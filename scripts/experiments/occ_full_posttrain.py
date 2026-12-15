"""Full-parameter SmolVLA pilot with source-stratified, masked action supervision."""

import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
import json
from pathlib import Path
import shutil
import time
from unittest.mock import patch


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument(
        "--manifest",
        type=Path,
        help="Success-only episode registry. Relative NPZ paths resolve from its directory.",
    )
    sources.add_argument("--smoke", action="store_true")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--local-full-checkpoint", action="store_true")
    parser.add_argument(
        "--mix", nargs=3, type=int, default=(25, 35, 40), metavar=("RESCUE", "OCC", "LIBERO")
    )
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--accumulation", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument(
        "--vlm-lr",
        type=float,
        help="VLM peak LR; --lr then controls the action expert and projections",
    )
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--start-update", type=int, default=0)
    parser.add_argument("--prefix-log", type=Path)
    parser.add_argument(
        "--draw-plan",
        type=Path,
        help="Ordered window selections required for the joint-batch controls",
    )
    parser.add_argument("--window-instructions", type=Path)
    parser.add_argument(
        "--advantage-labels",
        type=Path,
        help="Per-window signed labels on an unchanged success-only action bank",
    )
    parser.add_argument("--save-steps", type=int, nargs="+")
    parser.add_argument("--seed", type=int, default=9121)
    parser.add_argument(
        "--route",
        choices=("legacy", "mix", "mix_meta", "recap", "recap_plain", "dagger", "dagger_equal"),
        default="legacy",
    )
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument(
        "--extend",
        action="store_true",
        help="Supervise up to 50 observed actions of the same contiguous provenance",
    )
    parser.add_argument("--audit-action-noise", action="store_true")
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument(
        "--noise-reference",
        type=Path,
        help="Paired draw audit of the random-batch control at this seed",
    )
    parser.add_argument("--joint-batch", choices=("sum", "equal_norm", "random_pairs"))
    parser.add_argument("--vqa-manifest", type=Path)
    return parser.parse_args()


# Parse the CLI first so --help is available before installing the GPU stack.
if __name__ == "__main__":
    cli_args = parse_args()


import numpy as np
from PIL import Image
import torch
from safetensors.torch import load_file, load_model

from experiments import run_smolvla_executor_qualification as q


ROOT = Path(__file__).resolve().parents[2]
CONTRACT = ROOT / "configs/executor_contracts/smolvla_libero_a24_native.json"
SALAD = ROOT / "results/verified_memory/salad_short_student_20261127/sources"
SOURCES = ("rescue", "occ_success", "libero_demo")
HORIZON = 10


def read(path):
    return json.loads(path.read_text())


def smoke_manifest():
    # On initial state 18 the first two native seeds succeeded; on 20 all failed.
    cases = [(18, 83127), (18, 84127), *((20, s) for s in (81127, 82127, 83127, 84127))]
    records = []
    for layout, seed in cases:
        folder = SALAD / f"i{layout}_s{seed}"
        result = read(folder / "source.json")
        assert result["official"] and result["layout"] == layout and result["seed"] == seed
        records.append(
            {
                "episode": f"salad_{layout}_{seed}",
                "layout": layout,
                "source": "rescue",
                "task_id": "occ_libero_object_02",
                "instruction": "pick up the salad dressing and place it in the basket",
                "path": str(folder / "windows.npz"),
                "action_key": "teacher",
                "native_success": False,
                "official_success": True,
                "receipt": str(folder / "source.json"),
            }
        )
    return {"records": records, "heldout_layouts": {}, "diagnostic": True}


def source_bank(manifest, root):
    entries = defaultdict(list)
    episode_ids = set()
    for row in manifest["records"]:
        kind = row["source"]
        if kind not in SOURCES or row["episode"] in episode_ids or not row["official_success"]:
            raise ValueError(f"Invalid or duplicate training source {row['episode']}")
        episode_ids.add(row["episode"])
        # 同现场的对照策略也成功时，只能算成功示范。学生救回还要核对失败策略的权重哈希。
        if kind == "rescue":
            if row.get("reference_kind") == "student_128":
                if (
                    row.get("reference_success") is not False
                    or row.get("learner_success") is not False
                    or not row.get("reference_policy_sha256")
                    or row["reference_policy_sha256"] != row.get("policy_hash")
                ):
                    raise ValueError("Student rescue requires a matched failed reference policy")
            elif row.get("native_success") is not False:
                raise ValueError("Rescue requires a matched native failure")
        if kind == "occ_success" and row["native_success"] is not True:
            raise ValueError("Occ success requires successful unassisted execution")
        heldout = manifest["heldout_layouts"].get(row["task_id"], [])
        if kind != "libero_demo" and row["layout"] in heldout:
            raise ValueError(f"Held-out physical layout in training {row['episode']}")
        path = root / row["path"]
        with np.load(path, allow_pickle=False) as saved:
            windows = {k: saved[k] for k in ("images", "state", "mask")}
            actions = saved[row.get("action_key", "actions")]
        images, state, mask = (windows[k] for k in ("images", "state", "mask"))
        n = len(state)
        valid = (
            images.ndim == 5
            and images.shape[:2] == (n, 2)
            and images.shape[-1] == 3
            and images.dtype == np.uint8
            and state.shape == (n, 8)
            and actions.shape == (n, HORIZON, 7)
            and mask.shape == (n, HORIZON)
            and mask.dtype == bool
            and np.isfinite(state).all()
            and np.isfinite(actions[mask]).all()
            and np.abs(actions[mask]).max(initial=0) <= 1.00001
            and mask.any(axis=1).all()
        )
        if not valid or not n:
            raise ValueError(f"Invalid action, mask or observation contract in {path}")
        entries[kind].append((row, images, state, actions, mask))
    return entries


def load_policy(checkpoint, device, contract, local_full_checkpoint):
    local = q.LocalPolicy(checkpoint, contract, device, HORIZON)
    local.cfg.freeze_vision_encoder = False
    local.cfg.train_expert_only = False
    local.cfg.train_state_proj = True
    local.cfg.push_to_hub = False
    if local_full_checkpoint:
        from transformers import AutoConfig, AutoModelForImageTextToText

        def from_config(model_id, **_):
            config = AutoConfig.from_pretrained(model_id, local_files_only=True)
            return AutoModelForImageTextToText.from_config(config, dtype=torch.bfloat16)

        # The already-complete policy file supplies the VLM tensors in load().
        with patch.object(AutoModelForImageTextToText, "from_pretrained", side_effect=from_config):
            local.load()
    else:
        local.load()
    local.policy.float().requires_grad_(True).train()
    return local


def observed_actions(sample, index, width):
    """Join consecutive NAS10 blocks from one recorded segment, ending at handoff."""
    row, _, _, actions, mask = sample
    if row.get("no_stitch"):
        width = min(width, HORIZON)
    limit = index + (width + HORIZON - 1) // HORIZON
    valid = mask[index:limit].reshape(-1)[:width]
    # 只取从决策点开始的连续有效前缀。跳过空位再拼接，会把交接后的动作配给旧观测。
    ends = np.flatnonzero(~valid)
    length = int(ends[0]) if len(ends) else len(valid)
    if length < 1:
        raise ValueError("Missing action at decision boundary")
    return actions[index:limit].reshape(-1, 7)[:length]


def batch_for(local, sample, index, normalizer, contract, extend=False):
    row, images, state, actions, available = sample
    encoded = {"task": row["instruction"], "observation.state": state[index].astype(np.float32)}
    height, width = contract["image_size"]
    for feature, rgb in zip(contract["camera_map"], images[index], strict=True):
        resized = np.asarray(
            Image.fromarray(rgb).resize((width, height), Image.Resampling.BILINEAR)
        )
        encoded[feature] = np.ascontiguousarray(resized.transpose(2, 0, 1), dtype=np.float32) / 255
    batch = local.process(encoded)
    chunk = local.policy.config.chunk_size
    mask = torch.zeros(chunk, dtype=torch.bool)
    if extend:
        selected = torch.from_numpy(observed_actions(sample, index, chunk).astype(np.float32))
        mask[: len(selected)] = True
    else:
        mask[:HORIZON] = torch.from_numpy(available[index])
        selected = torch.from_numpy(actions[index].astype(np.float32))[mask[:HORIZON]]
    action = torch.zeros((chunk, 7), dtype=torch.float32)
    mean, std = normalizer["action.mean"], normalizer["action.std"]
    action[mask] = (selected - mean) / (std + 1e-8)
    batch["action"] = action.unsqueeze(0).to(local.device)
    batch["action_is_pad"] = (~mask).unsqueeze(0).to(local.device)
    return batch


def phase(name):
    if "vision_model" in name:
        return "vision"
    if ".vlm." in name:
        return "vision_language_connector" if ".connector." in name else "text_backbone"
    if ".lm_expert." in name:
        return "action_expert"
    return "control_projections"


def lr_group(name):
    if phase(name) in ("vision", "vision_language_connector", "text_backbone"):
        return "vlm"
    return "action"


def train(args):
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "training.jsonl").exists():
        raise ValueError("Use a fresh output directory for a new run")
    manifest = smoke_manifest() if args.smoke else read(args.manifest)
    bank = source_bank(manifest, ROOT if args.smoke else args.manifest.parent)
    route = getattr(args, "route", "legacy")
    queries = []
    if route == "mix_meta":
        from experiments import occ_posttrain_sources

        if any("duration_bin" not in row for row in manifest["records"]):
            raise ValueError("Metadata training requires a train-only duration registration")
    labels_path = getattr(args, "advantage_labels", None)
    if labels_path:
        if route != "recap" or not args.draw_plan or args.window_instructions or args.start_update:
            raise ValueError(
                "Dense return labels require a fresh, registered RECAP run without extra prompts"
            )
        from experiments import occ_recap_branch

        label_data = read(labels_path)
        if label_data["manifest_sha256"] != q.digest(args.manifest):
            raise ValueError("Advantage annotations belong to a different training pool")
        labels = label_data["labels"]
    elif route in ("recap", "recap_plain"):
        from experiments import occ_recap_branch

        if manifest.get("paired_recap_family") == "multitask_matched_first_chunk_v1":
            from experiments.occ_multitask_recap import paired_bank

            bank = paired_bank(bank)
        else:
            bank = occ_recap_branch.expand_bank(bank)
    elif route in ("dagger", "dagger_equal"):
        from experiments.occ_dagger_branch import load_queries

        queries = load_queries(manifest, args.manifest.parent)
        if not queries:
            raise ValueError("DAgger requires teacher annotations of the current student")
    ratios = (100, 0, 0) if args.smoke else tuple(args.mix)
    if min(ratios) < 0 or sum(ratios) != 100 or args.steps < 1 or args.accumulation < 1:
        raise ValueError("Mixture must add to 100 and training lengths must be positive")
    if any(weight and not bank[kind] for kind, weight in zip(SOURCES, ratios, strict=True)):
        raise ValueError("Every source with a nonzero sampling share must have verified windows")
    if not args.smoke and args.save_every < 1:
        raise ValueError("Full runs must save at least the final checkpoint")
    draw_plan = getattr(args, "draw_plan", None)
    planned = read(draw_plan)["rows"] if draw_plan else None
    samples_by_episode = {item[0]["episode"]: item for group in bank.values() for item in group}
    for item in queries:
        samples_by_episode[item[0]["episode"]] = item
    if planned is not None and len(planned) < args.steps * args.accumulation:
        raise ValueError("Not enough registered decision windows")
    instruction_file = getattr(args, "window_instructions", None)
    instructions = read(instruction_file)["instructions"] if instruction_file else {}
    if instructions and planned is None:
        raise ValueError("Window instruction experiments require registered draws")
    for episode, assigned in instructions.items():
        sample = samples_by_episode[episode]
        for window, prompt in assigned.items():
            if not (
                0 <= int(window) < len(sample[2]) and isinstance(prompt, str) and prompt.strip()
            ):
                raise ValueError(f"Invalid window annotation: {episode}, {window}")
    start_update = getattr(args, "start_update", 0)
    prefix = []
    if start_update:
        if planned is None or not 0 < start_update < args.steps or not args.prefix_log:
            raise ValueError("A paired fork needs a registered schedule and its parent's updates")
        with args.prefix_log.open() as stream:
            for expected in range(1, start_update + 1):
                event = json.loads(next(stream))
                if event["step"] != expected:
                    raise ValueError("Parent update sequence is incomplete")
                prefix.append(event)
        if args.checkpoint.name != f"step_{start_update:06d}":
            raise ValueError("Fork weights and prefix step disagree")
    contract = read(CONTRACT)
    normalizer_path = next(args.checkpoint.glob("policy_preprocessor_step*normalizer*.safetensors"))
    normalizer = load_file(str(normalizer_path))
    if not torch.all(normalizer["action.std"] > 0):
        raise ValueError("Checkpoint uses a degenerate action scale")
    if getattr(args, "deterministic", False):
        import os

        if args.device.startswith("cuda") and os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (
            ":4096:8",
            ":16:8",
        ):
            raise ValueError(
                "Launch deterministic CUDA training with a reproducible cuBLAS workspace"
            )
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    groups = dict(zip(SOURCES, ratios, strict=True))
    profile = {
        "diagnostic_only": args.smoke,
        "device": args.device,
        "steps": args.steps,
        "effective_batch": args.accumulation,
        "learning_rate": args.lr,
        "sampling_percent": groups,
        "pool": {
            kind: {
                "episodes": len(data),
                "windows": sum(len(x[2]) for x in data),
                "control_labels": sum(int(x[4].sum()) for x in data),
            }
            for kind, data in bank.items()
        },
        "optimizer_restart_at": start_update or None,
        "prefix_log": str(args.prefix_log) if start_update else None,
        "draw_plan_sha256": q.digest(draw_plan) if draw_plan else None,
        "instruction_sha256": q.digest(instruction_file) if instruction_file else None,
        "route": route,
        "warmup": getattr(args, "warmup", 0),
        "contiguous_chunk_labels": getattr(args, "extend", False),
        "current_student_queries": len(queries),
        "sampling_seed": args.seed,
        "checkpoint": str(args.checkpoint),
        "base_sha256": q.digest(args.checkpoint / "model.safetensors"),
        "sources": manifest,
    }
    if getattr(args, "deterministic", False):
        profile["determinism"] = dict(
            torch_version=str(torch.__version__),
            algorithms=torch.are_deterministic_algorithms_enabled(),
            warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
            cudnn_benchmark=torch.backends.cudnn.benchmark,
            cublas_workspace=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        )
    if getattr(args, "joint_batch", None):
        profile["joint_batch"] = args.joint_batch
    if labels_path:
        profile["advantage_labels_sha256"] = q.digest(labels_path)
    q.write_json(args.out / "protocol.json", profile)
    print("Registered", profile["pool"], groups, args.device, flush=True)
    local = load_policy(args.checkpoint, args.device, contract, args.local_full_checkpoint)
    policy = local.policy
    if route != "legacy":
        # The VLM constructor may instantiate BF16 tensors; preserve the full saved
        # base or previous FP32 student exactly when starting another round.
        load_model(policy, args.checkpoint / "model.safetensors", strict=True, device="cpu")
    joint = None
    if getattr(args, "joint_batch", None):
        from experiments.occ_balanced_joint import JointBatch

        joint = JointBatch(args, planned, policy)
    noise_audit = None
    qa_training = None
    if getattr(args, "audit_action_noise", False) or getattr(args, "vqa_manifest", None):
        from experiments.occ_shared_vqa import ActionNoise, QATrain, VisualQA

        noise_audit = ActionNoise(policy.model)
        if args.vqa_manifest:
            qa_training = QATrain(
                VisualQA(policy, args.vqa_manifest), args.out, args.steps - start_update, args.seed
            )
    named = dict(policy.named_parameters())
    assert all(p.requires_grad for p in named.values())
    vlm_lr = getattr(args, "vlm_lr", None)
    rates = {"action": args.lr, "vlm": args.lr if vlm_lr is None else vlm_lr}
    if not np.isfinite(list(rates.values())).all() or args.lr <= 0 or rates["vlm"] < 0:
        raise ValueError(
            "Learning rates must be finite, with positive action LR and nonnegative VLM LR"
        )
    if vlm_lr is None:
        optimizer = torch.optim.AdamW(named.values(), lr=args.lr, weight_decay=0.01, foreach=False)
    else:
        # A zero VLM rate keeps its weights fixed. Its gradients still contribute to the
        # common clipping norm so changing the VLM rate doesn't silently change that rule.
        partitions = [
            {"name": group, "params": [p for n, p in named.items() if lr_group(n) == group]}
            for group in rates
        ]
        optimizer = torch.optim.AdamW(partitions, lr=args.lr, weight_decay=0.01, foreach=False)
    param_counts = Counter()
    for name, parameter in named.items():
        param_counts[phase(name)] += parameter.numel()
    q.write_json(args.out / "parameters.json", {"all_parameter_groups": dict(param_counts)})
    if vlm_lr is not None:
        q.write_json(
            args.out / "learning_rates.json",
            {
                "peak": rates,
                "warmup_updates": getattr(args, "warmup", 0),
                "schedule": "linear warmup, then constant",
                "global_clip_before_adamw": 1.0,
                "betas": optimizer.defaults["betas"],
                "eps": optimizer.defaults["eps"],
                "weight_decay": optimizer.defaults["weight_decay"],
                "including_zero_lr_in_clip": True,
                "parameter_count": {
                    g["name"]: sum(p.numel() for p in g["params"]) for g in partitions
                },
                "phase_mapping": {phase(n): lr_group(n) for n in named},
            },
        )
    counts = Counter()
    origins, tags, draws_by_episode = Counter(), Counter(), Counter()
    valid_actions = 0
    controls_by_origin = Counter()
    cond_rng = np.random.default_rng(args.seed + 201)
    if prefix:
        counts.update(prefix[-1]["draws"])
        origins.update(prefix[-1]["origin_counts"])
        tags.update(prefix[-1]["condition_counts"])
        controls_by_origin.update(prefix[-1]["control_presentations_by_origin"])
        valid_actions = prefix[-1]["action_target_presentations"]
        draws_by_episode.update(
            slot["episode"] for slot in planned[: start_update * args.accumulation]
        )
        for event in prefix:
            q.append_json(args.out / "training.jsonl", event)
    caption_exposures = Counter()
    latest_query = False
    start = time.monotonic()
    # Allocating exactly the requested source proportions each cycle eases comparisons.
    draw = np.repeat(SOURCES, ratios)
    deck = []
    for i in range(start_update + 1, args.steps + 1):
        warmup = getattr(args, "warmup", 0)
        multiplier = min(1, (i - start_update) / warmup) if warmup else 1.0
        lr = args.lr * multiplier
        for group in optimizer.param_groups:
            group["lr"] = rates[group.get("name", "action")] * multiplier
        optimizer.zero_grad(set_to_none=True)
        value = 0.0
        for micro in range(args.accumulation):
            prompt = None
            if planned is None:
                if not deck:
                    deck = rng.permutation(draw).tolist()
                kind = deck.pop()
                population = bank[kind]
                if kind == "rescue" and queries:
                    latest_query = not latest_query
                    if latest_query:
                        population = queries
                sample = population[int(rng.integers(len(population)))]
            else:
                slot = planned[(i - 1) * args.accumulation + micro]
                sample = samples_by_episode[slot["episode"]]
                kind, index = slot["source"], slot["window"]
                stratum = "rescue" if sample[0]["source"] == "dagger_query" else sample[0]["source"]
                if stratum != kind or not 0 <= index < len(sample[2]):
                    raise ValueError(f"Registered draw inconsistent with data: {slot}")
                prompt = instructions.get(slot["episode"], {}).get(str(index))
                if prompt:
                    sample = (
                        {**sample[0], "instruction": prompt, "used_condition": "scene"},
                        *sample[1:],
                    )

            if route == "recap":
                if labels_path:
                    row = sample[0]
                    sign = "none" if kind == "libero_demo" else labels[row["episode"]][str(index)]
                    sample = ({**row, "advantage_condition": sign}, *sample[1:])
                sample = occ_recap_branch.condition_sample(sample, cond_rng.random())
            elif route == "mix_meta":
                unconditioned = sample[0]["instruction"]
                sample = occ_posttrain_sources.annotate_metadata(sample, *cond_rng.random(2))
                active = sample[0]["instruction"] != unconditioned
                sample[0]["used_condition"] = sample[0]["duration_bin"] if active else "none"
            if prompt:
                caption_exposures[sample[0]["instruction"]] += 1
            weight = float(sample[0].get("loss_weight", 1)) if route == "dagger" else 1.0
            if not np.isfinite(weight) or weight <= 0:
                raise ValueError("Invalid teacher-query weight")
            origins[sample[0].get("action_origin", kind)] += 1
            tags[sample[0].get("used_condition", "none")] += 1
            draws_by_episode[sample[0]["episode"]] += 1
            if planned is None:
                index = int(rng.integers(len(sample[2])))
            counts[kind] += 1
            batch = batch_for(
                local, sample, index, normalizer, contract, getattr(args, "extend", False)
            )
            valid = int((~batch["action_is_pad"]).sum())
            valid_actions += valid
            controls_by_origin[sample[0].get("action_origin", kind)] += valid
            amp = (
                torch.autocast("cuda", dtype=torch.bfloat16)
                if args.device.startswith("cuda")
                else nullcontext()
            )
            with amp:
                loss, _ = policy(batch)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite flow-matching loss")
            (loss * weight / args.accumulation).backward()
            value += float(loss.detach()) / args.accumulation
            if joint is not None and micro == 1:
                joint.split(optimizer)
        if joint is not None:
            task_stats = joint.merge()
        if qa_training is not None:
            qa_training.backward(i - start_update - 1)
        component_norms = {}
        if vlm_lr is not None and (i == start_update + 1 or i % 32 == 0 or i == args.steps):
            for group in optimizer.param_groups:
                grads = [p.grad.detach() for p in group["params"] if p.grad is not None]
                component_norms[group["name"]] = float(
                    torch.linalg.vector_norm(
                        torch.stack([torch.linalg.vector_norm(g) for g in grads])
                    )
                )
        grad_norm = torch.nn.utils.clip_grad_norm_(
            named.values(), 1.0, foreach=False, error_if_nonfinite=True
        )
        probe = {}
        if i == start_update + 1:
            for name, parameter in named.items():
                part = phase(name)
                if parameter.grad is not None and part not in probe:
                    grad = parameter.grad.detach().flatten()
                    location = int(grad.abs().argmax())
                    if vlm_lr is not None and rates[lr_group(name)] > 0:
                        # During very low LR warmup the largest gradient can belong
                        # to a weight whose FP32 spacing exceeds the requested update.
                        weights = parameter.detach().flatten()
                        representable = weights.abs() < rates[lr_group(name)] * multiplier * 2**21
                        candidate = int(torch.argmax(grad.abs() * representable))
                        if representable[candidate] and grad[candidate] != 0:
                            location = candidate
                    if float(grad[location]) != 0:
                        probe[part] = (
                            parameter,
                            location,
                            float(parameter.detach().flatten()[location]),
                            name,
                        )
        optimizer.step()
        if i == start_update + 1:
            updates = {
                part: {"weight": name, "delta": float(param.detach().flatten()[j]) - before}
                for part, (param, j, before, name) in probe.items()
            }
            if set(updates) != set(param_counts) or any(
                (u["delta"] == 0) != (rates[lr_group(u["weight"])] == 0) for u in updates.values()
            ):
                raise RuntimeError(f"Missing first-step update in a model component {updates}")
            q.write_json(args.out / "updates.json", updates)
        event = {
            "step": i,
            "loss": value,
            "lr": lr,
            "action_target_presentations": valid_actions,
            "origin_counts": dict(origins),
            "control_presentations_by_origin": dict(controls_by_origin),
            "condition_counts": dict(tags),
            "grad_norm": float(grad_norm),
            "draws": dict(counts),
            "seconds": round(
                time.monotonic() - start + (prefix[-1]["seconds"] if prefix else 0), 2
            ),
        }
        if joint is not None:
            event["joint"] = task_stats
        if vlm_lr is not None:
            event["lr_by_group"] = {g["name"]: g["lr"] for g in optimizer.param_groups}
            if component_norms:
                event["grad_norm_before_clip_by_group"] = component_norms
        if args.device.startswith("cuda"):
            event["peak_cuda_allocated_gib"] = torch.cuda.max_memory_allocated(args.device) / 2**30
            event["peak_cuda_reserved_gib"] = torch.cuda.max_memory_reserved(args.device) / 2**30
        elif args.device == "mps":
            event["mps_driver_allocated_gib"] = torch.mps.driver_allocated_memory() / 2**30
        q.append_json(args.out / "training.jsonl", event)
        print(json.dumps(event), flush=True)
        selected_steps = getattr(args, "save_steps", None)
        save = (
            i in selected_steps if selected_steps else args.save_every and i % args.save_every == 0
        )
        if save or (i == args.steps and args.save_every):
            staged = args.out / f".step_{i:06d}.tmp"
            staged.mkdir()
            policy.save_pretrained(staged)
            for file in args.checkpoint.glob("policy_*"):
                if file.is_file():
                    shutil.copy2(file, staged / file.name)
            ckpt_dir = args.out / f"step_{i:06d}"
            staged.rename(ckpt_dir)
            if (
                planned
                and route == "dagger"
                and i == 256
                and manifest.get("verify_warmstart_at_256")
            ):
                actual = q.digest(ckpt_dir / "model.safetensors")
                same_bytes = actual == manifest["student_sha256"]
                if not same_bytes:
                    from safetensors import safe_open

                    reference = Path(manifest["query_checkpoint"])
                    with (
                        safe_open(reference, framework="pt", device="cpu") as a,
                        safe_open(
                            ckpt_dir / "model.safetensors", framework="pt", device="cpu"
                        ) as b,
                    ):
                        if set(a.keys()) != set(b.keys()) or any(
                            not torch.equal(a.get_tensor(k), b.get_tensor(k)) for k in a.keys()
                        ):
                            raise RuntimeError(
                                "DAgger at 256 differs from the actual query-generating student"
                            )
                q.write_json(
                    args.out / "warmstart_match.json",
                    {
                        "step": 256,
                        "equal_tensors": True,
                        "equal_files": same_bytes,
                        "query_sha": manifest["student_sha256"],
                        "student_sha": actual,
                    },
                )

    if joint is not None:
        joint.verify(noise_audit.result(), args.out)
    if noise_audit is not None:
        q.write_json(args.out / "action_noise.json", noise_audit.result())
    if instructions:
        q.write_json(args.out / "instruction_exposure.json", dict(caption_exposures))
    q.write_json(args.out / "draws_by_episode.json", dict(draws_by_episode))
    q.write_json(args.out / "complete.json", event)


if __name__ == "__main__":
    train(cli_args)

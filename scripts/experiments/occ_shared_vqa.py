"""Co-train SmolVLA with an auxiliary two-view, two-time-point language question."""

import argparse
from collections import Counter
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_model
from torch.nn import functional as F

from experiments import occ_full_posttrain as fit

ANSWERS = ("more occluded", "less occluded")
CAMERAS = ("Previous front:", "Previous wrist:", "Current front:", "Current wrist:")
WEIGHT = 0.1


def snapshot_rng(device):
    def digest(state):
        return hashlib.sha256(state.cpu().numpy().tobytes()).hexdigest()

    return (
        digest(torch.get_rng_state()),
        digest(torch.cuda.get_rng_state(device)) if device.type == "cuda" else None,
    )


class ActionNoise:
    """Record the original implementation's actual draws; do not replace its generator."""

    def __init__(self, action_model):
        self.hashes = {}
        self.counts = Counter()
        for key in ("sample_noise", "sample_time"):
            self.hashes[key] = hashlib.sha256()
            setattr(action_model, key, self.wrap(key, getattr(action_model, key)))

    def wrap(self, key, original):
        def sample(*a, **kw):
            result = original(*a, **kw)
            self.hashes[key].update(
                result.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
            )
            self.counts[key] += 1
            return result

        return sample

    def result(self):
        return {
            "counts": dict(self.counts),
            "sha256": {k: v.hexdigest() for k, v in self.hashes.items()},
        }


class VisualQA:
    """Use the checkpoint's vision encoder, connector, text layers and native vocabulary."""

    def __init__(self, policy, manifest):
        self.manifest = Path(manifest)
        self.record = fit.read(self.manifest)
        self.rows = self.record["rows"]
        self.expert = policy.model.vlm_with_expert
        self.vlm = self.expert.vlm
        self.text = self.expert.get_vlm_model().text_model
        self.tokenizer = self.expert.processor.tokenizer
        self.device = next(self.text.parameters()).device
        self.tokens = {}
        # The shared suffix "occluded" cannot distinguish the classes. Supervise
        # the discriminating first answer word over the entire native vocabulary.
        word_ids = [
            self.tokenizer.encode(" " + s.split()[0], add_special_tokens=False) for s in ANSWERS
        ]
        if any(len(ids) != 1 for ids in word_ids) or word_ids[0] == word_ids[1]:
            raise ValueError(f"Answer-word tokenization drift {word_ids}")
        self.answers = torch.tensor([ids[0] for ids in word_ids], device=self.device)
        self.head = self.vlm.get_output_embeddings()
        if self.head is None:
            raise ValueError("Missing native vocabulary projection")
        self.question = self.record.get("question") or self.rows[0]["question"]
        if any(r.get("question", self.question) != self.question for r in self.rows):
            raise ValueError("Question must be identical across examples")
        if not self.rows or any(r["answer"] not in ANSWERS for r in self.rows):
            raise ValueError("Empty dataset or invalid answer")
        self.cache = {}

    def embed_text(self, s):
        if s not in self.tokens:
            ids = self.tokenizer.encode(s, add_special_tokens=False)
            self.tokens[s] = torch.tensor(ids, device=self.device).unsqueeze(0)
        return self.expert.embed_language_tokens(self.tokens[s])

    def logits(self, row, variant="ordered"):
        path = self.manifest.parent / row["images"]
        if path not in self.cache:
            with np.load(path, allow_pickle=False) as archive:
                frames = archive["frames"]
            assert frames.ndim == 4 and frames.shape[0] == 4 and frames.shape[-1] == 3
            if frames.dtype != np.uint8:
                raise ValueError("Expected uint8 RGB camera frames")
            self.cache[path] = np.array(frames, copy=True)
        order = {"ordered": [0, 1, 2, 3], "repeat_current": [2, 3, 2, 3], "reverse": [2, 3, 0, 1]}[
            variant
        ]
        image = (
            torch.from_numpy(self.cache[path][order]).to(self.device).permute(0, 3, 1, 2).float()
            / 127.5
            - 1
        )
        # 256 square matches native policy observations; multiples of patch_size
        # and pixel-shuffle stride preserve the vision connector geometry.
        image = F.interpolate(image, size=(256, 256), mode="bilinear", align_corners=False)
        visual = self.expert.embed_image(image)
        blocks = []
        for index, name in enumerate(CAMERAS):
            blocks.extend([self.embed_text(name), visual[index : index + 1]])
        blocks.append(self.embed_text("\n" + self.question + "\nAnswer:"))
        # Use the native causal LM pathway of the same 16 retained VLM layers.
        # The robot action path separately receives only its original task.
        hidden = self.text(
            inputs_embeds=torch.cat(blocks, dim=1), use_cache=False, return_dict=True
        ).last_hidden_state[:, -1]
        return self.head(hidden).float()

    def target(self, row):
        return self.answers[ANSWERS.index(row["answer"])].view(1)

    def decode(self, logits):
        raw_id = int(logits.argmax(dim=1)[0])
        pair = logits[0].index_select(0, self.answers)
        return {
            "prediction": ANSWERS[int(pair.argmax())],
            "greedy_vocab_word": self.tokenizer.decode([raw_id]),
            "answer_token_ids": self.answers.tolist(),
            "choice_logits": pair.detach().cpu().tolist(),
        }


class QATrain:
    def __init__(self, qa, outf, count, seed):
        self.qa, self.out = qa, outf
        grouped = {}
        for row in qa.rows:
            grouped.setdefault(row["pair_id"], []).append(row)
        if not all(
            len(rr) == 2 and {r["answer"] for r in rr} == set(ANSWERS) for rr in grouped.values()
        ):
            raise ValueError("Each pair must contain opposite answers")
        # Pair order is based only on IDs, so both arms see precisely the same
        # frames every update even when all answers are swapped.
        rng = np.random.default_rng(seed + 909)
        self.plan = []
        while len(self.plan) < count:
            for pair in rng.permutation(sorted(grouped)):
                rows = sorted(grouped[pair], key=lambda r: r["id"])
                self.plan.extend([rows[k] for k in rng.permutation(2)])
        self.plan = self.plan[:count]
        fit.q.write_json(
            outf / "vqa_training_config.json",
            {
                "data": str(qa.manifest),
                "data_sha256": fit.q.digest(qa.manifest),
                "weight": WEIGHT,
                "optimizer_steps": count,
                "visual_resolution": 256,
                "lm_vocab_size": qa.head.weight.shape[0],
                "answer_ids": qa.answers.tolist(),
                "ordered_ids": [r["id"] for r in self.plan],
                "deployment": "original instruction only",
                "objectives": "native-vocabulary first distinguishing answer token CE; ordinary action flow matching",
            },
        )

    def backward(self, offset):
        qa = self.qa
        rng0 = snapshot_rng(qa.device)
        devices = [qa.device] if qa.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            row = self.plan[offset]
            with torch.autocast("cuda", dtype=torch.bfloat16) if devices else nullcontext():
                logits = qa.logits(row)
                loss = F.cross_entropy(logits, qa.target(row))
            if not torch.isfinite(loss):
                raise FloatingPointError("Invalid VQA CE")
            if offset == 0:
                probes = {
                    "vision": next(qa.expert.get_vlm_model().vision_model.parameters()),
                    "connector": next(qa.expert.get_vlm_model().connector.parameters()),
                    "text_layer0_q_proj": qa.text.layers[0].self_attn.q_proj.weight,
                }
                gradient = torch.autograd.grad(loss, list(probes.values()), retain_graph=True)
                v = {
                    k: float(t.detach().float().norm())
                    for k, t in zip(probes, gradient, strict=True)
                }
                if any(not np.isfinite(x) or x <= 0 for x in v.values()):
                    raise ValueError(f"VQA did not reach all shared modules {v}")
                fit.q.write_json(self.out / "vqa_shared_gradients.json", v)
                combined = {}
                for (name, parameter), qa_grad in zip(probes.items(), gradient, strict=True):
                    action_grad = parameter.grad
                    auxiliary = qa_grad.detach().flatten().float()
                    action = None if action_grad is None else action_grad.detach().flatten().float()
                    action_norm = 0.0 if action is None else float(action.norm())
                    combined[name] = {
                        "action_norm": action_norm,
                        "qa_norm_unweighted": v[name],
                        "weighted_qa_to_action_norm_ratio": WEIGHT * v[name] / action_norm
                        if action_norm
                        else None,
                        "cosine": float(F.cosine_similarity(auxiliary, action, dim=0))
                        if action_norm
                        else None,
                    }
                fit.q.write_json(self.out / "first_update_gradient_alignment.json", combined)
            (WEIGHT * loss).backward()
            receipt = {
                **qa.decode(logits),
                "update_after_fork": offset + 1,
                "id": row["id"],
                "target": row["answer"],
                "vqa_ce": float(loss.detach()),
            }
        if snapshot_rng(qa.device) != rng0:
            raise RuntimeError("Auxiliary QA changed the action RNG stream")
        fit.q.append_json(self.out / "vqa_updates.jsonl", receipt)


def assess(args):
    cfg = fit.read(fit.CONTRACT)
    torch.set_num_threads(2)
    p = fit.load_policy(args.checkpoint, args.device, cfg, True).policy
    load_model(p, args.checkpoint / "model.safetensors", strict=True, device="cpu")
    p.eval().requires_grad_(False)
    qa = VisualQA(p, args.manifest)
    rows = []
    with torch.inference_mode():
        for row in qa.rows:
            with (
                torch.autocast("cuda", dtype=torch.bfloat16)
                if qa.device.type == "cuda"
                else nullcontext()
            ):
                logits = qa.logits(row, args.variant)
            out = qa.decode(logits)
            out.update(
                id=row["id"],
                pair_id=row["pair_id"],
                target=row["answer"],
                ce=float(F.cross_entropy(logits, qa.target(row))),
            )
            rows.append(out)
    fit.q.write_json(
        args.out,
        {
            "model_sha256": fit.q.digest(args.checkpoint / "model.safetensors"),
            "manifest_sha256": fit.q.digest(args.manifest),
            "variant": args.variant,
            "rows": rows,
            "accuracy": sum(r["prediction"] == r["target"] for r in rows) / len(rows),
            "greedy_vocab_accuracy": sum(
                r["greedy_vocab_word"].strip() == r["target"].split()[0] for r in rows
            )
            / len(rows),
        },
    )
    print("VQA scores", args.out, len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--variant", choices=("ordered", "repeat_current", "reverse"), default="ordered")
    p.add_argument("--device", default="cuda:0")
    assess(p.parse_args())

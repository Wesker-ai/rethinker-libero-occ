#!/usr/bin/env python3
"""Independent local SmolVLA qualification; no dimension repair or implicit clipping."""

from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
TASK_IDS = {
    "milk": "libero-occ-object-pick-up-the-milk-and-place-it-in-the-basket",
    "soup": "libero-occ-object-pick-up-the-alphabet-soup-and-place-it-in-the-basket",
    "bowl": "libero-occ-goal-put-the-bowl-on-the-plate",
}
PROPRIO = {
    "robot0_eef_pos": 3,
    "robot0_eef_quat": 4,
    "robot0_gripper_qpos": 2,
    "robot0_joint_pos": 7,
    "robot0_joint_vel": 7,
}
CAMERAS = {"agentview_image", "robot0_eye_in_hand_image"}
SOURCE_PATHS = (
    "scripts/experiments/run_smolvla_executor_qualification.py",
    "tests/unit/test_smolvla_executor_qualification.py",
    "docs/executor.md",
    "src/robot/libero_env.py",
)


class ContractError(ValueError):
    pass


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def jsonable(value):
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, np.generic):
        return jsonable(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [jsonable(v) for v in value]
    return value


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(jsonable(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def append_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        stream.write(json.dumps(jsonable(value), allow_nan=False) + "\n")


def array_audit(value):
    a = np.asarray(value)
    return dict(
        shape=list(a.shape), dtype=str(a.dtype), sha256=hashlib.sha256(a.tobytes()).hexdigest()
    )


def finite_array(value, shape, name):
    a = np.asarray(value)
    if a.shape != tuple(shape) or a.dtype.kind not in "fiu" or not np.isfinite(a).all():
        raise ContractError(
            f"{name}: exact finite numeric shape {tuple(shape)} required; got {a.shape}/{a.dtype}"
        )
    return a.astype(np.float32)


def quat_xyzw_to_axis_angle(value):
    """Match LeRobot LIBERO _quat2axisangle, including negative w, without hemisphere changes."""
    q = finite_array(value, (4,), "quaternion_xyzw")
    if abs(float(np.linalg.norm(q)) - 1.0) > 1e-3:
        raise ContractError("nonunit quaternion")
    # This numeric w clamp is the official orientation conversion, not action clipping.
    w = np.clip(q[3], -1.0, 1.0)
    den = np.sqrt(1.0 - w * w)
    return (
        (2.0 * np.arccos(w) * q[:3] / den).astype(np.float32)
        if den > 1e-10
        else np.zeros(3, np.float32)
    )


def validate_contract(c):
    required = {
        "schema",
        "provenance",
        "camera_map",
        "raw_image_size",
        "image_size",
        "image_transform",
        "state_fields",
        "action_semantics",
        "normalization_mapping",
        "nominal_action_low",
        "nominal_action_high",
        "allow_outside_nominal_action_range",
        "range_mode",
    }
    if set(c) != required or c["schema"] != "smolvla_executor_contract/v1":
        raise ContractError("explicit v1 contract fields required")
    if not isinstance(c["provenance"], str) or not c["provenance"].strip():
        raise ContractError("training/official contract provenance required")
    if c["image_transform"] not in ("none", "vertical", "rot180"):
        raise ContractError("explicit image transform required")
    for key in ("raw_image_size", "image_size"):
        if (
            not isinstance(c[key], list)
            or len(c[key]) != 2
            or any(type(v) is not int or v < 1 for v in c[key])
        ):
            raise ContractError("image sizes are exact [height,width]")
    mapping = c["camera_map"]
    if (
        not isinstance(mapping, dict)
        or not mapping
        or any(
            not k.startswith("observation.images.") or v not in CAMERAS for k, v in mapping.items()
        )
    ):
        raise ContractError("only explicitly mapped real RGB cameras are allowed; no zero fill")
    if len(set(mapping.values())) != len(mapping):
        raise ContractError("duplicated source camera")
    if not isinstance(c["state_fields"], list) or not c["state_fields"]:
        raise ContractError("state fields required")
    seen, dimension = set(), 0
    for field in c["state_fields"]:
        if (
            set(field) != {"key", "shape", "transform"}
            or field["key"] not in PROPRIO
            or field["key"] in seen
        ):
            raise ContractError("unique proprioceptive field required")
        seen.add(field["key"])
        if field["shape"] != [PROPRIO[field["key"]]]:
            raise ContractError("raw state field shape mismatch")
        if field["transform"] == "quat_xyzw_to_axis_angle" and field["key"] == "robot0_eef_quat":
            dimension += 3
        elif field["transform"] == "identity":
            dimension += field["shape"][0]
        else:
            raise ContractError("unsupported state transform")
    if c["action_semantics"] != "libero_osc_pose_delta_xyz_axisangle_gripper":
        raise ContractError("unsupported action meaning")
    if c["range_mode"] not in ("reject", "clip_to_env"):
        raise ContractError("explicit reject or clip_to_env range mode required")
    if c["normalization_mapping"] != {
        "VISUAL": "IDENTITY",
        "STATE": "MEAN_STD",
        "ACTION": "MEAN_STD",
    }:
        raise ContractError("this runner supports saved IDENTITY/MEAN_STD/MEAN_STD only")
    lo = finite_array(c["nominal_action_low"], (7,), "nominal_action_low")
    hi = finite_array(c["nominal_action_high"], (7,), "nominal_action_high")
    if not np.all(lo < hi) or type(c["allow_outside_nominal_action_range"]) is not bool:
        raise ContractError("invalid nominal action bounds")
    return dimension


def encode_observation(obs, instruction, c):
    from PIL import Image

    dimension = validate_contract(c)
    if not isinstance(instruction, str) or not instruction.strip():
        raise ContractError("full task text required")
    encoded, sources = {}, {}
    for feature, key in c["camera_map"].items():
        if key not in obs:
            raise ContractError(f"missing required camera: {key}")
        image = np.asarray(obs[key])
        if image.shape != (*c["raw_image_size"], 3) or image.dtype != np.uint8:
            raise ContractError(f"{key}: raw HWC uint8 shape mismatch")
        sources[key] = array_audit(image)
        if c["image_transform"] == "vertical":
            image = image[::-1]
        elif c["image_transform"] == "rot180":
            image = image[::-1, ::-1]
        if list(image.shape[:2]) != c["image_size"]:
            image = np.asarray(
                Image.fromarray(image).resize(
                    tuple(reversed(c["image_size"])), Image.Resampling.BILINEAR
                )
            )
        encoded[feature] = np.ascontiguousarray(image.transpose(2, 0, 1), dtype=np.float32) / 255.0
    parts = []
    for field in c["state_fields"]:
        key = field["key"]
        if key not in obs:
            raise ContractError(f"missing required proprioception: {key}")
        a = finite_array(obs[key], field["shape"], key)
        sources[key] = array_audit(a)
        parts.append(quat_xyzw_to_axis_angle(a) if field["transform"] != "identity" else a)
    encoded["observation.state"] = finite_array(
        np.concatenate(parts), (dimension,), "encoded state"
    )
    encoded["task"] = instruction
    audit = {
        "raw_sources": sources,
        "encoded": {k: array_audit(v) for k, v in encoded.items() if k != "task"},
        "task_sha256": hashlib.sha256(instruction.encode()).hexdigest(),
        "policy_keys": list(encoded),
    }
    return encoded, audit


def synthetic_observation(c):
    obs = {key: np.zeros((*c["raw_image_size"], 3), np.uint8) for key in c["camera_map"].values()}
    for field in c["state_fields"]:
        obs[field["key"]] = np.zeros(field["shape"], np.float32)
    if "robot0_eef_quat" in obs:
        obs["robot0_eef_quat"][3] = 1.0
    return obs


def seed_case(seed, device, *, torch_module=None):
    """Reset sampling streams per scheduled case; not a bitwise CUDA determinism claim."""
    if type(seed) is not int or not 0 <= seed <= 2**32 - 1:
        raise ContractError("case seed must fit uint32")
    if torch_module is None:
        import torch as torch_module
    random.seed(seed)
    np.random.seed(seed)
    torch_module.manual_seed(seed)
    cuda_explicit = device.startswith("cuda")
    if cuda_explicit:
        torch_module.cuda.manual_seed_all(seed)
    return {
        "seed": seed,
        "random": True,
        "numpy": True,
        "torch": True,
        "cuda_explicit": cuda_explicit,
        "bitwise_determinism_claim": False,
    }


def validate_checkpoint(checkpoint, c, *, stats_loader=None):
    """Validate exact checkpoint feature and saved normalizer contracts on CPU."""
    dimension = validate_contract(c)
    cfg = json.loads((checkpoint / "config.json").read_text())
    features = cfg.get("input_features", {})
    expected = {k: {"type": "VISUAL", "shape": [3, *c["image_size"]]} for k in c["camera_map"]}
    expected["observation.state"] = {"type": "STATE", "shape": [dimension]}
    if (
        cfg.get("type") != "smolvla"
        or features != expected
        or cfg.get("output_features") != {"action": {"type": "ACTION", "shape": [7]}}
    ):
        raise ContractError(
            "checkpoint exact camera/state/action feature mismatch; no dimension repair"
        )
    if cfg.get("normalization_mapping") != c["normalization_mapping"]:
        raise ContractError("checkpoint normalization mapping mismatch")
    if stats_loader is None:
        from safetensors.numpy import load_file

        stats_loader = load_file
    bundles, token_config = {}, None
    for filename, registry, fields in [
        ("policy_preprocessor.json", "normalizer_processor", ("observation.state", "action")),
        ("policy_postprocessor.json", "unnormalizer_processor", ("action",)),
    ]:
        config = json.loads((checkpoint / filename).read_text())
        steps = config.get("steps", [])
        normalizers = [s for s in steps if s.get("registry_name") == registry]
        if len(normalizers) != 1:
            raise ContractError("exactly one saved normalizer/unnormalizer required")
        normalizer = normalizers[0]
        nc = normalizer["config"]
        if (
            nc.get("norm_map") != c["normalization_mapping"]
            or not math.isfinite(nc.get("eps", float("nan")))
            or nc["eps"] <= 0
        ):
            raise ContractError("normalizer map/epsilon mismatch")
        state_name = Path(normalizer["state_file"])
        if state_name.is_absolute() or ".." in state_name.parts:
            raise ContractError("normalizer state path escape")
        state_path = (checkpoint / state_name).resolve()
        if checkpoint.resolve() not in state_path.parents:
            raise ContractError("normalizer state outside checkpoint")
        statistics = stats_loader(str(state_path))
        for name in fields:
            dim = dimension if name == "observation.state" else 7
            if nc.get("features", {}).get(name) != {
                "type": "STATE" if name == "observation.state" else "ACTION",
                "shape": [dim],
            }:
                raise ContractError("normalizer feature dimensions mismatch")
            for stat in ("mean", "std"):
                finite_array(statistics[name + "." + stat], (dim,), name + "." + stat)
            if np.any(np.asarray(statistics[name + ".std"]) < 0):
                raise ContractError("negative std")
        bundles[registry] = statistics
        if filename == "policy_preprocessor.json":
            candidates = [
                s["config"] for s in steps if s.get("registry_name") == "tokenizer_processor"
            ]
            if len(candidates) != 1:
                raise ContractError("saved tokenizer contract required")
            token_config = candidates[0]
    for stat in ("mean", "std"):
        key = "action." + stat
        if not np.array_equal(
            bundles["normalizer_processor"][key], bundles["unnormalizer_processor"][key]
        ):
            raise ContractError("pre/post action normalizer statistics differ")
    return {
        "config": cfg,
        "tokenizer": token_config,
        "state_dim": dimension,
        "zero_action_std_dimensions": np.flatnonzero(
            np.asarray(bundles["unnormalizer_processor"]["action.std"]) == 0
        ).tolist(),
    }


def action_gate(action, c, action_spec):
    a = np.asarray(action)
    if a.shape == (1, 7):
        a = a[0]
    a = finite_array(a, (7,), "postprocessed action")
    low = finite_array(action_spec[0], (7,), "environment action_spec low")
    high = finite_array(action_spec[1], (7,), "environment action_spec high")
    if np.any(low >= high):
        raise ContractError("invalid environment action_spec")
    outside_nominal = np.flatnonzero(
        (a < c["nominal_action_low"]) | (a > c["nominal_action_high"])
    ).tolist()
    outside_env = np.flatnonzero((a < low) | (a > high)).tolist()
    allowed = (not outside_env or c["range_mode"] == "clip_to_env") and (
        not outside_nominal or c["allow_outside_nominal_action_range"]
    )
    sent = np.clip(a, low, high) if allowed and c["range_mode"] == "clip_to_env" else a.copy()
    clipped = np.flatnonzero(sent != a).tolist()
    return sent, dict(
        allowed=allowed,
        outside_nominal_dimensions=outside_nominal,
        outside_environment_dimensions=outside_env,
        range_mode=c["range_mode"],
        raw_policy_action=a.tolist(),
        sent_action=sent.tolist() if allowed else None,
        clipping_applied=bool(clipped),
        clipped_dimensions=clipped,
        environment_low=low.tolist(),
        environment_high=high.tolist(),
    )


def make_schedule(catalogue, task_names, variants, indices):
    if (
        not task_names
        or len(set(task_names)) != len(task_names)
        or not set(task_names) <= set(TASK_IDS)
    ):
        raise ContractError("fixed task subset required")
    if (
        not variants
        or len(set(variants)) != len(variants)
        or not set(variants) <= {"normal", "occ"}
    ):
        raise ContractError("fixed native variants required")
    if (
        not indices
        or len(set(indices)) != len(indices)
        or any(type(i) is not int or not 0 <= i < 50 for i in indices)
    ):
        raise ContractError("native init indices 0..49 required")
    by_id = {r["id"]: r for r in catalogue["tasks"]}
    rows = []
    for name in task_names:
        task = by_id[TASK_IDS[name]]
        md = task["metadata"]
        if not md["libero_suite"].endswith("_occluded"):
            raise ContractError("explicit public Occ catalogue required")
        for index in indices:
            for variant in variants:
                rows.append(
                    dict(
                        episode_id=f"{name}_{variant}_init{index}",
                        task_id=task["id"],
                        task_name=md["libero_task_name"],
                        suite=md["libero_suite"].removesuffix("_occluded")
                        if variant == "normal"
                        else md["libero_suite"],
                        variant=variant,
                        init_state_idx=index,
                        instruction=task["instruction"],
                    )
                )
    return rows


def policy_tensor_inputs(processed, expected_keys, instruction):
    """Check LeRobot's synthetic transition envelope, then omit it from policy input."""
    defaults = {
        "action": None,
        "next.reward": 0.0,
        "next.done": False,
        "next.truncated": False,
        "info": {},
    }
    if set(processed) != set(expected_keys) | set(defaults) | {"task"}:
        raise ContractError(
            "processed policy keys or transition envelope do not match saved input contract"
        )
    if processed["task"] != [instruction.rstrip("\n") + "\n"]:
        raise ContractError("saved processor changed the complete task string")
    for key, value in defaults.items():
        actual = processed[key]
        if type(actual) is not type(value) or actual != value:
            raise ContractError("nondefault transition metadata cannot enter policy: " + key)
    return {key: processed[key] for key in expected_keys}


def controller_contract(controller):
    if (
        not bool(getattr(controller, "use_delta", False))
        or not bool(getattr(controller, "use_ori", False))
        or getattr(controller, "control_dim", None) != 6
    ):
        raise ContractError("actual controller must use six-dimensional relative OSC pose commands")
    return {
        "class": type(controller).__module__ + "." + type(controller).__name__,
        "use_delta": True,
        "use_ori": True,
        "control_dim": 6,
        **{
            key: jsonable(getattr(controller, key, None))
            for key in (
                "input_min",
                "input_max",
                "output_min",
                "output_max",
                "control_freq",
                "impedance_mode",
            )
        },
    }


class LocalPolicy:
    def __init__(self, checkpoint, contract, device, n_action_steps=None):
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import make_pre_post_processors
        from transformers import AutoTokenizer

        self.torch, self.contract, self.path, self.device = torch, contract, checkpoint, device
        self.metadata = validate_checkpoint(checkpoint, contract)
        self.cfg = PreTrainedConfig.from_pretrained(str(checkpoint), local_files_only=True)
        self.cfg.device = "cpu"
        if n_action_steps is not None:
            if not 1 <= n_action_steps <= self.cfg.chunk_size:
                raise ContractError("n_action_steps outside chunk_size")
            self.cfg.n_action_steps = n_action_steps
        self.pre, self.post = make_pre_post_processors(
            policy_cfg=self.cfg,
            pretrained_path=str(checkpoint),
            preprocessor_overrides={"device_processor": {"device": "cpu"}},
        )
        tc = self.metadata["tokenizer"]
        self.tokenizer = AutoTokenizer.from_pretrained(tc["tokenizer_name"], local_files_only=True)
        self.max_tokens = int(tc["max_length"])
        self.policy = None
        self.reset_calls = 0
        self.select_calls = 0

    def process(self, encoded):
        tokens = self.tokenizer(
            encoded["task"].rstrip("\n") + "\n", truncation=False, add_special_tokens=True
        )["input_ids"]
        if len(tokens) > self.max_tokens:
            raise ContractError("complete task exceeds saved tokenizer length; refusing truncation")
        batch = {
            k: self.torch.from_numpy(v) if isinstance(v, np.ndarray) else v
            for k, v in encoded.items()
        }
        processed = self.pre(batch)
        expected_keys = {
            *self.contract["camera_map"],
            "observation.state",
            "observation.language.tokens",
            "observation.language.attention_mask",
        }
        processed = policy_tensor_inputs(processed, expected_keys, encoded["task"])
        for name, shape in {
            "observation.state": (1, self.metadata["state_dim"]),
            **{k: (1, 3, *self.contract["image_size"]) for k in self.contract["camera_map"]},
        }.items():
            value = processed[name]
            if tuple(value.shape) != shape or not self.torch.isfinite(value).all().item():
                raise ContractError("processed tensor shape/nonfinite: " + name)
        ids = processed["observation.language.tokens"]
        mask = processed["observation.language.attention_mask"]
        if tuple(ids.shape) != (1, self.max_tokens) or tuple(mask.shape) != (1, self.max_tokens):
            raise ContractError("processed tokenizer shape mismatch")
        if ids.dtype != self.torch.int64 or not self.torch.all((mask == 0) | (mask == 1)).item():
            raise ContractError("invalid tokens/attention mask")
        if ids[0][mask[0].bool()].detach().cpu().tolist() != tokens:
            raise ContractError("saved processor changed/truncated complete task tokens")
        return processed

    def preflight(self, encoded):
        processed = self.process(encoded)
        action = self.post(self.torch.zeros((1, 7), dtype=self.torch.float32))
        finite_array(action.detach().cpu().numpy(), (1, 7), "CPU postprocessor output")
        return {
            "processed_shapes": {
                k: list(v.shape) for k, v in processed.items() if hasattr(v, "shape")
            },
            "processed_finite": True,
            "model_loaded": False,
            "model_select_calls": 0,
            "cuda_initialized": self.torch.cuda.is_initialized(),
            "zero_action_std_dimensions": self.metadata["zero_action_std_dimensions"],
        }

    def load(self):
        import inspect
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        from lerobot.policies.factory import make_pre_post_processors

        self.cfg.device = self.device
        self.policy = SmolVLAPolicy.from_pretrained(
            str(self.path), config=self.cfg, local_files_only=True, strict=True
        )
        self.policy.to(self.device).eval()
        self.loaded_source = {
            "path": inspect.getfile(SmolVLAPolicy),
            "sha256": digest(Path(inspect.getfile(SmolVLAPolicy))),
        }
        self.pre, self.post = make_pre_post_processors(
            policy_cfg=self.policy.config,
            pretrained_path=str(self.path),
            preprocessor_overrides={"device_processor": {"device": self.device}},
        )

    def reset(self):
        self.policy.reset()
        self.reset_calls += 1

    def select_action(self, encoded):
        started = time.perf_counter()
        processed = self.process(encoded)
        if self.device.startswith("cuda"):
            self.torch.cuda.synchronize(self.device)
        self.select_calls += 1
        with self.torch.inference_mode():
            normalized = self.policy.select_action(processed)
            action = self.post(normalized)
        if self.device.startswith("cuda"):
            self.torch.cuda.synchronize(self.device)
        return action.detach().cpu().numpy(), {
            "select_action_seconds": time.perf_counter() - started,
            "normalized_action": normalized.detach().cpu().numpy().tolist(),
            "processed_input_audit": {
                k: array_audit(v.detach().cpu().numpy()) for k, v in processed.items()
            },
            "policy_select_action_calls": 1,
            "model_forward_calls": None,
            "queue_note": "select_action may return a cached chunk action; not counted as a fresh model forward",
            "peak_cuda_allocated_bytes_process": self.torch.cuda.max_memory_allocated(self.device)
            if self.device.startswith("cuda")
            else None,
        }


class NativeSession:
    def __init__(self, entry, contract, output, max_steps):
        from libero.libero import get_libero_path
        from libero.libero.envs import OffScreenRenderEnv
        from robot.libero_env import _resolve_bddl_path, get_task_init_states

        self.output = output
        self.reset_calls = 0
        self.state_restore_calls = []
        self.phase = "native_setup"
        self.steps = 0
        self.entry = entry
        self.env = None
        bddl = _resolve_bddl_path(
            entry["task_name"], entry["suite"], use_occ=entry["variant"] == "occ"
        )
        native = (
            Path(get_libero_path("init_states"))
            / entry["suite"]
            / (entry["task_name"] + ".pruned_init")
        )
        self.assets = {
            key: {"path": str(p.resolve()), "sha256": digest(p)}
            for key, p in [("bddl", bddl), ("native_init", native)]
        }
        self.init_states = get_task_init_states(entry["task_name"], entry["suite"])
        if entry["init_state_idx"] >= len(self.init_states):
            raise ContractError("native init subset unavailable")
        self.env = OffScreenRenderEnv(
            bddl_file_name=str(bddl),
            camera_heights=contract["raw_image_size"][0],
            camera_widths=contract["raw_image_size"][1],
            camera_names=[k.removesuffix("_image") for k in contract["camera_map"].values()],
            has_renderer=False,
            has_offscreen_renderer=True,
            use_camera_obs=True,
            control_freq=20,
            horizon=max_steps + 100,
        )
        original = self.env.step

        def logged(action):
            row = {
                "index": self.steps,
                "phase": self.phase,
                "action": jsonable(np.asarray(action)),
                "status": "started",
            }
            self.steps += 1
            try:
                result = original(action)
                row.update(
                    status="returned",
                    done=bool(result[2]),
                    reward=jsonable(result[1]),
                    official_task_success=bool(self.env.check_success()),
                    sim_time=float(self.env.sim.data.time),
                )
                return result
            except Exception as exc:
                row.update(status="error", error_type=type(exc).__name__)
                raise
            finally:
                append_json(output / "control_steps.jsonl", row)
                append_json(
                    output / "evaluator_only/state_journal.jsonl",
                    {
                        "index": row["index"],
                        "phase": self.phase,
                        "state_sha256": hashlib.sha256(
                            np.asarray(self.env.sim.get_state().flatten()).tobytes()
                        ).hexdigest(),
                    },
                )

        self.env.step = logged

    def initialize(self):
        if self.reset_calls:
            raise ContractError("second reset forbidden")
        self.env.seed(self.entry["init_state_idx"])
        self.reset_calls += 1
        self.env.reset()
        self.env.set_init_state(self.init_states[self.entry["init_state_idx"]])
        self.controller_audit = controller_contract(self.env.env.robots[0].controller)
        # Native set_init_state is permitted once during setup, never for recovery.
        for name in ("reset", "set_init_state"):

            def forbidden(*args, _name=name, **kwargs):
                self.state_restore_calls.append(_name)
                raise ContractError("post-setup reset/state restore forbidden")

            setattr(self.env, name, forbidden)
        for name in ("set_state", "set_state_from_flattened"):
            if hasattr(self.env.sim, name):

                def forbidden(*args, _name=name, **kwargs):
                    self.state_restore_calls.append("sim." + _name)
                    raise ContractError("post-setup simulator state restore forbidden")

                setattr(self.env.sim, name, forbidden)
        return self.env.env._get_observations()

    @property
    def action_spec(self):
        return self.env.env.action_spec

    def step(self, action, phase):
        self.phase = phase
        return self.env.step(action)

    def success(self):
        return bool(self.env.check_success())

    def close(self):
        if self.env is not None:
            self.env.close()


def unpack_step(result):
    if not isinstance(result, tuple) or len(result) not in (4, 5):
        raise ContractError("unexpected environment step result")
    obs, reward = result[:2]
    if len(result) == 4:
        done = result[2]
        terminated, truncated = None, None
    else:
        terminated, truncated = result[2:4]
        done = bool(terminated or truncated)
    if not isinstance(done, (bool, np.bool_)):
        raise ContractError("environment done must be boolean")
    return obs, {
        "reward": jsonable(reward),
        "done": bool(done),
        "terminated": terminated,
        "truncated": truncated,
    }


def run_episode(
    entry,
    output,
    *,
    policy,
    contract,
    mode,
    max_steps,
    session_factory=NativeSession,
    seed_fn=seed_case,
    device="cpu",
):
    output.mkdir(parents=True, exist_ok=False)
    record = {
        **entry,
        "status": "started",
        "policy_steps": 0,
        "policy_step_attempts": 0,
        "policy_action_attempts": 0,
        "policy_select_calls_known": 0,
        "policy_reset_calls": 0,
        "clipped_dimensions_counts": [0] * 7,
        "settle_steps": 0,
        "official_task_success": False,
        "environment_done": False,
        "errors": [],
        "mode": mode,
    }
    session = None
    try:
        if "case_seed" in entry:
            record["rng_before_environment"] = seed_fn(entry["case_seed"], device)
        session = session_factory(entry, contract, output, max_steps)
        obs = session.initialize()
        policy.reset()
        record["policy_reset_calls"] = 1
        # Even the settle action is checked against the actual environment bounds.
        settle, gate = action_gate(np.zeros(7, np.float32), contract, session.action_spec)
        if not gate["allowed"]:
            raise ContractError("zero settle action rejected by action specification")
        for step in range(50):
            obs, transition = unpack_step(session.step(settle, "settle"))
            record["settle_steps"] += 1
            if transition["done"]:
                record.update(
                    status="done_during_settle",
                    environment_done=True,
                    official_task_success=session.success(),
                )
                return record
        if session.success():
            record.update(
                status="already_successful_initial_state",
                initial_task_success=True,
                official_task_success=True,
            )
            return record
        # LIBERO env.seed may reset NumPy; start policy sampling from its own recorded case seed.
        if "case_seed" in entry:
            record["rng_before_policy"] = seed_fn(entry["case_seed"], device)
        record["status"] = "budget_exhausted"
        for step in range(1 if mode == "forward-only" else max_steps):
            encoded, audit = encode_observation(obs, entry["instruction"], contract)
            folder = output / "policy_inputs" / f"{step:04d}"
            folder.mkdir(parents=True, exist_ok=False)
            np.savez_compressed(
                folder / "input.npz", **{k: v for k, v in encoded.items() if k != "task"}
            )
            write_json(folder / "audit.json", audit)
            event = {"step": step, "input_audit": audit, "executed": False}
            started = time.perf_counter()
            try:
                record["policy_action_attempts"] += 1
                action, cost = policy.select_action(encoded)
                event.update(proposed_action=jsonable(action), cost=cost)
                record["policy_select_calls_known"] += cost.get("policy_select_action_calls", 0)
                action, gate = action_gate(action, contract, session.action_spec)
                event["action_gate"] = gate
                if not gate["allowed"]:
                    record["status"] = "action_rejected"
                    break
                if mode == "forward-only":
                    record["status"] = "forward_only_completed"
                    break
                record["policy_step_attempts"] += 1
                event.update(execution_attempted=True, physical_state_change_possible=True)
                obs, transition = unpack_step(session.step(action, "policy"))
                event.update(executed=True, **transition)
                record["policy_steps"] += 1
                success = session.success()
                event["official_task_success"] = success
                for dim in gate["clipped_dimensions"]:
                    record["clipped_dimensions_counts"][dim] += 1
                record.update(official_task_success=success, environment_done=transition["done"])
                if success:
                    record["status"] = "task_success"
                    break
                if transition["done"]:
                    record["status"] = "environment_done_without_success"
                    break
            except Exception as exc:
                event["error"] = {"type": type(exc).__name__, "message": str(exc)}
                raise
            finally:
                event["attempt_seconds"] = time.perf_counter() - started
                append_json(output / "policy_steps.jsonl", event)
    except Exception as exc:
        record.update(status="failed", errors=[{"type": type(exc).__name__, "message": str(exc)}])
    finally:
        if session is not None:
            record.update(
                native_reset_calls=session.reset_calls,
                state_restore_calls=session.state_restore_calls,
                total_control_steps=session.steps,
                controller_contract=getattr(session, "controller_audit", None),
            )
            if session.reset_calls != 1 or session.state_restore_calls:
                record["errors"].append({"type": "ContinuityViolation"})
            try:
                write_json(output / "evaluator_only/assets.json", session.assets)
                record["changed_assets"] = [
                    name
                    for name, value in session.assets.items()
                    if digest(Path(value["path"])) != value["sha256"]
                ]
                if record["changed_assets"]:
                    record["errors"].append({"type": "AssetChanged"})
            except Exception as exc:
                record["errors"].append({"type": "AssetAuditError", "message": str(exc)})
            try:
                session.close()
            except Exception as exc:
                record["errors"].append({"type": "CloseError", "message": str(exc)})
        write_json(output / "episode.json", record)
    return record


def freeze_tree(path):
    return {
        str(p.relative_to(path)): {
            "sha256": digest(p),
            "size_bytes": p.stat().st_size,
            "mtime_ns": p.stat().st_mtime_ns,
        }
        for p in sorted(path.rglob("*"))
        if p.is_file()
    }


def summarize(records):
    groups = {}
    for key in sorted({(r["task_id"], r["variant"]) for r in records}):
        rows = [r for r in records if (r["task_id"], r["variant"]) == key]
        successes = sum(r.get("status") == "task_success" and not r.get("errors") for r in rows)
        groups["/".join(key)] = {
            "scheduled": len(rows),
            "successes": successes,
            "success_rate": successes / len(rows),
        }
    return {
        "scheduled_episodes": len(records),
        "statuses": dict(Counter(r["status"] for r in records)),
        "official_task_successes": sum(
            r["status"] == "task_success" and not r.get("errors") for r in records
        ),
        "per_task_variant": groups,
        "policy_steps": sum(r.get("policy_steps", 0) for r in records),
        "policy_step_attempts": sum(r.get("policy_step_attempts", 0) for r in records),
        "total_control_steps": sum(r.get("total_control_steps", 0) for r in records),
        "settle_steps": sum(r.get("settle_steps", 0) for r in records),
        "policy_action_attempts": sum(r.get("policy_action_attempts", 0) for r in records),
        "policy_select_calls_known": sum(r.get("policy_select_calls_known", 0) for r in records),
        "clipped_dimensions_counts": [
            sum(r.get("clipped_dimensions_counts", [0] * 7)[i] for r in records) for i in range(7)
        ],
        "qualification_scope": "fixed_public_cohort_only",
        "general_skill_claim": False,
        "memory_benefit_claim": False,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, default=ROOT / "configs/forge_tasks_libero_occ.yaml")
    parser.add_argument("--task-subset", default="milk,soup,bowl")
    parser.add_argument("--variants", default="normal,occ")
    parser.add_argument("--init-indices", default="0,1")
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument(
        "--mode", choices=("preflight", "forward-only", "execute"), default="preflight"
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--n-action-steps", type=int)
    parser.add_argument("--seed", type=int, default=1000)
    args = parser.parse_args(argv)
    if not 1 <= args.max_steps <= 900:
        parser.error("max-steps must be 1..900 (settle/setup separately charged)")
    for name in ("checkpoint", "contract", "out_dir", "tasks"):
        setattr(args, name, getattr(args, name).resolve())
    if not args.checkpoint.is_dir():
        parser.error("local checkpoint directory required")
    if args.out_dir == args.checkpoint or args.checkpoint in args.out_dir.parents:
        parser.error("output inside checkpoint forbidden")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import yaml

    c = json.loads(args.contract.read_text())
    validate_contract(c)
    schedule = make_schedule(
        yaml.safe_load(args.tasks.read_text()),
        args.task_subset.split(","),
        args.variants.split(","),
        [int(i) for i in args.init_indices.split(",")],
    )
    if not 0 <= args.seed <= 2**32 - len(schedule):
        parser.error("seed plus schedule index must fit uint32")
    for index, entry in enumerate(schedule):
        entry.update(
            schedule_index=index,
            case_seed=args.seed + index,
            environment_seed=entry["init_state_idx"],
        )
    args.out_dir.mkdir(parents=True, exist_ok=False)
    run_started = time.perf_counter()
    records = [{**entry, "status": "planned", "errors": []} for entry in schedule]
    write_json(args.out_dir / "records.json", records)
    manifest = {
        "schema": "smolvla_executor_qualification/v1",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "mode": args.mode,
        "contract": c,
        "contract_sha256": digest(args.contract),
        "catalogue_sha256": digest(args.tasks),
        "schedule": schedule,
        "max_policy_steps": args.max_steps,
        "settle_steps": 50,
        "device": args.device if args.mode != "preflight" else "cpu",
        "seed": args.seed,
        "seed_derivation": "case_seed = seed + zero-based schedule_index; reset before env and before policy",
        "n_action_steps_override": args.n_action_steps,
        "model_path": str(args.checkpoint),
        "model_files": freeze_tree(args.checkpoint),
        "source_sha256": {name: digest(ROOT / name) for name in SOURCE_PATHS},
        "policy_input": "explicit RGB + proprioception + complete task only",
        "gt_policy_input_allowed": False,
        "python": sys.version,
        "errors": [],
    }
    manifest["package_versions"] = {}
    for package in (
        "torch",
        "lerobot",
        "transformers",
        "safetensors",
        "numpy",
        "Pillow",
        "mujoco",
        "robosuite",
    ):
        try:
            manifest["package_versions"][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            manifest["package_versions"][package] = None
    write_json(args.out_dir / "manifest.json", manifest)
    for name in SOURCE_PATHS:
        dest = args.out_dir / "source_snapshot" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes((ROOT / name).read_bytes())
    try:
        start = time.perf_counter()
        policy = LocalPolicy(args.checkpoint, c, args.device, args.n_action_steps)
        manifest["processor_initialization_seconds"] = time.perf_counter() - start
        manifest["checkpoint_contract"] = policy.metadata
        manifest["n_action_steps_effective"] = policy.cfg.n_action_steps
        preflight = []
        for instruction in dict.fromkeys(r["instruction"] for r in schedule):
            encoded, _ = encode_observation(synthetic_observation(c), instruction, c)
            start = time.perf_counter()
            result = policy.preflight(encoded)
            preflight.append(
                {
                    "instruction": instruction,
                    "synthetic_only": True,
                    "seconds": time.perf_counter() - start,
                    **result,
                }
            )
        manifest["cpu_preflight"] = preflight
        if any(row["cuda_initialized"] for row in preflight):
            raise ContractError("CPU preflight initialized CUDA")
        if args.mode != "preflight":
            start = time.perf_counter()
            policy.load()
            manifest["model_load_seconds"] = time.perf_counter() - start
            manifest["loaded_policy_source"] = policy.loaded_source
            manifest["checkpoint_load_strict"] = True
            manifest["loaded_chunk_size"] = policy.policy.config.chunk_size
            manifest["loaded_n_action_steps"] = policy.policy.config.n_action_steps
        for index, entry in enumerate(schedule):
            records[index] = (
                {**entry, "status": "cpu_contract_passed_synthetic_only", "errors": []}
                if args.mode == "preflight"
                else run_episode(
                    entry,
                    args.out_dir / entry["episode_id"],
                    policy=policy,
                    contract=c,
                    mode=args.mode,
                    max_steps=args.max_steps,
                    device=args.device,
                )
            )
            write_json(args.out_dir / "records.json", records)
            write_json(args.out_dir / "summary.json", summarize(records))
    except Exception as exc:
        manifest["errors"].append({"type": type(exc).__name__, "message": str(exc)})
        for record in records:
            if record["status"] == "planned":
                record["status"] = "skipped_setup_failure"
    manifest["changed_model_files"] = [
        name
        for name, value in manifest["model_files"].items()
        if not (args.checkpoint / name).is_file()
        or (args.checkpoint / name).stat().st_size != value["size_bytes"]
        or (args.checkpoint / name).stat().st_mtime_ns != value["mtime_ns"]
    ]
    manifest["added_model_files"] = sorted(
        set(str(p.relative_to(args.checkpoint)) for p in args.checkpoint.rglob("*") if p.is_file())
        - set(manifest["model_files"])
    )
    manifest["end_small_files_rehashed"] = [
        n for n, v in manifest["model_files"].items() if v["size_bytes"] <= 16 * 1024 * 1024
    ]
    manifest["changed_model_files"] = sorted(
        set(manifest["changed_model_files"])
        | {
            n
            for n in manifest["end_small_files_rehashed"]
            if (args.checkpoint / n).is_file()
            and digest(args.checkpoint / n) != manifest["model_files"][n]["sha256"]
        }
    )
    manifest["changed_sources"] = [
        n for n, h in manifest["source_sha256"].items() if digest(ROOT / n) != h
    ]
    manifest["contract_unchanged"] = digest(args.contract) == manifest["contract_sha256"]
    manifest["catalogue_unchanged"] = digest(args.tasks) == manifest["catalogue_sha256"]
    manifest["completed_at"] = datetime.now(timezone.utc).isoformat()
    manifest["total_seconds"] = time.perf_counter() - run_started
    write_json(args.out_dir / "manifest.json", manifest)
    write_json(args.out_dir / "records.json", records)
    write_json(args.out_dir / "summary.json", summarize(records))
    return (
        2
        if manifest["errors"]
        or manifest["changed_sources"]
        or manifest["changed_model_files"]
        or manifest["added_model_files"]
        or not manifest["contract_unchanged"]
        or not manifest["catalogue_unchanged"]
        or any(r.get("errors") for r in records)
        else 0
    )


if __name__ == "__main__":
    raise SystemExit(main())

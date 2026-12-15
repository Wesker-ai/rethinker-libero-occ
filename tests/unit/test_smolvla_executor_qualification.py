"""CPU fixtures only; not evidence of SmolVLA task competence."""

import copy
import json
from pathlib import Path
import random
from types import SimpleNamespace
import numpy as np
import pytest
from experiments import run_smolvla_executor_qualification as q


@pytest.fixture
def contract():
    return {
        "schema": "smolvla_executor_contract/v1",
        "provenance": "synthetic fixture; never a trained policy",
        "camera_map": {
            "observation.images.camera1": "agentview_image",
            "observation.images.camera2": "robot0_eye_in_hand_image",
        },
        "raw_image_size": [4, 4],
        "image_size": [4, 4],
        "image_transform": "rot180",
        "state_fields": [
            {"key": "robot0_eef_pos", "shape": [3], "transform": "identity"},
            {"key": "robot0_eef_quat", "shape": [4], "transform": "quat_xyzw_to_axis_angle"},
            {"key": "robot0_gripper_qpos", "shape": [2], "transform": "identity"},
        ],
        "action_semantics": "libero_osc_pose_delta_xyz_axisangle_gripper",
        "normalization_mapping": {"VISUAL": "IDENTITY", "STATE": "MEAN_STD", "ACTION": "MEAN_STD"},
        "nominal_action_low": [-1] * 7,
        "nominal_action_high": [1] * 7,
        "allow_outside_nominal_action_range": False,
        "range_mode": "reject",
    }


def test_official_axisangle_negative_w_is_not_canonicalized():
    rng = np.random.default_rng(20261029)
    for _ in range(100):
        quat = rng.normal(size=4).astype(np.float32)
        quat /= np.linalg.norm(quat)
        w = np.clip(quat[3], -1, 1)
        den = np.sqrt(1 - w * w)
        expected = 2 * np.arccos(w) * quat[:3] / den if den > 1e-10 else np.zeros(3)
        np.testing.assert_allclose(q.quat_xyzw_to_axis_angle(quat), expected, atol=2e-6)
    value = q.quat_xyzw_to_axis_angle([np.sqrt(0.5), 0, 0, -np.sqrt(0.5)])
    assert value[0] > np.pi


@pytest.mark.parametrize("transform", ["none", "vertical", "rot180"])
def test_image_transform_exact_and_only_legal_inputs(contract, transform):
    contract["image_transform"] = transform
    obs = q.synthetic_observation(contract)
    obs["agentview_image"] = np.arange(48, dtype=np.uint8).reshape(4, 4, 3)
    obs["milk_1_pos"] = np.array([999, 999, 999])
    obs["object-state"] = np.full(12, 999)
    encoded, audit = q.encode_observation(obs, "Pick the milk and place it in the basket", contract)
    expected = obs["agentview_image"]
    if transform == "vertical":
        expected = expected[::-1]
    if transform == "rot180":
        expected = expected[::-1, ::-1]
    np.testing.assert_array_equal(
        encoded["observation.images.camera1"], expected.transpose(2, 0, 1) / np.float32(255)
    )
    assert encoded["observation.state"].shape == (8,)
    assert set(encoded) == {"task", "observation.state", *contract["camera_map"]}
    assert "milk" not in json.dumps(audit) and "999" not in json.dumps(audit)


@pytest.mark.parametrize(
    "change",
    ["missing_camera", "missing_state", "nan", "wrong_state", "wrong_image", "gt_state_key"],
)
def test_realistic_bad_input_rejected_without_zero_fill(contract, change):
    obs = q.synthetic_observation(contract)
    if change == "missing_camera":
        del obs["agentview_image"]
    if change == "missing_state":
        del obs["robot0_gripper_qpos"]
    if change == "nan":
        obs["robot0_eef_pos"][1] = np.nan
    if change == "wrong_state":
        obs["robot0_gripper_qpos"] = np.zeros(3)
    if change == "wrong_image":
        obs["agentview_image"] = np.zeros((3, 4, 4), np.uint8)
    if change == "gt_state_key":
        contract["state_fields"][0]["key"] = "milk_1_pos"
    with pytest.raises(q.ContractError):
        q.encode_observation(obs, "full task", contract)


def checkpoint(tmp_path, contract):
    path = tmp_path / "checkpoint"
    path.mkdir()
    features = {
        k: {"type": "VISUAL", "shape": [3, *contract["image_size"]]} for k in contract["camera_map"]
    }
    features["observation.state"] = {"type": "STATE", "shape": [8]}
    action = {"type": "ACTION", "shape": [7]}
    q.write_json(
        path / "config.json",
        {
            "type": "smolvla",
            "input_features": features,
            "output_features": {"action": action},
            "normalization_mapping": contract["normalization_mapping"],
        },
    )
    for prefix, registry in [("pre", "normalizer_processor"), ("post", "unnormalizer_processor")]:
        name = "policy_" + ("preprocessor" if prefix == "pre" else "postprocessor") + ".json"
        steps = [
            {
                "registry_name": registry,
                "state_file": prefix + ".safetensors",
                "config": {
                    "eps": 1e-8,
                    "features": {**features, "action": action}
                    if prefix == "pre"
                    else {"action": action},
                    "norm_map": contract["normalization_mapping"],
                },
            }
        ]
        if prefix == "pre":
            steps.insert(
                0,
                {
                    "registry_name": "tokenizer_processor",
                    "config": {"max_length": 48, "tokenizer_name": "fixture"},
                },
            )
        q.write_json(path / name, {"steps": steps})
        (path / (prefix + ".safetensors")).write_bytes(b"fixture")
    statistics = {
        "observation.state.mean": np.zeros(8),
        "observation.state.std": np.ones(8),
        "action.mean": np.zeros(7),
        "action.std": np.array([1, 1, 1, 0, 0, 0, 1]),
    }
    return path, statistics


def test_checkpoint_exact_dims_and_saved_zero_std(contract, tmp_path):
    path, statistics = checkpoint(tmp_path, contract)
    result = q.validate_checkpoint(path, contract, stats_loader=lambda p: statistics)
    assert result["state_dim"] == 8 and result["zero_action_std_dimensions"] == [3, 4, 5]
    contract["state_fields"][1]["transform"] = "identity"
    with pytest.raises(q.ContractError, match="feature mismatch"):
        q.validate_checkpoint(path, contract, stats_loader=lambda p: statistics)


@pytest.mark.parametrize("bad", ["missing", "nonfinite", "wrong_dim", "post_stats"])
def test_normalizer_rejected(contract, tmp_path, bad):
    path, statistics = checkpoint(tmp_path, contract)

    def loader(name):
        stats = copy.deepcopy(statistics)
        if bad == "missing":
            del stats["action.std"]
        if bad == "nonfinite":
            stats["action.mean"][0] = np.inf
        if bad == "wrong_dim":
            stats["action.mean"] = np.zeros(6)
        if bad == "post_stats" and Path(name).name.startswith("post"):
            stats["action.mean"][0] = 0.5
        return stats

    with pytest.raises((q.ContractError, KeyError)):
        q.validate_checkpoint(path, contract, stats_loader=loader)


@pytest.mark.parametrize(
    "action", [np.zeros(6), np.zeros((7, 1)), np.full(7, np.nan), np.full(7, np.inf)]
)
@pytest.mark.parametrize("mode", ["reject", "clip_to_env"])
def test_bad_actions_never_repaired(contract, action, mode):
    contract["range_mode"] = mode
    with pytest.raises(q.ContractError):
        q.action_gate(action, contract, (-np.ones(7), np.ones(7)))


def test_explicit_range_modes_preserve_raw_and_clip_accounting(contract):
    action = np.array([1.2, -1.2, 0, 0, 0, 0, 0], np.float32)
    spec = (-np.ones(7), np.ones(7))
    sent, gate = q.action_gate(action, contract, spec)
    assert not gate["allowed"] and not gate["clipping_applied"]
    np.testing.assert_array_equal(sent, action)
    contract.update(range_mode="clip_to_env", allow_outside_nominal_action_range=True)
    sent, gate = q.action_gate(action, contract, spec)
    assert (
        gate["allowed"]
        and gate["clipped_dimensions"] == [0, 1]
        and gate["raw_policy_action"] != gate["sent_action"]
    )
    np.testing.assert_array_equal(sent, [1, -1, 0, 0, 0, 0, 0])
    contract["range_mode"] = "reject"
    sent, gate = q.action_gate(action, contract, (-np.ones(7) * 2, np.ones(7) * 2))
    assert gate["allowed"] and not gate["clipping_applied"]


def processor_envelope():
    return {
        "observation.state": object(),
        "observation.language.tokens": object(),
        "action": None,
        "next.reward": 0.0,
        "next.done": False,
        "next.truncated": False,
        "info": {},
        "task": ["complete task\n"],
    }


def test_official_synthetic_transition_envelope_is_checked_then_removed():
    processed = processor_envelope()
    keys = {"observation.state", "observation.language.tokens"}
    result = q.policy_tensor_inputs(processed, keys, "complete task")
    assert set(result) == keys and result["observation.state"] is processed["observation.state"]
    assert "task" in processed  # Never mutate the processor output to hide evidence.


@pytest.mark.parametrize(
    "delta,orientation,dim", [(True, True, 6), (False, True, 6), (True, False, 3), (True, True, 18)]
)
def test_actual_controller_semantics_are_required(delta, orientation, dim):
    c = SimpleNamespace(use_delta=delta, use_ori=orientation, control_dim=dim)
    if delta and orientation and dim == 6:
        assert q.controller_contract(c)["use_delta"] is True
    else:
        with pytest.raises(q.ContractError):
            q.controller_contract(c)


@pytest.mark.parametrize(
    "bad", ["unknown", "missing", "task", "reward", "done", "truncated", "action", "info"]
)
def test_transition_envelope_cannot_supply_state_or_privileged_metadata(bad):
    p = processor_envelope()
    keys = {"observation.state", "observation.language.tokens"}
    if bad == "unknown":
        p["milk_1_pos"] = [999] * 3
    if bad == "missing":
        del p["observation.state"]
    if bad == "task":
        p["task"] = ["different task\n"]
    if bad == "reward":
        p["next.reward"] = 1.0
    if bad == "done":
        p["next.done"] = True
    if bad == "truncated":
        p["next.truncated"] = True
    if bad == "action":
        p["action"] = [0] * 7
    if bad == "info":
        p["info"] = {"success": True}
    with pytest.raises(q.ContractError):
        q.policy_tensor_inputs(p, keys, "complete task")


class Session:
    done = False
    successful = False

    def __init__(self, entry, contract, output, max_steps):
        self.obs = q.synthetic_observation(contract)
        self.obs["milk_1_pos"] = [999] * 3
        self.reset_calls = 0
        self.state_restore_calls = []
        self.steps = 0
        self.assets = {}
        self.closed = False
        self.policy_steps = 0
        self.action_spec = (-np.ones(7), np.ones(7))
        self.actions = []

    def initialize(self):
        self.reset_calls += 1
        return self.obs

    def step(self, action, phase):
        self.steps += 1
        self.actions.append(np.array(action))
        if phase == "policy":
            self.policy_steps += 1
        return self.obs, 0.0, bool(self.done and self.policy_steps), {}

    def success(self):
        return bool(self.successful and self.policy_steps)

    def close(self):
        self.closed = True


class Policy:
    action = np.zeros((1, 7), np.float32)

    def __init__(self):
        self.resets = 0
        self.seen = []

    def reset(self):
        self.resets += 1

    def select_action(self, encoded):
        self.seen.append(encoded)
        assert set(encoded) == {
            "task",
            "observation.state",
            "observation.images.camera1",
            "observation.images.camera2",
        }
        return self.action.copy(), {"policy_select_action_calls": 1}


@pytest.mark.parametrize(
    "mode,steps,status",
    [("execute", 2, "budget_exhausted"), ("forward-only", 0, "forward_only_completed")],
)
def test_fixed_budget_one_reset_and_no_forward_action(contract, tmp_path, mode, steps, status):
    policy = Policy()
    sessions = []

    def factory(*args):
        sessions.append(Session(*args))
        return sessions[-1]

    entry = {
        "episode_id": "fixture",
        "task_id": "fixture",
        "variant": "normal",
        "instruction": "complete task",
    }
    record = q.run_episode(
        entry,
        tmp_path / "episode",
        policy=policy,
        contract=contract,
        mode=mode,
        max_steps=2,
        session_factory=factory,
    )
    assert (
        record["status"] == status
        and record["policy_steps"] == steps
        and record["settle_steps"] == 50
    )
    assert record["native_reset_calls"] == record["policy_reset_calls"] == policy.resets == 1
    assert sessions[0].closed and sessions[0].steps == 50 + steps
    assert not record["official_task_success"] and not record["errors"]


@pytest.mark.parametrize(
    "success,status", [(False, "environment_done_without_success"), (True, "task_success")]
)
def test_done_does_not_imply_success(contract, tmp_path, success, status):
    class EndSession(Session):
        done = True
        successful = success

    record = q.run_episode(
        {"instruction": "task"},
        tmp_path / "episode",
        policy=Policy(),
        contract=contract,
        mode="execute",
        max_steps=10,
        session_factory=EndSession,
    )
    assert record["status"] == status and record["policy_steps"] == 1
    assert record["official_task_success"] == success and record["environment_done"] is True


def test_bad_first_action_retained_then_stop(contract, tmp_path):
    policy = Policy()
    policy.action = np.array([0, 0, 0, 0, 0, 0, np.nan])
    record = q.run_episode(
        {"instruction": "task"},
        tmp_path / "episode",
        policy=policy,
        contract=contract,
        mode="execute",
        max_steps=10,
        session_factory=Session,
    )
    events = [
        json.loads(l) for l in (tmp_path / "episode/policy_steps.jsonl").read_text().splitlines()
    ]
    assert record["status"] == "failed" and record["policy_steps"] == 0 and len(events) == 1
    assert events[0]["proposed_action"][-1] == "nan" and not events[0]["executed"]
    assert len(policy.seen) == 1 and record["native_reset_calls"] == 1


def test_default_public_schedule_and_failure_denominator():
    catalogue = {
        "tasks": [
            {
                "id": value,
                "instruction": "full task " + name,
                "metadata": {"libero_task_name": name, "libero_suite": "libero_object_occluded"},
            }
            for name, value in q.TASK_IDS.items()
        ]
    }
    rows = q.make_schedule(catalogue, ["milk", "soup", "bowl"], ["normal", "occ"], [0, 1])
    assert len(rows) == 12 and len({r["episode_id"] for r in rows}) == 12
    assert len(q.make_schedule(catalogue, ["milk", "soup"], ["normal", "occ"], [0])) == 4
    summary = q.summarize([{**r, "status": "skipped_setup_failure", "errors": []} for r in rows])
    assert summary["scheduled_episodes"] == 12 and summary["official_task_successes"] == 0
    assert all(group["scheduled"] == 2 for group in summary["per_task_variant"].values())


def test_setup_failure_retains_all_slots_and_refuses_overwrite(contract, tmp_path, monkeypatch):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    cp = tmp_path / "contract.json"
    q.write_json(cp, contract)

    def fail(*args, **kwargs):
        raise RuntimeError("fixture processor unavailable")

    monkeypatch.setattr(q, "LocalPolicy", fail)
    output = tmp_path / "run"
    args = ["--checkpoint", str(model), "--contract", str(cp), "--out-dir", str(output)]
    assert q.main(args) == 2
    records = json.loads((output / "records.json").read_text())
    assert len(records) == 12 and all(r["status"] == "skipped_setup_failure" for r in records)
    assert [r["case_seed"] for r in records] == list(range(1000, 1012))
    with pytest.raises(FileExistsError):
        q.main(args)


def test_seed_helper_resets_sampling_without_cuda_on_cpu():
    calls = []
    torch = SimpleNamespace(
        manual_seed=lambda seed: calls.append(("torch", seed)),
        cuda=SimpleNamespace(manual_seed_all=lambda seed: calls.append(("cuda", seed))),
    )
    q.seed_case(1004, "cpu", torch_module=torch)
    expected = (random.random(), np.random.rand())
    random.random()
    np.random.rand(17)
    q.seed_case(1004, "cpu", torch_module=torch)
    assert (random.random(), np.random.rand()) == expected
    assert calls == [("torch", 1004), ("torch", 1004)]
    report = q.seed_case(1004, "cuda:0", torch_module=torch)
    assert calls[-2:] == [("torch", 1004), ("cuda", 1004)] and report["cuda_explicit"]


def test_episode_rng_reseed_is_before_environment_and_policy_and_isolates_prior_length(
    contract, tmp_path
):
    events = []
    samples = []
    torch = SimpleNamespace(manual_seed=lambda seed: None)

    def seed(seed, device):
        events.append(("seed", seed))
        return q.seed_case(seed, device, torch_module=torch)

    class ResetRngSession(Session):
        def __init__(self, *args):
            events.append(("environment", None))
            super().__init__(*args)

        def initialize(self):
            # Simulate LIBERO reset taking over NumPy's global seed.
            np.random.seed(0)
            return super().initialize()

    class RandomPolicy(Policy):
        def select_action(self, encoded):
            events.append(("policy", None))
            samples.append((random.random(), np.random.rand()))
            return super().select_action(encoded)

    entry = {"instruction": "task", "case_seed": 1005}
    for run, budget in [("first", 1), ("second", 3)]:
        q.run_episode(
            entry,
            tmp_path / run,
            policy=RandomPolicy(),
            contract=contract,
            mode="execute",
            max_steps=budget,
            session_factory=ResetRngSession,
            seed_fn=seed,
        )
    assert samples[0] == samples[1]
    assert events[:4] == [("seed", 1005), ("environment", None), ("seed", 1005), ("policy", None)]
    assert events[4:8] == events[:4]

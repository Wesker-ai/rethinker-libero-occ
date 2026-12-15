"""CPU contract fixtures only, never physical continuation or memory-effect evidence."""

from collections import deque
from types import SimpleNamespace
import json

import numpy as np
import pytest

from experiments import run_smolvla_continuation_probe as p
from experiments import run_smolvla_executor_qualification as q


@pytest.fixture
def contract():
    return {
        "schema": "smolvla_executor_contract/v1",
        "provenance": "synthetic fixture",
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


def catalogue():
    return {
        "tasks": [
            {
                "id": q.TASK_IDS[name],
                "instruction": "wrong paraphrase",
                "metadata": {"libero_task_name": name, "libero_suite": "libero_object_occluded"},
            }
            for name in ("milk", "soup")
        ]
    }


def languages(rows):
    return {
        r["task_name"]: {
            "instruction": "native " + r["task_name"],
            "native_task_id": i,
            "native_language_suite": "libero_object",
        }
        for i, r in enumerate(rows)
    }


def test_24_predeclared_slots_share_seed_and_native_text_only():
    rows = p.make_schedule(
        catalogue(), ["milk", "soup"], ["normal", "occ"], [0, 1], language_resolver=languages
    )
    assert len(rows) == 24 and len({r["episode_id"] for r in rows}) == 24
    for index in range(0, 24, 3):
        triplet = rows[index : index + 3]
        assert [r["arm"] for r in triplet] == list(p.ARMS)
        assert len({r["case_seed"] for r in triplet}) == 1
        assert all(
            r["instruction"].startswith("native ") and r["task_control_budget"] == 280
            for r in triplet
        )
    for tasks, indices in [(["bowl"], [0]), (["milk"], [2])]:
        with pytest.raises(q.ContractError):
            p.make_schedule(catalogue(), tasks, ["normal"], indices, language_resolver=languages)


def test_native_metadata_matched_by_name_not_guessed_task_index():
    tasks = [
        SimpleNamespace(name="soup", language="native soup"),
        SimpleNamespace(name="milk", language="native milk"),
    ]
    suite = SimpleNamespace(tasks=tasks, get_task=lambda i: tasks[i])
    rows = [{"suite": "libero_object_occluded", "task_name": "milk"}]
    result = p.native_languages(rows, lambda name: suite)
    assert result["milk"] == {
        "instruction": "native milk",
        "native_task_id": 1,
        "native_language_suite": "libero_object",
    }
    tasks.append(tasks[1])
    with pytest.raises(q.ContractError, match="unique native"):
        p.native_languages(rows, lambda name: suite)


class Session:
    prefix_qualified = True
    end_at = None
    successful = False
    mutate_read = False

    def __init__(self, entry, contract, output, max_steps):
        self.obs = q.synthetic_observation(contract)
        self.obs["milk_pos"] = [999, 999, 999]
        self.steps = self.task_steps = self.reset_calls = 0
        self.setup_complete = False
        self.state_restore_calls = []
        self.assets = {}
        self.action_spec = (-np.ones(7), np.ones(7))
        self.actions = []
        self.closed = False
        self.policy_steps = 0

    def initialize(self):
        self.reset_calls += 1
        return self.obs

    def finish_setup(self):
        self.setup_complete = True

    def step(self, action, phase):
        self.steps += 1
        self.task_steps += int(self.setup_complete)
        self.actions.append((phase, np.array(action)))
        if phase == "policy":
            self.policy_steps += 1
        return self.obs, 0, self.end_at is not None and self.policy_steps >= self.end_at, {}

    def observe(self):
        if self.mutate_read:
            self.obs["robot0_eef_pos"][0] += 1
        return self.obs

    def prefix(self):
        for i in range(12):
            self.step(np.zeros(7), "inspect" if i < 6 else "restore")
        return {"qualified": self.prefix_qualified}

    def success(self):
        return self.successful and self.policy_steps > 0

    def close(self):
        self.closed = True


class Policy:
    def __init__(self):
        self.policy = SimpleNamespace(_queues={"action": deque()})
        self.calls = self.resets = 0

    def reset(self):
        self.resets += 1
        self.policy._queues["action"].clear()

    def select_action(self, encoded):
        assert set(encoded) == {
            "task",
            "observation.state",
            "observation.images.camera1",
            "observation.images.camera2",
        }
        self.calls += 1
        queue = self.policy._queues["action"]
        if not queue:
            queue.extend([np.zeros(7) for _ in range(10)])
        return queue.popleft(), {"policy_select_action_calls": 1}


def entry(arm="baseline", budget=50):
    return {
        "episode_id": "fixture_" + arm,
        "case_id": "fixture",
        "arm": arm,
        "instruction": "complete native task",
        "case_seed": 1000,
        "init_state_idx": 0,
        "task_control_budget": budget,
    }


def execute(tmp_path, contract, arm="baseline", session_cls=Session, budget=50):
    sessions = []

    def factory(*args):
        sessions.append(session_cls(*args))
        return sessions[-1]

    policy = Policy()
    result = p.run_episode(
        entry(arm, budget),
        tmp_path / arm,
        policy=policy,
        contract=contract,
        session_factory=factory,
        seed_fn=lambda seed, device: {"seed": seed},
    )
    return result, sessions[0], policy


@pytest.mark.parametrize(
    "arm,policy_steps,resets",
    [("baseline", 50, 1), ("pause_refresh", 50, 2), ("prefix_inspect_restore", 38, 2)],
)
def test_shared_budget_native_dummy_and_no_scene_reset(
    tmp_path, contract, arm, policy_steps, resets
):
    result, session, policy = execute(tmp_path, contract, arm)
    assert result["status"] == "budget_exhausted" and result["policy_steps"] == policy_steps
    assert result["total_control_steps"] == 60 and result["task_control_steps"] == 50
    assert result["native_reset_calls"] == 1 and result["policy_reset_calls"] == resets
    assert not result["state_restore_calls"] and not result["errors"] and session.closed
    assert all(np.array_equal(a, [0, 0, 0, 0, 0, 0, -1]) for phase, a in session.actions[:10])
    if arm == "pause_refresh":
        assert result["refresh"] == {
            "after_policy_steps": 37,
            "queue_before": 3,
            "queue_after": 0,
            "physical_steps": 0,
            "same_input": True,
            "rng_reseeded": False,
        }


def test_unknown_gripper_mid_episode_never_invokes_observer(tmp_path, contract):
    class NoInspectSession(Session):
        def prefix(self):
            raise AssertionError("mid-episode observer must never be called")

    result, _, _ = execute(tmp_path, contract, "pause_refresh", NoInspectSession)
    assert result["status"] == "budget_exhausted" and result["refresh_count"] == 1


def test_prefix_failure_remains_in_denominator_without_vla_suffix(tmp_path, contract):
    class FailedPrefix(Session):
        prefix_qualified = False

    result, session, policy = execute(tmp_path, contract, "prefix_inspect_restore", FailedPrefix)
    assert result["status"] == "prefix_not_qualified" and policy.calls == 0
    assert result["task_control_steps"] == 12 and session.closed
    summary = p.summarize([result])
    assert summary["arms"]["prefix_inspect_restore"]["planned"] == 1
    assert summary["arms"]["prefix_inspect_restore"]["successes"] == 0


def test_pause_observation_change_is_not_silently_accepted(tmp_path, contract):
    class ChangedRead(Session):
        mutate_read = True

    result, _, _ = execute(tmp_path, contract, "pause_refresh", ChangedRead)
    assert result["status"] == "failed" and result["policy_steps"] == 37
    assert result["errors"][0]["type"] == "ContractError"


@pytest.mark.parametrize(
    "success,expected", [(False, "environment_done_without_success"), (True, "task_success")]
)
def test_done_not_success_and_early_terminal_not_forced_to_pause(
    tmp_path, contract, success, expected
):
    expected_success = success

    class End(Session):
        end_at = 2
        successful = expected_success

        def success(self):
            return self.successful and self.policy_steps >= self.end_at

    result, _, _ = execute(tmp_path, contract, "pause_refresh", End)
    assert result["status"] == expected and result["refresh_count"] == 0
    assert result["policy_steps"] == 2 and result["official_task_success"] == success


def test_pairing_audits_and_setup_failures_are_not_dropped():
    rows = [{**entry(arm), "status": "skipped_setup_failure", "errors": []} for arm in p.ARMS]
    summary = p.summarize(rows)
    assert summary["planned_episodes"] == 3
    assert not summary["initial_pairing"][0]["initial_inputs_equal"]
    assert all(v["planned"] == 1 and v["successes"] == 0 for v in summary["arms"].values())
    assert summary["memory_benefit_claim"] is summary["prompt_evolution_claim"] is False


def test_unknown_queue_layout_fails_closed(tmp_path, contract):
    class UnknownQueue:
        def reset(self):
            pass

    result = p.run_episode(
        entry(),
        tmp_path / "unknown_queue",
        policy=UnknownQueue(),
        contract=contract,
        session_factory=Session,
        seed_fn=lambda seed, device: {},
    )
    assert result["status"] == "failed" and result["policy_steps"] == 0
    assert result["errors"][0]["type"] == "ContractError"


@pytest.mark.parametrize("capture_fails", [False, True])
def test_inspection_peak_capture_and_restore_even_if_capture_fails(
    tmp_path, contract, monkeypatch, capture_fails
):
    calls = []

    class Observer:
        restore_required = False

        def inspect(self, view):
            calls.append(("inspect", view))
            self.restore_required = True
            return {"success": True}

        def restore(self):
            calls.append(("restore", None))
            self.restore_required = False
            return {"success": True}

    session = SimpleNamespace(
        observer=Observer(),
        output=tmp_path,
        entry=entry(),
        contract=contract,
        observe=lambda: q.synthetic_observation(contract),
    )
    original = p.save_observation

    def capture(*args):
        calls.append(("capture", args[1]))
        if capture_fails:
            raise OSError("fixture capture failure")
        return original(*args)

    monkeypatch.setattr(p, "save_observation", capture)
    result = p.ContinuationSession.prefix(session)
    assert calls == [("inspect", "left"), ("capture", "inspection_peak"), ("restore", None)]
    assert result["qualified"] is not capture_fails and not session.observer.restore_required
    if not capture_fails:
        assert (tmp_path / "observation_snapshots/inspection_peak/input.npz").is_file()

"""Paired live tests of three post-training routes with the teacher removed."""

import argparse
import hashlib
import time
from pathlib import Path
from tempfile import TemporaryDirectory


PANELS = {
    "dev": tuple(range(4)),
    "test": tuple(range(8, 18)),
    "standard": tuple(range(4)),
    "standard_late": tuple(range(40, 44)),
    "drawer": tuple(range(4)),
    "drawer_registry": tuple(range(4)),
    "replication": tuple(range(40, 50)),
}


def parse_args():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--arm", required=True)
    cli.add_argument("--checkpoint", required=True, type=Path)
    cli.add_argument(
        "--panels", nargs="+", choices=list(PANELS), default=["dev", "test", "standard"]
    )
    cli.add_argument(
        "--condition", choices=["none", "positive", "negative", "short", "long"], default="none"
    )
    cli.add_argument("--device", default="cuda:0")
    return cli.parse_args()


# Parse the CLI first so --help is available before installing the GPU stack.
if __name__ == "__main__":
    cli_args = parse_args()


from safetensors.torch import load_model

from experiments import occ_full_posttrain as fit
from experiments import run_smolvla_continuation_probe as bench


OUT = Path(__file__).resolve().parents[2] / "results/verified_memory/occ_three_routes_20261209"


def run(
    args,
    *,
    out=OUT,
    cases=None,
    conditioner=None,
    reuse_chunk=False,
    record_runtime=False,
    policy_seed_offsets=None,
    entry_factory=None,
    result_file=None,
    defer_unused_rgb=False,
):
    # Paired runs provide their own task registry and have no live HMS dependency.
    if entry_factory is None:
        from experiments.suite_expert_data import salad_entry as entry_factory
    c = fit.read(fit.CONTRACT)
    policy = fit.load_policy(args.checkpoint, args.device, c, False)
    load_model(policy.policy, args.checkpoint / "model.safetensors", strict=True, device="cpu")
    policy.policy.eval().requires_grad_(False)
    weight_sha = fit.q.digest(args.checkpoint / "model.safetensors")
    for panel in args.panels:
        for layout in PANELS[panel] if cases is None else cases[panel]:
            target = (
                result_file(layout)
                if result_file is not None
                else out / "eval" / args.arm / panel / f"i{layout}.json"
            )
            if target.exists():
                done = fit.read(target)
                if done["sha"] != weight_sha or done["condition"] != args.condition:
                    raise ValueError(f"Different policy already evaluated: {target}")
                continue
            started = time.monotonic()
            control_hash = hashlib.sha256() if record_runtime else None
            prefix_hash = None
            setup_seed = (97000 if panel in ("test", "replication") else 142091) + layout
            seed = policy_seed_offsets[0] + layout if policy_seed_offsets else setup_seed
            continuation_seed = (policy_seed_offsets[1] if policy_seed_offsets else 98200) + layout
            if policy_seed_offsets and panel not in ("test", "replication"):
                raise ValueError("Policy seed overrides cover only the paired Occ protocol")
            spec = entry_factory(layout, setup_seed)
            if panel in ("standard", "standard_late"):
                spec = {**spec, "suite": spec["suite"].removesuffix("_occluded"), "variant": "base"}
            if panel in ("drawer", "drawer_registry"):
                name = "open_the_middle_drawer_of_the_cabinet"
                spec = {
                    **spec,
                    "suite": "libero_goal_occluded",
                    "variant": "occ",
                    "task_name": name,
                    "task_id": name,
                    "case_id": f"{name}/occ/init_{layout}",
                    "instruction": "Open the middle layer of the drawer",
                }
                if panel == "drawer_registry":
                    from libero.libero import benchmark

                    suite = benchmark.get_benchmark_dict()["libero_goal"]()
                    spec["instruction"] = next(t.language for t in suite.tasks if t.name == name)
            instruction = spec["instruction"]
            if args.condition in ("short", "long"):
                from experiments.occ_posttrain_sources import with_metadata_instruction

                instruction = with_metadata_instruction(instruction, args.condition)
            elif args.condition != "none":
                from experiments.occ_recap_branch import condition_instruction

                instruction = condition_instruction(instruction, args.condition)
            fit.q.seed_case(setup_seed, "cpu")
            with TemporaryDirectory() as tmp:
                env = bench.ContinuationSession(spec, c, Path(tmp), 600)
                frames = None
                try:
                    env.initialize()
                    if defer_unused_rgb:
                        if (
                            not reuse_chunk
                            or set(policy.policy._queues) != {"action"}
                            or policy.policy.config.adapt_to_pi_aloha
                        ):
                            raise ValueError("Deferred RGB requires the action-only NAS10 queue")
                        from experiments.occ_scale_queued_rgb import QueuedRGB

                        frames = QueuedRGB(env.env.sim, c["camera_map"].values())
                    for _ in range(10):
                        env.step([0, 0, 0, 0, 0, 0, -1], "native_dummy")
                    env.finish_setup()
                    initial = fit.q.array_audit(env.env.sim.get_state().flatten())["sha256"]
                    _, observation = fit.q.encode_observation(env.observe(), spec["instruction"], c)
                    fit.q.seed_case(seed, args.device)
                    policy.reset()
                    semantic_inputs = []
                    if reuse_chunk and (
                        set(policy.policy._queues) != {"action"}
                        or policy.policy.config.adapt_to_pi_aloha
                    ):
                        raise ValueError("Chunk reuse requires the action-only SmolVLA cache")
                    while env.task_steps < 600 and not env.success():
                        if panel in ("test", "replication") and env.task_steps == 40:
                            assert not policy.policy._queues["action"]
                            fit.q.seed_case(continuation_seed, args.device)
                        observation_now = env.observe()
                        queued = bool(policy.policy._queues["action"])
                        if queued and reuse_chunk:
                            with policy.torch.inference_mode():
                                normalized = policy.policy.select_action({})
                                action = policy.post(normalized).detach().cpu().numpy()
                        else:
                            encoded, _ = fit.q.encode_observation(observation_now, instruction, c)
                            if not queued and conditioner is not None:
                                encoded["task"] = conditioner(
                                    layout, env.task_steps, encoded, instruction
                                )
                                semantic_inputs.append(
                                    {"step": env.task_steps, "instruction": encoded["task"]}
                                )
                            action, _ = policy.select_action(encoded)
                        action, gate = fit.q.action_gate(action, c, env.action_spec)
                        if not gate["allowed"]:
                            raise ValueError("Action contract failed")
                        if control_hash is not None:
                            control_hash.update(fit.np.asarray(action, dtype="<f8").tobytes())
                            if env.task_steps == 39:
                                prefix_hash = control_hash.hexdigest()
                        if frames is not None:
                            frames.render_next = not bool(policy.policy._queues["action"])
                        env.step(action, "student")
                    assert env.reset_calls == 1 and not env.state_restore_calls
                    record = dict(
                        arm=args.arm,
                        panel=panel,
                        layout=layout,
                        seed=seed,
                        sha=weight_sha,
                        condition=args.condition,
                        budget=600,
                        observation=observation["encoded"],
                        initial=initial,
                        instruction=instruction,
                        success=bool(env.success()),
                        steps=env.task_steps,
                    )
                    if control_hash is not None:
                        record.update(
                            elapsed_s=round(time.monotonic() - started, 3),
                            action_sha256=control_hash.hexdigest(),
                            prefix40_sha256=prefix_hash,
                        )
                    if policy_seed_offsets:
                        record.update(
                            setup_seed=setup_seed,
                            environment_seed=layout,
                            reseed_at_40=continuation_seed,
                            observations_per_chunk=1,
                            action_chunk_executed=10,
                            external_text_calls=0 if conditioner is None else None,
                        )
                    if conditioner is not None:
                        record["semantic_inputs"] = semantic_inputs
                    if result_file is not None:
                        record.update(
                            task_name=spec["task_name"],
                            suite=spec["suite"],
                            assets=env.assets,
                            rgb_rendering="queue_consumed_rgb_v1"
                            if frames is not None
                            else "native_all_rgb",
                            skipped_rgb_calls=frames.skipped if frames is not None else 0,
                        )
                    fit.q.write_json(target, record)
                    print(panel, layout, args.arm, record["success"], record["steps"], flush=True)
                finally:
                    if frames is not None:
                        frames.close()
                    env.close()


if __name__ == "__main__":
    run(cli_args)

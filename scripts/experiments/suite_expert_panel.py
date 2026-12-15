"""Shared LIBERO-Occ helpers from the suite_expert_panel experiments."""

from experiments.suite_expert_data import OUT, BREADTH, get_policy, read, write


def cases():
    protocol = read(OUT / "protocol.json")
    for init, seed in zip(protocol["test_inits"], protocol["test_seeds"], strict=True):
        for key, spec in protocol["tasks"].items():
            name = f"{key}_i{init}_s{seed}"
            entry = {
                **spec,
                "case_id": f"{spec['task_id']}/occ/init_{init}",
                "environment_seed": init,
                "episode_id": name,
                "case_seed": seed,
                "init_state_idx": init,
            }
            yield name, key, entry

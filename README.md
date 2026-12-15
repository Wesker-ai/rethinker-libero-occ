# Rethinker for LIBERO-Occ

**When should a robot reuse a successful recovery, and when should it learn that recovery in its policy weights?**

A robot reaches for a mug near a microwave. The last successful approach now hits a rack. Replaying the same motion may fail, yet interrupting a good grasp can also ruin the placement. We test which parts of a previous attempt still apply by comparing continuations of the same physical state. A failed transfer gives the system evidence about where to stop reusing that experience.

This repository contains the LIBERO-Occ research branch of Rethinker. It covers task-scoped memory, simulator-assisted recovery and continued training of SmolVLA. The LIBERO-Pro experiments with π0.5 stay separate.

[Research design](docs/research-design.md) · [Executor setup](docs/executor.md) · [Experience routing](docs/experience-routing.md) · [Student training](docs/post-training.md)

## Check the evidence first

From the repository root, run one command with Python 3.11 or newer. It uses only the standard library.

```bash
python scripts/verify_results.py
```

The script recomputes routing totals from [40 task summaries](evidence/occ40.json) and student results from [80 matched conditions](evidence/student.json), with five policies per condition. It checks for missing tasks, inconsistent seeds, unpaired initial states and invalid step counts. It does not rerun the simulator.

| Question | Comparison | What the result supports |
| --- | --- | --- |
| Can the system recover more episodes? | Frozen SmolVLA **204/320** → calibrated routing **297/320** stable completions | 96 rescues and 3 regressions on the development and acceptance panel. The teacher has simulator state and task-specific tools. |
| Does updating memory beat a strong fixed reference? | Cheese and wine, fixed **14/16**, earlier HMS **13/16**, revised HMS **14/16** | The revision recovered one loss and matched the fixed reference. Its advantage over that reference remains unproven. |
| Does continued training preserve the gain? | Frozen **18/32**, gradient-balanced students **22/32** and **15/32** | The apparent improvement depended on the training seed. Neither student beat the frozen policy on the eight additional layouts. |

The first two comparisons require stable release. The student comparison uses the official task predicate. The panels have different purposes and should be read separately.

## How the experiments connect

```mermaid
flowchart TD
    A[Task and current observations] --> B[Frozen SmolVLA]
    B --> C[Matched decision point]
    C --> D[Continue the native policy]
    C --> E[Try a reference or a geometric repair]
    D --> F[Compare outcome, release and control cost]
    E --> F
    F --> G[Rethinker reviews successes and counterexamples]
    G --> H[Task-scoped HMS card]
    H --> I[Check applicability on a later rollout]
    I --> C
    F --> J[Verified action windows]
    J --> K[Train a separate student with replay]
    K --> L[Test without the teacher or HMS]
```

The diagram spans several controlled experiments. Forks are development tests. A deployed route acts on one scene and cannot see the alternative outcome. The 40-task evaluation used a calibrated route per task, with frozen SmolVLA retained for 22 tasks. The other 18 could use geometric control or a demonstration. Its score does not measure the incremental benefit of a live language-model planner.

## Run the code

The CPU suite tests memory contracts, counterexample handling, visual evidence boundaries and executor inputs without a service or model download.

```bash
conda create -n rethinker-occ python=3.12 -y
conda activate rethinker-occ
python -m pip install -e '.[test]'
python -m pytest -q
```

For simulation, install the benchmark and model runtime separately in a compatible environment. Follow the [executor guide](docs/executor.md) for an archive-free native rollout. The [routing guide](docs/experience-routing.md) lists the additional artifacts for replaying historical decisions. The [training guide](docs/post-training.md) describes the success-only registry, action windows, controls and launchers.

## Code map

| Start here | Purpose |
| --- | --- |
| [Demonstration ranking](src/experience_memory/demonstration_value.py) | Estimate transfer success and limit a source switch using paired harms. |
| [Robot memory](src/experience_memory/robot_hms.py) and [episode review](scripts/experiments/hms_episode_review.py) | Attribute evidence to the task and executor, preserve provenance and retrieve counterexamples. |
| [Visual planner](scripts/experiments/hms_robot_route.py) and [route revision](scripts/experiments/occ_task_card_review.py) | Separate online decisions from retrospective, paired review. |
| [Live rollout](scripts/experiments/occ40_current_policy.py) and [release check](scripts/experiments/occ40_threshold.py) | Share one physical budget and measure what remains true after opening the gripper. |
| [Trainer](scripts/experiments/occ_full_posttrain.py) and [gradient balancing](scripts/experiments/occ_balanced_joint.py) | Mix verified windows, align flow samples and compare joint updates. |
| [Paired evaluation](scripts/experiments/occ_deterministic_eval.py) and [audit](scripts/experiments/occ_deterministic_audit.py) | Separate training randomness, policy resampling, new layouts and retention. |

## Scope and provenance

This is a curated code release from the Rethinker and EmbodiedPromptForge research workspace. The original experiment module names are retained where they identify controller or training protocols. Shared helpers are limited to the paths used here. Checkpoints, simulator assets, videos, raw trajectories, private memory banks, API credentials and machine configuration stay outside Git.

The work builds on [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO), [LIBERO-Occ](https://github.com/litsh/Libero-Occ), [LeRobot](https://github.com/huggingface/lerobot), [SmolVLA for LIBERO](https://huggingface.co/lerobot/smolvla_libero) and [HMS](https://github.com/Shadow-Weave/HMS). Each upstream project distributes its own code, assets or weights under its own terms.

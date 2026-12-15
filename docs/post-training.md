# Can a local rescue survive removal of the teacher?

The training experiment asks whether a policy can learn from a short intervention and retain the skills it already has. The two targets are salad dressing into a basket and cream cheese into a bowl in LIBERO-Occ. Standard LIBERO versions of those tasks and an untrained occluded drawer task check for regressions.

A **rescue** requires a failed reference rollout and a successful intervention from the same scene. A **student gain** requires the unassisted student to succeed where the frozen policy failed on a matched evaluation episode. A regression reverses that outcome. These are separate measurements. Count both directions even when total success stays flat.

## Run a new mixed-data experiment

The generic trainer accepts a local checkpoint and a new episode registry. The scripts do not download datasets or weights. Use Python 3.11 or newer. The recorded GPU run used Python 3.12, PyTorch 2.7.1 with CUDA 12.6, and LeRobot 0.6.0. Training also requires NumPy, Pillow, safetensors, Transformers and the SmolVLA dependencies of LeRobot. The registered batch planner uses NetworkX. Live rollouts additionally require the LIBERO-Occ benchmark, its assets, and a working MuJoCo renderer.

Run from the repository root. These help commands work without the GPU stack or an experiment directory.

```bash
export PYTHONPATH="$PWD/scripts:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python -m experiments.occ_full_posttrain --help
python -m experiments.occ_deterministic_eval --help
bash scripts/experiments/occ_deterministic_train.sh --help
```

Use a complete local copy of `lerobot/smolvla_libero` at revision `a24f1f380461b665158d52acd140152c79e8b36d`. Keep the model configuration, tokenizer, saved processors and normalization tensors together. Cache the underlying vision-language configuration locally. The trainer loads the full policy state and keeps model uploads disabled.

```bash
export SMOLVLA_CHECKPOINT="$PWD/models/smolvla-libero-a24f1f380461"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -m experiments.occ_full_posttrain \
  --route mix --manifest data/occ/manifest.json \
  --checkpoint "$SMOLVLA_CHECKPOINT" --local-full-checkpoint \
  --out results/occ-mix-trial --device cuda:0 \
  --mix 10 50 40 --steps 256 --save-every 256 --accumulation 4 \
  --lr 3e-7 --vlm-lr 3e-7 --warmup 8 --seed 121105 --deterministic
```

This example draws a fresh mixture. Replaying the published C1b and C3 comparison also requires the original window schedule and audit records described below. Choose a fresh output directory for each run. The trainer refuses to overwrite a training log.

### Prepare the registry

The following JSON shows a single illustrative record. Supply actual files and include at least one verified episode for every source with a positive sampling share. Paths are relative to the manifest directory. Use the same task ID for each occurrence of a task and keep evaluation layouts out of both occluded training sources.

```json
{
  "heldout_layouts": {"occ_libero_goal_06": [2, 3, 4]},
  "records": [
    {
      "episode": "cheese_training_example",
      "task_id": "occ_libero_goal_06",
      "layout": 1,
      "source": "occ_success",
      "instruction": "put the cream cheese in the bowl",
      "native_success": true,
      "official_success": true,
      "no_stitch": true,
      "path": "windows/cheese_training_example.npz"
    }
  ]
}
```

The source types, in the order accepted by `--mix`, are `rescue`, `occ_success` and `libero_demo`. A native rescue has `native_success=false` and a successful teacher outcome. An autonomous Occ episode has `native_success=true`. Standard demonstrations use their original task instructions. Every record needs a unique episode ID and an official success signal. Retain the paired failure and intervention receipts separately for provenance. The generic loader validates the declared flags and arrays but cannot independently reconstruct a missing rollout.

| NPZ member | Shape | Meaning |
| --- | --- | --- |
| `images` | N × 2 × H × W × 3 | uint8 RGB, front then wrist, in policy orientation |
| `state` | N × 8 | End-effector position, axis-angle rotation, two gripper coordinates |
| `actions` | N × 10 × 7 | Executed controller actions in [−1, 1]. Set `action_key` if the array has a different name. |
| `mask` | N × 10 | Boolean. Mark the valid prefix of each window and exclude padding. |

Each row starts at a policy observation. Align actions with that observation before writing the array. The archived standard demonstration conversion used a one-frame offset specific to its recording format. Check the order of your own recorder before applying it. End teacher labels at handoff and mark independent segments with `no_stitch=true`. The action queue is renewed every ten controls. The [executor contract](../configs/executor_contracts/smolvla_libero_a24_native.json) defines camera mapping and command semantics.

## Revisit the registered comparison

The three launchers preserve the recorded schedules. Their paths are relative to the repository root. Set `PYTHON` to the desired interpreter and `SMOLVLA_CHECKPOINT` to the local model directory when overriding defaults. The historical archive is external to the source release.

| Stage | Launcher | What changed |
| --- | --- | --- |
| Mixed-data control | `occ_joint_train.sh` | Compare ordinary mixing, lower learning rate and a window-level advantage prompt. |
| Batch composition | `occ_balanced_train.sh` | C1b keeps random batches and groups the sum. C2 uses two windows per task. C3 also equalizes their gradient norms before global clipping. |
| Reproducibility | `occ_deterministic_train.sh` | Pair C1b and C3 by training seed and original draw index, then repeat one C3 training run independently. |

The recorded run used 37 source trajectories. Each task contributed 51 rescue draws, 256 autonomous draws and 205 standard demonstration draws. Across both tasks this amounts to 1,024 window presentations over 256 updates. These include repeated samples. The deterministic comparison changes both batch composition and gradient scaling, so it cannot isolate the effect of scaling alone.

The registered runs look under `results/verified_memory/` for these inputs.

- `occ_joint_recheck_20261215/registration/` contains the manifest and ordered draws. The conditioned arm also needs labels. Rebuilding the registry uses the earlier `occ_rescue_transfer_round2_20261210/registration/sites8/` bank and three additional autonomous cheese episodes at layouts 19, 20 and 30. Update old absolute paths before rebuilding derived hashes.
- `occ_joint_recheck_20261215/training/mixed/` supplies the reference noise audit. The balanced planner writes the matched and random draw schedules under `occ_balanced_joint_20261215/registration/`.
- For live scoring, restore the earlier frozen rollouts under `occ_rescue_transfer_round2_20261210/eval/frozen/`, the control hash in `occ_joint_recheck_20261215/scores.json`, and `full_env_breadth_20261119/manifest.json`. The latest panel reuses 72 controls and executes eight new frozen episodes. An empty checkout has no such controls.

With those inputs restored and fresh training output directories, the original run order is as follows.

```bash
bash scripts/experiments/occ_joint_train.sh mixed
python -m experiments.occ_balanced_joint
for arm in c1b_s121105 c3_s121105 c1b_s121515 c3_s121515 repeat_s121105; do
  bash scripts/experiments/occ_deterministic_train.sh "$arm"
done
for arm in frozen c1b_s121105 c3_s121105 c1b_s121515 c3_s121515; do
  python -m experiments.occ_deterministic_eval --arm "$arm" --panel main check fresh
done
python -m experiments.occ_deterministic_eval --score \
  --arms c1b_s121105 c3_s121105 c1b_s121515 c3_s121515
```

## Interpret the outcome

| Policy | Target /32 | Gains / regressions | Same layouts, alternate policy seeds /16 | Additional layouts /8 | Retention /24 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen | 18 | — | 11 | 3 | 20 |
| C1b, 121105 | 15 | 1 / 4 | 10 | 2 | 19 |
| C3, 121105 | 22 | 6 / 2 | 14 | 2 | 19 |
| C1b, 121515 | 15 | 2 / 5 | 11 | 2 | 17 |
| C3, 121515 | 15 | 1 / 4 | 10 | 3 | 17 |

The independent repeat of C3 at seed 121105 produced identical checkpoint bytes on the same machine. Changing the training seed took target success from 22 to 15. Across both training and deployment seeds, C3 consistently recovered cheese layout 7 and consistently lost layout 17. None of the four students improved on the frozen policy in the eight additional scenes. The frozen policy remains the reference. A matched zero-teacher arm would be needed to attribute gains to teacher data.

# Frozen executor and rollout contract

The SmolVLA adapter consumes the original benchmark instruction, two RGB views taken at the same control tick and eight proprioceptive values. The [registered contract](../configs/executor_contracts/smolvla_libero_a24_native.json) maps the external and wrist cameras to the model inputs. Both views rotate 180 degrees. The state concatenates end-effector position, axis-angle orientation and two finger positions. The seven output values are normalized Cartesian and angular increments plus the gripper command.

The qualification tool checks the local processor, tensor shapes and explicit action bounds. A preflight uses synthetic observations. It cannot establish task success. The continuation probe separately measures the effect of pausing, resetting the action queue and moving to inspect the scene.

## Local checks

Run from the checkout with an installed SmolVLA environment and the full checkpoint directory, including the processors. Use an unused output directory.

```bash
export PYTHONPATH="$PWD/src:$PWD/scripts"
export SMOLVLA_CHECKPOINT="$PWD/models/smolvla-libero-a24f1f380461"
python -m experiments.run_smolvla_executor_qualification \
  --checkpoint "$SMOLVLA_CHECKPOINT" \
  --contract configs/executor_contracts/smolvla_libero_a24_native.json \
  --out-dir results/preflight --mode preflight
```

For simulation install [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) and the matching [LIBERO-Occ assets](https://github.com/litsh/Libero-Occ). Set `LIBERO_OCC_ROOT` to the directory containing `bddl_files/` and `init_files/`. The experiments used MuJoCo offscreen rendering on Linux. Use a dedicated Conda environment compatible with the benchmark. Check that both cameras and the serialized initial states load before starting a rollout.

The early qualification protocol uses its own setup and step limits. The 40-task router and the paired student experiment each have separate budgets and outcome definitions. For student evaluation the policy consumes ten actions per observation. Changing the deployment seed at step 40 changes subsequent policy sampling while physics continues from the same state. The geometry track can read simulator state. Its evidence must remain separate from the RGB and proprioception available to the student.

## One native rollout without an archive

Make the occluded suite directories under LIBERO's configured `init_states` path resolve to the corresponding `init_files/<suite>` in the benchmark assets. The asset loader validates numeric state arrays and requires the exact registered task. Set `LIBERO_OCC_ROOT` before Python starts. Use the same checkpoint as above.

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
python -m experiments.occ40_current_policy occ_libero_object_02 36 \
  --native --seed 5702 --experiment baseline
```

This runs the frozen policy on salad dressing, using the [40-task catalogue](../configs/occ_tasks.json). The action tape and JSON receipt go under `results/verified_memory/occ40_stable_threshold_20261130/native_live/`. Choose a new experiment name to run again. The controller stops at the first official success and spends up to ten remaining controls checking a stable release. The native option bypasses HMS and the release registry entirely. Omitting it selects the archived task router and requires the evidence described in the routing guide.

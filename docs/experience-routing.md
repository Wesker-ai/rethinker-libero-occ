# When should a robot reuse a successful trajectory?

A mug can start near the position seen in a successful episode while the approach from that episode now clips the rack. The interesting decision is whether to persist with the current grasp, change the reference, or leave the frozen policy in control. We test that decision by comparing two continuations of the same physical state and counting both rescues and regressions.

The [40-task evidence file](../evidence/occ40.json) contains the task instructions, route families and aggregate counts. The full panel measures a calibrated system. Separate experiments below isolate the value of changing a demonstration and updating memory.

## From a previous success to an executable route

1. **Scope the evidence.** Keep successful references with the same task and asset version. Store executed commands, wrist and object poses, grasp and release events, and the outcome after release. A reference is a trajectory from another episode. Its number identifies that source, never a request to reset the current scene.
2. **Measure transfer.** In the cheese and wine experiments, three candidates each ran on two shared calibration layouts. The best two continued on four more. The [ranking function](../src/experience_memory/demonstration_value.py) scores a source with `(stable successes + 1) / (trials + 2)`. Ties favor a verified lift and then lower control cost. The two-stage search used 28 episodes and 3,990 controls across both tasks. Exhaustive calibration used 36 episodes and 5,803 controls and chose the same defaults. These counts exclude collecting the candidate successes, including 20 additional native trials for wine.
3. **Test an exception.** Compare the default and the challenger on the same layout, initial state and policy seed. For a mid-episode switch, also match the prefix and physical state at the switch. A win from step zero does not validate switching halfway through a lift. In the local exception rule, the closest paired rescue must be within 55 mm in context space and closer than any paired regression for that challenger. A tie keeps the default. This distance combines object and wrist offsets and does not directly measure obstacle clearance.
4. **Publish a task card.** HMS stores a versioned route with its scope and evidence. In the [Rethinker experiment](../scripts/experiments/occ_task_card_review.py), the model reviews paired outcomes, geometry and front/wrist frames. It can propose up to three predicates. Development forks must show a rescue and no regression before a predicate qualifies. [The executor](../scripts/experiments/occ_task_reference_gates.py) checks the actual stage and current features. A new evidence record can leave the executable condition unchanged.

The 40-task evaluation used [a fixed route per task](../scripts/experiments/occ40_current_policy.py). Twenty-two tasks retained frozen SmolVLA. For the other 18, the runner fetched a preselected card from HMS and checked its task and receipt. A card can select a particular demonstration, select a nearby reference from a bank, or invoke a task-specific controller. The controller can respond to live state even when its route is fixed. No online language model selected an action for each test layout. The scoring and card-update experiments above are separate controls.

## What the geometric teacher can see

The teacher can read simulator poses, receiving regions and finger contacts. It aligns the reference to the current scene and corrects wrist motion during execution. Some tasks use a native prefix or dedicated grasp and placement logic. The shared panel reused recorded native commands and prefixes generated from their matching initial states. New layouts used the same frozen policy to generate new prefixes. The selected route ran without looking ahead at alternative simulated futures during evaluation.

These privileges matter. A vision-only system would need to estimate object identity, pose and contact under occlusion. The results here do not establish that it can do so. They also do not establish that the student can retain a repair after removing the teacher. The bundled aggregates let readers audit counts. Replaying the controller additionally requires the benchmark assets, model checkpoint, reference banks and matching HMS state.

## Forty tasks under one budget

The shared development and acceptance panel used layouts 36–43 for each task with one policy seed per layout. Ten setup steps preceded a budget of 600 controls. On the first official success, the [release check](../scripts/experiments/occ40_threshold.py) spent up to ten remaining steps opening the gripper. **Stable success** required at least five checks and a true task predicate without a bilateral hold on each of the final five. A rescue converts native failure into stable success. A regression loses a native stable success.

| Suite | Episodes | Native stable | Routed official | Routed stable | Rescues | Regressions |
|---|---:|---:|---:|---:|---:|---:|
| Long | 80 | 23 | 76 | 72 | 52 | 3 |
| Goal | 80 | 58 | 78 | 76 | 18 | 0 |
| Object | 80 | 68 | 76 | 75 | 7 | 0 |
| Spatial | 80 | 55 | 76 | 74 | 19 | 0 |
| **Total** | **320** | **204** | **306** | **297** | **96** | **3** |

All 40 tasks reached at least six stable completions out of eight. The three regressions occurred on the book task and the mug-and-pudding task. All three briefly met the official predicate before failing the release check. The counts satisfy `204 + 96 − 3 = 297`.

The first version completed 125 of 144 additional trials on the 18 intervention tasks. Four tasks missed the six-of-eight threshold. After revising their cards, the same follow-up panel reached 139/144. That panel informed the revisions. Only the four revised tasks received a separate, preregistered confirmation panel, with 31/32 stable successes. The shared 320 trials therefore describe development coverage. Generalization to all 40 tasks on untouched layouts remains open.

## When switching helps and when it hurts

**Microwave.** Start with reference 21. If its pickup attempt ends without a held mug and the mug remains outside, [the controller](../scripts/experiments/occ40_revision.py) opens the gripper and retreats for 14 controls, then follows reference 13 from the resulting state. If the mug is already inside, it can proceed to door closure. The environment and budget continue across the switch. [Matched forks](../scripts/experiments/occ_microwave_source_forks.py) compared this route with continuing reference 21.

Across all 50 available layouts, continuing 21 succeeded 42 times. The rule triggered eight times and rescued all eight, yielding 50/50. The set includes development layouts. On six layouts reserved for the memory update, the earlier rule and the updated card both achieved 6/6 with identical commands. Added evidence supported the existing rule. It produced no incremental gain over that rule.

**Cheese and wine.** Across eight reserved layouts per task, the strongest fixed reference, earlier HMS card and revised card achieved 14/16, 13/16 and 14/16 stable successes. All three reached the official predicate in 14/16. The single improvement over the old card came from earlier stabilization after release. A forced switch at grasp closure had positive net effect on only two of ten additional tasks, zero on four and negative effect on four.

The practical test for a memory update is whether it changes the right decision against a strong fixed route under the same observations, tool access and budget. A better geometric controller can raise the ceiling while leaving that question unanswered.

## Replaying an archived route

Run the native example in the [executor guide](executor.md) first. The routed version uses the same task key, initial layout and total control budget. With the original release assets restored, omit `--native` and use a fresh experiment name. The following records live under `results/verified_memory/` in the research workspace.

| Artifact | What the executor checks |
| --- | --- |
| `occ_four_suite_experts_20261120/protocol.json` | Task identity, instruction and paired layout seeds |
| `occ40_stable_threshold_20261130/registry/` and `revision/cards/` | Frozen route, active version and expected receipt |
| `occ40_stable_threshold_20261130/hms/` and the corresponding HMS service | Scope, corpus, geometry provenance and content digest |
| `occ40_stable_threshold_20261130/bank/` and `occ_edge_distribution_20261127/refs/` | Archived reference trajectories or object-relative grasp offsets, depending on the route |

Set `HMS_API_URL` to a dedicated [HMS](https://github.com/Shadow-Weave/HMS) service compatible with the [client contract](../src/experience_memory/hms_backend.py). The default is loopback on port 18080. Archive metadata cannot recreate a missing server-side document. A missing or mismatched card should fail the run. Keep calibration writes in a separate bank from frozen evaluation.

The optional paired visual review in `occ_task_card_review.py` sends development frames and a prompt to the configured DeepSeek endpoint if it needs a new proposal. It requires an explicit `DEEPSEEK_API_KEY`. Use that command only for inputs approved for that service. Local Qwen episode review is a separate path. Neither service is needed for the bundled evidence, the native example or student inference.

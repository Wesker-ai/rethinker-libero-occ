# When to trust experience

## Start from a failure the policy almost solves

A failed episode can contain a reliable approach and a poor release. A successful episode can contain several missed grasps. Treating the entire episode as a single training example obscures the decision we want to study.

Our working hypothesis is that an intervention becomes useful at three different levels. First, it can rescue a particular state. Second, the conditions for repeating that repair can be recorded and tested on another layout. Third, the useful actions might transfer into a policy that works without assistance. Each claim needs its own control.

| Claim | Controlled comparison | Failure signal |
| --- | --- | --- |
| Local recovery | From the same physical checkpoint, continue the frozen policy or intervene with the same remaining budget. | A grasp improves, but the final placement fails or the object falls after release. |
| Experience reuse | Compare a pinned card with the strongest fixed source, then test an updated card on disjoint layouts. | The update selects the same actions as the fixed rule, or its extra switches break native successes. |
| Policy transfer | Remove all teachers and compare the student with its frozen parent and a matched student without teacher windows. | A gain vanishes under a different seed, or an old task regresses. |

## What each component sees

The **Planner** receives the task, current observations, available tools, recent execution feedback and a bounded memory context. It can propose a route. A proposal and a dispatched action are recorded separately. The visual routing interface and the calibrated geometry evaluation have distinct inputs.

The **executor** consumes the registered task instruction, two RGB views and robot state for native SmolVLA actions. The simulated geometric teacher additionally reads poses, finger contacts and receiver geometry. The latter information is privileged. A controller that succeeds with it sets a recovery reference for this simulator.

The **Rethinker** reviews the completed attempt. An official task result establishes whether the predicate held. A fixed-camera comparison helps distinguish an actual change in the scene from camera motion. Short paired views can suggest where interference occurred. They do not establish that an object was grasped. The [partitioned review](../scripts/experiments/partitioned_visual_review.py) is a task-specific diagnostic, while the [paired card review](../scripts/experiments/occ_task_card_review.py) uses matched development evidence.

The **HMS client** stores evidence with an explicit task scope, provenance and document identity. A derived proposal must retain its supporting evidence and linked challenges. Reading a previously successful card never changes the physical state. The [frozen client mode](../src/experience_memory/hms_backend.py) prevents client writes. Reproducing an experiment also requires the designated bank contents and matching receipts.

## When decisions happen

1. **Before control**, bind the task, asset version, executor and evaluation split. Resolve the selected route against its receipt. On the calibrated panel, the native success count and task-specific mappings were determined during development.
2. **During control**, physical observations and action selection are synchronous. A queued policy action can continue without invoking a reviewer. Controller-specific checkpoints can test a grasp, retreat or change the reference. A reference switch keeps the current scene, elapsed controls and prior physical changes.
3. **After the episode**, compare matching forks and update candidate conditions. A learned exception needs a supporting rescue. A closer paired regression can narrow the region where it applies. Freeze the candidate before testing later layouts.
4. **Between training rounds**, export eligible action windows, preserve the observation associated with each replan and track which actions came from which source. Train a separate checkpoint. Preserve the parent for comparison and rollback. The current experiments do not run gradient updates inside the control loop.

## A concrete counterexample

On the microwave task, one reference can leave the mug outside the oven after the gripper opens. In the evaluated repair, the controller first retreats, then adopts a different demonstrated approach. Repeating this intervention after a successful insertion would waste controls and risk disturbing the mug. A paired fork tests whether the reference change mattered at that exact point.

The [calibration results](experience-routing.md) explain why an unconditional switch is risky. Switching had a negative net outcome on four of ten additional tasks. Preserve the event, action and outcome together so a later trial can disagree with the proposed rule.

## What remains open

The largest measured recovery gain includes hand-engineered task routing and privileged geometry. Demonstrating general visual diagnosis requires controlling tool access and comparing against an equally capable fixed route. The most recent two-task students also show why a successful repair alone is insufficient evidence for updating weights. Cheese layout 7 improved repeatedly while layout 17 regressed repeatedly.

The next controlled comparison would hold the batch composition and flow samples fixed while varying gradient scaling. A matched zero-teacher arm is needed to measure the value of the rescue windows themselves. The [student study](post-training.md) records the current results and limits.

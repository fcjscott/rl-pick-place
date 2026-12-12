# Milestone assessments

Questions to check understanding at the end of each milestone. They cover three things:

- **Your code**: the exercises you wrote (E1-E11). Expect to walk through it and defend the choices.
- **The framework**: the harness Claude prepared. You didn't write it, but you need to understand it
  well enough to trust its numbers and debug it at 3 am.
- **RL in practice**: predictions, diagnoses and interpretation of your own results.

Question tags: `[yours]` your code, `[framework]` prepared code, `[concept]` RL ideas,
`[predict]` say what will happen before checking, `[debug]` a symptom to diagnose,
`[results]` about your own runs.

Questions for M3 onward refer to parts that don't exist yet. They'll be adjusted when those
milestones are built, so they match the real code.

## How these are run

When you finish a milestone, ask Claude to quiz you on it. Claude asks one question at a time,
waits for your answer, probes weak spots with follow-ups, and only then gives its own view. At the
end it summarises what's solid and what to revisit. Answers are deliberately not in this file.

---

## M0: Setup

1. `[framework]` `mujoco` is pinned to 3.10.0. What breaks with 3.11, and how would you have
   diagnosed it if the pin weren't there?
2. `[framework]` `random_rollout.py --speed 0.25` slows both the mp4 and the live window. How does
   each mode slow down, and why does neither change the simulation itself?
3. `[concept]` In the random-policy video, how often does the block move? What does that predict
   about learning from the sparse reward?
4. `[framework]` Why do the video helpers render with `render_mode="rgb_array"` rather than
   `"human"`? Which one would work on a machine with no display?

## M1: Know the environment

1. `[framework]` Walk through `env.step(action)` in order: clipping, action scaling, physics
   substeps, observation, success check, reward. Where is `truncated` set, and why is `terminated`
   always `False`?
2. `[concept]` Which observation entries does a policy need to grasp the block? Which entries are
   redundant, and why are they there anyway?
3. `[concept]` The velocity entries are multiplied by 0.04. What are their units, and where might
   that trip you up?
4. `[concept]` An action of `dx = 1.0` asks for 5 cm. Why does the gripper move only about 3 cm per
   step? What does a gripper command of `0` do, and why?
5. `[predict]` Half the goals are in mid-air. A policy that pushes perfectly but never lifts: roughly
   what success rate can it reach? Explain your estimate.
6. `[concept]` Explain why the dense reward is flat during the first part of a scripted episode.
   Give a concrete local optimum the dense reward could trap an agent in on this task.
7. `[concept]` The random policy succeeds about 6% of the time. Give the most likely mechanism and
   describe a quick experiment that would confirm it.
8. `[debug]` Add 1 cm of Gaussian noise to `object_pos` in the scripted controller's input. Which
   phase fails first, and which threshold in `scripted.py` is responsible?
9. `[concept]` While the block is held, `gripper_state` sums to about 0.048. How could a policy tell
   "holding the block" from "closed on nothing" from "open"?
10. `[concept]` Why is "the reward depends only on `achieved_goal` and `desired_goal`" the property
    that makes HER possible?
11. `[concept]` The scripted controller solves the task at 100%. List three changes to the task that
    would make a hand-written controller impractical.

## M2: Training setup and FetchReach warm-up

### Your code: E1 (discrete actions)

1. `[yours]` Walk through your `DiscreteActions`. Why must the move actions send gripper `0` rather
   than `-1`? On pick-and-place, what would happen to a held block if moves sent `+1`?
2. `[yours]` Which continuous actions can your 8 actions no longer express? Count the steps your
   wrapper needs to move 10 cm diagonally in x/y, versus the continuous action space.
3. `[predict]` FetchReach succeeds within 5 cm. With `step_size=0.5` (target moves 2.5 cm per step),
   could DQN oscillate around the goal? What about `step_size=1.0`?
4. `[framework]` The first version of the skeleton stored `self.step = step`, and DQN crashed with
   `'float' object is not callable`. Explain exactly why.

### Your code: E2 (run tracking)

5. `[yours]` Your eval metrics use environment steps as the MLflow step. What goes wrong when you
   compare SAC (1 env) with PPO (4 envs) if you use update count or wall-clock time instead?
6. `[yours]` Why does `git_sha` add `-dirty`? Describe a situation where that suffix saves you.
7. `[yours]` You log the whole flattened config as params, not just the values you tuned. Why?
8. `[yours]` When should something be a tag, a param or a metric? `seed` is logged as both a tag
   and a param. Is that redundant?
9. `[yours]` What happens to the MLflow run if training crashes, before and after `fail()` works?
   Why will FAILED status matter when you build the scorecard in M6?

### The framework

10. `[framework]` Trace `python scripts/train.py configs/m2/sac.yaml --reward her --seeds 0 1`: which
    files are read and merged, which env ID is created, which folders and MLflow runs appear. Which
    env ID does `--reward dense` use instead?
11. `[framework]` `load_config` refuses `ppo` with `her`. Explain why HER needs a replay buffer and
    why PPO can't simply be given one.
12. `[framework]` `evaluate()` uses seeds 10000, 10001, ... in every run and `deterministic=True`.
    What bias would appear if each run evaluated on random goals, or with exploration noise on?
13. `[framework]` Periodic eval uses 20 episodes, final eval 100. What is the standard error of a
    20-episode success rate near 50%? Given that, and `eval.freq = 2000`, how precise is
    `steps_to_80`?
14. `[framework]` PPO uses `n_envs=4`, `n_steps=512`. How many env steps go into each update? Why is
    PPO's steps/s about 9 times SAC's on your laptop, and does that make PPO "faster"?
15. `[framework]` What happens during SAC's first `learning_starts = 1000` steps? Why does HER in
    particular need complete episodes in the buffer before it can sample?
16. `[framework]` All three algorithms use `MultiInputPolicy`. What does it do with the observation
    dict, and why would training fail if the network never saw `desired_goal`?
17. `[framework]` `tests/conftest.py` turns `NotImplementedError("E...")` into a skip. Describe a
    case where this hides a real bug.
18. `[framework]` Before E2 is done, training falls back to `NullTracker` with a warning instead of
    crashing. Argue for and against that design.

### Results and interpretation

19. `[results]` Go through your M2 hypotheses one by one. Which were wrong, and what mechanism did
    you miss?
20. `[results]` Compare `sac-sparse`, `sac-her` and `sac-dense` on FetchReach. Explain what you see.
21. `[results]` With 3 seeds per cell, can you claim one algorithm beats another on FetchReach? What
    would you need to make that claim properly?
22. `[results]` In the tuning pass, was any best learning rate at the edge of its grid? What does
    that imply, and is a 3-value grid fair to all three algorithms?
23. `[results]` Using your throughput numbers, propose step budgets for M3-M5 that fit your
    overnight windows. Defend the trade-off between steps per run and number of cells.

## M3: SAC on pick-and-place

### Your code: E3 (shaped reward)

1. `[yours]` Walk through your shaped reward term by term. What behaviour does each term encourage?
2. `[yours]` Find a way the agent could exploit your reward without solving the task. Did you see it
   in training, and how did you guard against it?
3. `[concept]` Is your shaping potential-based? If not, how could it change which policy is optimal?
4. `[concept]` SAC tunes its entropy coefficient automatically. Why does the scale of your reward
   matter to SAC more than to DQN?

### Your code: E4 (training diagnostics)

5. `[yours]` Which SAC signals do you stream, and what does each one tell you? What does a
   collapsing entropy coefficient look like, and what does it mean?
6. `[yours]` Where in SB3 do you read loss values, and at which point in training are they filled
   in? What is the cost of logging too often?
7. `[debug]` A run shows rising critic loss, a growing Q-value estimate and flat success. Diagnose
   it and propose two checks.

### The framework and results

8. `[framework]` HER uses `n_sampled_goal=4` with the `future` strategy. What fraction of sampled
   transitions are relabelled? Why `future` rather than `final`?
9. `[results]` Plain sparse SAC: did it learn anything on pick-and-place? Explain the difference
   from FetchReach.
10. `[results]` Watch the best SAC+HER policy. Does it push for table goals and lift for air goals?
    How does its success split between the two?
11. `[debug]` An overnight run crashed at 3 am. Using MLflow alone, how do you find it, and what do
    you know about where and why it stopped?
12. `[results]` Compare sparse, HER, dense and shaped by env steps and by wall-clock time. Does the
    ranking change between the two?

## M4: PPO on pick-and-place

1. `[concept]` Explain why relabelled data breaks PPO's update, in terms of the probability ratio.
2. `[predict]` Doubling `n_envs` changes throughput, sample efficiency and how correlated the batch
   is. Predict each one, then check one of them.
3. `[framework]` Interpret `approx_kl`, `clip_fraction` and `explained_variance`. What healthy and
   unhealthy values look like, and what explained variance near 0 means on sparse reward.
4. `[results]` Did PPO with dense reward settle into pushing? Use the videos and the
   table-goal/air-goal success split.
5. `[concept]` With `gamma = 0.95` and 50-step episodes, what is the effective horizon? How does it
   affect a reward that only arrives once the block is lifted?
6. `[concept]` Observations aren't normalised. Would normalising help PPO more than SAC? If you add
   it, what does the fairness rule require?
7. `[results]` Compare PPO and SAC on steps to 80% and on wall-clock time to 80%. Which one wins
   depends on the axis. Which axis matters for a real robot, and which for simulation?
8. `[debug]` PPO's action standard deviation drops near zero early and success stays at 0. What's
   happening, and which knob would you turn?

## M5: DQN on pick-and-place

1. `[results]` What was the second discretisation, and what did comparing the two isolate?
2. `[concept]` HER works with DQN because DQN is off-policy. Does discretisation interact with
   relabelling in any way?
3. `[concept]` Compare epsilon-greedy exploration with SAC's entropy-based exploration on a task that
   needs a precise sequence (hover, descend, close, lift).
4. `[framework]` Does SB3's DQN use double Q-learning? Check the source, then explain why it matters
   for overestimation.
5. `[results]` How did you measure smoothness or precision, and what did you find?
6. `[predict]` With 8 actions, how many steps does the shortest grasp-and-lift sequence take from a
   typical start? What does that imply for exploration?
7. `[concept]` What does `target_update_interval = 1000` trade off?

## M6: Comparison

### Your code: E5 (scorecard)

1. `[yours]` Walk through your query: which experiments, filters and tags. How do you handle FAILED
   runs and missing seeds?
2. `[yours]` The same cell was launched twice by accident. How does your scorecard notice and decide
   which run counts?
3. `[yours]` How do you show `steps_to_80` for a seed that never reached 80%? Why is averaging it as
   0 or NaN wrong?
4. `[yours]` Why report the spread over seeds, not just the mean?

### Interpretation

5. `[results]` Answer each of the five research questions in the plan, with the evidence for each.
   Which answer rests on the weakest evidence?
6. `[results]` With 3 seeds, which differences are you confident in? What would you need for the
   rest?
7. `[results]` How did the known bias (the task suits SAC+HER) show up? What would a fairer
   comparison need?
8. `[results]` Score your hypotheses: right, wrong, or untested, with the reason for each.
9. `[concept]` For a real-robot pick task, which algorithm would you start from, and what else would
   you need besides the algorithm?

## M7: Algorithm internals

### E6: DQN

1. `[yours]` Write out your TD target. Why is the target network's output treated as a constant?
2. `[yours]` Fetch episodes end by truncation, not termination. Should your target bootstrap on the
   last step? What goes wrong if you treat truncation as termination?
3. `[yours]` Huber loss or MSE: which did you use, and why?

### E7-E8: PPO

4. `[yours]` Derive GAE from TD errors. What do lambda = 0 and lambda = 1 reduce to?
5. `[yours]` How does your GAE handle the last step of a rollout that cuts an episode in half?
6. `[yours]` In your clipped loss, what happens when the advantage is negative and the ratio is
   below 1 - epsilon? Why take the minimum?

### E9: SAC

7. `[yours]` Why two critics, and why the minimum of the two in the target?
8. `[yours]` The target entropy is -4 here. Where does that come from, and why optimise log(alpha)
   rather than alpha?
9. `[yours]` Explain the reparameterisation trick in your actor loss, and the log-probability
   correction for tanh squashing.

### E10-E11 (optional)

10. `[yours]` How does your HER pick a `future` goal, and how do you guarantee it comes from the same
    episode?
11. `[yours]` What does a registered model version give you that a path to `model.zip` doesn't?

### Matching the library

12. `[debug]` Your implementation learns more slowly than SB3's on FetchReach. Describe a systematic
    way to find the difference.

## M8: Ablations and wrap-up

1. `[results]` HER relabelling ratio: what curve shape did you expect, and what did you get?
2. `[results]` Fixed versus automatic entropy coefficient for SAC: what changed, and why?
3. `[results]` PPO clip range and `n_envs`: which mattered more?
4. `[results]` DQN action granularity: where is the sweet spot, and why does it exist?
5. `[results]` Under observation noise, which held up better: the scripted controller or the learned
   policies? Explain the mechanism.
6. `[concept]` Why does action delay hurt? Which assumption does it break, and what are two standard
   fixes?
7. `[results]` What makes an algorithm "robust to hyperparameters"? Show it with your sensitivity
   plots.
8. `[results]` State the three biggest limitations of your conclusions, and what you would do next.

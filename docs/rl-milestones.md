# Milestones: who does what

Companion to `rl-pick-and-place-plan.md`. Revised 2026-11-21: Chaojie implements only the pieces that carry the learning; Claude prepares everything else. Revised 2026-12-05: experiment tracking with MLflow added to the harness, with its learning-worthy parts as exercises; exercises renumbered in milestone order.

## Division of work

Claude prepares: repo skeleton, install instructions, environment exploration notebook, scripted baseline controller, train/evaluate/plot scripts, configs, seeding, the local MLflow store and its conventions (below), observation handling (SB3's `MultiInputPolicy` for all three, which also covers PPO), tuning script, all Stable-Baselines3 runs configured as one-line commands, plotting, skeleton files with marked gaps, and unit tests for each gap.

Chaojie implements (11 exercises, each a marked gap in a prepared file with a test that passes when it is right):

| # | Exercise | Milestone | Size | What it teaches |
|---|---|---|---|---|
| E1 | Discrete action wrapper for DQN | M2 | ~30 lines | Action-space design; what discretisation throws away |
| E2 | Run tracking: log params, tags, final metrics and artifacts to MLflow | M2 | ~30 lines | What makes a run reproducible and findable later |
| E3 | Shaped reward function for pick-and-place | M3 | ~30 lines | Reward design, the most transferable robotics RL skill |
| E4 | Training callback: stream RL diagnostics to MLflow | M3 | ~40 lines | Which signals show a run is healthy or broken, and when |
| E5 | Scorecard: query MLflow runs, aggregate over seeds | M6 | ~40 lines | Answering questions from tracked runs, not folders of CSVs |
| E6 | DQN: TD target and loss, epsilon-greedy | M7 | ~30 lines | Value learning, bootstrapping, target networks |
| E7 | PPO: advantage estimation (GAE) | M7 | ~20 lines | Credit assignment, bias-variance trade-off |
| E8 | PPO: clipped policy loss | M7 | ~20 lines | Why policy updates are constrained |
| E9 | SAC: critic, actor and entropy-coefficient losses | M7 | ~50 lines | Actor-critic, maximum entropy, twin critics |
| E10 | HER goal relabelling (optional stretch) | M7 | ~40 lines | Why hindsight solves sparse reward |
| E11 | Model registry: register the best policy per algorithm, load by alias (optional) | M7 | ~25 lines | Versioning models separately from runs |

Chaojie also does three non-coding things nobody else can: write hypotheses before the runs, launch the training runs, and interpret the results. At the end of each milestone, Chaojie is quizzed with the questions in `assessments.md`.

## Milestones

| # | Milestone | Claude prepares | Chaojie does | Done when |
|---|---|---|---|---|
| M0 | Setup | Repo, install guide, smoke test | Install, run smoke test | Video of random policy exists |
| M1 | Know the environment | Exploration notebook, scripted controller | Read notebook, run it | Can explain observation, action, reward; baseline success measured |
| M2 | Harness and warm-up | Scripts, configs, MLflow store, SB3 runs on FetchReach, tuning | E1, E2; launch runs; write hypotheses | All three solve FetchReach; runs browsable in `mlflow ui`; throughput measured; budgets fixed |
| M3 | SAC on pick-and-place | Run configs, plots | E3, E4; launch overnight runs | Curves for sparse, HER, dense, shaped; training diagnostics visible per run |
| M4 | PPO on pick-and-place | Run configs, plots | Launch overnight runs | Curves for sparse, dense, shaped |
| M5 | DQN on pick-and-place | Run configs, plots, second discretisation | Launch overnight runs | Curves per cell; wrapper effect separated |
| M6 | Comparison | Figures | E5; check hypotheses vs results; write conclusions | Scorecard built from MLflow; pros/cons of each backed by curves |
| M7 | Algorithm internals | Skeleton dqn.py, ppo.py, sac.py with tests and reference curves | E6, E7, E8, E9 (E10, E11 optional) | Each matches the library curve on FetchReach |
| M8 | Ablations and wrap-up | Sweep configs, robustness tests, plots | Launch runs; final write-up | Sensitivity plots and report in project |

## Checkpoints

- After M2: go/no-go on budgets from measured laptop throughput.
- After M6: core goal met. M7 can be interleaved earlier (E6 with M5, E7-E8 with M4, E9 with M3) if preferred.

## Experiment tracking conventions

Fixed up front so the exercise tests, plots and scorecard agree.

- Tracking store: local, inside the repo, not tracked by git. Browse it with `mlflow ui`.
- One MLflow experiment per milestone task, e.g. `m2-fetchreach`, `m3-sac-pick`.
- Run name: `{algo}-{reward}-s{seed}`, e.g. `sac-her-s1`.
- Tags on every run: `algo`, `reward` (`sparse`, `her`, `dense`, `shaped`), `env`, `seed`, `milestone`, `git_sha`.
- Metric step axis: environment steps, never wall-clock time or update count.
- Runs also write CSVs to `results/`, so training works before E2 and E4 are done.

## Constraints

- Training runs execute on Chaojie's laptop, which is also where Claude Code runs. Claude runs tests, smoke runs and short checks; Chaojie launches the real training runs.
- Reference solutions for E1-E11 are kept in a separate folder so the exercises are not spoiled.

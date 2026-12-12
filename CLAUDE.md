# CLAUDE.md

A hands-on study comparing DQN, SAC and PPO on one task: `FetchPickAndPlace-v4`
(Gymnasium-Robotics 1.4.2, MuJoCo). Library-first with Stable-Baselines3, then single-file
re-implementations. CPU only, on an Apple laptop. The point is to **learn RL**, not to
solve the task. A ~40-line scripted controller already gets 100%.

Background: [docs/rl-pick-and-place-plan.md](docs/rl-pick-and-place-plan.md) (problem and
experiment matrix), [docs/rl-milestones.md](docs/rl-milestones.md) (who does what),
[docs/environment.md](docs/environment.md) (the task on one page).

## Division of work (most important rule)

Chaojie implements only the parts that carry the learning: eleven exercises, **E1-E11**,
numbered in milestone order. Claude prepares everything else.

| # | Exercise | Milestone |
|---|---|---|
| E1 | Discrete action wrapper for DQN | M2 |
| E2 | MLflow run tracking: params, tags, final metrics, artifacts | M2 |
| E3 | Shaped reward for pick-and-place | M3 |
| E4 | MLflow training callback: stream RL diagnostics | M3 |
| E5 | Scorecard from MLflow runs (query, aggregate over seeds) | M6 |
| E6 | DQN: TD target and loss, epsilon-greedy | M7 |
| E7 | PPO: GAE | M7 |
| E8 | PPO: clipped policy loss | M7 |
| E9 | SAC: critic, actor and entropy-coefficient losses | M7 |
| E10 | HER goal relabelling (optional) | M7 |
| E11 | MLflow model registry (optional) | M7 |

For each exercise:
- Ship a skeleton file with a clearly marked gap (`raise NotImplementedError` plus a
  docstring giving the expected inputs and outputs) and a unit test that passes once the
  gap is filled correctly.
- **Do not fill in the gap**, and do not leave hints in code or comments that give the
  answer away. Reference solutions go in a separate folder, kept apart from the exercises.
- Everything else (scripts, configs, seeding, logging, tuning, plots,
  local MLflow setup) should be finished and run with a single command.
- MLflow exercise tests use a temporary tracking URI and must not touch the real store.
- Until E2/E4 are done, training must still work: keep CSV logging to `results/` as the
  fallback so the exercises never block a milestone's runs.

Chaojie also writes the hypotheses, launches the training runs and interprets the
results. Don't pre-write conclusions or name winners. State outcomes as hypotheses.

## Milestone assessments

`docs/assessments.md` holds quiz questions per milestone (Chaojie's code, the framework, RL
concepts, results). When asked to quiz on a milestone: ask one question at a time, wait for
the answer, probe with follow-ups, then give your view. Never show answers up front. End
with a short summary of what's solid and what to revisit. When building a milestone, update
its questions to match the real code.

## Constraints

- Claude Code runs on the same laptop as training. Claude may run tests, smoke runs and
  short checks (a few minutes). Launching the real training runs is Chaojie's job: give
  them as copy-paste commands, don't start them.
- Keep smoke tests fast (seconds). Use tiny step budgets in tests.
- Versions are pinned on purpose: `mujoco==3.10.0` (3.11 and later break the Fetch envs
  in gymnasium-robotics 1.4.2) and `gymnasium-robotics==1.4.2`. Don't bump them.
- Python 3.10-3.13. SB3, tensorboard and MLflow live in the `train` extra (from M2 onward).

## Fair-comparison rules (apply to every experiment)

- Same network size, seeds (3 per cell) and evaluation protocol for all three algorithms.
- Primary metric: success rate over 100 deterministic eval episodes. Also report env
  steps *and* wall-clock time, steps to 80% success, and seed variance.
- Every algorithm gets the same small tuning budget, spent on the FetchReach warm-up.
- Sparse, dense and shaped rewards are available to all three. HER applies to SAC and DQN
  only, not PPO.
- Known accepted bias: the task favours SAC + HER. Results describe this task only.

## MLflow conventions

Fixed up front, so the exercise tests and the scorecard agree (full list in
`docs/rl-milestones.md`):
- Local store in the repo, untracked. Experiment per milestone task (`m2-fetchreach`).
- Run name `{algo}-{reward}-s{seed}`. Tags: `algo`, `reward`, `env`, `seed`, `milestone`,
  `git_sha`.
- Metrics are stepped by environment steps.

## Commands

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # add ,train for M2+ (SB3, MLflow)
pytest                             # smoke tests
python scripts/random_rollout.py   # M0: results/random_policy.mp4
python scripts/explore_env.py      # M1: annotated obs/action/reward
python scripts/eval_scripted.py --video
python scripts/throughput.py       # M2: steps/s per algorithm, run-time estimates
python scripts/train.py configs/m2/sac.yaml --reward her --smoke   # seconds-long check
python scripts/plot.py m2-fetchreach
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Run scripts from the repo root (the MLflow store lives there). When smoke-testing scripts
here, use a scratch copy of the repo so test runs don't land in the real `mlflow.db`.

## Code layout and conventions

- Package code lives in `src/rlpp/`: `envs.py` (`make_env`, `ENV_IDS` short names
  `reach`/`reach_dense`/`pick`/`pick_dense`, `OBS_LAYOUT`, constants), `scripted.py`
  (baseline), `video.py`, `training.py` (harness), `evaluate.py`, and the exercise files
  `wrappers.py` (E1) and `tracking.py` (E2). Entry points go in `scripts/`, tests in
  `tests/`, exercise tests in `tests/exercises/`, reference solutions in `solutions/`.
- Configs: `configs/base.yaml` holds everything shared across algorithms (network, eval,
  HER); `configs/<milestone>/<algo>.yaml` holds the rest. Fairness settings go in base only.
- Exercise gaps raise `NotImplementedError("E<n>: ...")`; `tests/conftest.py` reports those
  as skipped, so `pytest` stays green until Chaojie starts an exercise. Verify reference
  solutions by swapping them into a scratch copy, never into `src/`.
- All three algorithms use SB3's `MultiInputPolicy`, which flattens the observation dict
  for the network. That covers the "PPO dict flattening" item; no separate wrapper.
- The plan doc sketches top-level `configs/ envs/ algos/ notes/` folders. Treat that as
  intent. Put new library code under `src/rlpp/` unless the user says otherwise.
- `results/` holds generated output (videos, CSVs, plots, checkpoints) and is untracked,
  as is the MLflow store (`mlruns/`, `mlflow.db`).
- Style: small modules, a docstring on every script showing its usage line, `argparse`
  for CLIs, `from __future__ import annotations`. Use shared constants
  (`ACTION_SCALE_M`, `SUCCESS_THRESHOLD_M`) rather than repeating numbers. Comments say
  *why*, not what.
- Write docs and READMEs in plain, short language for Chaojie as a learner. Each milestone
  section ends with "Done when ...".

## Environment facts worth remembering

- Obs is a dict: `observation` (25), `achieved_goal` (3), `desired_goal` (3).
- Action is 4-D in [-1, 1]: `dx, dy, dz, gripper` (>0 opens). One unit is 0.05 m per step.
- 50 steps at 25 Hz. Truncation only, never terminated early. Success means the block is
  within 0.05 m of the goal on the final step.
- Reward depends only on `(achieved_goal, desired_goal)`, which is what makes HER work.
  Dense reward is flat while the arm reaches for the block, which is the motivation for E3.
- Baselines: random 6%, scripted 100%.

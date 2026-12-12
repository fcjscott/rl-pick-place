# rl-pick-place

A hands-on study of DQN, SAC and PPO on one robotics problem: Fetch pick-and-place in
MuJoCo. Library-first (Stable-Baselines3), CPU only, built to run on an Apple laptop.

Status: M0 (setup), M1 (know the environment) and M2 (training setup, FetchReach warm-up) are ready.

## Install

Python 3.10 to 3.13.

```bash
cd ~/projects/rl-pick-place
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Versions are pinned on purpose: MuJoCo 3.11 and later break the Fetch environments in
gymnasium-robotics 1.4.2, so `pyproject.toml` pins `mujoco==3.10.0`.

## M0: check it works

```bash
pytest                              # 9 tests, a few seconds
python scripts/random_rollout.py    # writes results/random_policy.mp4
```

To watch live instead of saving a file: `python scripts/random_rollout.py --window`.
If the window does not open on macOS, try `mjpython scripts/random_rollout.py --window`,
or just use the mp4.

Done when the tests pass and you have watched the arm flail in the video.

## M1: know the environment

```bash
python scripts/explore_env.py            # annotated observation, actions, rewards
python scripts/eval_scripted.py --video  # hand-written baseline + results/scripted_policy.mp4
```

Then read `docs/environment.md` and `src/rlpp/scripted.py` (the baseline, about 40 lines).

Done when you can answer these without looking:

1. Which observation entries would a policy need in order to grasp the block?
2. Why does a random policy get zero learning signal from the sparse reward in most episodes?
3. Why is the dense reward flat for the first part of an episode?
4. The scripted controller solves this without learning. What would have to change about
   the task before a hand-written controller became impractical?

## M2: training setup and FetchReach warm-up

FetchReach is pick-and-place without the block: move the gripper to a goal. It trains in
minutes, so it's where you check that the training setup and every algorithm work before
committing to overnight runs.

```bash
pip install -e ".[dev,train]"      # adds Stable-Baselines3 and MLflow
```

Work through these in order:

1. **Measure your laptop.** `python scripts/throughput.py` reports training speed per
   algorithm and estimated hours per run. Use it to check the `total_timesteps` values in
   `configs/m2/` and to plan M3.
2. **Write hypotheses** in `notes/hypotheses.md` before launching anything.
3. **E1: discrete action wrapper.** Fill the gap in `src/rlpp/wrappers.py` until
   `pytest tests/exercises/test_e01_discrete_actions.py` passes. DQN can't train until this
   is done.
4. **E2: MLflow run tracking.** Fill the gap in `src/rlpp/tracking.py` until
   `pytest tests/exercises/test_e02_tracking.py` passes. Until then, runs are logged to CSV only.
5. **Check it runs:** `python scripts/train.py configs/m2/sac.yaml --reward her --smoke`
   (a few seconds, logged to a separate `-smoke` experiment).
6. **Launch the warm-up runs** (3 seeds each):

   ```bash
   python scripts/train.py configs/m2/sac.yaml --reward her sparse dense --seeds 0 1 2
   python scripts/train.py configs/m2/ppo.yaml --reward dense sparse --seeds 0 1 2
   python scripts/train.py configs/m2/dqn.yaml --reward her sparse dense --seeds 0 1 2
   ```

7. **Look at the results:**

   ```bash
   mlflow ui --backend-store-uri sqlite:///mlflow.db    # then open http://127.0.0.1:5000
   python scripts/plot.py m2-fetchreach                 # results/m2-fetchreach_success.png
   ```

8. **Tune**, with the same budget per algorithm (3 learning rates each, logged to `m2-tuning`):
   `python scripts/tune.py configs/m2/sac.yaml --reward her`, and likewise for
   `ppo.yaml --reward dense` and `dqn.yaml --reward her`.

Run every command from the repo root: MLflow's store (`mlflow.db`, `mlruns/`) lives there.
`pytest` skips the exercise tests until you start an exercise, then runs them for real.
Reference solutions are in `solutions/`, if you want to compare after finishing.

Done when all three algorithms reach 80% success on FetchReach, every run is browsable in
`mlflow ui`, your laptop's throughput is measured, and budgets for M3 are set.

## Layout

```
src/rlpp/envs.py      environment creation, observation layout
src/rlpp/scripted.py  hand-written pick-and-place controller (baseline)
src/rlpp/video.py     record episodes to mp4
src/rlpp/training.py  config -> env -> SB3 model -> periodic eval -> CSV + MLflow
src/rlpp/evaluate.py  shared evaluation (same 100 seeded episodes for every algorithm)
src/rlpp/wrappers.py  E1: discrete action wrapper for DQN
src/rlpp/tracking.py  E2: MLflow run tracking
configs/              base.yaml (shared settings) + one file per algorithm per milestone
scripts/              runnable entry points for each milestone
tests/                smoke tests; tests/exercises/ checks your exercise solutions
notes/                your hypotheses and findings
solutions/            reference solutions (spoilers)
docs/environment.md   the task on one page
results/              videos, plots, logs (not tracked by git)
```

## What comes next

| Milestone | You do | Prepared for you |
|---|---|---|
| M2 Warm-up on FetchReach | E1: discrete action wrapper for DQN; E2: MLflow run tracking; write hypotheses | Train/evaluate/plot scripts, configs, MLflow setup |
| M3 SAC on pick-and-place | E3: shaped reward; E4: training diagnostics callback | Run configs, plots |
| M4 PPO on pick-and-place | Launch runs | Run configs, plots |
| M5 DQN on pick-and-place | Launch runs | Run configs, plots |
| M6 Comparison | E5: scorecard from MLflow; check hypotheses, write conclusions | Figures |
| M7 Algorithm internals | E6-E9: DQN, PPO and SAC update code (E10 HER, E11 model registry optional) | Skeleton files, tests |
| M8 Ablations and wrap-up | Launch runs, final write-up | Sweep configs |

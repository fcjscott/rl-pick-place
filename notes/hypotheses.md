# Hypotheses

Write these **before** launching the runs they are about, and don't edit them afterwards.
Add a dated "Result" line under each one once the runs are in. Being wrong is the useful
part.

For each hypothesis: what you expect, why (the mechanism), and what result would prove you
wrong.

## M2: FetchReach warm-up

FetchReach: move the gripper (no block) to a goal within 5 cm. Same network, eval and seeds
for all three algorithms.

1. Ranking by environment steps to 80% success (SAC+HER, PPO dense, DQN+HER):
   - Expect:
   - Because:
   - Wrong if:

2. Ranking by wall-clock time to 80% success. Does it differ from 1? Why?
   - Expect:
   - Because:
   - Wrong if:

3. Does HER matter on FetchReach for SAC? (Compare `sac-sparse`, `sac-her`, `sac-dense`.)
   - Expect:
   - Because:
   - Wrong if:

4. What will DQN's discrete actions cost on a task this simple?
   - Expect:
   - Because:
   - Wrong if:

## M3-M5: pick-and-place

(Write these after M2, before the first overnight run. The plan's starting guesses are in
`docs/rl-pick-and-place-plan.md`. Agree or disagree with them, with reasons.)

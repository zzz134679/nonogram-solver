# Nonogram solver — make.fun entry

Entry for make.fun's **"Build the best nonogram solver, 2 December 2026"**
($150 USDC, deadline 2026-12-04 12:00 UTC, free to enter).

## What it does

One program answers a whole set of 10 nonograms in a single run.
Each instance is one `puzzle.txt`: its width and height, then the block
lengths of every row (top to bottom) and every column (left to right);
an empty line's clue is `0`. The program writes one
`solution.txt` per instance: one line per row, `#` filled and `.` empty.

## How to run

```sh
node main.ts
# reads  /input/<id>/puzzle.txt, writes /output/<id>/solution.txt
```

Locally, point it at the kit's practice set instead:

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

Node 22 runs it (`node /bot/main.ts`); it is a single TypeScript file using
only erasable syntax, Node's built-in modules, no installs, no network.
`MAKEFUN_DEBUG=1` prints per-instance status and work counts to stderr.

## How it solves

1. **Exact line solving.** For each row/column a forward/backward DP over
   the clue's blocks finds every cell forced in all placements consistent
   with the cells already known. Applied to a fixed point (propagation).
   On the practice set's big puzzles propagation alone settles nothing
   (0 of 4,026 cells), so the search below does the real work.
2. **Loopy belief propagation.** A weighted forward/backward DP turns each
   line into messages for its cells (a cell's own prior divided out); a
   cell's belief is the normalised product of its row and column messages.
   Messages are damped and iterated until they barely move. Beliefs
   are well calibrated: on fresh puzzles with a known planted grid, cells
   with belief ≥ 0.99 or ≤ 0.01 agree with the planted grid about 99.9%
   of the time. Messages are kept strictly inside (0, 1) — a message at
   exactly 0 or 1 used to make another line's weighted total underflow to
   zero and falsely report a contradiction, aborting the whole search.
   BP is warm-started: messages persist across refreshes instead of
   restarting at 0.5 (cells backtracked since the last refresh restart
   at 0.5), so each refresh costs far fewer rounds to converge and the
   same work budget buys many more search nodes. If a refresh still
   fails, the search keeps the previous beliefs and branches anyway —
   propagation already proved the grid consistent, so the failure is a
   message artifact, not a contradiction.
3. **Depth-first search.** Branches one cell at a time on the unknown cell
   whose belief is furthest from a half (most settled), most likely value
   first, with propagation at every node. Branching on a single cell keeps
   backtracking local: when a belief is wrong only that level is undone,
   instead of a whole batch's subtree (batch decimation was tried and was
   worse). Belief propagation is expensive, so it refreshes only every 64
   search nodes; between refreshes the search reuses the last beliefs.
   The first full grid found is verified against every clue. A puzzle may
   have more than one solution; any grid satisfying every clue counts, so
   the search stops at the first one.
4. **Portfolio driver.** The search outcome is sensitive to the BP
   schedule, so the driver runs a portfolio instead of one setting.
   Pass 1 solves every instance once with warm BP 15 rounds / damping
   0.5 under a 200,000-unit per-instance cap, so one hard instance cannot
   burn the whole budget (solved instances never needed more than
   ~135,000 units in testing). Still-unsolved instances are then
   retried, strategy-major, with warm BP 5 rounds / damping 0.9,
   warm 3 rounds / damping 1.0, warm 5 rounds / damping 1.0, warm 10
   rounds / damping 0.9, and cold 10 rounds / damping 1.0, bounded by
   a 1,800,000-unit global counted-work budget. Each schedule cracks a
   different stubborn puzzle the others miss (in single-instance tests:
   fresh0 i010 by warm 5/0.9, fresh0 i009 by warm 3/1.0 and by cold
   10/1.0, fresh4 i007 by warm 5/1.0 and warm 10/0.9). Every cutoff is
   counted work, never the clock, so two runs still write identical
   bytes.

## Budget and determinism

Scoring is all-or-nothing per instance: 1,000 points only when every row
and column clue is satisfied, 0 otherwise; the score is 1,000 × the mean
over the 10 instances (max 1,000,000). The whole set shares one 60-second
wall budget, and two executions must write the same bytes, so the search
is budgeted purely in counted line solves — never by the wall clock —
with no randomness. Each instance gets a share proportional to its size
and unspent shares roll over to later instances; instances are solved
smallest first. An instance the budget does not finish is still answered
with its partial grid (unknown cells empty), a valid answer in format.

## Files in this repository

- `main.ts` — the whole solver (the entry point the harness runs).
- `README.md` — this file.
- `LICENSE` — MIT.

The test harness and sample puzzles live outside this repository
(`../nonogram-tests/`) so the submitted entry stays small: the score
tie-break goes to the smaller entry on an exact tie.

## Local test results

Measured 2026-12-03, scored with the kit's checker (see
`../nonogram-tests/` for the harness):

- Practice set (kit's `practice/`): **10/10 solved, score 1,000,000**.
  Runtime ~9.5 s for the whole set.
- Eight fresh random sets drawn generator-style (same tiers as the
  final set), scored with the kit's checker: fresh0–fresh4
  **1,000,000 / 1,000,000 / 900,000 / 1,000,000 / 1,000,000** and
  fresh5–fresh7 (generated later, unseen while the portfolio was
  designed) **900,000 / 1,000,000 / 900,000**. Mean over all nine sets
  (practice + fresh0–fresh7) is 966,667; the previous portfolio scored
  950,000 on the first six sets and 833,333 on the three unseen ones.
  The only unsolved instances are fresh2 i007 (68×62), fresh5 i006
  (43×45) and fresh7 i008 (70×62) — no tried BP schedule solves any of
  them (0/10 variants each at a 200,000-unit cap).
- Deterministic: two runs write byte-identical outputs (verified on
  the practice set by the harness, and on fresh0).
- Runtime on this machine: ~4–23 s per set, well inside the 60-second
  wall budget. The whole set shares a 1,800,000-unit counted-work budget;
  the worst measured set spent 1.27M units.
- Unit tests: four small puzzles (5×5, 4×4 ambiguous, 10×10) all solved
  and verified against every clue. Line DP differential-tested against
  the kit's reference solver (20,000 random lines, 0 mismatches);
  weighted messages verified against brute-force enumeration (805 cases,
  0 mismatches).

The house baseline (line-guess 1.0.0) scores 200,000 on the same
practice set (2/10 solved), so this entry beats it by 800,000 points
on the practice set and by ~700,000–800,000 on fresh sets.

## What was tried and rejected

- **Batch decimation** (fix all ~1,000 extreme cells at once): a batch
  almost always hides one wrong cell; capped at 128 it was worse.
- **Sequential decimation with flip-on-contradiction:** unsound — the
  contradicting cell isn't necessarily the wrong one (practice dropped
  to 500,000).
- **Probing extreme beliefs:** ate the budget and made practice i008 fail.
- **Line-placement branching** (branch on a whole line with ≤ 32
  placements, most likely placement first; enumeration verified against
  brute force on 3,000 random lines): practice 500,000, fresh0 500,000,
  fresh2 400,000 — the placements are individually far less likely than
  the most-settled single cell, and each wrong placement costs a large
  subtree.
- **Branching on the least-settled cell** (belief nearest a half):
  practice 400,000, fresh0 500,000, fresh2 400,000.
- **BP tuning, single setting:** at damping 0.5, rounds 10 scores
  1000/700/900/800/900/800 and rounds 15 scores 900/800/1000/800/900/800
  across (practice, fresh0, fresh1, fresh2, fresh3, fresh4); rounds 5
  scores 700/700/800 on (practice, fresh0, fresh2) only. No single
  setting wins everywhere, which is why the driver runs the portfolio
  above instead of picking one.
- **BP refresh every 16 nodes:** burns the budget on BP instead of
  search (0/7 stubborn instances solved).
- **Damping 0.25:** 0/7 stubborn instances solved.
- **Exact per-line marginals as beliefs** (no loopy iteration): 0/12
  runs solved a stubborn instance — including practice i008, which
  loopy BP solves — so the iteration itself is essential, not just the
  marginals.
- **Randomised restarts** (branch among the top-5/top-20 most-settled
  cells with seeded randomness): all failed on the stubborn instances.
- **Sound singleton probing** (force a cell only when the opposite value
  provably contradicts): forces 0–8 cells per 200 probes — too weak for
  its cost.
- **Longer caps** (500,000 / 1,000,000 units on one instance): still
  unsolved, up to ~25 s for a single instance — rejected on wall time.
- **Conflict learning / CDCL** (trail with per-cell reasons, 1-UIP
  analysis, backjumping, learned clauses): learned clauses average
  500–1,258 literals because each propagated cell's reason is a whole
  60–70-cell line, so backjumps average only 1.3–3.0 levels; it cracks
  none of fresh2 i007, fresh5 i006 or fresh7 i008 in any BP setting,
  and the full 9-set mean drops to 933,333 (fresh3 900,000 and fresh4
  800,000, both regressions from 1,000,000). Rejected; v3 kept.
- **CDCL with exact minimal line reasons** (deletion-minimal reason
  for each forced cell and deletion-minimal infeasible core for the
  conflicting line, computed by DP feasibility tests, validated
  against brute-force enumeration on small lines — 837 reason and 240
  core checks, all passing): clauses shrink to 67–119 literals on
  average, reasons to ~5–6 cells, cores to ~8–10, backjumps lengthen
  to 2.4–6.6 levels, and the 9-set mean rises to 955,556 (from
  933,333) — but it still does not beat v3's 966,667, fresh3 i008
  regresses to 900,000, and none of fresh2 i007, fresh5 i006 or
  fresh7 i008 is solved even at a 2,000,000-unit cap. Rejected;
  v3 kept.

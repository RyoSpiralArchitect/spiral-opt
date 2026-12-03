# Spiral Opt v0.17: completed-terminal-session reuse

Decision date: 2026-11-05. Follows v0.16 raw-value sharing. No new optimizer ranking
or optimality claim. Primary code/generator/analysis frozen before the new panel.
This in-session seal is not external preregistration. Unit tests and the original
objective demo are development only.

## Main question
After raw-value sharing across the final three tickets, can we avoid restarting
a local solver for an EXACT already completed no-op computation, preserving its
entire logical trace and final state?

## Three arms
cold: unchanged v0.16, no cache.
values: unchanged v0.16, raw-value tail cache.
terminal: same raw cache plus exact completed-noop local-transcript reuse.

Eligibility: native local success; 0 < calls < ticket cap; no external verification;
archive x/f unchanged at binary64 bit level. Key: start x/f, objective revision,
polisher, bounds, cap, unit map, physical contract, requested gap, FD settings,
fixed native options and implementation version. Cache bound to one run/objective.
Interrupted/failed/improving sessions do not authorize session reuse, but their raw
values can still be shared. Every replayed query must already be in the raw cache.
Replay advances the unchanged request ledger and restores recorded local outputs
and diagnostic deltas, without invoking the solver or evaluating derivatives.
Replayed transcript entries are explicitly flagged, NOT called live solver work.
Legacy derivative/iteration fields are logical; actual work is reported separately.

## Unchanged policy
Box [-16,16], x0=0; medium11 + full22 directional proposals; short BFGS; relative FD;
4 tickets capped at 16 (B512) or 32 (B1024); first at a cycle boundary after B/8,
last three in reserve phase; native unused credit returns logically to exploration.
Clocks and budgets use requests. No reinvestment, new event rule, cross-ticket
secant memory, value imputation or post-return polish. Quality stays unverified.
Only finite immutable deterministic side-effect-free objectives; user flags are
assertions, not automatic validation. All previous public APIs remain unchanged.

## Panel / outcomes
12 new blocks x near/far x coarse/fine = 48 functions, seed 202611051701; same
function generator class, new parameters. 4 solver seeds (0..3); B512/B1024;
lbfgsb / contract_both / contract_secant. 1152 groups, 3456 full runs.
Primary: far_fine / B512 / contract_secant (12 functions x4 seeds).
Required invariants: serialized logical-result identity, query bits/phases, archive
history, proposals, session starts/stops, quality, and physical backend trace
identity between values and terminal. Benefit: fewer executed local-solver calls
versus values at unchanged physical objective calls. Also report replayed request
counts, eligibility, cold-to-values savings and all strata. No new optimum referee
is needed for unchanged paths; identical returned points do not certify optima.
Failures remain and prevent adoption, no task replacement. Descriptive bootstrap:
10000 base-block resamples preserving seeds/related cases. No universal claims.

## Secondary serial timing (only after parity)
Original demo + first fresh block's four conditions, seed0, B512, all three
polishers. Interleave values and terminal in deterministic random order, warm up
once, repeat 15 times serially, threads=1, trace=False. No sleeps/expensive oracle
simulation. Include overhead and unfavorable results; no general speedup claim.

## Validation / distribution
Test exact-key invalidation, budgets, signed zero, run lifetime, actual native
solver dispatch counts and transcript parity. Independently audit every query.
Archived fixtures and mechanical replays are validation, not new trial evidence.
Copy the single file to an empty folder; test the extracted package. Option stays
explicit; no automatic promotion over the previous default.

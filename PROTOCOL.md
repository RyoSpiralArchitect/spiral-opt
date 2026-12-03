# Spiral Opt v0.18: compact fixed-scope terminal replay

Decision date: 2026-11-05. Implementation-cost experiment, not a new optimizer or
optimum-certification claim. Source, generator, analysis and timing recipe are
hashed before generating fresh parameters. In-session, not external registration.

## Fixed intervention
Earlier APIs byte-preserved. New explicit API: one owned frozen scope per final
block; only incumbent coordinate/value binary64 bits and cap form the dynamic key.
A changed setting requires a NEW context. No exposed mutable scope, concurrent
calls or external solver callbacks. Deterministic side-effect-free objective.

Eligibility unchanged: native local success; 0 < calls < cap; no verification;
exactly unchanged incumbent x/f. Before replay all raw values must still exist
and match bits. Missing values => miss; corrupt values => error. Interrupted,
failed and improving work never authorizes session replay. Raw values remain usable.

Restore request/phase/local counters and current-state deltas. Feed EXACT raw
little-endian x/value transcript bytes to both old SHA-256 streams. No objective
or solver call on hit. Private nested reports are shared read-only during the
numerical loop and detached before the API returns; this cost IS timed. All old
requests, clocks, RNG, caps, stop reasons and quality fields unchanged. No reinvestment.

## Controls and new panel
values: unchanged raw-value sharing API from v0.17 source.
heavy: v0.17 terminal-session replay with full keys/deepcopy.
compact: fixed scope, small dynamic key, batched ledger updates.

12 blocks x near/far x coarse/fine = 48 related functions; generator202611051801;
solver seeds0..3; budgets512/1024; lbfgsb/contract_both/contract_secant; three modes:
1152 paired groups, 3456 runs. Primary cost slice: far_fine/512/contract_secant.
Require serialized logical-result identity INCLUDING full queries, proposals,
sessions and improvements; physical evaluation trace/accounting identity; equal
actual solver and replay counts for heavy/compact. No new optimizer-success
leaderboard. Failures stay visible and block adoption. No independent seed claims.

## Serial timing, after parity
Original objective + FIRST TWO new blocks' four variants: 9 tasks x3 polishers.
seed0, B512, trace=False. Complete API calls, including scope creation, misses,
record construction, hashing, output detachment and return assembly.
One warmup per case/mode. Three batches x21 interleaved repeats per case/mode,
fixed randomized order. perf_counter_ns and process_time_ns; GC enabled; threads1;
pin to one permitted CPU if supported and record it. No simultaneous audit/experiment
work. No artificial expensive backend/sleeps. Output median per case/mode, ratios
vs values/heavy, median of case ratios, ranges, faster-case counts and each batch.
Host-specific descriptive timings; do not select favorable cases or retune on them.

## Tests and adoption
Check signed zeros, fresh scopes, dynamic keys, raw-cache clear/corruption,
request caps, source partial/failed work, actual solver bypass, report alias safety,
full state/trace identity. Re-read all query provenance independently. Archived
fixtures and mechanical replays are audits, not new statistical trials. Test
extracted ZIP and monolith alone. Less solver work alone is insufficient: compact
must repay all management costs versus values, not just outperform heavy.

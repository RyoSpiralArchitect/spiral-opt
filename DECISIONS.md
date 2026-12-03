# v0.18 decision record

- Keep all prior numerical APIs/defaults unchanged.
- Retain compact replay as explicit optional replacement for heavy session replay.
- Do NOT promote completed-session reuse over raw-value sharing as a universal default.
- Full trace/backend parity passes in all 1152 measured groups; 235 unit tests pass.
- Full-call runtime: median case ratio compact/heavy 0.9652, compact/values 1.0178.
- L-BFGS-B subset shows a small negative runtime delta but not in every batch/case.
- No objective-call reduction beyond value reuse. No reinvestment. No certificate.
- Freeze remains unchanged after timing. Post-outcome profile is diagnostic only.
- Keep one-file runtime and separate comparison/audit machinery.

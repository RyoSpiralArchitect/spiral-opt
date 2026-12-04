# Correction fixed before evaluation

The selection SHA-256 is `d33ef86bae11b4331d68af2ff8acac7dd693e06265cbe84d5e57e35c48809ce0`.

If the previous geometry gate would wait, start now when the current best was first observed within the last 16 evaluation intervals (age ≤16) and at most half the adjacent observed pairs in coordinate order have identical values. If the previous gate would start now, wait when the smaller immediate spacing at the best valley is at most one fourth of the larger spacing and guarded parabolic interpolation predicts a reduction of at least 1/256 of the observed value range. Otherwise keep its choice. The source defines plateau handling and all equality cases.

Among 10,303 possible corrections on each side, 79 admission and 53 veto effect vectors were nondominated on the six development metrics. The exact search ranked their 4,187 combinations; the original space has 106,151,809 legal pairs. Development is restricted to the five previously published populations. The amended fresh design is in the [protocol](../PROTOCOL.md). [Selection](development/selection.json) · [Frontier](development/frontier.csv.gz)

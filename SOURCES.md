# Primary documentation checked 2026-11-05

- Python copy: https://docs.python.org/3.13/library/copy.html
  Deep copy recursively copies compound data; sharing requires read-only ownership.
- Python dataclasses: https://docs.python.org/3.13/library/dataclasses.html
  Frozen assignment protection is not a security boundary. Nested numerical
  settings here are immutable scalars/tuples or newly constructed frozen records.
- Python hashlib: https://docs.python.org/3.13/library/hashlib.html
  update(a); update(b) equals update(a+b). Replayed ORIGINAL bytes, not digest
  concatenation, are used for trajectory identity.
- Python time: https://docs.python.org/3.13/library/time.html
  perf_counter_ns elapsed and process_time_ns CPU time recorded separately.

All performance values are from this package's own measured results, not these
sources. No OpenAI/product/model facts are involved.

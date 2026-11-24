# Results

Phase 0 records a plumbing smoke test, not a mathematical-capability result.
The commit shown records the generated baseline dataset; mathematical
capability was not measured.

| Phase | Date | Git commit | Config | Scores / notes |
|---|---|---|---|---|
| 0 — Hygiene | 2026-11-24 | `74d8e58` | CPU; seed 7; 50 steps; batch 2; block 32; lr 0.0003; eval interval 50; 1 eval iteration; 16 embedding dims; 2 heads; 1 layer; dropout 0.1 | pytest: 5 passed; CPU smoke training completed within the test's 60-second timeout. Held-out math accuracy: not measured. |

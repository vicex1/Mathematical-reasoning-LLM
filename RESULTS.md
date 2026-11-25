# Results

| Experiment | Hypothesis | Baselines | Pre-registered criterion | Seeds | Result (mean, 95% CI) |
|---|---|---|---|---|---|
| Phase 0 — hygiene | Verify test/CI plumbing only | None | No mathematical-capability claim | 7 | CPU smoke run: 50 steps; held-out math accuracy not measured. |
| Phase 1 — pipeline correctness | Whole-example sampling, resumability and measurement code are testable | Unit tests and deterministic CPU rerun | All focused and full tests pass; no capability claim | 11 | 26 tests passed before the registered ablation; no model performance result. |

## Phase 1.3 format-ablation pre-registration

**Registered before looking at any ablation results.** The registration is
committed separately before the first ablation run: `3c8231ca4b8c3b1bf0e73a3893b38d29c7be32a3`.

- **Hypothesis:** Reversed-digit targets or explicit column-wise carry
  scratchpads may improve arithmetic accuracy over the plain target format.
  No format is assumed to win.
- **Metric:** exact-match answer accuracy and well-formed answer rate for the
  full in-distribution (ID) and 4-digit out-of-distribution (OOD) sets;
  memorisation gap is training-probe accuracy minus ID accuracy. Accuracy and
  well-formed proportions use 95% Wilson intervals per seed and operation.
  Memorisation-gap intervals use a two-proportion normal interval. Across-seed
  summaries report mean and sample standard deviation; repeated evaluations
  over the same examples are not pooled as independent samples.
- **Baselines:** A canonical-question lookup table built only from that seed's
  training split, and a character 5-gram trained on the same split and format.
- **Fixed protocol:** 10,000 generated training records (2,500 per operation);
  2,000 ID and 2,000 OOD test records (500 per operation each); generator
  seeds 1337/1338/1339 for train/ID/OOD; training seeds 11, 23 and 37;
  identical split logic, character vocabulary, model (32 embedding dimensions,
  4 heads, 1 layer, dropout 0.1), block size 256, batch size 16, and 300
  optimizer steps for all formats. Probe 100 training examples per operation
  per seed. The test sets are not used in training, validation, checkpoint
  selection, or hyperparameter decisions.
- **Positive-evidence criterion:** A format counts as a positive result only
  if its mean ID accuracy is at least 50%, mean OOD accuracy at least 25%,
  mean memorisation gap no more than 20 percentage points, and in at least
  two of three seeds its 95% Wilson lower bound exceeds the strongest
  non-neural baseline's upper bound on both ID and OOD. A non-plain format is
  called better than plain only if its paired-seed mean is at least 5
  percentage points higher on both ID and OOD and the paired 95% t-interval
  excludes zero for both. Otherwise report the result as null or inconclusive.
- **Results:** Not run at registration time.

## Dataset and implementation notes

- `SECURITY.md` was not present locally at the time of this work.
- The repository branch and its configured origin were identical before work
  began (`0` commits ahead and `0` behind).
- Phase 1 infrastructure alone is not evidence of arithmetic learning. No
  reasoning or generalisation capability is claimed without the registered
  measurements.

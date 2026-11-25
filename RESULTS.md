# Results

| Experiment | Hypothesis | Baselines | Pre-registered criterion | Seeds | Result (mean, 95% CI) |
|---|---|---|---|---|---|
| Phase 0 — hygiene | Verify test/CI plumbing only | None | No mathematical-capability claim | 7 | CPU smoke run: 50 steps; held-out math accuracy not measured. |
| Phase 1 — pipeline correctness | Whole-example sampling, resumability and measurement code are testable | Unit tests and deterministic CPU rerun | All focused and full tests pass; no capability claim | 11 | 27 tests passed; no model performance claim follows from the smoke tests. |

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

## Phase 1.2/1.3 final report

The complete run used the registered 3 formats × 3 seeds, 300 training steps,
the same 10,000-record training corpus, identical model dimensions, and full
held-out sets of 2,000 records each. Each split has 500 examples per operation.
The evaluation data were used only for this final reporting run; they were not
used for training, validation, checkpoint selection, or tuning. Per-operation
results and Wilson intervals for every seed are in
[`experiment_results.json`](./runs/ablation/experiment_results.json).

The runner used CPU with one thread for the registered run. This repository's
pre-registration did not explicitly state a hardware backend; all nine runs
nevertheless used the same backend. A preliminary execution was stopped for
runtime before saving results; the complete run retained the registered
thresholds and settings. The 95% Wilson intervals below are per seed and are
not pooled across repeated use of the same evaluation records.

| Format | Seed | ID exact match (95% CI) | ID well-formed (95% CI) | OOD exact match (95% CI) | OOD well-formed (95% CI) | Train probe exact match (95% CI) | Memorisation gap, pp (95% CI) |
|---|---:|---|---|---|---|---|---|
| Plain | 11 | 10/2000 (0.50%; 0.27–0.92) | 1785/2000 (89.25%; 87.82–90.53) | 0/2000 (0%; 0–0.19) | 1944/2000 (97.20%; 96.38–97.84) | 2/400 (0.50%; 0.14–1.80) | 0.00 (−0.55–1.32) |
| Plain | 23 | 6/2000 (0.30%; 0.14–0.65) | 1891/2000 (94.55%; 93.47–95.46) | 0/2000 (0%; 0–0.19) | 2000/2000 (100%; 99.81–100) | 0/400 (0%; 0–0.95) | −0.30 (−0.65–0.66) |
| Plain | 37 | 4/2000 (0.20%; 0.08–0.51) | 1845/2000 (92.25%; 91.00–93.34) | 0/2000 (0%; 0–0.19) | 1545/2000 (77.25%; 75.36–79.03) | 0/400 (0%; 0–0.95) | −0.20 (−0.51–0.76) |
| Reversed | 11 | 0/2000 (0%; 0–0.19) | 0/2000 (0%; 0–0.19) | 0/2000 (0%; 0–0.19) | 0/2000 (0%; 0–0.19) | 0/400 (0%; 0–0.95) | 0.00 (−0.19–0.95) |
| Reversed | 23 | 0/2000 (0%; 0–0.19) | 0/2000 (0%; 0–0.19) | 0/2000 (0%; 0–0.19) | 0/2000 (0%; 0–0.19) | 0/400 (0%; 0–0.95) | 0.00 (−0.19–0.95) |
| Reversed | 37 | 0/2000 (0%; 0–0.19) | 0/2000 (0%; 0–0.19) | 0/2000 (0%; 0–0.19) | 0/2000 (0%; 0–0.19) | 0/400 (0%; 0–0.95) | 0.00 (−0.19–0.95) |
| Scratchpad | 11 | 0/2000 (0%; 0–0.19) | 0/2000 (0%; 0–0.19) | 0/2000 (0%; 0–0.19) | 0/2000 (0%; 0–0.19) | 0/400 (0%; 0–0.95) | 0.00 (−0.19–0.95) |
| Scratchpad | 23 | 0/2000 (0%; 0–0.19) | 0/2000 (0%; 0–0.19) | 0/2000 (0%; 0–0.19) | 0/2000 (0%; 0–0.19) | 0/400 (0%; 0–0.95) | 0.00 (−0.19–0.95) |
| Scratchpad | 37 | 0/2000 (0%; 0–0.19) | 0/2000 (0%; 0–0.19) | 0/2000 (0%; 0–0.19) | 0/2000 (0%; 0–0.19) | 0/400 (0%; 0–0.95) | 0.00 (−0.19–0.95) |

| Format | ID accuracy mean ± seed SD | OOD accuracy mean ± seed SD | ID well-formed mean ± seed SD | OOD well-formed mean ± seed SD | Train probe mean ± seed SD | Gap mean ± seed SD |
|---|---:|---:|---:|---:|---:|---:|
| Plain | 0.33% ± 0.15% | 0% ± 0% | 92.02% ± 2.66% | 91.48% ± 12.41% | 0.17% ± 0.29% | −0.17 ± 0.15 pp |
| Reversed | 0% ± 0% | 0% ± 0% | 0% ± 0% | 0% ± 0% | 0% ± 0% | 0 ± 0 pp |
| Scratchpad | 0% ± 0% | 0% ± 0% | 0% ± 0% | 0% ± 0% | 0% ± 0% | 0 ± 0 pp |

| Format | Baseline | ID exact match (95% CI) | ID well-formed (95% CI) | OOD exact match (95% CI) | OOD well-formed (95% CI) |
|---|---|---|---|---|---|
| Plain | Lookup table | 0/2000 (0%; 0–0.19) | 0/2000 (0%; 0–0.19) | 0/2000 (0%; 0–0.19) | 0/2000 (0%; 0–0.19) |
| Plain | Character 5-gram | 0/2000 (0%; 0–0.19) | 0/2000 (0%; 0–0.19) | 0/2000 (0%; 0–0.19) | 0/2000 (0%; 0–0.19) |
| Reversed | Lookup table | 0/2000 (0%; 0–0.19) | 0/2000 (0%; 0–0.19) | 0/2000 (0%; 0–0.19) | 0/2000 (0%; 0–0.19) |
| Reversed | Character 5-gram | 54/2000 (2.70%; 2.08–3.51) | 2000/2000 (100%; 99.81–100) | 48/2000 (2.40%; 1.81–3.17) | 2000/2000 (100%; 99.81–100) |
| Scratchpad | Lookup table | 0/2000 (0%; 0–0.19) | 0/2000 (0%; 0–0.19) | 0/2000 (0%; 0–0.19) | 0/2000 (0%; 0–0.19) |
| Scratchpad | Character 5-gram | 0/2000 (0%; 0–0.19) | 0/2000 (0%; 0–0.19) | 0/2000 (0%; 0–0.19) | 0/2000 (0%; 0–0.19) |

**Outcome:** None of the formats met the pre-registered positive-evidence
criterion. No format demonstrated the specified accuracy thresholds; reversed
and scratchpad runs did not produce parseable answers in these budgets.
Plain-format exact matches were confined to subtraction (20/1,500 ID examples
across the three seeds); all OOD exact-match counts were zero. There is no
evidence here of useful arithmetic generalisation or a format-ablation winner.

**CI correction:** The registration specified a two-proportion normal interval
for the memorisation gap. That Wald interval degenerates to `[0, 0]` when both
observed rates are zero. After the run, the gap intervals were recomputed with
the Newcombe-Wilson method so zero-success cases retain uncertainty. This
changes interval estimation only; the registered thresholds, metrics, and
observed accuracies were not changed. The raw per-operation Wilson intervals
remain in the JSON report.

The JSON report includes SHA-256 hashes of the three data files, run
configuration, per-operation results, and every per-seed Wilson interval.
The standard evaluator CLI was also run on the plain/seed-11 checkpoint; its
[`eval_results.json`](./runs/ablation/eval_results.json) contains overall and
per-operation Wilson intervals for ID and OOD.

## Dataset and implementation notes

- `SECURITY.md` was not present locally at the time of this work.
- The repository branch and its configured origin were identical before work
  began (`0` commits ahead and `0` behind).
- The implementation and runner/reporting changes are recorded in commits
  `6e57c2da960fd83d21de66eba25da2df7ced5909` and
  `5647fc52d02c717e63a58d12b572b7fcd0c2d037`, respectively. The final report
  and evaluation JSON are committed in `21ef2a9` (full hash
  `21ef2a9b5b3e8b469c96e3d59f293386280e91cb`).
- Phase 1 infrastructure alone is not evidence of arithmetic learning. No
  reasoning or generalisation capability is claimed without the registered
  measurements.

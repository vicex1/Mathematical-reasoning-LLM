# Results

| Experiment | Hypothesis | Baselines | Pre-registered criterion | Seeds | Result (mean, 95% CI) |
|---|---|---|---|---|---|
| Phase 0 — hygiene | Verify test/CI plumbing only | None | No mathematical-capability claim | 7 | CPU smoke run: 50 steps; held-out math accuracy not measured. |
| Phase 1 — pipeline correctness | Whole-example sampling, resumability and measurement code are testable | Unit tests and deterministic CPU rerun | All focused and full tests pass; no capability claim | 11 | 27 tests passed; no model performance claim follows from the smoke tests. |
| Phase 1.3b — positional encoding | Rotary positions improve four-digit OOD accuracy | Learned absolute positions, lookup table, character 5-gram | Paired OOD improvement ≥5 pp, paired 95% t-interval excludes zero, and ID loss ≤5 pp | 11, 23, 37 | Null/inconclusive: OOD +0.52 pp (95% paired t CI −1.71 to +2.74); ID −14.75 pp. |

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

## Phase 1.3b positional-encoding secondary-ablation pre-registration

**Registered before running this comparison.** This is an exploratory
secondary ablation, not a confirmatory claim: it follows the format and scale
sweeps, but uses newly generated held-out sets so their answers have not been
used to select this comparison's result.

- **Hypothesis:** Rotary positional embeddings may improve four-digit OOD
  arithmetic accuracy over learned absolute positional embeddings. No winner
  is assumed.
- **Primary metric:** Per-seed OOD exact-match accuracy, with 95% Wilson
  intervals per operation. The paired comparison uses the three
  seed-matched differences (rotary minus learned absolute) and a 95% paired
  t-interval. ID exact match, well-formed rate, and the memorisation probe are
  secondary metrics. Results across seeds are summarized by mean and sample
  standard deviation; repeated evaluations are not pooled as independent.
- **Baselines:** Learned absolute positions trained with the same protocol,
  plus the per-seed training-split lookup table and character 5-gram.
- **Fixed protocol:** Plain target format; 10,000 training records (2,500 per
  operation); 2,000 ID and 2,000 four-digit OOD examples (500 per operation
  each); generation seeds 1337/1340/1341 for train/ID/OOD; training seeds 11,
  23, and 37. Both positional encodings use the same split logic and training
  examples, 128 embedding dimensions, 4 heads, 1 layer, dropout 0.1, block
  size 256, batch size 16, and 30,000 optimizer steps. The learning rate is
  3e-4 with 100 warmup steps; validation runs every 100 steps for 5 batches.
  Training uses MPS and evaluation uses CPU. Test data are reporting-only and
  are not used for training, validation, checkpoint selection, or tuning.
- **Decision rule:** Call rotary better only if its mean paired OOD
  improvement is at least 5 percentage points, the paired 95% t-interval
  excludes zero, and mean ID accuracy is no more than 5 percentage points
  below learned absolute. Otherwise report the result as null or inconclusive.
  Regardless of the outcome, this ablation alone is not evidence of
  mathematical reasoning or reliable arithmetic generalisation.
- **Results:** Not run at registration time.

### Positional-encoding results

The six runs completed with no changes to the registered protocol. Each
encoding used the same 10,000 training records and new held-out sets of 2,000
ID and 2,000 four-digit OOD examples, generated with seeds 1340 and 1341.
Training/validation/test leakage checks passed. The full report includes
per-operation Wilson intervals, baselines, loss curves, raw outputs, data
hashes, and SHA-256 fingerprints of the experiment code in
[`experiment_results.json`](./runs/ablation/position_encoding/experiment_results.json).

| Encoding | Seed | ID exact match (95% Wilson CI) | ID well-formed | OOD exact match (95% Wilson CI) | OOD well-formed | Train probe exact |
|---|---:|---|---:|---|---:|---:|
| Learned absolute | 11 | 993/2000 (49.65%; 47.46–51.84) | 2000/2000 | 0/2000 (0%; 0–0.19) | 1682/2000 | 240/400 |
| Learned absolute | 23 | 917/2000 (45.85%; 43.68–48.04) | 2000/2000 | 2/2000 (0.10%; 0.03–0.36) | 1427/2000 | 226/400 |
| Learned absolute | 37 | 786/2000 (39.30%; 37.18–41.46) | 2000/2000 | 0/2000 (0%; 0–0.19) | 1762/2000 | 199/400 |
| Rotary | 11 | 699/2000 (34.95%; 32.89–37.07) | 2000/2000 | 0/2000 (0%; 0–0.19) | 1635/2000 | 145/400 |
| Rotary | 23 | 399/2000 (19.95%; 18.26–21.76) | 2000/2000 | 33/2000 (1.65%; 1.18–2.31) | 1501/2000 | 106/400 |
| Rotary | 37 | 713/2000 (35.65%; 33.58–37.77) | 2000/2000 | 0/2000 (0%; 0–0.19) | 1685/2000 | 160/400 |

Across seeds, learned absolute positions reached 44.93% ± 5.24% ID exact
match and 0.03% ± 0.06% OOD exact match. Rotary reached 30.18% ± 8.87% ID
and 0.55% ± 0.95% OOD. The paired OOD difference was +0.52 percentage points
(95% t CI −1.71 to +2.74); paired ID difference was −14.75 points (95% t CI
−42.39 to +12.89). Lookup and character 5-gram baselines had 0/2,000 OOD
exact matches for every seed. All OOD per-operation metrics and baseline
intervals are recorded in the JSON report.

The registered improvement rule was not met: the OOD difference was below
5 points, its interval included zero, and rotary's mean ID score was more
than 5 points lower. One rotary seed produced 33 OOD correct answers while
the other two produced none; this is not reliable generalisation. The
positional-encoding ablation is complete, but there is no positional-encoding
winner or mathematical-reasoning claim. Rotary also removes the learned
128-by-256 absolute-position table (32,768 parameters), so parameter count
differs between the variants; this comparison does not isolate positional
encoding from that capacity difference.

## Original Phase 1.2/1.3 run (preserved as a null/failed run)

This is the original run as measured; its metrics are retained unchanged. It
is a failed run for conclusions. **Root cause:** the trainer evaluated only
steps 0, 100, and 200 of 300 and never considered the final trained state,
so checkpoint selection used a stale model. The correction and re-run follow
below. Do not infer a format ranking from this original table.

The run used the registered 3 formats × 3 seeds, 300 training steps,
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

## Diagnosis and corrected re-run

**Root cause:** the 300-step trainer evaluated at steps 0, 100, and 200, but
did not evaluate or consider the model after the 300th optimizer step.
`run_experiments.py` loaded the best checkpoint from those earlier
evaluations. A diagnostic reproduction confirmed that all nine pre-fix
checkpoints selected step 200 even though step-300 validation loss was lower.
For example, plain seed 11 went from 2.192 at step 200 to 1.457 at step 300.
This checkpoint-selection bug explains the especially poor original
formatting rates; gold parsing, mask coverage, tokenizer round-trips, and
context lengths all passed.

**Fix:** the trainer now evaluates the final state and includes it in best
checkpoint selection. The corrected re-run selected step 300 for all nine
configurations. Its complete curves, per-seed answer-digit teacher-forced
accuracy, five greedy ID outputs per format, token lengths, and Wilson
intervals are recorded in
[`rerun_finalstep/experiment_results.json`](./runs/ablation/rerun_finalstep/experiment_results.json).
The separate pre-fix reproduction is retained at
[`diagnostic_rerun/experiment_results.json`](./runs/ablation/diagnostic_rerun/experiment_results.json)
and is diagnostic only, not a valid format comparison.

| Format | Seed | Train loss 0 → 300 | Validation loss 0 → 300 | Teacher-forced answer-digit accuracy (train / ID) |
|---|---:|---:|---:|---:|
| Plain | 11 | 3.929 → 1.476 | 3.933 → 1.457 | 9.50% / 10.00% |
| Plain | 23 | 3.934 → 1.538 | 3.935 → 1.505 | 8.58% / 9.48% |
| Plain | 37 | 3.896 → 1.376 | 3.901 → 1.387 | 7.12% / 7.42% |
| Reversed | 11 | 3.929 → 1.431 | 3.930 → 1.409 | 2.63% / 2.79% |
| Reversed | 23 | 3.925 → 1.511 | 3.926 → 1.480 | 2.91% / 3.14% |
| Reversed | 37 | 3.905 → 1.382 | 3.907 → 1.396 | 3.23% / 3.45% |
| Scratchpad | 11 | 3.930 → 1.704 | 3.927 → 1.689 | 9.29% / 8.82% |
| Scratchpad | 23 | 3.909 → 1.765 | 3.909 → 1.745 | 11.03% / 11.17% |
| Scratchpad | 37 | 3.925 → 1.639 | 3.928 → 1.640 | 6.87% / 7.26% |

The full loss curves have points at 0, 100, 200, and 300 in the JSON report.
An initial ad-hoc overfit digit-accuracy calculation had an indexing error
and is discarded; the corrected, tested metric above includes all answer
digits. Corrected ID answer-digit accuracy ranges 7.42–10.00% for plain,
2.79–3.45% for reversed, and 7.26–11.17% for scratchpad. Digit frequencies
are not uniform, so these are descriptive teacher-forced token accuracies,
not a formal chance-level test; they show weak digit prediction even before
free-running output formatting.

| Format | ID exact match (mean ± seed SD) | ID well-formed (mean ± seed SD) | OOD exact match (mean ± seed SD) | OOD well-formed (mean ± seed SD) | Train-probe exact match | Memorisation gap (mean ± seed SD, pp) |
|---|---:|---:|---:|---:|---:|---:|
| Plain | 0.417% ± 0.115% | 89.85% ± 9.96% | 0% ± 0% | 84.18% ± 13.75% | 0.167% ± 0.289% | −0.250 ± 0.361 |
| Reversed | 0.117% ± 0.104% | 19.70% ± 18.78% | 0% ± 0% | 17.22% ± 14.44% | 0% ± 0% | −0.117 ± 0.104 |
| Scratchpad | 0.017% ± 0.029% | 42.65% ± 47.34% | 0.017% ± 0.029% | 57.53% ± 49.45% | 0% ± 0% | −0.017 ± 0.029 |

Corrected per-seed and per-operation Wilson CIs are in the report. Exact-match
accuracy remains near zero, no format met the registered success criterion,
and no format ordering or generalisation claim is made. The pre-registered
thresholds and protocol were not changed.

| Format | Seed | ID exact match (95% Wilson CI) | ID well-formed (95% Wilson CI) | OOD exact match (95% Wilson CI) | OOD well-formed (95% Wilson CI) | Train probe exact |
|---|---:|---|---|---|---|---:|
| Plain | 11 | 7/2000 (0.35%; 0.17–0.72) | 1954/2000 (97.70%; 96.95–98.27) | 0/2000 (0%; 0–0.19) | 1502/2000 (75.10%; 73.16–76.95) | 0/400 |
| Plain | 23 | 7/2000 (0.35%; 0.17–0.72) | 1864/2000 (93.20%; 92.01–94.22) | 0/2000 (0%; 0–0.19) | 2000/2000 (100%; 99.81–100) | 2/400 |
| Plain | 37 | 11/2000 (0.55%; 0.31–0.98) | 1573/2000 (78.65%; 76.80–80.39) | 0/2000 (0%; 0–0.19) | 1549/2000 (77.45%; 75.57–79.23) | 0/400 |
| Reversed | 11 | 4/2000 (0.20%; 0.08–0.51) | 748/2000 (37.40%; 35.31–39.54) | 0/2000 (0%; 0–0.19) | 500/2000 (25.00%; 23.15–26.94) | 0/400 |
| Reversed | 23 | 3/2000 (0.15%; 0.05–0.44) | 434/2000 (21.70%; 19.95–23.56) | 0/2000 (0%; 0–0.19) | 522/2000 (26.10%; 24.22–28.07) | 0/400 |
| Reversed | 37 | 0/2000 (0%; 0–0.19) | 0/2000 (0%; 0–0.19) | 0/2000 (0%; 0–0.19) | 11/2000 (0.55%; 0.31–0.98) | 0/400 |
| Scratchpad | 11 | 0/2000 (0%; 0–0.19) | 2/2000 (0.10%; 0.03–0.36) | 0/2000 (0%; 0–0.19) | 45/2000 (2.25%; 1.69–3.00) | 0/400 |
| Scratchpad | 23 | 1/2000 (0.05%; 0.01–0.28) | 1873/2000 (93.65%; 92.50–94.64) | 1/2000 (0.05%; 0.01–0.28) | 1951/2000 (97.55%; 96.78–98.14) | 0/400 |
| Scratchpad | 37 | 0/2000 (0%; 0–0.19) | 684/2000 (34.20%; 32.15–36.31) | 0/2000 (0%; 0–0.19) | 1456/2000 (72.80%; 70.81–74.71) | 0/400 |

The lookup baseline scored 0/2,000 on ID and OOD for every seed and run. The
character 5-gram scored 0/2,000 on both sets for plain and scratchpad; for
reversed it scored 54/2,000 ID (2.70%, 95% Wilson CI 2.08–3.51%) and 48/2,000
OOD (2.40%, CI 1.81–3.17%). The reversed 5-gram outputs were well-formed on
all 2,000 examples in each split; lookup and other-format 5-gram outputs had
zero well-formed answers. The table below records each run's memorisation gap;
baseline and probe counts for each are in their linked JSON reports.

| Format | Seed | Original gap (pp) | Pre-fix diagnostic gap (pp) | Corrected gap (pp, 95% CI) | 5-gram ID / OOD |
|---|---:|---:|---:|---:|---|
| Plain | 11 | 0.00 | 0.10 | −0.35 (−0.72–0.62) | 0 / 0 |
| Plain | 23 | −0.30 | −0.20 | 0.15 (−0.37–1.47) | 0 / 0 |
| Plain | 37 | −0.20 | 0.00 | −0.55 (−0.98–0.43) | 0 / 0 |
| Reversed | 11 | 0.00 | 0.00 | −0.20 (−0.51–0.76) | 54 / 48 |
| Reversed | 23 | 0.00 | 0.00 | −0.15 (−0.44–0.81) | 54 / 48 |
| Reversed | 37 | 0.00 | 0.00 | 0.00 (−0.19–0.95) | 54 / 48 |
| Scratchpad | 11 | 0.00 | 0.00 | 0.00 (−0.19–0.95) | 0 / 0 |
| Scratchpad | 23 | 0.00 | 0.00 | −0.05 (−0.28–0.90) | 0 / 0 |
| Scratchpad | 37 | 0.00 | 0.00 | 0.00 (−0.19–0.95) | 0 / 0 |

### Input, mask, parse, and output checks

For each format, all 10,000 rendered gold training examples parsed to their
expected answers and round-tripped through the character tokenizer. No
training example exceeded `block_size=256`. The vocabulary has no dedicated
padding token: batches right-pad with token ID 0, and the target loss mask is
false for every padding position. In the example below, next-token targets
are shifted by one character, so the first `U` is context only; prompt and
assistant-prefix targets are excluded, and the response is included.

The canonical-form leakage check passed against both `eval_id.jsonl` and
`eval_ood.jsonl`. Each split contains 2,000 records (500 per operation), with
no canonical duplicates within a split and no canonical question shared with
the 10,000 training records.

`<EOS>` in the examples is a readable label for the end-of-sequence character
(`\x04`).

| Format | Longest example | Decoded example | Excluded from loss | Included in loss |
|---|---:|---|---|---|
| Plain | 84 | `User: What is 632 + 947?\nAssistant: Add the two numbers. Answer: 1579<EOS>` | `ser: What is 632 + 947?\nAssistant:` | ` Add the two numbers. Answer: 1579<EOS>` |
| Reversed | 95 | `User: What is 632 + 947?\nAssistant: Add the two numbers. Answer (reversed): 9751<EOS>` | `ser: What is 632 + 947?\nAssistant:` | ` Add the two numbers. Answer (reversed): 9751<EOS>` |
| Scratchpad | 180 | `User: What is 632 + 947?\nAssistant: Column work: ones 2+7+0=9, write 9, carry 0; tens 3+4+0=7, write 7, carry 0; hundreds 6+9+0=15, write 5, carry 1; final carry 1. Answer: 1579<EOS>` | `ser: What is 632 + 947?\nAssistant:` | ` Column work: ones 2+7+0=9, write 9, carry 0; tens 3+4+0=7, write 7, carry 0; hundreds 6+9+0=15, write 5, carry 1; final carry 1. Answer: 1579<EOS>` |

The original-run diagnostic samples had 35-token prompts. Plain outputs were
45 tokens (80 total); reversed outputs were 56–57 (91–92 total); scratchpad
outputs hit the 180-token generation limit (215 total). None exceeded the
256-token context, and the sampled scratchpad outputs reached—but did not
exceed—the generation cap. The original report did not retain their raw
strings. In the corrected re-run, all 15 persisted samples were below both
limits: plain totals were 65–67 tokens, reversed totals 77, and scratchpad
totals 177 (142 generated tokens of the 180-token cap). Full prompts,
outputs, lengths, and exceed/cap flags are in its JSON report.

The 64-example sanity test reached training loss ≤0.01 for each format and
produced parseable outputs on all 64: exact answers were 64/64 plain, 60/64
reversed, and 56/64 scratchpad. The low-loss optimization gate passed, but
generation was not exact on every reversed/scratchpad example; treat this as
a partial sanity signal, not proof that every generation path is correct.

## Diagnostic plain-format scale sweep

The scale sweep is complete: 128/256 embedding dimensions × 3k/10k/30k
optimizer steps × seeds 11, 23, and 37 (18 runs total). Every run used 10,000
training examples (2,500 per operation), the same 2,000-example ID set and
2,000-example four-digit OOD set (500 per operation), and the same 4-head,
1-layer model with dropout 0.1. Training ran on Apple MPS and evaluation on
CPU. The training, ID, and OOD sets were generated with distinct seeds
1337/1338/1339. SHA-256 hashes in the JSON artifacts confirm identical data
across configurations. The repeated evaluations use the same fixed examples;
confidence intervals below are therefore not pooled across seeds or model
configurations.

Each cell gives the mean accuracy across the three model seeds ± the sample
standard deviation in percentage points, followed by the envelope of their
individual 95% Wilson intervals. The envelope is descriptive, not a pooled
confidence interval. The memorisation gap is training-probe exact match minus
ID exact match; its bracketed range is the envelope of per-seed Newcombe-Wilson
intervals. Each training probe contains 400 examples (100 per operation).

| Embedding | Steps | ID exact match % | OOD exact match % | Train probe % | Memorisation gap, pp |
|---:|---:|---:|---:|---:|---:|
| 128 | 3,000 | 5.83 ± 0.62 [4.26, 7.50] | 0.00 ± 0.00 [0.00, 0.19] | 5.42 ± 1.13 | −0.42 ± 1.73 [−4.06, 4.34] |
| 128 | 10,000 | 27.32 ± 2.98 [22.08, 31.43] | 0.07 ± 0.12 [0.00, 0.51] | 28.00 ± 2.75 | 0.68 ± 1.15 [−5.29, 6.43] |
| 128 | 30,000 | 43.48 ± 4.47 [36.69, 49.89] | 0.00 ± 0.00 [0.00, 0.19] | 54.17 ± 5.67 | 10.68 ± 1.68 [3.64, 17.55] |
| 256 | 3,000 | 5.53 ± 0.26 [4.36, 6.86] | 0.00 ± 0.00 [0.00, 0.19] | 4.42 ± 1.13 | −1.12 ± 0.96 [−3.71, 2.74] |
| 256 | 10,000 | 24.78 ± 10.47 [11.31, 33.26] | 0.02 ± 0.03 [0.00, 0.28] | 25.75 ± 10.18 | 0.97 ± 0.58 [−4.52, 6.41] |
| 256 | 30,000 | 44.90 ± 4.38 [37.87, 50.64] | 0.13 ± 0.23 [0.00, 0.79] | 57.58 ± 5.34 | 12.68 ± 1.05 [6.15, 18.67] |

| Embedding | Steps | ID well-formed % | OOD well-formed % |
|---:|---:|---:|---:|
| 128 | 3,000 | 100.00 ± 0.00 [99.81, 100.00] | 85.55 ± 4.06 [79.43, 90.53] |
| 128 | 10,000 | 100.00 ± 0.00 [99.81, 100.00] | 73.23 ± 10.64 [59.15, 83.38] |
| 128 | 30,000 | 100.00 ± 0.00 [99.81, 100.00] | 73.00 ± 17.55 [51.76, 89.82] |
| 256 | 3,000 | 99.88 ± 0.16 [99.35, 100.00] | 71.35 ± 6.72 [61.47, 77.43] |
| 256 | 10,000 | 100.00 ± 0.00 [99.81, 100.00] | 68.28 ± 15.69 [54.57, 87.59] |
| 256 | 30,000 | 100.00 ± 0.00 [99.81, 100.00] | 89.08 ± 8.14 [78.24, 96.64] |

The lookup-table and character 5-gram baselines each scored 0/2,000 exact
matches on both ID and OOD for every configuration. Although ID accuracy
increased with longer training in this grid, four-digit OOD exact match
remained 0–0.13% and training-probe accuracy exceeded ID accuracy at 30k steps.
These results show poor generalisation to the OOD split; they do not establish
reliable arithmetic performance or reasoning. This was a diagnostic
plain-format scale sweep, not a registered comparison of model sizes or a
format-ablation result. Full per-seed metrics, operation-level CIs, curves,
baselines, and hashes are in the six
[`scale_sweep`](./runs/ablation/scale_sweep/) JSON reports.

## Exploratory local 10k-step run

After the registered experiments, one local plain-format run was resumed from
an interrupted checkpoint and continued to 10,000 optimizer steps. It used
seed 1337, a 128-dimensional, 4-layer model, batch size 32, block size 128,
and Apple MPS. This run was not pre-registered, used one seed, and did not
include baselines; it is descriptive only.

| Split | Exact match | 95% Wilson CI | Well-formed |
|---|---:|---:|---:|
| ID | 1,192/2,000 (59.60%) | 57.43–61.73% | 2,000/2,000 (100%) |
| OOD, four-digit | 0/2,000 (0%) | 0–0.19% | 1,510/2,000 (75.50%) |

ID exact match by operation was 56.0% for addition, 36.8% for subtraction,
48.4% for multiplication, and 97.2% for the generated one-step equations.
OOD exact match was zero for every operation. This single run does not
demonstrate reliable arithmetic generalisation and does not change the
registered scale-sweep conclusions.

## Validation

- `ruff check .`: passed.
- `python3 -m pytest -q`: 44 passed; two upstream `discord.py` deprecation
  warnings.
- A CPU training test now compares two fresh runs with the same seed and
  configuration: their loss curves, validation metrics, and model weights
  match exactly. It also checks that a resumed run matches an uninterrupted
  run.
- Scaled-dot-product attention matches the prior manual implementation within
  the tested tolerance. Re-evaluating the local checkpoint produced identical
  ID/OOD exact-match results.
- Learned-absolute and rotary position encodings both pass CPU forward and
  checkpoint round-trip tests; the registered three-seed MPS/CPU ablation is
  complete.
- The standalone `pytest -q` entry point failed collection because it did not
  put the repository root on `sys.path` (seven root-module import errors).
  Running pytest as a Python module resolved the invocation issue; no test
  failures remain.
- `git diff --check`: passed.

## Dataset and implementation notes

- `SECURITY.md` was not present locally at the time of this work.
- Before creating the scale-sweep report commit, the repository branch matched
  its configured origin (`0` commits ahead and `0` behind); no upstream
  divergence required a rebase or merge. The six sweep reports and progress
  refresh are recorded in commit
  `deb089718b632a2738e3a4277fb0974205dc0113`.
- The diagnosis and corrected-run report were committed as
  `ae33c55d1feadf5e78973657a8cf0f15b05d94b3`.
- Expanded corrected-run confidence intervals and diagnosis details were
  committed as `090f47d8327c33417f26cbcfcad61408443ade3a`.
- The implementation and runner/reporting changes are recorded in commits
  `6e57c2da960fd83d21de66eba25da2df7ced5909` and
  `5647fc52d02c717e63a58d12b572b7fcd0c2d037`, respectively. The final report
  and evaluation JSON are committed in `21ef2a9` (full hash
  `21ef2a92496e8e04a507836df7b3dd2af3776809`).
- Diagnostic instrumentation, final-step checkpoint selection, and long-run
  checkpoint options are in commits `9c1d7fb3c342985026cbd97f888ec61c3b7ef03b`,
  `a2478fa2eab4874b4e7dd9d1557ac9eb7c885b9a`, and
  `6d07c4dfdacb2eb25d8464124e12c410d6f59a38`.
- Phase 1 infrastructure alone is not evidence of arithmetic learning. No
  reasoning or generalisation capability is claimed without the registered
  measurements.

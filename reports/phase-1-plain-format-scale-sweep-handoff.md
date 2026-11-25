# Phase 1 Plain-Format Scale Sweep: Results and Handoff

- **Prepared:** 2026-11-25
- **Scope:** the completed 18-run plain-format scale sweep, with the corrected
  format-ablation results included only as context.
- **Audience:** project owner and a future planning agent (Claude).
- **Status:** analysis/report only; no new training or architecture work was
  started for this handoff.

## Executive summary

The completed sweep varied embedding width (128 or 256) and training budget
(3,000, 10,000, or 30,000 optimizer steps), with three initialization/data
seeds (11, 23, 37) per configuration. All runs used the same 10,000-example
synthetic training corpus and the same fixed ID/OOD sets. Training ran on Apple
MPS; autoregressive evaluation ran on CPU.

The main findings are:

1. **More steps improved exact-match accuracy on the fixed ID set in this
   grid.** At 30k steps, mean ID exact match was 43.48% (128 dimensions) and
   44.90% (256 dimensions). At 3k it was about 5.5% for both widths.
2. **This did not transfer to the four-digit OOD set.** Mean OOD exact match
   was 0% to 0.13% at 30k. The 256-dimension/30k result is eight correct
   outputs out of 2,000 for one seed; the other two seeds had none. Across all
   18 runs, only 13 OOD answers were exact matches.
3. **The ID result is operation-skewed.** At 30k, equation accuracy averaged
   93–96% and single-digit multiplication about 48–51%, while addition and
   subtraction averaged about 15–17%. Overall ID accuracy therefore masks a
   substantial gap between operation families.
4. **The training probe diverged from held-out ID performance at 30k.** The
   probe used 400 training examples per seed (100 per operation). Its mean
   exact match was 54.17% and 57.58%, versus 43.48% and 44.90% on ID, giving
   mean gaps of 10.68 and 12.68 percentage points.
5. **Parseability is not correctness.** ID outputs were almost always
   parseable at the larger budgets, but nearly all OOD answers were wrong.
   `well_formed_rate` means `parse_answer` extracted an integer; it does not
   mean the answer is mathematically correct or that all generated text
   follows a strict schema.
6. **No model-size winner or reasoning capability is established.** At 30k
   the two widths had similar overall ID accuracy, but the grid is small, the
   seeds are few, and the same evaluation examples were reused across
   configurations. Most importantly, both widths failed on the target OOD
   generalization question.

The practical conclusion is a **negative result for reliable four-digit
generalization under this setup**, not a positive arithmetic capability
result. Do not describe the model as reasoning, a calculator, or a reliable
arithmetic solver on the basis of these experiments.

## 1. Research question and experiment boundary

This was a diagnostic scale sweep of the existing character-level,
decoder-only Transformer in the **plain** response format. It asked whether
more optimizer steps or a wider embedding improved results under one fixed
synthetic-data regime. It was not:

- a comparison of plain, reversed-digit, and scratchpad formats;
- a test of a symbolic arithmetic engine, AST, or proof checker;
- a broad scaling-law study (only two widths, three budgets, and three seeds);
- evidence that generated chain-of-thought or scratchpads improve
  mathematical ability; or
- a pre-registered test of a model-size success criterion.

The separate Phase 1.3 format comparison is summarized under
[Context from the format ablation](#8-context-from-the-format-ablation).
Its thresholds were fixed before that experiment, and none of the formats met
the registered positive-evidence criterion.

## 2. Dataset and task construction

### 2.1 Generated corpus

Each sweep configuration used a 10,000-record training corpus with 2,500
examples per operation:

| Operation | Generated task |
|---|---|
| `add` | Add two integers. |
| `sub` | Subtract a value between zero and the first operand from the first operand. |
| `mul_digit` | Multiply an integer by a single digit from 0 to 9. |
| `equation` | Solve the restricted form `x + offset = right_side`, where the offset is 1–9. |

The ID set contains 2,000 examples and the OOD set contains 2,000, each with
500 examples per operation. For the main randomized operands (including the
equation's unknown `x`), the training range is at most 999 and the OOD range
is 1,000–9,999, subject to operation-specific lower bounds. The multiplier
remains one digit; subtraction's second operand is bounded by the first.
Answers can have an extra digit, and an equation's right-hand side
(`x + offset`) can also cross a digit boundary. This is a deliberate
range/length shift, not merely a random holdout from an identical
input-length distribution.

Generation used separate seeds for training, ID, and OOD: **1337, 1338, and
1339**. The report artifacts record the following SHA-256 hashes, identical
across all six configurations:

| File | SHA-256 |
|---|---|
| Training JSONL | `1c33858015d2aa0177d335036b8458fa1eba6fd1d488c6412090184780bc1c65` |
| ID JSONL | `7675c0d8a778c4b27c27235aff85e90c9cb7be629576ed457659f7615e85bb0a` |
| OOD JSONL | `8e60cb4e2769fa58f74e8b1d52c182ffadc8f75645b14873d3717b391344e4ca` |

Canonical question deduplication is used for commutative questions, and the
training loader's evaluation-leak check compares canonical forms. The recorded
corpus split is not the final training batch: for each model seed, the 10,000
training records are deterministically split into 9,000 training and 1,000
validation records. The `train`/`validation` split changes with seed; the
held-out ID/OOD files do not.

### 2.2 Important domain limits

The task generator covers four narrow templates, not general arithmetic:

- multiplication always has a single-digit multiplier;
- equation solving only covers `x + offset = right_side`;
- there is no division, multi-step algebra, decimals, fractions, word
  problems, or arbitrary symbolic manipulation; and
- the same template family and wording appear throughout training and ID.

Consequently, a high score on one operation does not imply broad arithmetic
competence. ID and OOD results must be interpreted by operation, not only as
an overall average.

## 3. Model and training protocol

Every run used a character tokenizer and a one-layer decoder-only Transformer
with four attention heads, learned absolute position embeddings, dropout 0.1,
and block size 256. The varied parameter was `n_embd` (128 or 256). Batch size
was 16. The vocabulary contains 50 characters needed by the fixed task
templates and output formats. At this vocabulary size, the 128-dimensional
model has 243,762 trainable parameters and the 256-dimensional model has
880,690; doubling the embedding width therefore increases this model's
parameter count by about 3.6×.

Training configuration recorded in the artifacts:

| Setting | Value |
|---|---:|
| Optimizer | AdamW |
| Base learning rate | `3e-4` |
| Learning-rate schedule | 100-step linear warmup, then constant |
| Gradient clipping | Norm 1.0 |
| Batch size | 16 |
| Block size | 256 characters |
| Evaluation interval | 100 optimizer steps |
| Batches per train/validation loss estimate | 5 |
| Checkpoint write interval | 500 steps |
| Decoding | Greedy (`temperature=0`) |
| Maximum generated tokens | 180 |
| Training device | Apple MPS |
| Evaluation device | CPU, one CPU thread |
| PyTorch version in artifacts | 2.13.0 |

The same integer seed was passed to model initialization, batch sampling, and
the deterministic train/validation split. Thus the three model seeds vary
both initialization and data order/split, while the generated corpus itself
stays fixed.

Training examples are rendered as a user question followed by an assistant
response containing a short operation-specific phrase and the answer. The
training loss is next-character cross-entropy over the assistant response;
the prompt/assistant-prefix targets and padding targets are masked. The model
is therefore trained to continue a character sequence, not to execute a
calculator operation.

The checkpoint selector uses the lowest estimated validation loss. The
training code evaluates the final step as well, so the final model state is
eligible for selection. Per-run loss curves show the minimum validation-loss
step; the aggregate JSON does not copy an explicit `best_step` field, so the
step listed below is derived from the recorded curve. Validation loss is
estimated from only five batches at each check, which is a relatively noisy
checkpoint-selection signal.

For end-to-end reruns, the settings are recorded in each
[`experiment_results.json`](../runs/ablation/scale_sweep/128-3000/experiment_results.json).
The following is an equivalent command template for one grid cell; change
`--steps`, `--n-embd`, and the two output paths for each configuration:

```bash
python run_experiments.py \
  --formats plain --seeds 11 23 37 \
  --steps 30000 --n-embd 256 --n-head 4 --n-layer 1 --dropout 0.1 \
  --batch-size 16 --block-size 256 \
  --checkpoint-interval 500 --eval-interval 100 --eval-iters 5 \
  --eval-batch-size 16 --max-new-tokens 180 \
  --device mps --eval-device cpu \
  --output-dir runs/ablation/scale_sweep/256-30000 \
  --checkpoint-dir /tmp/math-llm-sweep/256-30000/checkpoints
```

The overall sweep process reported approximately 4 hours 22 minutes elapsed
near completion. Per-configuration wall-clock times are not recorded in the
committed result artifacts; treat the total as approximate.

## 4. Metrics and uncertainty

- **Exact-match accuracy:** the integer extracted from the generated answer
  equals the reference answer.
- **Well-formed rate:** `parse_answer` returns an integer. This is a permissive
  parser-based output-validity measure, not a correctness measure or strict
  full-response schema check.
- **Training probe:** 400 examples per run sampled from that run's training
  partition, with 100 examples per operation.
- **Memorisation gap:** probe exact-match accuracy minus ID exact-match
  accuracy, in percentage points.
- **Teacher-forced answer-digit accuracy:** fraction of answer-digit
  characters predicted correctly when the correct preceding sequence is
  supplied. This is a token-level diagnostic, not free-running exact match.
- **Baselines:** a canonical-question lookup built from the run's training
  partition, and a character 5-gram model fitted to rendered training text.

Per-run, per-operation, and overall exact-match/well-formed results include
95% Wilson intervals. Gap intervals use a Newcombe-Wilson construction from
the training-probe and ID rates. Tables below give mean ± sample standard
deviation across the three seed-level point estimates. Bracketed Wilson values
are the **envelope** from the three individual seed intervals (lowest lower
bound to highest upper bound), not a pooled interval or a formal CI on the
three-seed mean. Reusing the same evaluation examples across seeds and model
configurations makes pooling those predictions inappropriate.

## 5. Aggregate results

### 5.1 Exact match, probe, and memorisation gap

All values are percentages. Exact-match columns show mean ± seed SD
`[per-seed 95% Wilson envelope]`; probe is mean ± seed SD; gap is mean ± seed
SD in percentage points `[per-seed Newcombe-Wilson envelope]`.

| Embedding | Steps | ID exact match | OOD exact match | Training probe | Gap (pp) |
|---:|---:|---:|---:|---:|---:|
| 128 | 3,000 | 5.83 ± 0.62 [4.26, 7.50] | 0.00 ± 0.00 [0.00, 0.19] | 5.42 ± 1.13 | −0.42 ± 1.73 [−4.06, 4.34] |
| 128 | 10,000 | 27.32 ± 2.98 [22.08, 31.43] | 0.07 ± 0.12 [0.00, 0.51] | 28.00 ± 2.75 | 0.68 ± 1.15 [−5.29, 6.43] |
| 128 | 30,000 | 43.48 ± 4.47 [36.69, 49.89] | 0.00 ± 0.00 [0.00, 0.19] | 54.17 ± 5.67 | 10.68 ± 1.68 [3.64, 17.55] |
| 256 | 3,000 | 5.53 ± 0.26 [4.36, 6.86] | 0.00 ± 0.00 [0.00, 0.19] | 4.42 ± 1.13 | −1.12 ± 0.96 [−3.71, 2.74] |
| 256 | 10,000 | 24.78 ± 10.47 [11.31, 33.26] | 0.02 ± 0.03 [0.00, 0.28] | 25.75 ± 10.18 | 0.97 ± 0.58 [−4.52, 6.41] |
| 256 | 30,000 | 44.90 ± 4.38 [37.87, 50.64] | 0.13 ± 0.23 [0.00, 0.79] | 57.58 ± 5.34 | 12.68 ± 1.05 [6.15, 18.67] |

The training probe and ID results are close at 3k and 10k. At 30k the probe
is higher by about 11–13 percentage points on average. The positive gap
intervals at 30k are consistent with a training/held-out difference on this
sample, but the probe is small and the gap is not a direct measure of
memorising exact training questions.

### 5.2 Well-formed outputs

| Embedding | Steps | ID well-formed % | OOD well-formed % |
|---:|---:|---:|---:|
| 128 | 3,000 | 100.00 ± 0.00 [99.81, 100.00] | 85.55 ± 4.06 [79.43, 90.53] |
| 128 | 10,000 | 100.00 ± 0.00 [99.81, 100.00] | 73.23 ± 10.64 [59.15, 83.38] |
| 128 | 30,000 | 100.00 ± 0.00 [99.81, 100.00] | 73.00 ± 17.55 [51.76, 89.82] |
| 256 | 3,000 | 99.88 ± 0.16 [99.35, 100.00] | 71.35 ± 6.72 [61.47, 77.43] |
| 256 | 10,000 | 100.00 ± 0.00 [99.81, 100.00] | 68.28 ± 15.69 [54.57, 87.59] |
| 256 | 30,000 | 100.00 ± 0.00 [99.81, 100.00] | 89.08 ± 8.14 [78.24, 96.64] |

The high ID parse rate alongside low ID exact match at small budgets, and the
much higher OOD parse rate than OOD exact match at every budget, show why
parseability cannot stand in for mathematical correctness.

### 5.3 Seed-level spread and validation-selected point

Counts are exact matches over the full evaluation/probe set. `OOD` counts are
shown as `correct/2,000`; all implied percentages are intentionally not pooled
across configurations. “Lowest-val step” is the step with minimum recorded
validation loss in that run's curve.

| Embedding | Steps | Seed | ID | OOD | Probe / 400 | Gap (pp) | Lowest-val step |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 3,000 | 11 | 103/2,000 | 0/2,000 | 26 | 1.35 | 2,500 |
| 128 | 3,000 | 23 | 127/2,000 | 0/2,000 | 17 | −2.10 | 2,300 |
| 128 | 3,000 | 37 | 120/2,000 | 0/2,000 | 22 | −0.50 | 2,700 |
| 128 | 10,000 | 11 | 573/2,000 | 4/2,000 | 112 | −0.65 | 9,500 |
| 128 | 10,000 | 23 | 588/2,000 | 0/2,000 | 123 | 1.35 | 9,900 |
| 128 | 10,000 | 37 | 478/2,000 | 0/2,000 | 101 | 1.35 | 7,700 |
| 128 | 30,000 | 11 | 879/2,000 | 0/2,000 | 225 | 12.30 | 28,800 |
| 128 | 30,000 | 23 | 954/2,000 | 0/2,000 | 234 | 10.80 | 29,500 |
| 128 | 30,000 | 37 | 776/2,000 | 0/2,000 | 191 | 8.95 | 30,000 |
| 256 | 3,000 | 11 | 105/2,000 | 0/2,000 | 13 | −2.00 | 3,000 |
| 256 | 3,000 | 23 | 115/2,000 | 0/2,000 | 18 | −1.25 | 2,700 |
| 256 | 3,000 | 37 | 112/2,000 | 0/2,000 | 22 | −0.10 | 2,600 |
| 256 | 10,000 | 11 | 254/2,000 | 0/2,000 | 56 | 1.30 | 9,800 |
| 256 | 10,000 | 23 | 609/2,000 | 0/2,000 | 127 | 1.30 | 9,400 |
| 256 | 10,000 | 37 | 624/2,000 | 1/2,000 | 126 | 0.30 | 9,900 |
| 256 | 30,000 | 11 | 800/2,000 | 0/2,000 | 206 | 11.50 | 23,500 |
| 256 | 30,000 | 23 | 969/2,000 | 0/2,000 | 246 | 13.05 | 27,600 |
| 256 | 30,000 | 37 | 925/2,000 | 8/2,000 | 239 | 13.50 | 29,000 |

At 30k, all three seeds for both sizes have high ID scores, but their operation
mix matters (next subsection). Only seed 37 at 256/30k produced more than a
single OOD exact match. Per-seed and per-operation Wilson intervals, including
all failure samples retained by the evaluator, are in the linked JSON files.

### 5.4 Operation-level result at 30k

Each operation has 500 ID and 500 OOD examples per seed. The ID values below
are the mean exact-match accuracy across the three seeds ± sample SD. OOD
counts list the three seed counts in order 11, 23, 37.

| Embedding | ID add | ID subtract | ID single-digit multiply | ID equation | OOD exact-match counts: add / sub / multiply / equation |
|---:|---:|---:|---:|---:|---|
| 128 | 16.67 ± 12.94% | 15.47 ± 12.27% | 48.47 ± 4.15% | 93.33 ± 5.37% | `0,0,0 / 0,0,0 / 0,0,0 / 0,0,0` |
| 256 | 16.33 ± 6.01% | 16.80 ± 10.80% | 50.80 ± 0.92% | 95.67 ± 0.61% | `0,0,0 / 0,0,0 / 0,0,0 / 0,0,8` |

The table explains most of the headline ID result: equation and
single-digit-multiplication examples dominate correct generations at 30k;
addition and subtraction remain weak. The OOD equation result is eight
correct outputs in one seed, not a repeatable success across seeds. At
256/10k, the only OOD exact match was one subtraction answer; at 128/10k,
four OOD multiplication answers were correct. All other OOD operation/seed
cells were zero.

### 5.5 Loss and teacher-forced digit diagnostics

The loss curves confirm that the optimizer fits the training/validation
sequence objective increasingly well as the budget grows. This did not track
OOD exact-match success.

| Embedding | Steps | Mean final train loss | Mean final validation loss | Mean lowest validation loss |
|---:|---:|---:|---:|---:|
| 128 | 3,000 | 0.1320 | 0.1323 | 0.1291 |
| 128 | 10,000 | 0.0867 | 0.0937 | 0.0796 |
| 128 | 30,000 | 0.0413 | 0.0575 | 0.0464 |
| 256 | 3,000 | 0.1276 | 0.1287 | 0.1225 |
| 256 | 10,000 | 0.0850 | 0.1000 | 0.0854 |
| 256 | 30,000 | 0.0410 | 0.0529 | 0.0454 |

At 30k, the mean final validation loss is above the mean lowest recorded
validation loss for both sizes. Most runs' minimum was reached before the
final step. This suggests that “more optimizer steps” and “best validation
checkpoint” are not the same condition; do not treat the largest budget as a
uniformly better selected model.

Teacher-forced answer-digit accuracy (percent, mean ± seed SD) was:

| Embedding | Steps | Training answers | ID answers |
|---:|---:|---:|---:|
| 128 | 3,000 | 37.28 ± 0.53 | 36.26 ± 0.83 |
| 128 | 10,000 | 59.93 ± 5.87 | 57.98 ± 6.03 |
| 128 | 30,000 | 80.57 ± 5.74 | 73.91 ± 5.98 |
| 256 | 3,000 | 41.16 ± 1.44 | 39.60 ± 0.95 |
| 256 | 10,000 | 58.00 ± 4.88 | 55.59 ± 4.25 |
| 256 | 30,000 | 83.01 ± 4.10 | 75.58 ± 3.12 |

These are per-character predictions under gold-prefix conditioning, computed
only over answer-digit positions. They are not independent per-problem
successes and are not directly comparable to free-running exact match. The
large gap between good teacher-forced digit accuracy and near-zero OOD
generation exact match is an important warning against using token accuracy
as the project success metric.

### 5.6 Baselines

For every run, both baselines scored **0/2,000 exact matches on ID and 0/2,000
on OOD**:

- **Lookup table:** canonical question to answer mapping from that seed's
  training partition. Since the generated evaluation questions are disjoint
  and commutative questions are deduplicated, zero is expected by construction.
  It is a useful leakage sanity check, not a strong arithmetic baseline.
- **Character 5-gram:** character-level local continuation model fitted to
  rendered training records. It did not solve these tasks. Its zero result
  does not establish that the Transformer is better at arithmetic; the
  baseline itself has no arithmetic algorithm.

The baselines and their parseability measures are recorded for every
configuration in each JSON report.

## 6. Interpretation

### What the data support

- Longer budgets in this particular setup correlate with substantially higher
  ID exact match.
- The gain is not uniform across operations: equation templates and
  single-digit multiplication account for most of it.
- The model generally emits parseable answers on ID and often emits a
  parseable integer on OOD, yet almost never emits the correct OOD answer.
- At 30k, training-probe exact match is higher than ID exact match for all six
  seeds; the average gap is positive and its per-seed interval envelopes are
  above zero for these configurations.
- The tested 128/256 widths are too close and seed-sensitive for a defensible
  model-size ranking. The grid was not powered or preregistered for that
  comparison.

### What the data do not support

- They do not show reliable four-digit arithmetic, a general calculator, or
  mathematical reasoning.
- They do not show that the model executes carries or applies a general
  arithmetic algorithm. Exact match on equation/multiplication templates
  cannot, by itself, distinguish an algorithm from learned patterns.
- They do not establish that 30k is optimal or that a wider model is better.
- They do not establish generalization beyond these four synthetic templates,
  this generator, these character renderings, and these fixed evaluation
  sets.
- The baseline results do not prove superiority over algorithmic methods;
  neither baseline performs arithmetic.

### Why the OOD result is the decisive limitation

The primary reason to run the OOD split was to test transfer from up-to-three-
digit training inputs to four-digit inputs. The strongest configuration has
only eight correct OOD outputs in one of three seeds; all other 30k OOD
seed/configuration counts are zero. With outputs that are often parseable,
the failure is not simply “the parser could not find a number.” It is a
failure to generate the correct answer under a clear input-range shift. The
result therefore cannot be rescued by high ID accuracy, low language-model
loss, or teacher-forced digit accuracy.

## 7. Limitations and protocol cautions

1. **Only one fixed dataset realization was used across the model grid.**
   This gives a controlled paired comparison, but not independent replications
   over data-generation seeds.
2. **The same ID/OOD examples were evaluated for all 18 runs.** They were not
   used for gradient updates or validation checkpoint selection, but repeated
   inspection creates selection risk if future model or hyperparameter
   decisions are made from these results. There is no untouched final test
   set in this sweep. Before further tuning, generate and lock a new
   final-reporting set with fresh seeds.
3. **Only three model seeds were run.** The 256/10k ID result varies widely
   (12.70%, 30.45%, 31.20%); three seeds are not enough for strong claims
   about model-width effects.
4. **Validation estimates are low-budget.** Five randomly sampled batches per
   check provide noisy validation loss; selection of a checkpoint from many
   such checks can favor noise. A future study should justify a larger,
   deterministic validation estimate or evaluate a fixed full validation
   partition.
5. **The “well-formed” measure is permissive.** It only checks whether
   `parse_answer` extracts an integer, including when a response contains
   malformed or irrelevant surrounding text.
6. **The probe is a small sample.** It is 400 examples per run, not the full
   training set, and can vary with the run's training split and sampling seed.
7. **The synthetic task distribution is narrow.** There are four operation
   labels, but only one-digit multiplication and one family of linear
   equations. It does not represent a broad mathematical benchmark.
8. **Operation-level errors are only partially inspectable in the aggregate
   files.** The evaluator saves up to five failure examples per operation and
   run, and the runner stores five raw greedy ID outputs for the first seed
   only. It does not retain a full transcript for every OOD failure.
9. **The six report artifacts record different `runner_commit` hashes.**
   The 3k, 10k, and 30k groups were saved while report/documentation commits
   advanced. A source comparison between the earliest and latest recorded
   revisions shows only `RESULTS.md`/`README.md` changes; the training,
   evaluation, model, format, and baseline implementation files were
   unchanged. The protocol/data hashes are identical across the grid.
10. **Hardware and duration:** training used MPS, not CUDA/NVIDIA GPU.
    Evaluation used CPU. The run log reached about 4h22 total elapsed; the
    committed JSON artifacts do not preserve per-run timing.

## 8. Context from the format ablation

The preregistered Phase 1.3 comparison used plain, reversed-digit, and
explicit-carry scratchpad formats at 300 steps, three seeds, 32 embedding
dimensions, 4 heads, and 1 layer. The first run omitted the final training
state from checkpoint selection; that defect was fixed and the comparison was
rerun with final-step evaluation included. In the corrected rerun, exact-match
accuracy remained near zero across formats, the preregistered positive
criterion was not met, and no format winner was established. Full tables,
confidence intervals, and the registered thresholds are in
[`RESULTS.md`](../RESULTS.md) and
[`rerun_finalstep/experiment_results.json`](../runs/ablation/rerun_finalstep/experiment_results.json).

The registered positive criterion required at least 50% mean ID accuracy,
25% mean OOD accuracy, a memorisation gap no greater than 20 percentage
points, and a 95% Wilson lower bound above the strongest non-neural baseline's
upper bound on both splits in at least two of three seeds. A non-plain format
additionally had to exceed plain by at least five percentage points on both
ID and OOD with paired 95% intervals excluding zero. Corrected format means
were approximately 0.42% ID / 0% OOD for plain, 0.12% / 0% for reversed, and
0.02% / 0.02% for scratchpad. None approached the registered accuracy
thresholds.

Do not conflate that 300-step format experiment with the plain-only 3k–30k
scale sweep. The later sweep gives stronger ID performance under a larger
budget but does not reverse the near-zero four-digit OOD result.

## 9. Project status and handoff to Claude

### Verified current status

- Phase 1.1 pipeline correctness and Phase 1.2 measurement infrastructure are
  documented as complete in the project README.
- The preregistered Phase 1.3 format comparison is complete and null against
  its fixed success criterion.
- The plain-format diagnostic scale sweep is complete and reported here.
- AST, symbolic-engine, proof-checker, positional-encoding, and attention
  implementation work has **not** started.
- No new training run is requested or started by this report.

### Questions for a planning pass

Claude should make a plan only after reading the evidence above and the linked
source/results. The next decision should address:

1. What concrete capability is the next experiment meant to establish:
   reliable in-range arithmetic, range extrapolation, or something else?
   Define an exact-match success threshold and confidence-interval rule before
   training.
2. Should the next study first repair the evaluation design with a fresh,
   untouched test seed and more robust validation/checkpoint selection, rather
   than changing the architecture?
3. Which smallest controlled intervention can distinguish algorithmic
   arithmetic from template/range memorization? Keep task coverage, training
   volume, model capacity, and step budget controlled.
4. Should results be reported per operation and digit-length band as primary
   outcomes, with overall accuracy only as a secondary summary?
5. Are algorithmic non-neural baselines needed before comparing neural
   variants? A lookup table and character 5-gram are not adequate measures of
   arithmetic competence.
6. What result would justify additional architecture work, and what null
   result would stop that direction?

### Guardrails for the handoff

- Treat all measured values and registered thresholds as immutable evidence;
  do not retune thresholds after seeing outcomes.
- Do not infer arithmetic reasoning from loss, token accuracy, parseability,
  or high ID accuracy alone.
- Separate observed results, hypotheses, and recommendations in any proposed
  plan.
- Reserve a fresh final test set before any further model selection or
  hyperparameter tuning.
- Do not start an AST, symbolic engine, proof checker, or new long-running
  experiment without the project owner's explicit decision.

## 10. Artifact index

The six machine-readable artifacts contain protocol settings, data hashes,
per-seed overall and per-operation counts, Wilson intervals, memorisation
gaps, loss curves, teacher-forced answer-digit results, baselines, and retained
failure examples:

- [128 dimensions, 3,000 steps](../runs/ablation/scale_sweep/128-3000/experiment_results.json)
- [128 dimensions, 10,000 steps](../runs/ablation/scale_sweep/128-10000/experiment_results.json)
- [128 dimensions, 30,000 steps](../runs/ablation/scale_sweep/128-30000/experiment_results.json)
- [256 dimensions, 3,000 steps](../runs/ablation/scale_sweep/256-3000/experiment_results.json)
- [256 dimensions, 10,000 steps](../runs/ablation/scale_sweep/256-10000/experiment_results.json)
- [256 dimensions, 30,000 steps](../runs/ablation/scale_sweep/256-30000/experiment_results.json)

For implementation details, consult [`run_experiments.py`](../run_experiments.py),
[`train.py`](../train.py), [`evaluate.py`](../evaluate.py),
[`generate_data.py`](../generate_data.py), [`data_format.py`](../data_format.py),
and [`baselines.py`](../baselines.py).

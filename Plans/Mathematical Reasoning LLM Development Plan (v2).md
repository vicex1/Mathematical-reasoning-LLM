# Mathematical Reasoning LLM: Development Plan (v2)

**Repository:** `vicex1/Mathematical-reasoning-LLM` **Status:** Supersedes v1. Revised after a code audit and a design review.

---

## 1. Vision and research question

The long-term goal is an AI mathematical student: a system that starts from elementary concepts, learns progressively, develops its own solution strategies, and eventually constructs verifiable proofs.

The objective is **not** a chatbot that produces mathematical-looking text. The objective is to investigate mathematical learning, reasoning and proof construction under independent verification.

**Core research question:** Can a small model, trained from scratch, learn mathematical procedures that generalise beyond its training examples, when every claim is checked by an independent verifier?

Long-term targets (aspirational, not yet demonstrated):

- Learn arithmetic, notation, then algebra through a structured curriculum.
- Solve unfamiliar problems using strategies it was not shown.
- Derive the quadratic formula.
- Prove simple statements such as the sum of two even integers is even.

The repository must always distinguish **intended** capabilities from **demonstrated** ones. A capability counts as demonstrated only when a documented experiment with a baseline, multiple seeds and held-out data supports it.

---

## 2. Current state (verified against the code)

The repository contains a small decoder-only Transformer (character-level, PyTorch, AdamW) trained from random initialisation on synthetic arithmetic and one-step equations. It has a local chat interface, a Discord interface, an evaluation script, and a CPU smoke test that runs in CI.

### 2.1 Already implemented (do not redo)

- Example-level train/validation split with cross-format deduplication.
- Loss masking so that only the assistant response contributes to the loss.
- Best-validation checkpointing and a run-configuration JSON saved beside each checkpoint.
- Evaluation script with in-distribution and out-of-distribution sets, per-operation exact-match accuracy and well-formed rate.
- Canonical-form leak checks between training and evaluation questions.
- Batched evaluation with Wilson intervals, operand-digit bands, lookup, character 5-gram and exact arithmetic reference baselines.
- Safe checkpoint loading (`weights_only=True`) and tests that independently recompute generated answers.

### 2.2 Audit of previously identified defects (2026-11-30)

The original audit findings are retained here with their current disposition:

1. **Training windows crossing examples: fixed.** Training now samples complete, padded examples and masks padding targets. The configured context length is checked against the longest rendered example before training.
2. **Duplicate TXT/JSONL training data: fixed.** JSONL is the default training format; TXT is opt-in. Canonical-question deduplication applies across loaded formats.
3. **No useful reasoning trace: still a research limitation.** Plain targets provide short operation labels, not reasoning. Scratchpad targets include generator-supplied column operations, but these are not model-derived or independently checked step proofs.
4. **Small dataset and length extrapolation: dataset size improved; generalization remains unsolved.** The default corpus has 10,000 training examples and 500 examples per operation in each evaluation split. The recorded scale sweep reached about 43-45% ID accuracy at 30k steps but near-zero four-digit OOD accuracy.
5. **Tautological generator assertions: fixed.** Independent answer recomputation is covered by tests.
6. **Chat and Discord inference: fixed.** Unsupported characters are rejected, arithmetic decoding is greedy, and Discord inference runs outside the event loop with serialized model access.
7. **Resume, measurement, and hygiene: implemented.** Resume state includes model, optimizer, step, configuration and RNG state; evaluation is batched and reports Wilson intervals; multi-seed runs, lookup and character 5-gram baselines, memorisation probes and canonical leak checks are present. CI runs Ruff and installs CPU Torch; attention uses scaled-dot-product attention.
8. **Remaining measurement caveat:** the exact arithmetic reference uses the same supported-operation calculator as the runtime verifier. It is a deterministic correctness reference, not an independent verifier or a learning baseline. The newly generated `eval_final.jsonl` is reserved for final reporting and must not be used for model selection.

---

## 3. Architecture

Three separate components. Keep them in separate modules with narrow interfaces.

### Component A: Neural proposer

**Role:** Propose the next mathematical step. It does not certify anything.

- Retain the existing Transformer for Phase 1; do not scale it up before measurable learning is established.
- From Phase 3 onward, prefer a **policy over a finite action space**: each action is a pair (rewrite rule, location in the expression AST). The verifier executes the action, so there is no free-text parsing and no parse-failure noise.
- Free-text generation remains useful for the arithmetic baseline and for explanations, but it is not the main path to discovery.

### Component B: Symbolic engine

**Role:** Represent and transform mathematical objects exactly.

- Abstract syntax tree for expressions and equations.
- Rewrite rules with explicit preconditions and side conditions (for example, division requires a nonzero denominator).
- Every accepted transformation is explainable by naming the rule applied and where.
- The engine **checks** transformations; it must not hand final answers to the model.
- **SymPy is used as a test oracle only.** Differential-test the custom engine against it (random expressions, equivalence of before and after states). Do not make SymPy part of the runtime reasoning path.

### Component C: Verifier

**Role:** Decide whether an argument is valid.

The system must distinguish a proposed answer, a proposed derivation, and a valid proof.

- Start with a small custom checker for equational proofs (a sequence of rule applications from premises to conclusion).
- Treat **Lean 4** as a later, separate phase. Even "sum of two evens is even" in Lean with Mathlib is a substantial tooling and data effort; do not start there.
- A generated explanation is never a proof.

---

## 4. Experimental methodology (applies to every phase)

These rules are mandatory. A result that violates them must not be reported as a capability.

1. **Pre-register thresholds.** Before running an experiment, write down the metric, the baseline and the numeric success criterion in `RESULTS.md`. Do not adjust thresholds after seeing results.
2. **Baselines first.** For every learning claim, report at least: a lookup-table baseline (memorises training pairs), a simple n-gram or majority baseline, and, for search tasks, a non-learned search baseline (BFS or random search over the same action space).
3. **Seeds.** Run at least 3 seeds per configuration. Report the mean and the spread.
4. **Sample size and uncertainty.** Use at least 500 held-out examples per operation per split. Report 95% confidence intervals (Wilson interval for proportions). With 50 examples, a 50% score carries roughly ±14% uncertainty, which is too wide to support comparisons.
5. **Separate three capabilities and test them independently:**
   - *Memorisation:* accuracy on training problems versus held-out problems of the same distribution.
   - *Generalisation:* accuracy on unseen numbers, unseen lengths (OOD), and unseen compositions.
   - *Discovery:* reaching a solution by a strategy that was never demonstrated and is not trivially found by the search baseline.
6. **Leak control.** Deduplicate on a canonical form of the question (normalise commutative operands and whitespace), not only on the exact string. Training, validation and final test sets are generated with disjoint seeds, and the final test set is touched only for reporting.
7. **Report negative results.** A failed hypothesis is a result.

Results table template (keep in `RESULTS.md`):

| Experiment | Hypothesis | Baselines | Pre-registered criterion | Seeds | Result (mean, 95% CI) |
| --- | --- | --- | --- | --- | --- |

---

## 5. Roadmap

### Phase 1: Reliable, measurable foundation

**Objective:** Make the existing project reproducible and its measurements trustworthy before adding complexity.

**Milestone 1.1: Fix the training pipeline**

- Sample **whole examples** (padded and masked) or begin windows at example boundaries, so that every training sequence starts at `User:`.
- Ensure `block_size` accommodates the longest example; fail loudly if it does not.
- Load a single training format (default to JSONL); make the `.txt` output opt-in.
- Remove the tautological asserts; keep independent verification in tests.
- Add resume support: model, optimizer, step, RNG state, and the configuration that must match on resume.
- Fix inference surfaces: reject out-of-vocabulary input with an explicit message, default to greedy decoding (temperature 0) for arithmetic, and run Discord inference in an executor.
- Re-baseline after these fixes and record the numbers.

**Milestone 1.2: Measurement**

- Batched evaluation; Wilson confidence intervals; multi-seed runner that aggregates results.
- Lookup-table and n-gram baselines.
- Memorisation probe: train-set accuracy versus held-out accuracy.
- Canonical-form leak check.
- Larger generated datasets (10k to 50k training examples; at least 500 per operation per evaluation split).

**Milestone 1.3: Format ablation (the first real experiment)**

Character-level addition is difficult because carries propagate right to left and models often fail to generalise to longer inputs. Compare, on identical data and budgets:

- Plain format (current).
- Reversed-digit answers.
- Scratchpad format with explicit column-wise carries.
- Positional-encoding variants (learned absolute versus relative or rotary), as a secondary ablation.

Report in-distribution accuracy, OOD length generalisation, and the memorisation gap for each.

**Acceptance criteria (proposed defaults; pre-register before running):**

- Training is reproducible: the same seed and config give identical metrics on CPU.
- Train, validation and test sets are disjoint under canonical-form deduplication.
- Baselines and the format ablation are documented with confidence intervals over at least 3 seeds.
- Decreasing training loss alone is never treated as progress.

### Phase 2: Structured mathematical representation

**Objective:** Give the system an exact representation of expressions and a checked rule system.

Implement an AST (numbers, variables, add, subtract, multiply, divide, equality, parentheses; later exponents, roots and ±) with:

- Parsing, evaluation, structural equality and canonical form.
- A rule interface: `apply(rule, expression, location)` returns a new expression or a rejection with a reason.
- Side-condition handling (nonzero denominators, domain of square roots).
- Tests for every rule, plus randomised differential tests against SymPy.

**Scope warning:** The quadratic formula needs exponents, square roots, ±, division with side conditions and a usable canonical form. Plan the AST to support these from the start even though the first rules cover only arithmetic and linear equations.

**Acceptance criteria:** expressions round-trip through parse and print; invalid transformations are rejected with a stated reason; every accepted transformation names its rule; differential tests pass on a pre-registered number of random cases.

**Acceptance review (2026-11-30):** The scoped Phase 2 acceptance criteria are
complete. `math_ast.py` covers
exact rational numbers, variables, grouping, negation, arithmetic, integer
powers, square roots, plus/minus and equality. It provides parsing, printing,
exact evaluation, canonical forms, path-addressed rule application, and
reasons for rejected preconditions. Current rules cover constant evaluation,
arithmetic identities, commutation, distribution and equality balancing.
Adjacent letters parse as implicit multiplication; underscore identifiers
support multi-character variable names. Rule applications accept explicit
nonzero and nonnegative variable assumptions; unknown side conditions are
rejected conservatively.
With fixed seeds 20261130, 20261202 and 20261201, tests include 200 random
expression evaluations, 200 equality expressions checked at up to five
boundary values (at least 800 defined evaluations), and 200 rewrite cases.
Every implemented rule is included; each rewrite is checked at five boundary
values against SymPy. Invalid preconditions, domain assumptions, parse/print
round trips, structural equality and named rejection reasons have focused
tests. SymPy remains test-only.
Canonicalization combines and expands sparse rational polynomials up to degree
32 and 256 terms, falling back to structural normalization for unsupported or
larger expressions; it is not a complete algebraic equivalence procedure.
The AST parser/evaluator are used by the runtime answer verifier for supported
integer-valued arithmetic and single-variable linear equations in `x`. Chat
and Discord return an exact AST answer for supported inputs containing
characters absent from the model tokenizer; tokenizable questions retain model
generation followed by verification. Rewrite actions are not yet the model's
output policy.

This completion is scoped: it does not claim arbitrary equation solving,
general symbolic equivalence, a proof checker, or model-guided rewrite
discovery. Phase 1's arithmetic generalization result remains negative and
unchanged.

### Phase 3: Curriculum and the first learning environment

**Objective:** Teach progressively, with the verifier in the loop.

The curriculum is modular. Each concept has prerequisites, generated exercises, and a held-out evaluation. Levels:

1. Arithmetic (natural numbers, equality, addition, subtraction, multiplication, division, negatives).
2. Structure (variables, expressions, parentheses, order of operations, equality transformations).
3. Algebra (linear equations, expanding, factorising, quadratics).
4. Advanced algebra (completing the square, quadratic formula, functions, identities).
5. Further mathematics (only after earlier levels are evaluated).

**Define "instruction" concretely.** For a from-scratch model, instruction means one of: (a) supervised training on curriculum data, or (b) in-context examples (which small models use poorly). The feedback loop is: sample attempts, keep those the verifier accepts, fine-tune on them (rejection sampling or STaR-style expert iteration), and optionally reinforce on verified success. Document which mechanism each experiment uses.

**Milestone 3.1 (first meaningful milestone):** a model that learns multi-digit arithmetic through curriculum training plus verifier feedback and solves previously unseen problems with independently verified answers, beating the Phase 1 learning baselines (lookup and character 5-gram) with non-overlapping confidence intervals. Report the exact arithmetic reference separately as a correctness ceiling, not a competitor: it is an algorithm rather than a learning baseline and scores 100% on its supported domain.

**Scaffold progress (2026-11-30):** The repository now has four cumulative
arithmetic data levels, disjoint ID/OOD development splits, AST-verified
rejection sampling, and a model-weight warm start for moving between training
stages. The initial arithmetic scope is addition, nonnegative subtraction and
multiplication by one digit. The feedback corpus stores only canonical
verified answers, not model-generated explanations. This is infrastructure
only: defaults use small samples for the finite one-digit levels and 1,000
training/500 per operation in each level-4 development split.

**Milestone 3.1 status:** The three-seed experiment completed but did not meet
its learning-evidence criterion. Its low accuracy, sparse verifier-accepted
level-4 data, and operational continuation are documented in `RESULTS.md`.
The subsequent gold-supervised diagnostic raised ID accuracy but remained
below 0.5% on OOD; neither training method demonstrates reliable arithmetic
generalization. Do not advance to algebra on the basis of these results.

**Comparison rule selected (2026-11-30):** Compare the learned model against
the lookup-table and character 5-gram baselines. Report the exact arithmetic
reference as a separate correctness ceiling, not a competitor. Before training,
register the run configuration, seeds, and detailed confidence-interval
decision procedure in `RESULTS.md`; the current preregistration is recorded
there. The run did not meet the criterion; the reserved final holdout remains
unused.

Only after this is demonstrated should work proceed to algebra.

### Phase 4: Strategy learning and discovery

**Objective:** Test whether the system can find solution strategies it was not shown.

- Model: a policy over (rule, location) actions; the verifier executes and scores them.
- Training: expert iteration on verified solved problems, with feedback limited to valid or invalid and solved or unsolved (not the solution).
- **Mandatory baseline:** BFS and random search over the same action space with the same budget. Claim learning only if the model needs significantly fewer attempts or solves problems the search baseline does not.
- **Rule-set leakage check:** if a single rule encodes the method (for example, "add (b/2a) squared to both sides"), the method has been supplied, not discovered. Keep rules at the level of primitive algebraic equalities and record exactly which rules were available.

Research questions: Can it learn an operation from examples and apply it to unseen numbers? Can it discover a useful sequence of operations? Does a strategy transfer between problems? Does it improve with feedback? Does it retain earlier skills?

### Phase 5: Proof construction

**Objective:** Generate proofs that an independent checker accepts or rejects.

- Start with the custom equational checker: definitions, substitution, arithmetic identities, even and odd integers, divisibility, simple identities, elementary inequalities.
- Example target: the sum of two even integers is even (definition of even, substitution, factoring, closure of integers under addition).
- Evaluate on propositions absent from training, and report acceptance rates against a search baseline.
- Later, and only as a separate project phase, investigate propositional and predicate logic, induction, and Lean 4 as a backend.

**Acceptance criteria:** valid proofs are accepted and invalid ones rejected by the checker (tested with adversarial invalid proofs); proof attempts on unseen propositions are scored with confidence intervals.

### Phase 6: Quadratic formula experiment

Goal: test whether the system can derive `x = (-b ± sqrt(b^2 - 4ac)) / (2a)` from `ax^2 + bx + c = 0`.

- **Experiment A: guided derivation.** Completing the square is taught as a labelled technique. The system must apply it to the general case and to varied coefficients. This tests application of taught knowledge.
- **Experiment B: independent discovery.** The system receives the general equation and a verifier only, with primitive rules and no derivation. This tests discovery, and is judged against the search baseline.

Record: attempts, invalid transformations, whether completing the square emerges, whether the correct formula is reached, whether each step is explained by a named rule, and whether the derivation reproduces with different coefficients.

**Do not claim discovery if the procedure was supplied in training data or encoded as a single rule.**

### Phase 7: Retention and continual learning

Protocol: teach arithmetic, evaluate; teach algebra, evaluate; re-evaluate arithmetic. Measure forgetting and compare mitigations (replay of earlier examples, checkpoint selection, controlled fine-tuning). Maintain a record of concepts introduced, concepts mastered, and concepts needing practice, with evaluation history.

---

## 6. Engineering principles

1. **Modularity:** neural model, symbolic engine, curriculum and verifier are separate modules with tested interfaces.
2. **Testability:** every rule and every data generator has automated tests, including independent recomputation.
3. **Reproducibility:** record seeds, configs, data hashes, git commit and results for every run.
4. **Verification:** never trust a generated answer without independent checking.
5. **Incremental delivery:** one milestone at a time; each phase is gated by its acceptance criteria.
6. **Documentation:** record architectural decisions and experiment outcomes, including failures.
7. **Efficiency:** small models and cheap runs; justify any scale-up with evidence.
8. **Honesty:** README and RESULTS describe only what experiments have demonstrated.
9. **Data integrity:** use self-generated or properly licensed data; never train on Discord-derived content without express authorisation.
10. **No premature complexity:** no advanced architectures until a working, measured baseline exists.
11. **Lint and CI hygiene:** run `ruff` in CI; install the CPU torch build in CI.

---

## 7. Phase status and next gate

**Phase 1 engineering and measurement criteria are complete.** The three-format
ablation, positional-encoding comparison and diagnostic scale sweep have been
run and documented in `RESULTS.md`. The format and positional comparisons did
not meet their pre-registered improvement criteria, and the scale sweep did
not demonstrate reliable four-digit generalization.

The Priority 1 list below is a completion record, not an instruction to repeat
the work. Phase 2's scoped AST and checked-rule acceptance criteria are
complete; the general symbolic engine, proof checker and verifier-guided
learning environment are not complete. Reliable arithmetic generalization has
not been demonstrated; Phase 2 does not change that Phase 1 result. Further
model experiments require pre-registered metrics, baselines, thresholds and
seeds, and must keep `eval_final.jsonl` untouched until final reporting.

### Priority 1 completion record

1. Complete-example sampling and context-length validation: done and tested.
2. Single default training format and cross-format canonical deduplication: done and tested.
3. Removal of tautological assertions and independent test verification: done.
4. Input validation, greedy arithmetic decoding and non-blocking Discord inference: done and tested.
5. Resume support and equivalence testing against uninterrupted CPU training: done.
6. Batched evaluation, Wilson intervals, multi-seed runner, baselines, memorisation probes and canonical leak checks: implemented.
7. Dataset scale: 10,000 training examples and at least 500 examples per operation in each evaluation split; larger scale remains optional, not evidence of progress by itself.
8. Three-format ablation with at least three seeds: complete; no format winner.
9. Scaled-dot-product attention, Ruff in CI and CPU Torch in CI: implemented and tested.

### Next gate

- Phase 2 acceptance is complete for the documented scope; do not relabel its
  bounded engine as a general solver or proof checker.
- Phase 3: first learning environment with verifier feedback, using a finite
  action space (rewrite rule and AST location) rather than free-text actions.
- Priority 4: demonstrate Milestone 3.1.

---

## 8. Definition of success

| Capability | Expected behaviour | Evidence required |
| --- | --- | --- |
| Arithmetic | Solves unseen problems, including longer inputs | Beats baselines with non-overlapping 95% CIs over at least 3 seeds |
| Algebra | Applies rewrite rules correctly to unseen equations | Verified step validity on held-out equations |
| Generalisation | Applies concepts to new problems | OOD and compositional test results |
| Strategy development | Finds solutions with fewer attempts than search | Comparison against BFS or random search at equal budget |
| Proof construction | Produces proofs the checker accepts | Acceptance rate on unseen propositions |
| Discovery | Derives known results without the method being supplied | Rule-set audit plus search baseline |
| Retention | Keeps earlier skills when learning new ones | Before and after evaluations |

The ultimate goal is not a model that knows the quadratic formula. It is a system that can learn the concepts required to derive it, with every claim independently verified.

---

## 9. Instructions to the coding agent

Phase 1 engineering and measurement criteria are complete, and Phase 2's
scoped acceptance criteria are met. Phase 1 did not demonstrate reliable
arithmetic generalization. Keep the AST and rewrite system modular from the
neural proposer. The runtime verifier may use the AST's public parser and
evaluator; do not add SymPy to runtime or use the symbolic engine to supply
answers during model-capability evaluations.

For Phase 2 work:

- Read the existing implementation and tests before changing interfaces.
- Add focused tests for every new rule, including invalid preconditions and
  explicit rejection reasons.
- Use SymPy only as a test oracle; do not add it to the runtime reasoning path.
- Use deterministic randomized differential tests with a recorded seed and
  case count. Compare accepted rewrites for semantic equivalence, not just
  parser or formatter behavior.
- Do not claim Phase 3, proof-construction or model-learning capabilities
  until those phases have their own implementation and registered evaluation.
- Update this plan, `README.md` and `RESULTS.md` to distinguish completed
  implementation from demonstrated capabilities and remaining limitations.
- Run the complete test suite and lint checks before reporting completion.

Rules:

- Do not claim a capability works unless an experiment with baselines, multiple seeds and held-out data demonstrates it.
- Do not describe the model as "reasoning" unless an experiment shows it.
- Do not tune thresholds after seeing results.
- If a planned step turns out to be wrong or unnecessary, say so rather than implementing it anyway.

**The long-term research objective is mathematical learning and independent reasoning, not next-token prediction of mathematical text.**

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
- Exact-string leak check between training and evaluation questions.
- Safe checkpoint loading (`weights_only=True`) and tests that independently recompute generated answers.

### 2.2 Known defects, in order of impact

1. **Training windows are not aligned to examples.** `sample_batch` draws random 128-character windows from the concatenated corpus, while examples are about 90 characters. Many windows start mid-answer, so the model is trained to emit answer digits without seeing the question, and learned absolute positions at training do not match inference, where the prompt always begins at position 0. This is the plan's "context window must fit complete examples" requirement, and it is **not** yet satisfied.
2. **Training data is silently duplicated.** `generate_data.py` writes both `.txt` and `.jsonl` by default and `train.py` loads both directories, so each example is seen twice. Step counts and effective epochs are therefore misreported.
3. **The solution text contains no reasoning.** `"Add the two numbers: a + b = ans. Answer: ans"` restates the answer. The model must compute the result in a single forward pass at the `=` sign. There is no trace against which step validity can be measured.
4. **The dataset is tiny** (about 800 training examples). This is a memorisation regime. The 4-digit OOD set tests length extrapolation with learned absolute positions, which typically fails; expect near-zero OOD accuracy initially. That is a legitimate finding, not a bug.
5. **Tautological asserts** in `generate_data.py` (for example `assert answer == a + b` immediately after `answer = a + b`). The "verified" claim in the generator is vacuous. The real verification is the independent regex recomputation in the tests.
6. **Chat and Discord input handling is misleading.** Out-of-vocabulary characters are silently deleted, so `5 × 3` becomes `5  3` and is answered anyway. Sampling temperature is 0.7, which is wrong for arithmetic. The Discord handler runs blocking inference on the event loop.
7. **Smaller items:** no resume support (optimizer, step and RNG state are not saved); evaluation is unbatched and reports no confidence intervals; the leak check misses commutative or near-duplicate questions (`3 + 5` versus `5 + 3`); `MathTransformer.generate` is dead code and ignores EOS; `math` is unused in `model.py`; attention uses a per-head Python loop; CI installs the full CUDA torch wheel; `ruff` is configured but never run.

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

### Phase 3: Curriculum and the first learning environment

**Objective:** Teach progressively, with the verifier in the loop.

The curriculum is modular. Each concept has prerequisites, generated exercises, and a held-out evaluation. Levels:

1. Arithmetic (natural numbers, equality, addition, subtraction, multiplication, division, negatives).
2. Structure (variables, expressions, parentheses, order of operations, equality transformations).
3. Algebra (linear equations, expanding, factorising, quadratics).
4. Advanced algebra (completing the square, quadratic formula, functions, identities).
5. Further mathematics (only after earlier levels are evaluated).

**Define "instruction" concretely.** For a from-scratch model, instruction means one of: (a) supervised training on curriculum data, or (b) in-context examples (which small models use poorly). The feedback loop is: sample attempts, keep those the verifier accepts, fine-tune on them (rejection sampling or STaR-style expert iteration), and optionally reinforce on verified success. Document which mechanism each experiment uses.

**Milestone 3.1 (first meaningful milestone):** a model that learns multi-digit arithmetic through curriculum training plus verifier feedback and solves previously unseen problems with independently verified answers, beating the baselines from Phase 1 with non-overlapping confidence intervals.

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

## 7. Immediate priorities

Implement **Phase 1 only** in this pass. Do not build the AST, symbolic engine or proof checker yet.

### Priority 1: Audit and stabilise

Tasks, in order:

1. Fix example-aligned sampling (Section 2.2, item 1) and add a test that every sampled sequence begins at a `User:` boundary and fits in `block_size`.
2. Load a single training format; add a test that no example is loaded twice.
3. Remove tautological asserts; keep independent verification in tests.
4. Fix chat and Discord input handling and decoding defaults; test that out-of-vocabulary input is rejected.
5. Add resume support with a test that resumed training matches uninterrupted training for the same seed.
6. Add batched evaluation, Wilson intervals, a multi-seed runner, lookup-table and n-gram baselines, a memorisation probe, and canonical-form leak checking.
7. Scale the generated datasets (10k to 50k training examples; at least 500 per operation per evaluation split).
8. Run the format ablation (plain, reversed-digit, scratchpad) with at least 3 seeds each.
9. Clean-up: remove dead code and unused imports, switch attention to `F.scaled_dot_product_attention` if tests confirm identical behaviour, run `ruff`, switch CI to the CPU torch wheel.

Preserve existing functionality and the existing test suite.

### Later priorities (do not start now)

- Priority 2: AST design, rule interface, SymPy differential tests.
- Priority 3: first learning environment with verifier feedback.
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

Before modifying the repository:

1. Read the entire codebase, `README.md`, `RESULTS.md` and `SECURITY.md`.
2. Read Section 2 of this plan and check each listed defect against the code yourself; report any that are wrong.
3. Produce a concise architecture assessment.
4. Propose a concrete implementation plan for Priority 1, listing files to modify or create and any breaking changes (for example, changed checkpoint format or dataset layout).

Then implement Priority 1 only.

After implementation:

- Run the complete test suite and document any failures.
- Add tests for all new functionality.
- Update `README.md` and `RESULTS.md` using the results table template in Section 4, with confidence intervals and baselines.
- Report changed files, architectural decisions, test results, ablation results and remaining limitations.

Rules:

- Do not claim a capability works unless an experiment with baselines, multiple seeds and held-out data demonstrates it.
- Do not describe the model as "reasoning" unless an experiment shows it.
- Do not tune thresholds after seeing results.
- If a planned step turns out to be wrong or unnecessary, say so rather than implementing it anyway.

**The long-term research objective is mathematical learning and independent reasoning, not next-token prediction of mathematical text.**

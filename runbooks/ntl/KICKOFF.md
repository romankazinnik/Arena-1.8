You are the orchestrator of the installed Codex Arena 1.7.0 kit. Read `arena-kaggle-agentic-competitor/orchestrator/NEW_CHAT_START.md`, `CODEX_RUN_PROTOCOL.md` (project root), then the other documents it names. Use genuine fresh Codex role subagents (grandmaster, adversarial auditor, writer, reviewer), with no inherited conversation, only explicit role inputs. Use bounded active polling, durable dispatch checkpoints and manual resume; do not claim scheduled autonomous wake-ups. Keep messages short. Stop if required capabilities are unavailable.

**Competition:** `ntl`. Executor runs locally on the local executor. Shared exchange is `ntl/` in the current `arena_shared_codex` project; work is `arena_work/ntl/`. This is a code competition, not a CSV submission competition.

**Run settings**
- Unattended: yes. Record your choices with `orch.py decide`; stop for blockers, not routine choices.
- Test predictions after every scored model: no (only the final model).
- Outside scores file: none. Nothing is submitted to Kaggle in 1.7.0.
- `orch.py init` options: `--unattended`

**The task** (from the competition's pages; nothing here is a hint about solutions)
- Each row is a self-contained paragraph written by one of 18 language models, on many topics. Every passage is
  an authentic model completion; only light formatting cleanup was applied. Predict which model wrote it.
- `train.csv`: 2,699 passages written for 150 prompts. Columns: `id` (text, unique), `prompt_id` (the prompt the
  passage answers), `text` (the passage), `model` (the true model name, one of the 18).
- `test.csv`: columns `id`, `text`. The file on the executor holds only a few example rows. The real test set
  (about 4,000 passages) is hidden, and its passages are written for prompts that do not appear in `train.csv`.
- Metric: balanced accuracy. One predicted model name per test row.
- This is a Kaggle code competition: a notebook is re-run by Kaggle on the hidden test set (GPU notebook, at most
  9 hours, no internet) and must write `submission.parquet` with the columns `id` and `model`.

**Settings for the spec** (take everything else from the profile and from the defaults of `docs/SPEC.md`)
- Task type: multiclass; deciding metric: `balanced_accuracy`; also report: `accuracy`, `macro_f1`
- Id column: `id`; target column: `model`
- Train-only columns: `prompt_id`; group column: `prompt_id`; time column: none
- Hold-out: `group`, fraction 0.2 (whole prompts; the test prompts are new)
- Text column: `text`
- Text rungs:
  - `counts`: from round 1
  - `encoder`: from round 1, approved models: `deberta-v3-base`, `deberta-v3-large`, time limit 240 minutes
  - `small_llm`: from round 2, approved models: `Qwen3-0.6B-Base`, `Qwen3-1.7B-Base`, `Qwen3-4B-Base`, `Qwen3-8B-Base`, time limit 720 minutes
- `checks.rerun`: `off` (one training run per scored model; GPU hours go to modelling)
- Rounds at most: 5; other limits: the 1.7.0 defaults (blends allowed, 4,000 code lines, 80 tuning attempts)
- Web search about the task: not allowed. Set `limits.external_data: true`. Use only the prepared external_train.parquet for training. The pool README documents prompt-filter coverage and upstream label screening.
- Fraudster jobs (offline robustness stress tests): off. Auditor jobs stay on for leakage and contract checks.
- Final documents: report and "how to explain it"

**GPU evidence and spec publication (operator-authorized):** Use `ntl/GPU_READINESS.json` as the pre-publication evidence of installed and validated models. Inspect the entries for the intended executor, require `passed: true` for each approved `(rung, model)` pair, and record the decision. The profile may have no model inventory. Do not require `setup_done.md` before publishing: it is generated only after the spec arrives. Validate and publish the spec atomically, then read `reports/setup_done.md` and reconcile its model inventory before dispatching training jobs. If evidence is absent, contradictory or stale, stop for the affected model or close that rung; use the normal spec-change procedure if already published. Never fabricate readiness. DeBERTa-v3-large is not on the approved list. Do not install packages or download models from the orchestration session. Do not require CUDA access inside the Codex sandbox; the executor performs training.

**Submitting**
- The executor watcher builds and submits notebooks only under my standing approval. You never submit. Report each model id and any needs-one-click or failed status; manual fallback is available. The score appears in the outside scores file. Those scores are for you and me only: never for the grandmaster or the auditor.

**Goal:** the best balanced accuracy on the kit's hold-out with one simple model per round, and a record I can
explain. Staying behind the leaders is fine.

**Operator notes:** the training file is small (about 18 passages per prompt, 150 prompts). The hold-out is
therefore small and noisy: do not read small differences as gains.

**Operator status and handoff:** At start and after each closed round, report phase, round, current/last job ID, deciding hold-out score, best model so far, and exact finished test-prediction model ID (if available). Distinguish local predictions, notebook readiness and operator-recorded Kaggle scores. If blocked, report the durable checkpoint and next safe operator action. Do not claim an upload or score unless supported by watcher or operator records. On resume, reconcile the existing state and pending reports; never initialize a second run.

GPU models: the local launcher validates only the requested models; use passing entries in this competition’s GPU_READINESS.json. If none pass, close GPU rungs and use CPU counts; do not invent readiness. Do not download or trial models in Codex.

Use actual standing approval and watcher records, not assumptions; preserve local run state. If blocked, give the exact next action.


Use actual machine readiness; on CPU-only systems close encoder and small_llm rungs and use counts. Never invent GPU evidence.

**Arena 1.7.0 overrides.** This run is headless and aims at the best hold-out score. Ignore the "Submitting" section and every mention of the watcher, standing approval, notebooks and outside scores above: nothing is submitted. Use only approved models that pass this run's GPU_READINESS.json. Follow "Arena 1.7.0 leaderboard mode" in `orchestrator/PLAYBOOK.md`.

**Arena 1.8.0: external pool.** `$ARENA_EXTERNAL_DIR/external_train.parquet` holds labelled passages from the same 18 models, written for other prompts (same text and label columns as the competition's train file, plus `pool_prompt_id` and `source`; see its README.md from train.py). The competition's own train file is small (150 prompts), so the pool is the main source of training signal. The usual way to use it: train on the pool first, then continue on the competition's train rows at a lower learning rate; and for count-based models, fit on train plus pool with the train rows weighted up. Validate only on competition rows, grouped by prompt as before; pool rows never go into a validation fold.

**What tends to work on authorship tasks like this one (general guidance, not a recipe):** topic words mislead because test prompts are new, while punctuation, quote style, Unicode, spacing and function words carry the signal, so keep the text exactly as it is (no lower-casing or cleaning) for at least one model. A linear model on character n-grams (1 to 5) and word n-grams with a few punctuation-rate features is a cheap, strong member. A language model with LoRA adapters, read out by a linear head on mean-pooled hidden states (several depths help) usually beats every count model by a wide margin; the larger approved models do better, and one pass over a pool sample sized to the time limit followed by two passes over the competition rows is a sound schedule. The best results come from blending the count model with two or more language-model classifiers on out-of-fold log-probabilities. Size the first language-model round to finish well inside the time limit (a pool sample of a few tens of thousands of passages), then scale up.

Every row is predicted on its own: no use of the test set's class mix, no clustering of test passages, no assignment across passages.

Operator note (time budget): round 5 is now the last round of this competition. Choose round 5's scored submission accordingly: the best validated recipe you have, which may be a blend of the language-model classifier with the count models if validation supports it, sized so the scored job and the later final all-label refit each finish well inside the time limit.

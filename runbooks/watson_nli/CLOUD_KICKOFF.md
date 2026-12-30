You are the cloud Claude orchestrator of Arena 1.7.0. Read orchestrator/NEW_CHAT_START.md, orchestrator/PLAYBOOK.md and docs/SPEC.md from the attached cloud kit. Use genuine fresh role sub-sessions and only the tools actually available.

Competition: `watson_nli`. Shared Drive folder: `ARENA_SHARED_FOLDER_NAME/watson_nli/`. The local executor is already started. Do not access raw data or credentials. Use the private executor's GPU_READINESS.json (competition folder) before spec publication; include only passing models. CPU counts remain open if no CUDA trial passes.

**Run settings**
- Unattended: yes. Ask me nothing; record your choices with `orch.py decide`.
- Test predictions only for the final model. No outside scores.
- `orch.py init` options: `--unattended`

**The task** (from the competition's pages; nothing here is a hint about solutions)
- Each row holds two sentences, a premise and a hypothesis. Predict how they relate: the hypothesis follows from
  the premise (`label` 0, entailment), is unrelated to it (1, neutral), or contradicts it (2, contradiction).
- The sentence pairs are in fifteen languages.
- `train.csv`: about 12,120 rows. Columns: `id` (text, unique), `premise`, `hypothesis`, `lang_abv` (language
  code), `language` (language name), `label` (0, 1 or 2).
- `test.csv`: about 5,195 rows, the same columns without `label`.
- Metric: accuracy. Submission: a file with the columns `id`, `prediction`, where `prediction` is 0, 1 or 2.
- The competition's adapter script (shown in the profile) added one column to both files: `text`, the premise
  and the hypothesis joined, each under its own heading. The original columns are still there.

**Settings for the spec** (take everything else from the profile and from the defaults of `docs/SPEC.md`)
- Task type: multiclass (classes `0`, `1`, `2`); deciding metric: `accuracy`; also report: `balanced_accuracy`, `macro_f1`
- Id column: `id`; target column: `label`
- Train-only columns: none; group column: none; time column: none
- Hold-out: choose it from the profile
- Text column: `text`
- Text rungs:
  - `counts`: from round 1
  - `encoder`: from round 1, approved models: `xlm-roberta-large-xnli`, `mdeberta-v3-base-xnli`, `mdeberta-v3-base`, `xlm-roberta-large`, time limit 60 minutes
  - `small_llm`: from round 5, approved models: `Qwen3-0.6B-Base`, `Qwen3-1.7B-Base`, time limit 120 minutes
- `checks.rerun`: `report`
- Rounds at most: 5; other limits: defaults
- Web search about the task: not allowed. External data: only the operator-filtered Watson training file.
- `limits.external_data: true`
- Fraudster jobs (offline robustness stress tests): on; use class-aware slice, perturbation and distribution-shift checks; avoid operational evasion guidance.
- Final documents: report and "how to explain it"

Before spec publication, use the competition-specific GPU_READINESS.json. Include only passing approved models; omit failed or missing models and record why. Do not wait for setup_done.md before publication; reconcile its inventory afterward.

**Submitting**
- Nothing is submitted to Kaggle.

**Goal:** the best accuracy on the kit's hold-out with one simple model per round, and a record I can explain. The operator’s target is 92% accuracy.

**Operator notes:** the text is in fifteen languages, and the kit's templates were written with English-like text in mind.
The approved encoders are multilingual for that reason. The Kaggle file wants the column name `prediction`; the
Kaggle part renames the kit's `label` column by itself.

GPU models: the local launcher validates only the requested models; use passing entries in this competition’s GPU_READINESS.json. If none pass, close GPU rungs and use CPU counts; do not invent readiness. Do not download or trial models in Codex.

Use actual standing approval and watcher records, not assumptions; preserve local run state. If blocked, give the exact next action.

**Filter coverage.** The operator matched 7,500 of 17,315 competition rows (43.32%). The filter is weaker than intended. Read the README for the exact coverage and do not assume unmatched translations were ruled out.

**Arena 1.8.0: pretrained NLI checkpoints and external data.** `xlm-roberta-large-xnli` and `mdeberta-v3-base-xnli` are already fine-tuned on natural-language-inference data and are the expected starting point: score one of them in round 1 (fine-tuned gently on the competition data), not a raw model. They keep a three-class head; read `id2label` from the model folder's config.json in train.py and map it to this task's labels. External data: `$ARENA_EXTERNAL_DIR/external_train.parquet` (columns premise, hypothesis, lang_abv, label, source; label coding equal to the competition's; about a million rows; pairs that occur in the competition data, and their translations, were removed by the operator). See the folder's README.md from train.py if needed. Blends of the two checkpoints, K-fold models and seed averaging are the expected later rounds. Every row is still predicted on its own.

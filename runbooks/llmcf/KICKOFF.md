You are the local Codex orchestrator of Arena 1.7.0. Read `arena-kaggle-agentic-competitor/orchestrator/NEW_CHAT_START.md`, `CODEX_RUN_PROTOCOL.md` and the documents they name. Use genuine isolated-context role agents, durable checkpoints and bounded active polling. Never reinstall or use Drive.

**Competition:** `llmcf`. The executor runs on the local executor; the local exchange is `llmcf/` and work is `arena_work/llmcf/`.

**Run settings**
- Unattended: yes. Ask me nothing; record your choices with `orch.py decide`.
- Test predictions after every scored model: no (only the final model).
- Outside scores file: none. Nothing is submitted to Kaggle in 1.7.0.
- `orch.py init` options: `--unattended`

**The task** (from the competition's pages; nothing here is a hint about solutions)
- Each row is one head-to-head comparison from a chatbot arena: a user wrote one or more prompts, two language
  models answered, and the user chose the better answer or called it a tie. Predict the user's choice.
- `train.csv`: about 57,000 rows. Raw columns: `id` (whole number, unique), `model_a`, `model_b` (the names of the
  two models; training file only), `prompt`, `response_a`, `response_b` (each a conversation, stored as a JSON
  list of turns), and three 0/1 columns `winner_model_a`, `winner_model_b`, `winner_tie`, exactly one of them 1.
- `test.csv`: columns `id`, `prompt`, `response_a`, `response_b`. The file on the executor holds only a few
  example rows. The real test set (about 25,000 rows) is hidden.
- Metric: multiclass log loss on the three predicted probabilities.
- This is a Kaggle code competition: a notebook is re-run by Kaggle on the hidden test set (CPU or GPU notebook,
  at most 9 hours, no internet) and must write `submission.csv` with the columns `id`, `winner_model_a`,
  `winner_model_b`, `winner_tie`.
- The competition's adapter script (shown in the profile) changed both files, row by row: the three 0/1 columns
  became one column `winner` whose value is the name of the column that was 1, and one column `text` was added:
  the three conversations decoded to plain text and joined, each under its own heading. The original text columns
  are still there. The notebook runs the same script on the hidden test file.

**Settings for the spec** (take everything else from the profile and from the defaults of `docs/SPEC.md`)
- Task type: multiclass (classes `winner_model_a`, `winner_model_b`, `winner_tie`); deciding metric:
  `neg_log_loss` (one probability per class); also report: `accuracy`, `macro_f1`
- Id column: `id`; target column: `winner`
- Train-only columns: `model_a`, `model_b`; group column: none; time column: none
- Hold-out: choose it from the profile
- Text column: `text`
- Text rungs:
  - `counts`: from round 1
  - `encoder`: from round 1, approved models: `deberta-v3-base`, `deberta-v3-large`, time limit 480 minutes
  - `small_llm`: from round 2, approved models: `Qwen3-0.6B-Base`, `Qwen3-1.7B-Base`, `Qwen3-4B-Base`, `Qwen3-8B-Base`, time limit 900 minutes
- `checks.rerun`: `off` (one training run per scored model; GPU hours go to modelling)
- Rounds at most: 8; other limits: the 1.7.0 defaults (blends allowed, 4,000 code lines, 80 tuning attempts)
- Web search about the task: not allowed. External data: not allowed.
- Fraudster jobs (offline robustness stress tests): off. Auditor jobs stay on for leakage and contract checks.
- Final documents: report and "how to explain it"

Before spec publication, use the competition-specific GPU_READINESS.json. Include only passing approved models; omit failed or missing models and record why. Do not wait for setup_done.md before publication; reconcile its inventory afterward.

**Submitting**
- With the watcher: this is a code competition, and the Kaggle part's watcher on the executor builds, uploads and
  submits the notebook of each round's `test_predictions` job and of the final model under my standing yes. You
  never submit. The scores appear in the outside scores file; they are for you and me only, never for the
  grandmaster or the auditor.
- If a line of the outside scores file starts with `needs one click` or `failed`, give me that line word for word
  in your next message and go on with the run.

**Goal:** the best log loss on the kit's hold-out with one simple model per round, and a record I can explain. Staying behind the leaders is fine.

**Operator notes:** the executor has one NVIDIA GPU with 10 GB. The training file is about twenty times larger than the
test file the executor sees, and the texts are long: the time limits of the GPU rungs are 480 and 900 minutes for
that reason. On Kaggle the finished model must predict about 25,000 hidden rows inside the notebook's 9 hours.

GPU models: the local launcher validates only the requested models; use passing entries in this competition’s GPU_READINESS.json. If none pass, close GPU rungs and use CPU counts; do not invent readiness. Do not download or trial models in Codex.

Use actual standing approval and watcher records, not assumptions; preserve local run state. If blocked, give the exact next action.


Use actual machine readiness; on CPU-only systems close encoder and small_llm rungs and use counts. Never invent GPU evidence.

**Arena 1.7.0 overrides.** This run is headless and aims at the best hold-out score. Ignore the "Submitting" section and every mention of the watcher, standing approval, notebooks and outside scores above: nothing is submitted. Use only approved models that pass this run's GPU_READINESS.json. Follow "Arena 1.7.0 leaderboard mode" in `orchestrator/PLAYBOOK.md`.

**Arena 1.8.0 guidance for a pairwise-preference task (general, not a recipe).** The signal is in the two responses much more than in the prompt, and long conversations are the norm, so how the text is cut matters: give each response its own token budget and keep the beginning and the end of each rather than truncating the whole conversation from the right. A large language model with LoRA adapters and a three-way head, trained for about one pass over the full training set with the longest context the GPU allows, is the strong single model here; count models and small encoders are far behind and are worth one early round at most. Train with the two responses in random order (swap A and B and swap the label) and predict by averaging both orders for every row; that is per-row and allowed. Calibrate: the metric is log loss, so check temperature scaling on cross-validation. Plan the first language-model round on a subsample that finishes in a third of the time limit, measure seconds per step, then size the full run to the limit. Later rounds: more context, a second seed or a second model size, and a blend on out-of-fold probabilities.

Operator note (time budget): the current round is now the last round of this competition. Choose its scored submission accordingly: the best validated recipe you have, sized so the scored job and the later final all-label refit each finish well inside the time limit. If it does not beat the best eligible earlier round, the selection rule will keep that earlier round.

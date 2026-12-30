# Arena 1.8.0

This source release is Arena 1.7.0 patched to 1.8.0. The kit still identifies itself internally as 1.7.0.

- 1.7.1 — GPU readiness trials retry with smaller batches, templates honor the batch divisor, and 4-bit language-model training enables gradient checkpointing, including the corrected checkpoint call.
- 1.7.2 — Large encoders freeze word embeddings when memory is tight, and readiness trials support a batch divisor of 16.
- 1.7.3 — The grandmaster prompt and playbook guide teams to try different model families and measure complementary errors when scores plateau.
- 1.7.4 — The referee validates each approved checkpoint in a blend, and templates resolve each member of a multi-model declaration separately.
- 1.8.0 — The orchestration brief and grandmaster prompt support task-pretrained checkpoints and permitted external training data. The Watson NLI runbook uses three-class readiness checks.

The packaged CLI and manager include the local external-directory forwarding and discovery fixes. The Name That LLM and LLM Classification Finetuning runbooks include their revised time limits.

## Kaggle public leaderboard results on 29 December 2026

| Competition | Public score |
| --- | ---: |
| Contradictory, My Dear Watson | 0.92954 |
| Name That LLM | 0.541 |
| LLM Classification Finetuning | 0.91379 |

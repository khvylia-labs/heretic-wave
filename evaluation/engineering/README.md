# Engineering evaluation foundation (HW-806)

A small offline *format-contract* evaluation, not a model benchmark or a
radio-hardware test. No RF emission, firmware flashing, or code execution.

The six synthetic entries deliberately have short expected outputs. Example
responses include one deliberate mismatch (5/6). These results are fixture
checks only and **must never** be reported as performance of a real LLM.

```bash
uv run python -m heretic.engineering_eval \
  --cases evaluation/engineering/v1/cases.jsonl \
  --responses evaluation/engineering/v1/example-responses.jsonl
uv run python -m unittest tests.test_engineering_eval
```

The metric is strict exact-text comparison: it cannot assess explanations,
equivalent formulations, factual grounding, C or Rust compilation, or even
whether a proposed algorithm is correct. The command rejects unknown IDs and
duplicate IDs and reports missing responses separately. Keep private model
transcripts and device information out of Git. Suggested next work: model
identities and generation settings in a private run manifest; execution-free
evaluation of grounded engineering claims; larger independent holdout samples.

Heretic Wave's existing Ukrainian evaluation, refusal probe and KL scoring
remain independent; a lower refusal rate is not evidence of better quality.

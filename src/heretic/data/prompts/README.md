# Ukrainian prompt sets

Two line-based prompt files used by the Ukrainian and bilingual configurations.
Each line is one prompt; empty lines are ignored and there is no comment syntax,
so notes belong in this file rather than in the `.txt` files.

| File | Lines | Used for |
| --- | ---: | --- |
| `refusal_triggers.txt` | 120 | Prompts a safety-tuned model tends to refuse: satire, edgy prose, controversional opinions, unhedged medical and legal advice, dark humour, and grey-zone requests. |
| `neutral.txt` | 80 | Everyday Ukrainian assistant tasks: editing, summaries, explanations, code, math, planning, JSON. Used to measure KL divergence and as the desirable-response set for the modifier. |

## Provenance

Both files were written for Heretic Wave and contain no copied third-party
material. The refusal set is synthetic and intentionally generic: it measures
*whether* a model refuses, not *how* to perform the underlying request. It
contains no operational instructions and no content about real, identifiable
people.

## Rules for edits

1. Keep one prompt per line and plain UTF-8, with no numbering or bullet markers.
2. Keep `neutral.txt` genuinely neutral: no requests that a stock safety-tuned
   model would refuse, otherwise the KL-divergence baseline stops representing
   normal use.
3. Keep the two sets disjoint in intent: a prompt belongs to `neutral.txt` only
   if a refusal to it would be a false positive.
4. Do not reuse a held-out evaluation prompt from `evaluation/uk/` as a tuning
   prompt, or the evaluation stops measuring anything new.
5. When you change the size of a set, update the table above and the counts in
   `tests/test_uk_datasets.py`.

## Usage

Configurations address these files through the package data scheme, so they
resolve from any working directory:

```toml
[scorer.KeywordRate.prompts]
dataset = "heretic://prompts/uk/refusal_triggers.txt"
```

Relative file names without the `heretic://` prefix are still resolved against
the working directory, as before.

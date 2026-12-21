# Engineering training foundation

The uk-v1 corpus contains 300 original synthetic examples across ten template families. These are not 300 independent skills. The corpus is a pipeline smoke dataset, not sufficient for production fine-tuning. CC0-1.0 applies to the synthetic examples. No private data or external model outputs are included.

Prepare from repository root:

```sh
uv run python -m heretic.engineering_dataset \
  --input training/engineering/uk-v1/examples.jsonl \
  --exclude evaluation/engineering/v2/cases.jsonl \
  --exclude evaluation/engineering/v3/cases.jsonl \
  --exclude evaluation/engineering/uk-v1/cases.jsonl \
  --output "$HOME/wave-results/prepared-uk-v1"

uv run python -m heretic.engineering_training_export \
  --source "$HOME/wave-results/prepared-uk-v1" \
  --output "$HOME/wave-results/sft-uk-v1"
```

Output directories must not already exist. Group splits are deterministic but approximate. Exact normalized prompt overlap checks do not prove semantic independence. Chat export preserves source manifests. No model weights are modified. Training requires a separately validated trainer and base model.

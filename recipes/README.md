# Official `model1` Recipes

Canonical, reproducible YAML configs representing the official training path for `model1`.

- Every recipe in `recipes/` is schema-validated automatically by `tests/test_recipes.py`.
- Exploratory sweeps belong in [`experiments/`](../experiments/) until proven.
- Published model checkpoints & tokenizers live on Hugging Face at [`https://huggingface.co/OSAILABS`](https://huggingface.co/OSAILABS).

## Starter Hardware Recipes
- [`model1_nano_p150a/pretrain.yaml`](model1_nano_p150a/pretrain.yaml) — ~150M-param starter run aligned to Tenstorrent Blackhole `p150a` (32 GB GDDR6, tile-aligned dims)
- [`model1_small_blackwell/pretrain.yaml`](model1_small_blackwell/pretrain.yaml) — ~500M-param starter run targeting RTX PRO 6000 Blackwell (96 GB GDDR7)
- [`model1_small_tpu/pretrain.yaml`](model1_small_tpu/pretrain.yaml) — ~1B-param starter run targeting a Google TPU slice (MXU-aligned dims, FSDP+TP)

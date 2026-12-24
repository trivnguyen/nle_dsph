# Tutorials

| notebook | question |
|---|---|
| `00_nle_frontend.ipynb` | How do I train a model and sample a posterior from it? |
| `01_nle_internals.ipynb` | What do those four API calls do? |

Start with `00`. `01` is for changing something the API does not expose.
Its last cell maps each step onto the `api` call that replaces it.

Run from this directory, with the `torch` venv.

`example_config.py` is the documented config, with a comment on every
field. `CONFIG.md` has the same notes as tables. Copy `example_config.py`
and strip the comments to make a config of your own.

The batch equivalents are in `scripts/`: `train_nle.py` for training
(same config file, same run directory) and `diagnostics/` for the test
scripts.

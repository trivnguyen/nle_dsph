# Config reference

Every field of `example_config.py`, grouped. The config file carries the
same notes as comments. Fields read with `config.get(...)` may be left out.
They are marked OPTIONAL in `example_config.py`.

**Seeds.**

| field | what it does |
|---|---|
| `seed_data` | the train/val split, and the normalization measured from it |
| `seed_training` | weight initialization and batch shuffling |

Val losses are comparable only at the same `seed_data`. Changing
`seed_training` alone measures optimizer noise.

**Data.** Shards are read from `<data_root>/<data_name>/data.<i>.h5` for
`i` in `range(init, init + num_datasets)`.

| field | what it does |
|---|---|
| `data_root`, `data_name`, `num_datasets`, `init` | which shards to read |
| `labels` | the inferred parameters, **in the order the flow sees them** |
| `cond_labels` | the measured galaxy properties |
| `train_frac` | fraction of *galaxies* (not stars) used for training |
| `num_workers` | DataLoader workers, 0 for the main process |
| `data_on_device` | load the whole dataset onto the GPU and batch by indexing |
| `max_val_galaxies` | cap on the number of validation galaxies |
| `deterministic_val` | freeze one projection and noise draw for validation |

Posterior columns, prior boxes and corner-plot axes follow the `labels`
order, so a saved posterior is tied to it.

**Bookkeeping.** Checkpoints and the config snapshot go to
`<workdir>/<wandb_project>/<run id>/`.

| field | what it does |
|---|---|
| `workdir` | where run directories are created |
| `wandb_project`, `entity`, `name`, `tags` | wandb bookkeeping |
| `debug` | `True` disables wandb |
| `checkpoint` | resume from this checkpoint |
| `reset_optimizer` | `True`: load the weights only and restart the optimizer and LR schedule (fine-tuning). `False`: continue the run where it stopped |
| `save_top_k` | how many best-val checkpoints to keep |
| `patience` | stop after this many validations (not epochs) with no improvement |

**Model.** `model.position` sets how the sky position enters:

| `position` | the model is |
|---|---|
| `'target'` | `p(x, y, v \| theta, ...)` |
| `'xy'` | `p(v \| x, y, theta, ...)` |
| `'radius'` | `p(v \| log10 R, theta, ...)` |
| `'radius_angle'` | `p(v \| log10 R, X/R, Y/R, theta, ...)` |

Configs and checkpoints with the old `condition_on_position`,
`condition_on_radius` and `condition_on_angle` flags are still read.

Conditioning on position makes the likelihood independent of any
position-only selection function. Conditioning on `R` also builds in
axisymmetry.

| flow field | what it does |
|---|---|
| `flows.flow_type` | `'spline'` (zuko NSF) or `'maf'` |
| `flows.num_transforms` | number of stacked transforms |
| `flows.hidden_features` | hidden layers predicting each transform |
| `flows.num_bins` | spline bins per transform (`'spline'` only) |
| `flows.activation` | `tanh`, `relu`, `gelu`, `sigmoid`, `identity` |
| `context_embedding.*` | optional MLP over the context before the flow |

**Observation pipeline (`pre_transforms`).** Redrawn for every training
batch, so each epoch sees a new projection and noise draw of every star.

| field | what it does |
|---|---|
| `apply_projection` | project onto a random line of sight |
| `projection_args.use_proper_motions` | keep the two sky-plane velocities too |
| `apply_uncertainty` | draw a sigma for each star and add Gaussian noise |
| `uncertainty_args.distribution_type` | distribution of sigma, see below |
| `uncertainty_args.vel_idx` | velocity column to perturb (0 = `v_los`) |
| `uncertainty_args.low_range`, `width_range` | the sigma range, km/s |

`distribution_type` is `'uniform'`, `'gaussian'`, `'jeffreys'`,
`'gamma'`, `'uniform_varied'` or `'jeffreys_varied'`. `'jeffreys'` is
log-uniform in sigma. The `_varied` forms redraw the distribution's range
for each galaxy.

The pipeline is not applied at inference.

**Optimizer, schedule and loop.**

| field | what it does |
|---|---|
| `optimizer.name`, `lr`, `weight_decay` | `'AdamW'` or `'Adam'` |
| `scheduler.name` | `'WarmUpCosineAnnealingLR'`, `'CosineAnnealingLR'`, `'ReduceLROnPlateau'` |
| `scheduler.decay_steps` | length of the cosine decay in steps, normally equal to `num_steps` |
| `scheduler.warmup_steps` | linear warm-up from 0 |
| `scheduler.eta_min` | **a multiplier on `lr`, not an absolute LR**: `lr=1e-3`, `eta_min=1e-3` gives a floor of `1e-6` |
| `scheduler.interval` | `'step'` or `'epoch'` |
| `accelerator` | `'gpu'`, `'cpu'` or `'mps'` |
| `train_batch_size`, `eval_batch_size` | batch sizes |
| `num_epochs`, `num_steps` | set exactly one, the other is `-1` |
| `gradient_clip_val` | clip the global gradient norm |
| `val_check_interval` | validate every N steps instead of once per epoch |
| `precision` | `'32-true'` or `'16-mixed'` |
| `matmul_precision` | `'highest'` (default) or `'high'` (TF32) |

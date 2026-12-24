"""Production NLE on 8p_ZhaoPlumCOM_v4.

Models p(v_los | log10 R, theta, log r_half, sigma_v) with the
architecture of nle_8p_v4.py (4 x [128, 128] spline transforms, 8 bins,
context MLP to 64).

Differences from nle_8p_v4.py
  data      20 -> 57 shards (5.48M galaxies, 540M stars),
            train_frac 0.98
  batch     4096 -> 16384
  steps     100k -> 500k (~15 epochs)
  val       deterministic held-out set capped at 50k galaxies, checked
            every 10k steps
"""

import os

from ml_collections import ConfigDict


def get_config():
    config = ConfigDict()
    config.seed_data = 213189751
    config.seed_training = 792139710

    config.data_root = os.path.expanduser(
        '~/scratch/dsph/sims/training/datasets')
    config.data_name = '8p_ZhaoPlumCOM_v4'
    config.num_datasets = 57
    config.init = 0
    config.labels = (
        'dm_alpha', 'dm_beta', 'dm_gamma', 'dm_log_rdm', 'dm_log_rho0',
        'df_beta0', 'df_log_ra',
    )
    config.cond_labels = ('stellar_log_rstar_kpc',)
    config.train_frac = 0.98
    config.max_val_galaxies = 50_000   # cap on the validation split
    config.deterministic_val = True    # fixed projection and noise
    config.data_on_device = True       # whole dataset on GPU, batches
                                       # gathered by index
    config.num_workers = 0

    config.workdir = os.path.expanduser(
        '~/scratch/dsph/models/trained_models/nle')
    config.wandb_project = 'nle_8p_ZhaoPlumCOM_v4'
    config.entity = 'sbi_dsph'
    config.name = 'prod_57sh_A'
    config.tags = ['nle', 'production', '57shards']
    config.debug = False
    # '' = unset (ml_collections cannot override a None field from the
    # command line).
    config.checkpoint = ''
    config.id = ''  # wandb run id to resume into
    config.reset_optimizer = False
    config.enable_progress_bar = True
    config.save_top_k = 3

    config.model = model = ConfigDict()
    model.condition_on_position = True
    model.condition_on_radius = True
    model.flows = ConfigDict()
    model.flows.flow_type = 'spline'
    model.flows.num_transforms = 4
    model.flows.hidden_features = [128, 128]
    model.flows.num_bins = 8
    model.flows.activation = 'tanh'
    model.context_embedding = ConfigDict()
    model.context_embedding.hidden_sizes = [128, 128]
    model.context_embedding.output_size = 64
    model.context_embedding.act_name = 'relu'
    model.context_embedding.batch_norm = False
    model.context_embedding.dropout = 0.0

    # Velocity errors drawn over ~0.01-30 km/s.
    config.pre_transforms = pre_transforms = ConfigDict()
    pre_transforms.apply_projection = True
    pre_transforms.projection_args = {'use_proper_motions': False}
    pre_transforms.apply_uncertainty = True
    pre_transforms.uncertainty_args = {
        'distribution_type': 'jeffreys_varied',
        'vel_idx': 0,
        'low_range': (0.01, 0.1),
        'width_range': (5.0, 30.0),
    }

    config.optimizer = optimizer = ConfigDict()
    optimizer.name = 'AdamW'
    optimizer.lr = 1e-3
    optimizer.weight_decay = 1e-4

    config.scheduler = scheduler = ConfigDict()
    scheduler.name = 'WarmUpCosineAnnealingLR'
    scheduler.decay_steps = 500_000
    scheduler.warmup_steps = 5_000
    scheduler.eta_min = 1e-3           # multiplier: final lr = 1e-6
    scheduler.interval = 'step'

    config.accelerator = 'gpu'
    config.train_batch_size = 16384
    config.eval_batch_size = 65536
    config.num_epochs = -1
    config.num_steps = scheduler.decay_steps
    config.val_check_interval = 10_000  # steps between validation runs
    config.patience = 20               # val checks (= 200k steps) w/o gain
    config.gradient_clip_val = 0.5
    config.matmul_precision = 'highest'  # full-fp32 matmuls (TF32 off)
    # '32-true' or '16-mixed'.
    config.precision = '32-true'
    return config

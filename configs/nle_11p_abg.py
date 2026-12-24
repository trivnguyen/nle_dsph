"""NLE on 11p_ZhaoABGCOM_v2 (Zhao alpha-beta-gamma tracer profile).

Models p(v_los | log10 R, theta, tracer profile, sigma_v) with the
model and schedule of nle_8p_v4_prod.py on 53 shards (5.25M galaxies,
500M stars). theta is the seven Zhao and Osipkov-Merritt parameters.
The tracer's Zhao profile is a condition, not a label, in the order of
the NPE config chebconv_11params_abg_v2.py. stellar_log_rstar_kpc is
the tracer's Zhao scale radius, not the half-light radius.

    ./slurm/train_nle.sh configs/nle_11p_abg.py
"""

import os

from ml_collections import ConfigDict


def get_config():
    config = ConfigDict()
    config.seed_data = 4768732
    config.seed_training = 687765413

    config.data_root = os.path.expanduser(
        '~/scratch/dsph/sims/training/datasets')
    config.data_name = '11p_ZhaoABGCOM_v2'
    config.num_datasets = 53
    config.init = 0
    config.labels = (
        'dm_alpha', 'dm_beta', 'dm_gamma', 'dm_log_rdm', 'dm_log_rho0',
        'df_beta0', 'df_log_ra',
    )
    config.cond_labels = (
        'stellar_log_rstar_kpc', 'stellar_alpha',
        'stellar_beta', 'stellar_gamma',
    )
    config.train_frac = 0.98
    config.max_val_galaxies = 50_000
    config.deterministic_val = True
    config.data_on_device = True
    config.num_workers = 0

    config.workdir = os.path.expanduser(
        '~/scratch/dsph/models/trained_models/nle')
    config.wandb_project = 'nle_11p_ZhaoABGCOM_v2'
    config.entity = 'sbi_dsph'
    config.name = 'prod_53sh_A'
    config.tags = ['nle', 'production', 'abg']
    config.debug = False
    config.checkpoint = ''
    config.id = ''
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
    scheduler.eta_min = 1e-3
    scheduler.interval = 'step'

    config.accelerator = 'gpu'
    config.train_batch_size = 16384
    config.eval_batch_size = 65536
    config.num_epochs = -1
    config.num_steps = scheduler.decay_steps
    config.val_check_interval = 10_000
    config.patience = 20
    config.gradient_clip_val = 0.5
    config.matmul_precision = 'highest'
    config.precision = '32-true'
    return config

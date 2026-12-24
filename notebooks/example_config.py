"""Documented example NLE config.

Copy it and keep only the fields you change. Fields marked OPTIONAL
are read with `config.get(...)` and may be left out.
"""

from ml_collections import ConfigDict


def get_config():
    config = ConfigDict()

    # Seeds. `seed_data` fixes the train/val split and the
    # normalization measured from it. `seed_training` fixes weight
    # initialization and batch shuffling. Val losses are comparable
    # only at the same `seed_data`.
    config.seed_data = 213189751
    config.seed_training = 792139710

    # Data. Shards are read from `<data_root>/<data_name>/data.<i>.h5`
    # for i in range(init, init + num_datasets).
    config.data_root = (
        '/home/jupyter-tvnguyen/scratch/sbi_dsph/training_datasets')
    config.data_name = '8p_ZhaoPlumCOM_v4'
    config.num_datasets = 1
    config.init = 0                       # OPTIONAL, default 0

    # Inferred parameters, in the order the flow sees them. Posterior
    # columns, prior boxes and corner-plot axes follow this order.
    config.labels = (
        'dm_alpha', 'dm_beta', 'dm_gamma', 'dm_log_rdm', 'dm_log_rho0',
        'df_beta0', 'df_log_ra',
    )

    # Measured galaxy properties, passed to the flow as context like
    # `labels`. At inference their prior is the measurement and its
    # error. OPTIONAL: omit for no conditioning.
    config.cond_labels = ('stellar_log_rstar_kpc',)

    # Fraction of galaxies (not stars) used for training.
    config.train_frac = 0.95

    # DataLoader worker processes (0: main process).
    config.num_workers = 0

    # OPTIONAL, default False. Load the whole dataset onto the
    # accelerator and batch by indexing instead of a DataLoader.
    # config.data_on_device = False

    # OPTIONAL. Cap the number of validation galaxies and freeze one
    # projection and noise draw for them.
    # config.max_val_galaxies = 20_000
    # config.deterministic_val = True

    # Bookkeeping and logging. Checkpoints, the normalization and the
    # config snapshot are written to
    # `<workdir>/<wandb_project>/<run id>/`.
    config.workdir = str(
        '/home/jupyter-tvnguyen/scratch/sbi_dsph/trained_models/nle')
    config.wandb_project = 'nle_8p_ZhaoPlumCOM_v4'   # OPTIONAL
    config.entity = 'sbi_dsph'            # OPTIONAL, wandb team
    config.name = None                    # OPTIONAL, wandb run name
    config.tags = ['nle']                 # OPTIONAL

    # True disables wandb (mode='disabled').
    config.debug = False                  # OPTIONAL

    # OPTIONAL. Force 'online' or 'offline' instead of probing whether
    # the wandb API is reachable.
    # config.wandb_mode = 'offline'

    # OPTIONAL. Resume: `checkpoint` is a file name in the run's
    # `checkpoints/` or an absolute path. `reset_optimizer=True` loads
    # the weights and restarts the optimizer and LR schedule. False
    # continues the run where it stopped.
    config.checkpoint = None
    config.reset_optimizer = False

    config.enable_progress_bar = True     # OPTIONAL
    config.save_top_k = 3                 # OPTIONAL, best-val ckpts kept

    # Model
    config.model = model = ConfigDict()

    # condition_on_position (pos) and condition_on_radius (rad) set
    # what the flow models:
    #
    #   pos    rad        model
    #   False  (ignored)  p(x, y, v | theta, ...)
    #   True   False      p(v | x, y, theta, ...)
    #   True   True       p(v | log10 R, theta, ...)
    #
    # condition_on_radius=True requires condition_on_position=True.
    model.condition_on_position = True
    model.condition_on_radius = True

    # Conditional normalizing flow.
    model.flows = ConfigDict()
    # 'spline' (zuko neural spline flow) or 'maf' (masked
    # autoregressive flow).
    model.flows.flow_type = 'spline'
    # Number of stacked transforms.
    model.flows.num_transforms = 4
    # Hidden layers of the network that predicts each transform's
    # parameters from the context.
    model.flows.hidden_features = [128, 128]
    # Spline bins per transform ('spline' only).
    model.flows.num_bins = 8
    # 'tanh', 'relu', 'gelu', 'sigmoid' or 'identity'.
    model.flows.activation = 'tanh'

    # OPTIONAL. MLP over the concatenated context before the flow.
    model.context_embedding = ConfigDict()
    model.context_embedding.hidden_sizes = [128, 128]
    model.context_embedding.output_size = 64   # what the flow receives
    model.context_embedding.act_name = 'relu'
    model.context_embedding.batch_norm = False
    model.context_embedding.dropout = 0.0

    # Observation pipeline, redrawn for every training batch. Not
    # applied at inference.
    config.pre_transforms = pre_transforms = ConfigDict()

    # Project onto a random line of sight.
    pre_transforms.apply_projection = True
    # False keeps only v_los. True also keeps the two sky-plane
    # velocity components.
    pre_transforms.projection_args = {'use_proper_motions': False}

    # Draw a measurement sigma, add Gaussian noise to that velocity
    # component, and pass sigma to the flow as context. False trains
    # the noiseless p(v_true | ...), used with `vel_error=None`.
    pre_transforms.apply_uncertainty = True
    pre_transforms.uncertainty_args = {
        # 'uniform', 'gaussian', 'jeffreys' (log-uniform), 'gamma',
        # 'uniform_varied' or 'jeffreys_varied'. The '_varied' forms
        # redraw the distribution's range for each galaxy.
        'distribution_type': 'jeffreys_varied',
        # Velocity column to perturb (0: v_los).
        'vel_idx': 0,
        # For '_varied': the galaxy's lower sigma bound is drawn from
        # `low_range` and the width from `width_range`, both km/s.
        'low_range': (0.01, 0.1),
        'width_range': (5.0, 30.0),
    }

    # Optimizer and schedule
    config.optimizer = optimizer = ConfigDict()
    optimizer.name = 'AdamW'              # or 'Adam'
    optimizer.lr = 1e-3
    optimizer.weight_decay = 1e-4

    config.scheduler = scheduler = ConfigDict()
    # 'WarmUpCosineAnnealingLR', 'CosineAnnealingLR' or
    # 'ReduceLROnPlateau'.
    scheduler.name = 'WarmUpCosineAnnealingLR'
    # Length of the cosine decay in steps, normally `num_steps`.
    scheduler.decay_steps = 100_000
    # Linear warm-up from 0.
    scheduler.warmup_steps = 2_000
    # Multiplier on `lr`, not an absolute rate: the floor is 1e-6.
    scheduler.eta_min = 1e-3
    # Step the schedule every optimizer 'step' or every 'epoch'.
    scheduler.interval = 'step'

    # Training loop
    config.accelerator = 'gpu'            # 'gpu', 'cpu' or 'mps'
    config.train_batch_size = 4096
    config.eval_batch_size = 8192         # no gradients, so it can be larger

    # Set exactly one of these. The other is -1.
    config.num_epochs = -1
    config.num_steps = scheduler.decay_steps

    # Early stopping after this many validations (not epochs) without
    # improvement in val/loss.
    config.patience = 20

    # Clip the global gradient norm.
    config.gradient_clip_val = 0.5

    # OPTIONAL. Validate every N steps instead of once per epoch.
    # Needed when `num_steps` is shorter than one epoch, since
    # checkpoints are selected on val/loss.
    # config.val_check_interval = 2_000

    # OPTIONAL, default '32-true'. '16-mixed' runs matmuls in fp16
    # under autocast.
    # config.precision = '32-true'

    # OPTIONAL, default 'highest'. 'high' enables TF32 matmuls.
    # config.matmul_precision = 'highest'

    return config

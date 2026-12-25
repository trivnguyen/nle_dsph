"""Train and load NLEs."""

import importlib.util
import json
from pathlib import Path

import pytorch_lightning as pl

from nle_dsph import training
from nle_dsph.nle import NLE
from nle_dsph.transforms import build_transformation

__all__ = [
    'load_config',
    'load_model',
    'train',
]


# Config fields that may be overridden without being declared.
OPTIONAL_FIELDS = frozenset({
    'checkpoint', 'cond_labels', 'debug',
    'deterministic_val', 'enable_progress_bar', 'entity',
    'gradient_clip_val', 'id', 'init', 'matmul_precision',
    'max_val_galaxies', 'name', 'norm_max_stars', 'precision',
    'reset_optimizer', 'save_top_k', 'tags',
    'val_check_interval', 'wandb_mode', 'wandb_project',
})


def load_config(path, **overrides):
    """Load `get_config()` from a config module and apply overrides.

    Args:
        path: Path to a config module defining `get_config()`.
        **overrides: Top-level fields to replace, e.g. `num_steps=2000`.

    Returns:
        The `ConfigDict`.

    Raises:
        KeyError: If an override names neither a declared field nor one
            of `OPTIONAL_FIELDS`.

    Example:
        >>> config = load_config('configs/nle_8p_v4.py', num_steps=2000)
    """
    spec = importlib.util.spec_from_file_location('nle_config', str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = module.get_config()

    for key, value in overrides.items():
        if key not in config and key not in OPTIONAL_FIELDS:
            raise KeyError(
                f'{key!r} is neither a field of {path} nor a known '
                'optional field (api.OPTIONAL_FIELDS)')
        config[key] = value
    return config


def train(config, config_path=None):
    """Train an NLE from a config.

    Args:
        config: Config from `load_config`. With `checkpoint` set,
            training resumes from it with its `norm_dict`.
        config_path: Config file, copied into the run directory, or
            None.

    Returns:
        The run directory, holding `checkpoints/` and
        `config_snapshot.json`.

    Raises:
        RuntimeError: If no checkpoint was written because validation
            never ran within `num_steps`.
    """
    init_seed, fit_seed = training.split_seed(config.seed_training)

    # create working directory with training snapshot
    logger, project_dir = training.create_wandb_logger(config, tag='nle')
    training.save_config_snapshot(config, project_dir, config_path)

    checkpoint_path, norm_dict = training.resume_checkpoint(config, project_dir)

    train_loader, val_loader, norm_dict = training.prepare_data(config, norm_dict=norm_dict)
    pl.seed_everything(init_seed, workers=True)
    pre_transforms = build_transformation(**config.pre_transforms.to_dict())
    model = training.create_model(config, pre_transforms, norm_dict)

    trainer = training.build_trainer(
        config, project_dir, training.create_base_callbacks(config), logger,
        num_train_batches=len(train_loader))

    pl.seed_everything(fit_seed, workers=True)
    training.fit(trainer, model, train_loader, val_loader,
                 checkpoint_path=checkpoint_path,
                 reset_optimizer=config.get('reset_optimizer', False))

    # Lightning can put the checkpoints outside project_dir (with
    # debug=True wandb reports project 'dummy').
    run_dir = Path(trainer.checkpoint_callback.dirpath).parent
    if run_dir != project_dir:
        print(f'[Setup] Checkpoints went to {run_dir}, not {project_dir}; '
              'writing the snapshot there too')
        training.save_config_snapshot(config, run_dir, config_path)

    if not list((run_dir / 'checkpoints').glob('*.ckpt')):
        raise RuntimeError(f'no checkpoint in {run_dir}/checkpoints: validation never ran; '
                           'set config.val_check_interval below num_steps')
    return run_dir


def load_model(run_dir, checkpoint='last.ckpt'):
    """Load a trained NLE and its config snapshot from a run directory.

    Args:
        run_dir: Run directory holding `checkpoints/` and
            `config_snapshot.json`.
        checkpoint: File name inside `<run_dir>/checkpoints`.

    Returns:
        model: The NLE, in eval mode on the CPU.
        config: The config snapshot, as a dict.
    """
    run_dir = Path(run_dir)
    model = NLE.load_from_checkpoint(
        str(run_dir / 'checkpoints' / checkpoint), map_location='cpu',
        pre_transforms=None).eval()
    with open(run_dir / 'config_snapshot.json') as f:
        config = json.load(f)
    return model, config

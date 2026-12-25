"""NLE training helpers: logger, data, model, callbacks, trainer and fit."""

import json
import os
import shutil
import socket
from pathlib import Path

import ml_collections
import numpy as np
import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger

from nle_dsph.data.loaders import prepare_dataloaders
from nle_dsph.data.readers import read_dataset_tensors
from nle_dsph.nle import NLE


def _wandb_server_reachable(timeout: float = 3.0) -> bool:
    """Whether the wandb API answers within `timeout` seconds."""
    try:
        socket.create_connection(('api.wandb.ai', 443), timeout=timeout).close()
        return True
    except OSError:
        return False


def create_wandb_logger(config: ml_collections.ConfigDict, tag: str):
    """Create a WandbLogger for the run, tagged with `tag`.

    Args:
        config: Training config. Without `wandb_mode`, the mode is
            'online' when wandb is reachable, else 'offline'.
        tag: Tag added to `config.tags`.

    Returns:
        The logger and the project directory.
    """
    workdir = Path(config.workdir)
    workdir.mkdir(parents=True, exist_ok=True)

    if config.get('debug', False):
        wandb_mode = 'disabled'
    else:
        wandb_mode = config.get('wandb_mode', None)
        if wandb_mode is None:
            wandb_mode = 'online' if _wandb_server_reachable() else 'offline'
    print(f'[WandB] Mode: {wandb_mode}')

    tags = set(config.get('tags', [])) | {tag}
    logger = WandbLogger(
        project=config.get('wandb_project', 'nle_dsph'),
        name=config.get('name'),
        entity=config.get('entity', None),
        id=config.get('id') or None,
        save_dir=str(workdir),
        log_model='all',
        config=config.to_dict(),
        mode=wandb_mode,
        resume='allow',
        tags=list(tags),
    )
    project_dir = workdir / logger.experiment.project / logger.experiment.id
    project_dir.mkdir(parents=True, exist_ok=True)
    print(f'[Setup] Project directory: {project_dir}')
    return logger, project_dir


def save_config_snapshot(
    config: ml_collections.ConfigDict, snapshot_dir: Path, config_path: str | None = None,
) -> None:
    """Write a JSON (and .py) config snapshot to `snapshot_dir`.

    Args:
        config: Training config.
        snapshot_dir: Directory to write into.
        config_path: Config file to copy as `config_snapshot.py`.
    """
    snapshot_path = snapshot_dir / 'config_snapshot.json'
    with open(snapshot_path, 'w') as f:
        json.dump(config.to_dict(), f, indent=2, default=str)
    print(f'[Setup] Wrote config snapshot -> {snapshot_path}')

    if config_path and os.path.exists(config_path):
        shutil.copy2(config_path, snapshot_dir / 'config_snapshot.py')


def resume_checkpoint(
    config: ml_collections.ConfigDict, project_dir: Path,
) -> tuple[str | None, dict | None]:
    """The checkpoint to resume from and its normalization, if any.

    Resumed weights were fitted to the checkpoint's norm_dict, so the
    run reuses it instead of measuring a new one.

    Args:
        config: Training config, with an optional `checkpoint`, absolute
            or relative to `project_dir/checkpoints`.
        project_dir: Run directory.

    Returns:
        checkpoint_path: Path of the checkpoint, or None.
        norm_dict: Its normalization, or None.
    """
    if not config.get('checkpoint'):
        return None, None

    checkpoint_path = config.checkpoint
    if not os.path.isabs(checkpoint_path):
        checkpoint_path = str(project_dir / 'checkpoints' / checkpoint_path)
    print(f'[Checkpoint] Resuming from: {checkpoint_path}')
    print(f"[Checkpoint] Reset optimizer: {config.get('reset_optimizer', False)}")

    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    norm_dict = checkpoint['hyper_parameters']['norm_dict']
    return checkpoint_path, norm_dict


def prepare_data(config: ml_collections.ConfigDict, norm_dict=None):
    """Load data and build the train/val dataloaders.

    The dataset is held in float32 on the accelerator and batched by
    indexing.

    Args:
        config: Training config.
        norm_dict: Normalization to use instead of computing one from
            the data, or None.

    Returns:
        (train_loader, val_loader, norm_dict).
    """
    data = read_dataset_tensors(
        config.data_root, config.data_name, config.num_datasets,
        labels=config.labels, cond_labels=config.get('cond_labels', None),
        init=config.get('init', 0))

    # Lightning accelerator name to torch device.
    device = {'gpu': 'cuda', 'mps': 'mps'}.get(config.accelerator, 'cpu')

    return prepare_dataloaders(
        data,
        train_frac=config.train_frac,
        max_val_galaxies=config.get('max_val_galaxies', None),
        pre_transform_kwargs=config.pre_transforms.to_dict(),
        position=config.model.position,
        norm_dict=norm_dict,
        norm_max_stars=config.get('norm_max_stars', None),
        train_batch_size=config.train_batch_size,
        eval_batch_size=config.eval_batch_size,
        deterministic_val=config.get('deterministic_val', True),
        seed=config.seed_data,
        device=device,
    )


def split_seed(seed: int) -> tuple[int, int]:
    """Independent seeds for the weight initialization and the training loop.

    Both come from one `numpy.random.SeedSequence`, so the training loop
    does not replay the random stream of the initialization.

    Args:
        seed: Training seed, `config.seed_training`.

    Returns:
        init_seed: Seed of the weight initialization.
        fit_seed: Seed of the training loop: shuffling and the
            augmentation draws.
    """
    init_seed, fit_seed = np.random.SeedSequence(seed).generate_state(2)
    return int(init_seed), int(fit_seed)


def create_model(config: ml_collections.ConfigDict, pre_transforms, norm_dict) -> NLE:
    """Create the NLE model from the config.

    Args:
        config: Training config.
        pre_transforms: Augmentation pipeline from
            `build_transformation`.
        norm_dict: Normalization dictionary.

    Returns:
        The untrained NLE.
    """
    context_embedding = config.model.get('context_embedding', None)
    if context_embedding is not None:
        context_embedding = context_embedding.to_dict()

    print('[Model] Creating NLE model...')
    return NLE(
        norm_dict=norm_dict,
        position=config.model.position,
        condition_on_error=config.pre_transforms.get('apply_uncertainty', True),
        flows_args=config.model.flows.to_dict(),
        context_embedding_args=context_embedding,
        optimizer_args=config.optimizer.to_dict(),
        scheduler_args=config.scheduler.to_dict(),
        pre_transforms=pre_transforms,
    )


def create_base_callbacks(config: ml_collections.ConfigDict) -> list:
    """Early-stopping, checkpoint and LR-monitor callbacks.

    Args:
        config: Training config, with `patience` and an optional
            `save_top_k`.

    Returns:
        List of callbacks.
    """
    return [
        EarlyStopping(
            monitor='val/loss',
            mode='min',
            patience=config.patience,
            verbose=True,
            check_on_train_epoch_end=False,
        ),
        ModelCheckpoint(
            filename='epoch={epoch}-step={step}-loss={val/loss:.4f}',
            monitor='val/loss',
            mode='min',
            save_top_k=config.get('save_top_k', 3),
            save_weights_only=False,
            auto_insert_metric_name=False,
        ),
        ModelCheckpoint(
            filename='last',
            save_weights_only=False,
            save_last=True,
            auto_insert_metric_name=False,
            enable_version_counter=False,
        ),
        LearningRateMonitor(logging_interval='step'),
    ]


def build_trainer(
    config: ml_collections.ConfigDict,
    project_dir: Path,
    callbacks: list,
    wandb_logger: WandbLogger,
    num_train_batches: int,
    **trainer_kwargs,
) -> pl.Trainer:
    """Construct the PyTorch Lightning Trainer.

    Args:
        config: Training config. `val_check_interval`, in steps, is
            capped at one epoch, as Lightning requires.
        project_dir: Default root directory of the trainer.
        callbacks: Lightning callbacks.
        wandb_logger: Logger from `create_wandb_logger`.
        num_train_batches: Training batches per epoch.
        **trainer_kwargs: Extra `pl.Trainer` arguments.

    Returns:
        The trainer.

    Raises:
        ValueError: If `config.precision` is not '32-true' or
            '16-mixed'.
    """
    print(f'[Trainer] Max epochs: {config.num_epochs}, Max steps: {config.num_steps}')
    print(f'[Trainer] Accelerator: {config.accelerator}')

    # bf16 is not offered: its 8-bit mantissa is too coarse for narrow
    # velocity peaks.
    precision = config.get('precision', '32-true')
    if precision not in ('32-true', '16-mixed'):
        raise ValueError(f"config.precision={precision!r}; use '32-true' or '16-mixed'")
    print(f'[Trainer] Precision: {precision}')

    # Full fp32 matmuls by default: TF32 loses spline-knot precision.
    torch.set_float32_matmul_precision(config.get('matmul_precision', 'highest'))

    val_check_interval = config.get('val_check_interval', None)
    if val_check_interval is not None:
        val_check_interval = min(int(val_check_interval), num_train_batches)
        print(f'[Trainer] Validation every {val_check_interval} steps')

    return pl.Trainer(
        default_root_dir=str(project_dir),
        max_epochs=config.num_epochs,
        max_steps=config.num_steps,
        accelerator=config.accelerator,
        precision=precision,
        callbacks=callbacks,
        logger=wandb_logger,
        enable_progress_bar=config.get('enable_progress_bar', True),
        gradient_clip_val=config.get('gradient_clip_val', None),
        val_check_interval=val_check_interval,
        num_sanity_val_steps=0,
        **trainer_kwargs,
    )


def fit(trainer, model, train_loader, val_loader, checkpoint_path=None,
        reset_optimizer=False) -> None:
    """Run `trainer.fit`, from scratch or from a checkpoint.

    Args:
        trainer: Lightning trainer.
        model: NLE to fit.
        train_loader: Training dataloader.
        val_loader: Validation dataloader.
        checkpoint_path: Checkpoint to resume from, or None.
        reset_optimizer: Load only the weights from `checkpoint_path`,
            with a fresh optimizer state.
    """
    if checkpoint_path is not None and reset_optimizer:
        print('[Training] Loading model weights with fresh optimizer state')
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        model.load_state_dict(checkpoint['state_dict'])
        checkpoint_path = None
    elif checkpoint_path is not None:
        print('[Training] Resuming training from full checkpoint')
    else:
        print('[Training] Starting fresh training')

    trainer.fit(model, train_loader, val_loader, ckpt_path=checkpoint_path)
    print('[Training] Training complete!')

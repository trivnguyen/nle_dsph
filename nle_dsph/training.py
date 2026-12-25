"""NLE training helpers: logger, callbacks, trainer, data and model."""

import json
import os
import shutil
import socket
import warnings
from pathlib import Path
from typing import Optional

import torch
import ml_collections
import pytorch_lightning as pl
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    LearningRateMonitor,
)

from nle_dsph import datasets
from nle_dsph.nle import NLE


def _wandb_server_reachable(timeout: float = 3.0) -> bool:
    """Whether the wandb API answers within `timeout` seconds."""
    try:
        socket.create_connection(
            ("api.wandb.ai", 443), timeout=timeout).close()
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
    print(f"[WandB] Mode: {wandb_mode}")

    tags = set(config.get('tags', [])) | {tag}
    logger = WandbLogger(
        project=config.get("wandb_project", "nle_dsph"),
        name=config.get("name"),
        entity=config.get("entity", None),
        id=config.get("id") or None,
        save_dir=str(workdir),
        log_model="all",
        config=config.to_dict(),
        mode=wandb_mode,
        resume="allow",
        tags=list(tags),
    )
    project_dir = workdir / logger.experiment.project / logger.experiment.id
    project_dir.mkdir(parents=True, exist_ok=True)

    print(logger, project_dir)
    return logger, project_dir


def get_checkpoint_path(
    config: ml_collections.ConfigDict, project_dir: Optional[Path] = None,
) -> Optional[str]:
    """Resolve the checkpoint path to resume from, if any.

    Args:
        config: Training config, with an optional `checkpoint`.
        project_dir: Run directory, for a relative `checkpoint`.

    Returns:
        The checkpoint path, or None.

    Raises:
        ValueError: If `checkpoint` is relative and `project_dir` is
            None.
    """
    if not config.get('checkpoint'):
        return None

    ckpt = config.checkpoint
    if os.path.isabs(ckpt):
        return ckpt

    if project_dir is None:
        raise ValueError(
            "If `config.checkpoint` is a relative path, `project_dir` must be"
            " provided to resolve the full path.")
    return str(project_dir / 'checkpoints' / ckpt)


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
            filename="epoch={epoch}-step={step}-loss={val/loss:.4f}",
            monitor='val/loss',
            mode='min',
            save_top_k=config.get('save_top_k', 3),
            save_weights_only=False,
            auto_insert_metric_name=False,
        ),
        ModelCheckpoint(
            filename="last",
            save_weights_only=False,
            save_last=True,
            auto_insert_metric_name=False,
            enable_version_counter=False,
        ),
        LearningRateMonitor(logging_interval="step"),
    ]


def report_param_counts(model) -> None:
    """Print total, trainable and frozen parameter counts.

    Args:
        model: A torch module.
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Model] Total parameters: {total:,}")
    print(f"[Model] Trainable parameters: {trainable:,}")
    print(f"[Model] Frozen parameters: {total - trainable:,}")


def build_trainer(
    config: ml_collections.ConfigDict,
    project_dir: Path,
    callbacks: list,
    wandb_logger: WandbLogger,
    **trainer_kwargs,
) -> pl.Trainer:
    """Construct the PyTorch Lightning Trainer.

    Args:
        config: Training config.
        project_dir: Default root directory of the trainer.
        callbacks: Lightning callbacks.
        wandb_logger: Logger from `create_wandb_logger`.
        **trainer_kwargs: Extra `pl.Trainer` arguments.

    Returns:
        The trainer.

    Raises:
        ValueError: If `config.precision` is not '32-true' or
            '16-mixed'.
    """
    print(f"[Trainer] Max epochs: {config.num_epochs}, "
          f"Max steps: {config.num_steps}")
    print(f"[Trainer] Accelerator: {config.accelerator}")

    # bf16 is not offered: its 8-bit mantissa is too coarse for narrow
    # velocity peaks.
    precision = config.get('precision', '32-true')
    if precision not in ('32-true', '16-mixed'):
        raise ValueError(
            f"config.precision={precision!r}; use '32-true' or '16-mixed'")
    print(f"[Trainer] Precision: {precision}")

    # Full fp32 matmuls by default: TF32 loses spline-knot precision.
    torch.set_float32_matmul_precision(
        config.get('matmul_precision', 'highest'))

    return pl.Trainer(
        default_root_dir=str(project_dir),
        max_epochs=config.num_epochs,
        max_steps=config.num_steps,
        accelerator=config.accelerator,
        precision=precision,
        callbacks=callbacks,
        logger=wandb_logger,
        enable_progress_bar=config.get("enable_progress_bar", True),
        gradient_clip_val=config.get('gradient_clip_val', None),
        **trainer_kwargs,
    )


def fit(
    trainer: pl.Trainer,
    model,
    train_loader,
    val_loader,
    checkpoint_path: Optional[str],
    reset_optimizer: bool,
) -> None:
    """Run `trainer.fit`, resuming or loading weights only if asked.

    Args:
        trainer: Lightning trainer.
        model: NLE to fit.
        train_loader: Training dataloader.
        val_loader: Validation dataloader.
        checkpoint_path: Checkpoint to resume from, or None.
        reset_optimizer: Load only the weights from `checkpoint_path`,
            with a fresh optimizer state.
    """
    if checkpoint_path and reset_optimizer:
        print("[Training] Loading model weights with fresh optimizer state")
        checkpoint = torch.load(
            checkpoint_path, map_location='cpu', weights_only=False)
        model.load_state_dict(checkpoint['state_dict'])
        trainer.fit(model, train_loader, val_loader)
    elif checkpoint_path:
        print("[Training] Resuming training from full checkpoint")
        trainer.fit(model, train_loader, val_loader, ckpt_path=checkpoint_path)
    else:
        print("[Training] Starting fresh training")
        trainer.fit(model, train_loader, val_loader)

    print("[Training] Training complete!")


def save_config_snapshot(
    config: ml_collections.ConfigDict, snapshot_dir: Path,
    config_path: str = None,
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
    print(f"[Setup] Wrote config snapshot -> {snapshot_path}")

    if config_path and os.path.exists(config_path):
        shutil.copy2(config_path, snapshot_dir / 'config_snapshot.py')


def _model_args(config: ml_collections.ConfigDict) -> dict:
    """Position, flow and context-MLP settings of `config.model`.

    Old setting names are renamed, with a FutureWarning.

    Args:
        config: Training config.

    Returns:
        Keyword arguments of `NLE`: `flows_args`,
        `context_embedding_args` and, if set, `position`.
    """
    context_embedding = config.model.get('context_embedding', None)
    if context_embedding is not None:
        context_embedding = context_embedding.to_dict()

    model_args = {
        'flows_args': config.model.flows.to_dict(),
        'context_embedding_args': context_embedding,
    }
    if 'position' in config.model:
        model_args['position'] = config.model.position
    for name in NLE._POSITION_FLAGS:
        if name in config.model:
            model_args[name] = config.model[name]
    if NLE._rename_old_settings(model_args):
        warnings.warn(
            'config.model uses old setting names (condition_on_position/radius/angle, '
            'flows.num_transforms, flows.num_bins, context_embedding.act_name). Use '
            'position, flows.transforms, flows.bins and context_embedding.activation.',
            FutureWarning, stacklevel=2)
    return model_args


def prepare_data(config: ml_collections.ConfigDict, norm_dict=None):
    """Load data and build the train/val dataloaders.

    Args:
        config: Training config. With `data_on_device`, the dataset is
            held in float32 on the accelerator and batched by indexing.
        norm_dict: Normalization to use instead of computing one from
            the data, or None.

    Returns:
        (train_loader, val_loader, norm_dict).

    Raises:
        ValueError: If `apply_rotation` is set without
            `data_on_device`.
    """
    position = _model_args(config).get('position', 'target')
    if config.pre_transforms.get('apply_rotation', False) and not config.get(
            'data_on_device', False):
        raise ValueError('apply_rotation is only wired into the device data '
                         'path; set data_on_device=True.')
    if config.get('data_on_device', False):
        data = datasets.read_datasets_f32(
            config.data_root, config.data_name, config.num_datasets,
            labels=config.labels, cond_labels=config.get('cond_labels', None),
            init=config.get('init', 0),
            jscale_column=config.get('jscale_column', None),
            jscale_velocity_column=config.get('jscale_velocity_column', None))
        # Lightning accelerator name to torch device.
        device = {'gpu': 'cuda', 'mps': 'mps'}.get(
            config.accelerator, 'cpu')
        return datasets.prepare_device_dataloaders(
            data,
            train_frac=config.train_frac,
            train_batch_size=config.train_batch_size,
            eval_batch_size=config.eval_batch_size,
            norm_dict=norm_dict,
            seed=config.seed_data,
            pre_transform_kwargs=config.pre_transforms.to_dict(),
            max_val_galaxies=config.get('max_val_galaxies', None),
            norm_max_stars=config.get('norm_max_stars', None),
            deterministic_val=config.get('deterministic_val', True),
            device=device,
            position=position,
        )

    node_feats, graph_feats = datasets.read_datasets(
        config.data_root,
        config.data_name,
        config.num_datasets,
        init=config.get('init', 0),
        is_directory=True,
        concat=True,
    )

    train_loader, val_loader, norm_dict = datasets.prepare_dataloaders(
        node_feats,
        graph_feats,
        config.labels,
        cond_labels=config.get('cond_labels', None),
        train_batch_size=config.train_batch_size,
        eval_batch_size=config.eval_batch_size,
        train_frac=config.train_frac,
        num_workers=config.num_workers,
        seed=config.seed_data,
        norm_dict=norm_dict,
        pre_transform_kwargs=config.pre_transforms.to_dict(),
        norm_max_stars=config.get('norm_max_stars', None),
        position=position,
    )

    return train_loader, val_loader, norm_dict


def create_model(
    config: ml_collections.ConfigDict, pre_transforms, norm_dict,
) -> NLE:
    """Create the NLE model from the config.

    Args:
        config: Training config.
        pre_transforms: Augmentation pipeline from
            `build_transformation`.
        norm_dict: Normalization dictionary.

    Returns:
        The untrained NLE.
    """
    print("[Model] Creating NLE model...")
    return NLE(
        norm_dict=norm_dict,
        condition_on_error=config.pre_transforms.get('apply_uncertainty', True),
        optimizer_args=config.optimizer.to_dict(),
        scheduler_args=config.scheduler.to_dict(),
        pre_transforms=pre_transforms,
        **_model_args(config),
    )

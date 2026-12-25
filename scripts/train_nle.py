"""Train an NLE, with the steps of `nle_dsph.api.train` spelled out.

    python scripts/train_nle.py --config configs/nle_8p_v4.py
    python scripts/train_nle.py --config configs/nle_8p_v4.py \
        --config.num_steps=50000
"""

import os
import sys
from pathlib import Path

os.environ.setdefault('WANDB_DATA_DIR',
                      os.path.expanduser('~/scratch/dsph/models/wandb_data'))

# Repo root on the path until the package is pip-installed.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import warnings  # noqa: E402
warnings.filterwarnings('ignore', category=UserWarning)

import ml_collections  # noqa: E402
import pytorch_lightning as pl  # noqa: E402
import torch  # noqa: E402
import wandb  # noqa: E402
from absl import flags  # noqa: E402
from ml_collections import config_flags  # noqa: E402
from pytorch_lightning.utilities.model_summary import summarize  # noqa: E402

from nle_dsph import training  # noqa: E402
from nle_dsph.transforms import build_transformation  # noqa: E402


def main(config: ml_collections.ConfigDict, config_path: str = None) -> None:
    """Train an NLE from `config`, logging to wandb.

    Args:
        config: Training config.
        config_path: Path to the config file.
    """
    wandb_logger, project_dir = training.create_wandb_logger(config, tag='nle')
    training.save_config_snapshot(config, project_dir, config_path)
    checkpoint_path, norm_dict = training.resume_checkpoint(config, project_dir)

    train_loader, val_loader, norm_dict = training.prepare_data(config, norm_dict=norm_dict)
    print(f'[Data] Train batches: {len(train_loader)}, Val batches: {len(val_loader)}')
    if torch.cuda.is_available():
        # Release the data-preparation scratch on a shared GPU.
        torch.cuda.empty_cache()

    init_seed, fit_seed = training.split_seed(config.seed_training)
    pl.seed_everything(init_seed, workers=True)
    pre_transforms = build_transformation(**config.pre_transforms.to_dict())
    model = training.create_model(config, pre_transforms, norm_dict)
    summarize(model, max_depth=3)
    wandb_logger.watch(model, log='all', log_freq=1000, log_graph=False)

    callbacks = training.create_base_callbacks(config)
    trainer = training.build_trainer(
        config, project_dir, callbacks, wandb_logger, num_train_batches=len(train_loader))

    pl.seed_everything(fit_seed, workers=True)
    training.fit(
        trainer, model, train_loader, val_loader,
        checkpoint_path=checkpoint_path,
        reset_optimizer=config.get('reset_optimizer', False),
    )

    wandb.finish()
    print('[WandB] Finished')


if __name__ == '__main__':
    FLAGS = flags.FLAGS
    config_flags.DEFINE_config_file(
        'config',
        None,
        'File path to the training hyperparameter configuration.',
        lock_config=True,
    )
    FLAGS(sys.argv)
    main(
        config=FLAGS.config,
        config_path=config_flags.get_config_filename(FLAGS['config']),
    )

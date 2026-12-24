"""Train an NLE through `nle_dsph.api.train`.

    python scripts/train_nle_api.py --config configs/nle_8p_v4.py
    python scripts/train_nle_api.py --config configs/nle_8p_v4.py \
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
from absl import flags  # noqa: E402
from ml_collections import config_flags  # noqa: E402

from nle_dsph import api  # noqa: E402


def main(config: ml_collections.ConfigDict, config_path: str = None) -> Path:
    """Train from `config` and print the run directory.

    Args:
        config: Training config.
        config_path: Path to the config file.

    Returns:
        The run directory.
    """
    run_dir = api.train(config, config_path=config_path)
    print(f'[Done] Run directory: {run_dir}')
    return run_dir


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

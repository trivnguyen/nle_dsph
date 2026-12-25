"""Add the galaxy columns `stellar_log_sigma3d_kms` and `stellar_log_jscale` to a dataset.

sigma_3D is the root-sum-square of the three velocity dispersions
(ddof = 0) of a galaxy's stars, and stellar_log_jscale =
log10(R_h sigma_3D) [kpc km/s] is the angular-momentum scale of
`AddRotation`, from `stellar_log_rhalf_kpc`. The shards are modified
in place; a column a shard already has is left unchanged, and
`stellar_log_jscale` is skipped in shards without
`stellar_log_rhalf_kpc`.

    python scripts/add_sigma3d_column.py ~/scratch/dsph/sims/training/datasets/8p_ZhaoPlumCOM_v5
"""

import argparse
from pathlib import Path

import h5py
import numpy as np


def log_sigma_3d(vel: np.ndarray, num_stars: np.ndarray) -> np.ndarray:
    """log10 sigma_3D [km/s] of each galaxy.

    Args:
        vel: (S, 3) velocities [km/s] of the stars of G galaxies, each
            galaxy's stars in one consecutive block.
        num_stars: (G,) number of stars of each galaxy.

    Returns:
        (G,) log10 sigma_3D.
    """
    starts = np.concatenate([[0], np.cumsum(num_stars)[:-1]])
    counts = num_stars[:, None].astype(np.float64)
    vel64 = vel.astype(np.float64)
    mean = np.add.reduceat(vel64, starts, axis=0) / counts
    mean_sq = np.add.reduceat(vel64 * vel64, starts, axis=0) / counts
    variance = np.clip(mean_sq - mean * mean, 0, None)
    sigma_3d = np.sqrt(variance.sum(axis=1))
    return np.log10(sigma_3d)


def add_galaxy_column(f: h5py.File, name: str, values: np.ndarray) -> None:
    """Write a galaxy column and append its name to the column lists."""
    f[name] = values
    for attribute in ('graph_features', 'all_features'):
        if attribute in f.attrs:
            f.attrs[attribute] = list(f.attrs[attribute]) + [name]


def main() -> None:
    """Add the columns to each shard of one dataset."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path, help='Directory of the data.{i}.h5 shards.')
    args = parser.parse_args()

    paths = sorted(args.dataset.glob('data.*.h5'))
    if not paths:
        raise SystemExit(f'no data.*.h5 shards in {args.dataset}')

    for path in paths:
        with h5py.File(path, 'a') as f:
            if 'stellar_log_sigma3d_kms' not in f:
                log_sigma = log_sigma_3d(f['vel'][:], f['num_stars'][:])
                add_galaxy_column(f, 'stellar_log_sigma3d_kms', log_sigma)
                print(f'{path.name}: added stellar_log_sigma3d_kms')

            if 'stellar_log_jscale' in f:
                continue
            if 'stellar_log_rhalf_kpc' not in f:
                print(f'{path.name}: no stellar_log_rhalf_kpc, stellar_log_jscale skipped')
                continue
            log_jscale = f['stellar_log_rhalf_kpc'][:] + f['stellar_log_sigma3d_kms'][:]
            add_galaxy_column(f, 'stellar_log_jscale', log_jscale)
            print(f'{path.name}: added stellar_log_jscale')


if __name__ == '__main__':
    main()

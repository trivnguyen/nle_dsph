"""Readers of the simulated HDF5 datasets."""

import os

import h5py
import numpy as np
import torch
from tqdm import tqdm


def _shard_paths(root, name, num_datasets, init):
    """Paths of the shards `root/name/data.{i}.h5` that exist.

    Raises:
        ValueError: If none of the shards exists.
    """
    paths = []
    for i in range(init, init + num_datasets):
        path = os.path.join(root, name, f'data.{i}.h5')
        if os.path.exists(path):
            paths.append(path)
        else:
            print(f'Warning: {path} does not exist. Skipping...')
    if not paths:
        raise ValueError(f'No shards found in {root}/{name} with init={init} and '
                         f'num_datasets={num_datasets}.')
    return paths


def _shard_sizes(paths):
    """Number of stars and number of galaxies in each shard."""
    stars_per_shard = []
    gals_per_shard = []
    for path in paths:
        with h5py.File(path, 'r') as f:
            num_stars = f['num_stars'][:]
        stars_per_shard.append(int(num_stars.sum()))
        gals_per_shard.append(len(num_stars))
    return stars_per_shard, gals_per_shard


def _column_dtype(stored_dtype, float_dtype):
    """dtype of a column read from a shard: `float_dtype` for floats."""
    if float_dtype is not None and np.issubdtype(stored_dtype, np.floating):
        return float_dtype
    return stored_dtype


def read_dataset_arrays(root, name, num_datasets, init=0, float_dtype=np.float32):
    """Read every column of a dataset into numpy arrays.

    Each column is allocated at its full size and filled shard by
    shard to avoid np.concatenate, which would hold the
    dataset in memory twice.

    Args:
        root: Parent directory of the dataset.
        name: Dataset name. Shards are `root/name/data.{i}.h5`.
        num_datasets: Number of shards to read.
        init: Index of the first shard.
        float_dtype: dtype of the floating-point columns. None keeps
            the stored precision. Integer columns keep their dtype.

    Returns:
        star_features: Dict of the star columns, e.g. `pos` and `vel`
            (S, 3).
        gal_features: Dict of the galaxy columns, e.g. `num_stars`
            (G,), and `ptr` (G + 1,), the offset of each galaxy's
            first star, for S stars in G galaxies.
    """
    # path and size of each shard
    paths = _shard_paths(root, name, num_datasets, init)
    stars_per_shard, gals_per_shard = _shard_sizes(paths)
    total_stars = sum(stars_per_shard)
    total_gals = sum(gals_per_shard)
    print(f'[Data] {len(paths)} shards, {total_gals:,} galaxies, {total_stars:,} stars')

    # allocate every column, with the columns and shapes of the first shard
    star_features = {}
    gal_features = {}
    with h5py.File(paths[0], 'r') as f:
        for key in f.attrs['node_features']:
            shape = (total_stars, *f[key].shape[1:])
            star_features[key] = np.empty(shape, dtype=_column_dtype(f[key].dtype, float_dtype))
        for key in f.attrs['graph_features']:
            if key == 'ptr':
                continue
            shape = (total_gals, *f[key].shape[1:])
            gal_features[key] = np.empty(shape, dtype=_column_dtype(f[key].dtype, float_dtype))

    # iterate over all data shards
    i_star = 0
    i_gal = 0
    for path, n_stars, n_gals in zip(tqdm(paths), stars_per_shard, gals_per_shard):
        with h5py.File(path, 'r') as f:
            for key in star_features:
                star_features[key][i_star:i_star + n_stars] = f[key][:]
            for key in gal_features:
                gal_features[key][i_gal:i_gal + n_gals] = f[key][:]
        i_star += n_stars
        i_gal += n_gals

    gal_features['ptr'] = np.concatenate([[0], np.cumsum(gal_features['num_stars'])])
    return star_features, gal_features


def read_dataset_tensors(root, name, num_datasets, labels, cond_labels=None, init=0):
    """Read the training columns of a dataset into float32 tensors.

    Args:
        root: Parent directory of the dataset.
        name: Dataset name. Shards are `root/name/data.{i}.h5`.
        num_datasets: Number of shards to read.
        labels: Galaxy columns inferred as theta.
        cond_labels: Galaxy columns used as conditioning, or None.
        init: Index of the first shard.

    Returns:
        Dict of `pos`, `vel` (S, 3), `theta` (G, n_labels), `cond`
        (G, n_cond) or None, `num_stars` (G,) and `log_jscale` (G, 1),
        the column `stellar_log_jscale` or None if the dataset has no
        such column, for S stars in G galaxies.
    """
    star_features, gal_features = read_dataset_arrays(root, name, num_datasets, init)

    theta = np.column_stack([gal_features[key] for key in labels])
    cond = None
    if cond_labels:
        cond = torch.from_numpy(np.column_stack([gal_features[key] for key in cond_labels]))
    log_jscale = None
    if 'stellar_log_jscale' in gal_features:
        log_jscale = torch.from_numpy(gal_features['stellar_log_jscale'][:, None])

    return dict(pos=torch.from_numpy(star_features['pos']),
                vel=torch.from_numpy(star_features['vel']),
                theta=torch.from_numpy(theta), cond=cond,
                num_stars=gal_features['num_stars'],
                log_jscale=log_jscale)

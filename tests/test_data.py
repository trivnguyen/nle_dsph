"""Tests for the dataset readers and the train/val split."""

import tempfile
from pathlib import Path

import h5py
import numpy as np
import torch

from nle_dsph.data.loaders import prepare_dataloaders
from nle_dsph.data.readers import read_dataset_arrays, read_dataset_tensors
from run_tests import close
from scripts.add_sigma3d_column import log_sigma_3d

LABELS = ('dm_alpha', 'dm_gamma')
COND_LABELS = ('stellar_log_rstar_kpc',)
PRE_TRANSFORMS = {
    'apply_projection': True,
    'apply_uncertainty': True,
    'uncertainty_args': {
        'distribution_type': 'jeffreys_varied', 'vel_idx': 0,
        'low_range': (0.01, 0.1), 'width_range': (5.0, 30.0)},
}


def write_shards(directory, n_shards=2, n_gals=20, seed=0):
    """Write shards `directory/data.{i}.h5` in the simulator's layout."""
    rng = np.random.default_rng(seed)
    graph_keys = ['num_stars'] + list(LABELS + COND_LABELS) + ['stellar_log_jscale']
    for i in range(n_shards):
        num_stars = rng.integers(5, 20, size=n_gals)
        n_rows = int(num_stars.sum())
        with h5py.File(Path(directory) / f'data.{i}.h5', 'w') as f:
            f.attrs['node_features'] = ['pos', 'vel']
            f.attrs['graph_features'] = graph_keys
            f['pos'] = rng.normal(size=(n_rows, 3))
            f['vel'] = rng.normal(scale=10.0, size=(n_rows, 3))
            f['num_stars'] = num_stars
            for key in LABELS + COND_LABELS + ('stellar_log_jscale',):
                f[key] = rng.normal(size=n_gals)


def read_fake_dataset_tensors():
    """`read_dataset_tensors` of two fake shards of 20 galaxies each."""
    with tempfile.TemporaryDirectory() as root:
        (Path(root) / 'fake').mkdir()
        write_shards(Path(root) / 'fake')
        return read_dataset_tensors(root, 'fake', 2, LABELS, COND_LABELS)


def split_gals(data, seed):
    """Galaxy ids of the train and val stars of `prepare_dataloaders`."""
    train_loader, val_loader, _ = prepare_dataloaders(
        data, norm_dict={}, seed=seed, deterministic_val=False, device='cpu')
    train_gals = train_loader.gal_id[train_loader.index].numpy()
    val_gals = val_loader.gal_id[val_loader.index].numpy()
    return train_gals, val_gals


def test_both_readers_give_the_same_stars():
    """read_dataset_arrays and read_dataset_tensors agree."""
    with tempfile.TemporaryDirectory() as root:
        (Path(root) / 'fake').mkdir()
        write_shards(Path(root) / 'fake')
        star_features, gal_features = read_dataset_arrays(root, 'fake', 2)
        data = read_dataset_tensors(root, 'fake', 2, LABELS, COND_LABELS)

    assert np.array_equal(gal_features['num_stars'], data['num_stars'])
    assert star_features['pos'].dtype == np.float32
    assert gal_features['num_stars'].dtype.kind == 'i'
    assert np.array_equal(star_features['pos'], data['pos'].numpy())
    assert np.array_equal(star_features['vel'], data['vel'].numpy())
    theta = np.column_stack([gal_features[key] for key in LABELS])
    assert np.array_equal(theta, data['theta'].numpy())
    assert data['cond'].shape == (40, 1)
    assert np.array_equal(gal_features['stellar_log_jscale'], data['log_jscale'][:, 0].numpy())


def test_log_sigma_3d_matches_numpy():
    """log_sigma_3d is the per-galaxy root-sum-square of np.var."""
    rng = np.random.default_rng(0)
    num_stars = np.array([50, 120, 7])
    vel = rng.normal(0.0, [3.0, 5.0, 8.0], size=(num_stars.sum(), 3))

    got = log_sigma_3d(vel, num_stars)

    starts = np.concatenate([[0], np.cumsum(num_stars)[:-1]])
    for galaxy, (start, count) in enumerate(zip(starts, num_stars)):
        sigma = np.sqrt(np.var(vel[start:start + count], axis=0).sum())
        assert close(got[galaxy], np.log10(sigma), rel=1e-10)


def test_split_never_puts_one_galaxy_in_both_sets():
    """No galaxy has stars in both the train and val sets."""
    train_gals, val_gals = split_gals(read_fake_dataset_tensors(), seed=0)
    assert set(train_gals) & set(val_gals) == set()


def test_split_is_a_partition_of_every_star():
    """Every star is in exactly one of the train and val sets."""
    data = read_fake_dataset_tensors()
    train_gals, val_gals = split_gals(data, seed=0)
    assert len(train_gals) + len(val_gals) == data['num_stars'].sum()
    assert len(set(train_gals)) == int(0.8 * len(data['num_stars']))


def test_split_is_reproducible_for_a_given_seed():
    """The split is fixed by the seed and changes with it."""
    data = read_fake_dataset_tensors()
    first, _ = split_gals(data, seed=7)
    again, _ = split_gals(data, seed=7)
    other, _ = split_gals(data, seed=8)
    assert np.array_equal(first, again)
    assert not np.array_equal(first, other)


def test_prepare_dataloaders_yields_star_batches_and_a_norm_dict():
    """Raw training batches, transformed validation batches, norm stats."""
    train_loader, val_loader, norm_dict = prepare_dataloaders(
        read_fake_dataset_tensors(), train_batch_size=16, eval_batch_size=16,
        seed=0, pre_transform_kwargs=PRE_TRANSFORMS, device='cpu')

    train_batch = next(iter(train_loader))
    assert train_batch.pos.shape == (16, 3), 'training batches are raw 3-D'
    assert train_batch.theta.shape[1] == len(LABELS)
    val_batch = next(iter(val_loader))
    assert val_batch.transformed
    assert val_batch.pos.shape[1] == 2
    assert 'cond_loc' in norm_dict
    assert isinstance(norm_dict['vel_loc'][0], float)
    assert torch.isfinite(val_batch.vel_error).all()

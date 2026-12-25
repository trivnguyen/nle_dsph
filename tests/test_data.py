"""Tests for the dataset readers and the train/val split."""

import tempfile
from pathlib import Path

import h5py
import numpy as np
import torch

from nle_dsph.data.loaders import prepare_dataloaders
from nle_dsph.data.readers import read_datasets, read_star_tensors
from nle_dsph.transforms import log_jscale

LABELS = ('dm_alpha', 'dm_gamma')
COND_LABELS = ('stellar_log_rstar_kpc',)
PRE_TRANSFORMS = {
    'apply_projection': True,
    'apply_uncertainty': True,
    'uncertainty_args': {
        'distribution_type': 'jeffreys_varied', 'vel_idx': 0,
        'low_range': (0.01, 0.1), 'width_range': (5.0, 30.0)},
}


def write_shards(directory, n_shards=2, n_galaxies=20, seed=0):
    """Write shards `directory/data.{i}.h5` in the simulator's layout."""
    rng = np.random.default_rng(seed)
    graph_keys = ['num_stars'] + list(LABELS) + list(COND_LABELS)
    for i in range(n_shards):
        num_stars = rng.integers(5, 20, size=n_galaxies)
        n_rows = int(num_stars.sum())
        with h5py.File(Path(directory) / f'data.{i}.h5', 'w') as f:
            f.attrs['node_features'] = ['pos', 'vel']
            f.attrs['graph_features'] = graph_keys
            f['pos'] = rng.normal(size=(n_rows, 3))
            f['vel'] = rng.normal(scale=10.0, size=(n_rows, 3))
            f['num_stars'] = num_stars
            for key in LABELS + COND_LABELS:
                f[key] = rng.normal(size=n_galaxies)


def read_fake_star_tensors():
    """`read_star_tensors` of two fake shards of 20 galaxies each."""
    with tempfile.TemporaryDirectory() as root:
        (Path(root) / 'fake').mkdir()
        write_shards(Path(root) / 'fake')
        return read_star_tensors(root, 'fake', 2, LABELS, COND_LABELS)


def split_galaxies(data, seed):
    """Galaxy ids of the train and val stars of `prepare_dataloaders`."""
    train_loader, val_loader, _ = prepare_dataloaders(
        data, norm_dict={}, seed=seed, deterministic_val=False, device='cpu')
    train_galaxies = train_loader.galaxy_id[train_loader.index].numpy()
    val_galaxies = val_loader.galaxy_id[val_loader.index].numpy()
    return train_galaxies, val_galaxies


def test_both_readers_give_the_same_stars():
    """read_datasets and read_star_tensors read the same shards alike."""
    with tempfile.TemporaryDirectory() as root:
        (Path(root) / 'fake').mkdir()
        write_shards(Path(root) / 'fake')
        node_feats, graph_feats = read_datasets(root, 'fake', 2)
        data = read_star_tensors(root, 'fake', 2, LABELS, COND_LABELS,
                                 jscale_column=COND_LABELS[0])

    assert np.array_equal(graph_feats['num_stars'], data['num_stars'])
    assert np.allclose(node_feats['pos'], data['pos'].numpy(), atol=1e-6)
    assert np.allclose(node_feats['vel'], data['vel'].numpy(), atol=1e-5)
    theta = np.column_stack([graph_feats[key] for key in LABELS])
    assert np.allclose(theta, data['theta'].numpy(), atol=1e-6)
    assert data['cond'].shape == (40, 1)
    jscale = log_jscale(node_feats['vel'], graph_feats['num_stars'],
                        graph_feats[COND_LABELS[0]])
    assert np.allclose(jscale, data['log_jscale'][:, 0].numpy(), atol=1e-5)


def test_split_never_puts_one_galaxy_in_both_sets():
    """No galaxy has stars in both the train and val sets."""
    train_galaxies, val_galaxies = split_galaxies(read_fake_star_tensors(), seed=0)
    assert set(train_galaxies) & set(val_galaxies) == set()


def test_split_is_a_partition_of_every_star():
    """Every star is in exactly one of the train and val sets."""
    data = read_fake_star_tensors()
    train_galaxies, val_galaxies = split_galaxies(data, seed=0)
    assert len(train_galaxies) + len(val_galaxies) == data['num_stars'].sum()
    assert len(set(train_galaxies)) == int(0.8 * len(data['num_stars']))


def test_split_is_reproducible_for_a_given_seed():
    """The split is fixed by the seed and changes with it."""
    data = read_fake_star_tensors()
    first, _ = split_galaxies(data, seed=7)
    again, _ = split_galaxies(data, seed=7)
    other, _ = split_galaxies(data, seed=8)
    assert np.array_equal(first, again)
    assert not np.array_equal(first, other)


def test_prepare_dataloaders_yields_star_batches_and_a_norm_dict():
    """Raw training batches, transformed validation batches, norm stats."""
    train_loader, val_loader, norm_dict = prepare_dataloaders(
        read_fake_star_tensors(), train_batch_size=16, eval_batch_size=16,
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

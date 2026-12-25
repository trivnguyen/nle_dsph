"""Readers of the simulated HDF5 datasets."""

import os

import h5py
import numpy as np
import torch
from tqdm import tqdm

from nle_dsph.transforms.rotation import log_jscale


def read_datasets(root, name, num_datasets=100, init=0):
    """Read and concatenate the HDF5 shards of a dataset.

    Args:
        root: Parent directory of the dataset.
        name: Dataset name. Shards are `root/name/data.{i}.h5`.
        num_datasets: Number of shards to read.
        init: Index of the first shard.

    Returns:
        node_feats: Dict of star features, concatenated over galaxies.
        graph_feats: Dict of galaxy features.
    """
    node_feats = {}
    graph_feats = {}
    for i in tqdm(range(init, init + num_datasets)):
        path = os.path.join(root, name, f'data.{i}.h5')
        if not os.path.exists(path):
            print(f'Warning: {path} does not exist. Skipping...')
            continue
        with h5py.File(path, 'r') as f:
            for key in f.attrs['node_features']:
                node_feats.setdefault(key, []).append(f[key][:])
            for key in f.attrs['graph_features']:
                graph_feats.setdefault(key, []).append(f[key][:])

    if not node_feats or not graph_feats:
        raise ValueError(f'No valid datasets found in {root}/{name} with '
                         f'init={init} and num_datasets={num_datasets}.')

    for key in node_feats:
        node_feats[key] = np.concatenate(node_feats[key])
    for key in graph_feats:
        graph_feats[key] = np.concatenate(graph_feats[key])
    return node_feats, graph_feats


def read_star_tensors(root, name, num_datasets, labels, cond_labels=None, init=0,
                      jscale_column=None, jscale_velocity_column=None):
    """Read shards into preallocated float32 tensors.

    Args:
        root: Parent directory of the dataset.
        name: Dataset name. Shards are `root/name/data.{i}.h5`.
        num_datasets: Number of shards to read.
        labels: Galaxy features inferred as theta.
        cond_labels: Galaxy features used as conditioning.
        init: Index of the first shard.
        jscale_column: Column of log10 R_h [kpc], e.g.
            'stellar_log_rhalf_kpc'. If set, also return log_jscale =
            log10(R_h V) [kpc km/s].
        jscale_velocity_column: Column of log10 V [km/s], e.g.
            'dm_log_vcirc_rhalf_kms'. If None, V is the sigma_3D of
            the galaxy's stars.

    Returns:
        Dict with `pos`, `vel` (S, 3), `theta` (G, n_labels), `cond`
        (G, n_cond) or None, `num_stars` (G,) and `log_jscale` (G, 1)
        or None, for S stars in G galaxies.
    """
    paths = []
    for i in range(init, init + num_datasets):
        path = os.path.join(root, name, f'data.{i}.h5')
        if os.path.exists(path):
            paths.append(path)
        else:
            print(f'Warning: {path} does not exist. Skipping...')
    if not paths:
        raise ValueError(f'No valid datasets found in {root}/{name}.')

    # pass 1: sizes only
    n_stars, n_gal = [], []
    for path in paths:
        with h5py.File(path, 'r') as f:
            ns = f['num_stars'][:]
            n_stars.append(int(ns.sum()))
            n_gal.append(len(ns))
    S, G = sum(n_stars), sum(n_gal)
    print(f'[Data] {len(paths)} shards, {G:,} galaxies, {S:,} stars '
          f'(float32 pos+vel {S * 24 / 1e9:.1f} GB)')

    pos = torch.empty((S, 3), dtype=torch.float32)
    vel = torch.empty((S, 3), dtype=torch.float32)
    theta = torch.empty((G, len(labels)), dtype=torch.float32)
    cond = (torch.empty((G, len(cond_labels)), dtype=torch.float32)
            if cond_labels else None)
    jscale = (torch.empty((G, 1), dtype=torch.float32)
              if jscale_column else None)
    num_stars = np.empty(G, dtype=np.int64)

    s = g = 0
    for path, n, ng in zip(tqdm(paths), n_stars, n_gal):
        with h5py.File(path, 'r') as f:
            pos[s:s + n] = torch.from_numpy(f['pos'][:n].astype(np.float32))
            vel_shard = f['vel'][:n]
            vel[s:s + n] = torch.from_numpy(vel_shard.astype(np.float32))
            theta[g:g + ng] = torch.from_numpy(np.column_stack(
                [f[k][:] for k in labels]).astype(np.float32))
            if cond is not None:
                cond[g:g + ng] = torch.from_numpy(np.column_stack(
                    [f[k][:] for k in cond_labels]).astype(np.float32))
            num_stars[g:g + ng] = f['num_stars'][:]
            if jscale is not None and jscale_velocity_column:
                shard_jscale = (f[jscale_column][:]
                                + f[jscale_velocity_column][:])
                jscale[g:g + ng, 0] = torch.from_numpy(
                    shard_jscale.astype(np.float32))
            elif jscale is not None:
                shard_jscale = log_jscale(
                    vel_shard, num_stars[g:g + ng], f[jscale_column][:])
                jscale[g:g + ng, 0] = torch.from_numpy(
                    shard_jscale.astype(np.float32))
        s += n
        g += ng
    return dict(pos=pos, vel=vel, theta=theta, cond=cond, num_stars=num_stars,
                log_jscale=jscale)

"""Train and validation batches of stars held on the training device."""

import numpy as np
import torch

from nle_dsph.data.batch import StarBatch
from nle_dsph.transforms.pipeline import build_transformation, compute_field_norm


class StarLoader:
    """Iterable of StarBatches drawn from stars held in memory.

    Fields shared by all stars of a galaxy can be stored once per
    galaxy in `gal_fields` and are gathered through `gal_id`.

    Args:
        stars: StarBatch with one row per star.
        batch_size: Stars per batch.
        shuffle: Permute the stars at the start of each epoch.
        index: Indices of the stars to iterate over. All stars if None.
        gal_fields: Per-galaxy fields of the batches, e.g.
            {'theta': (G, n_params) tensor}. A None value leaves the
            field None.
        gal_id: (S,) galaxy index of each star, used with
            `gal_fields`.
    """

    def __init__(self, stars: StarBatch, batch_size, shuffle=False, index=None,
                 gal_fields=None, gal_id=None):
        if index is None:
            index = torch.arange(stars.pos.shape[0], device=stars.pos.device)
        self.stars = stars
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.index = index
        self.gal_fields = gal_fields or {}
        self.gal_id = gal_id

    def __len__(self):
        return (len(self.index) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        index = self.index
        if self.shuffle:
            index = index[torch.randperm(len(index), device=index.device)]
        for start in range(0, len(index), self.batch_size):
            rows = index[start:start + self.batch_size]
            batch = self.stars[rows]
            if self.gal_fields:
                gal_rows = self.gal_id[rows].long()
                for name, values in self.gal_fields.items():
                    if values is not None:
                        setattr(batch, name, values[gal_rows])
            yield batch


def _apply_pipeline_fixed(pipeline, pos, vel, theta, cond, seed,
                          chunk=1_048_576, log_jscale=None):
    """Run the observation pipeline once, with a fixed seed."""
    parts = []
    with torch.random.fork_rng(devices=[pos.device] if pos.is_cuda else []):
        torch.manual_seed(seed)
        for a in range(0, pos.shape[0], chunk):
            sl = slice(a, a + chunk)
            parts.append(pipeline(StarBatch(
                pos=pos[sl], vel=vel[sl], theta=theta[sl],
                log_jscale=None if log_jscale is None else log_jscale[sl])))
    out = StarBatch(
        pos=torch.cat([p.pos for p in parts]),
        vel=torch.cat([p.vel for p in parts]),
        vel_error=(None if parts[0].vel_error is None
                   else torch.cat([p.vel_error for p in parts])),
        theta=torch.cat([p.theta for p in parts]), cond=cond,
        transformed=True)
    return out


def prepare_dataloaders(
    data, train_frac=0.8, train_batch_size=1024, eval_batch_size=1024,
    norm_dict=None, seed=0, pre_transform_kwargs=None, max_val_galaxies=None,
    deterministic_val=True, device='cuda', norm_chunk=65536,
    norm_max_stars=None, position='target',
):
    """Train/val iterables over stars on `device`, split by galaxy.

    Args:
        data: Output of `read_dataset_tensors`.
        train_frac: Fraction of galaxies in the training set.
        train_batch_size: Training batch size.
        eval_batch_size: Validation batch size.
        norm_dict: Normalization stats. Measured on the training stars,
            with `seed`, if None.
        seed: Seed of the split, the normalization and the validation
            pipeline.
        pre_transform_kwargs: kwargs of `build_transformation`.
        max_val_galaxies: Keep at most this many validation galaxies,
            a random subset.
        deterministic_val: Pass the validation stars through the
            pipeline once, with seed + 1.
        device: Device holding the tensors.
        norm_chunk: Stars per chunk when measuring `norm_dict`.
        norm_max_stars: See `compute_field_norm`.
        position: NLE position input, see `compute_field_norm`.

    Returns:
        train_loader: StarLoader of raw training stars.
        val_loader: StarLoader of the validation stars, transformed
            once if `deterministic_val`.
        norm_dict: Normalization stats.
    """
    pre_transform_kwargs = pre_transform_kwargs or {}
    num_stars = data['num_stars']
    G = len(num_stars)
    ns_t = torch.as_tensor(num_stars)

    rng = np.random.default_rng(seed)
    permutation = rng.permutation(G)
    n_train = int(train_frac * G)
    train_gal = permutation[:n_train]
    val_gal = permutation[n_train:]
    if max_val_galaxies is not None:
        val_gal = val_gal[:max_val_galaxies]

    # per-star galaxy id and per-galaxy star offsets
    gid = torch.repeat_interleave(torch.arange(G), ns_t)
    offsets = torch.zeros(G + 1, dtype=torch.int64)
    offsets[1:] = torch.cumsum(ns_t, 0)

    def stars_of(gals):
        gals = torch.as_tensor(np.sort(gals))
        starts, counts = offsets[gals], ns_t[gals]
        first = torch.repeat_interleave(torch.cumsum(counts, 0) - counts,
                                        counts)
        within = torch.arange(int(counts.sum())) - first
        return torch.repeat_interleave(starts, counts) + within

    train_idx = stars_of(train_gal)
    val_idx = stars_of(val_gal)
    print(f'[Data] {len(train_gal):,} train galaxies ({len(train_idx):,} stars), '
          f'{len(val_gal):,} val galaxies ({len(val_idx):,} stars)')

    pos = data['pos'].to(device)
    vel = data['vel'].to(device)
    theta_gal = data['theta'].to(device)
    cond_gal = None if data['cond'] is None else data['cond'].to(device)
    # only the rotation augmentation uses log_jscale
    jscale_gal = None
    if pre_transform_kwargs.get('apply_rotation', False):
        jscale_gal = data['log_jscale'].to(device)
    gid = gid.to(torch.int32).to(device)
    train_idx = train_idx.to(device)
    val_idx = val_idx.to(device)

    if norm_dict is None:
        print('Computing norm_dict from training stars (fixed seed)...')
        tg = torch.as_tensor(np.sort(train_gal), device=device)
        rng_devices = [device] if 'cuda' in str(device) else []
        with torch.random.fork_rng(devices=rng_devices):
            torch.manual_seed(seed)
            norm_dict = compute_field_norm(
                StarBatch(pos=pos[train_idx], vel=vel[train_idx],
                          theta=theta_gal[tg],
                          cond=None if cond_gal is None else cond_gal[tg],
                          log_jscale=(
                              None if jscale_gal is None
                              else jscale_gal[gid[train_idx].long()])),
                batch_size=norm_chunk, max_stars=norm_max_stars,
                seed=seed, position=position, **pre_transform_kwargs)
        if 'cuda' in str(device):
            torch.cuda.empty_cache()

    stars = StarBatch(pos=pos, vel=vel)
    gal_fields = {'theta': theta_gal, 'cond': cond_gal, 'log_jscale': jscale_gal}
    train_loader = StarLoader(stars, train_batch_size, shuffle=True, index=train_idx,
                              gal_fields=gal_fields, gal_id=gid)

    if deterministic_val:
        gv = gid[val_idx].long()
        pipeline = build_transformation(**pre_transform_kwargs)
        val_batch = _apply_pipeline_fixed(
            pipeline, pos[val_idx], vel[val_idx], theta_gal[gv],
            None if cond_gal is None else cond_gal[gv], seed=seed + 1,
            log_jscale=None if jscale_gal is None else jscale_gal[gv])
        val_loader = StarLoader(val_batch, eval_batch_size)
    else:
        val_loader = StarLoader(stars, eval_batch_size, index=val_idx,
                                gal_fields=gal_fields, gal_id=gid)

    return train_loader, val_loader, norm_dict

"""Train and validation batches of stars held on the training device."""

import numpy as np
import torch

from nle_dsph.data.batch import StarBatch
from nle_dsph.transforms.pipeline import (
    apply_in_chunks, build_transformation, compute_field_norm,
)


class StarLoader:
    """Iterable of StarBatches drawn from stars held in memory.

    Fields shared by all stars of a galaxy can be stored once per
    galaxy in `gal_fields` and are gathered through `star_gal_idx`.

    Args:
        star_batch: StarBatch with one row per star.
        batch_size: Stars per batch.
        shuffle: Permute the stars at the start of each epoch.
        star_idx: Indices of the stars to iterate over. All stars if
            None.
        gal_fields: Per-galaxy fields of the batches, e.g.
            {'theta': (G, n_params) tensor}. A None value leaves the
            field None.
        star_gal_idx: (S,) galaxy index of each star, used with
            `gal_fields`.
    """

    def __init__(self, star_batch: StarBatch, batch_size, shuffle=False, star_idx=None,
                 gal_fields=None, star_gal_idx=None):
        if star_idx is None:
            star_idx = torch.arange(star_batch.pos.shape[0], device=star_batch.pos.device)
        self.star_batch = star_batch
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.star_idx = star_idx
        self.gal_fields = gal_fields or {}
        self.star_gal_idx = star_gal_idx

    def __len__(self):
        return (len(self.star_idx) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        star_idx = self.star_idx
        if self.shuffle:
            star_idx = star_idx[torch.randperm(len(star_idx), device=star_idx.device)]
        for start in range(0, len(star_idx), self.batch_size):
            batch_star_idx = star_idx[start:start + self.batch_size]
            batch = self.star_batch[batch_star_idx]
            if self.gal_fields:
                batch_gal_idx = self.star_gal_idx[batch_star_idx].long()
                for name, values in self.gal_fields.items():
                    if values is not None:
                        setattr(batch, name, values[batch_gal_idx])
            yield batch


def _split_stars(num_stars, train_frac, max_val_galaxies=None, seed=0):
    """Randomly split the galaxies into train and val, and find their stars.

    All stars of a galaxy go to the same set.

    Args:
        num_stars: (G,) number of stars of each galaxy.
        train_frac: Fraction of galaxies in the training set.
        max_val_galaxies: Keep at most this many validation galaxies.
        seed: Seed of the split.

    Returns:
        star_gal_idx: (S,) galaxy index of each star.
        train_gal_idx: Sorted indices of the training galaxies.
        train_star_idx: Sorted indices of the training stars.
        val_star_idx: Sorted indices of the validation stars.
    """
    num_gals = len(num_stars)
    rng = np.random.default_rng(seed)

    # shuffle galaxies and split into train/val
    permutation = rng.permutation(num_gals)
    n_train = int(train_frac * num_gals)
    train_gal_idx = np.sort(permutation[:n_train])
    val_gal_idx = permutation[n_train:]
    if max_val_galaxies is not None:
        val_gal_idx = val_gal_idx[:max_val_galaxies]

    # split the stars by their train/val galaxies
    star_gal_idx = torch.repeat_interleave(torch.arange(num_gals), torch.as_tensor(num_stars))
    is_train_gal = torch.zeros(num_gals, dtype=torch.bool)
    is_train_gal[train_gal_idx] = True
    train_star_idx = torch.nonzero(is_train_gal[star_gal_idx]).squeeze(1)
    # not ~is_train_gal, since max_val_galaxies may leave galaxies out
    is_val_gal = torch.zeros(num_gals, dtype=torch.bool)
    is_val_gal[val_gal_idx] = True
    val_star_idx = torch.nonzero(is_val_gal[star_gal_idx]).squeeze(1)

    print(f'[Data] {len(train_gal_idx):,} train galaxies ({len(train_star_idx):,} stars), '
          f'{len(val_gal_idx):,} val galaxies ({len(val_star_idx):,} stars)')
    return star_gal_idx, torch.as_tensor(train_gal_idx), train_star_idx, val_star_idx


def _measure_norm(star_batch, gal_fields, star_gal_idx, train_star_idx, train_gal_idx,
                  pre_transform_kwargs, position='target', max_stars=None, seed=0,
                  chunk_size=65536):
    """Normalization stats of the training stars, with a fixed seed.

    theta and cond are passed once per training galaxy, the other
    fields once per training star.

    Args:
        star_batch: StarBatch with the pos and vel of every star.
        gal_fields: Per-galaxy theta, cond and log_jscale.
        star_gal_idx: (S,) galaxy index of each star.
        train_star_idx: Sorted indices of the training stars.
        train_gal_idx: Sorted indices of the training galaxies.
        pre_transform_kwargs: kwargs of `build_transformation`.
        position: NLE position input, see `compute_field_norm`.
        max_stars: Measure pos, vel and vel_error on at most this many
            training stars, drawn at random with replacement. theta
            and cond stay exact.
        seed: Seed of the subsample and the pipeline draws.
        chunk_size: Stars per call of the pipeline.

    Returns:
        norm_dict from `compute_field_norm`.
    """
    print('Computing norm_dict from training stars (fixed seed)...')

    # draw the subsample from the indices, before gathering any star
    norm_star_idx = train_star_idx
    if max_stars is not None and len(train_star_idx) > max_stars:
        generator = torch.Generator().manual_seed(seed)
        subsample = torch.randint(len(train_star_idx), (max_stars,), generator=generator)
        subsample = subsample.sort().values
        norm_star_idx = train_star_idx[subsample.to(train_star_idx.device)]
        print(f'Field normalization on {max_stars:,} of {len(train_star_idx):,} '
              'training stars')

    norm_stars = star_batch[norm_star_idx]
    norm_stars.theta = gal_fields['theta'][train_gal_idx]
    if gal_fields['cond'] is not None:
        norm_stars.cond = gal_fields['cond'][train_gal_idx]
    if gal_fields['log_jscale'] is not None:
        norm_stars.log_jscale = gal_fields['log_jscale'][star_gal_idx[norm_star_idx].long()]

    on_cuda = star_batch.pos.is_cuda
    with torch.random.fork_rng(devices=[star_batch.pos.device] if on_cuda else []):
        torch.manual_seed(seed)
        norm_dict = compute_field_norm(
            norm_stars, position=position, chunk_size=chunk_size, **pre_transform_kwargs)
    if on_cuda:
        torch.cuda.empty_cache()
    return norm_dict


def _fixed_val_batch(star_batch, gal_fields, star_gal_idx, val_star_idx, pre_transform_kwargs,
                     seed=0, chunk_size=1_048_576):
    """The validation stars passed once through the pipeline, with a fixed seed.

    Every epoch then sees the same validation observations.

    Args:
        star_batch: StarBatch with the pos and vel of every star.
        gal_fields: Per-galaxy theta, cond and log_jscale.
        star_gal_idx: (S,) galaxy index of each star.
        val_star_idx: Indices of the validation stars.
        pre_transform_kwargs: kwargs of `build_transformation`.
        seed: Seed of the pipeline draws.
        chunk_size: Stars per call of the pipeline.

    Returns:
        Transformed StarBatch of the validation stars.
    """
    val_stars = star_batch[val_star_idx]
    val_star_gal_idx = star_gal_idx[val_star_idx].long()
    for name, values in gal_fields.items():
        if values is not None:
            setattr(val_stars, name, values[val_star_gal_idx])

    pipeline = build_transformation(**pre_transform_kwargs)
    devices = [star_batch.pos.device] if star_batch.pos.is_cuda else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        parts = list(apply_in_chunks(pipeline, val_stars, chunk_size))
    val_batch = StarBatch.cat(parts)
    val_batch.transformed = True
    return val_batch


def prepare_dataloaders(
    data, train_frac=0.8, max_val_galaxies=None, pre_transform_kwargs=None,
    position='target', norm_dict=None, norm_max_stars=None, train_batch_size=1024,
    eval_batch_size=1024, deterministic_val=True, seed=0, device='cuda',
    norm_chunk=65536,
):
    """Train/val iterables over stars on `device`, split by galaxy.

    Args:
        data: Output of `read_dataset_tensors`. Its tensors are replaced
            by their copies on `device`.
        train_frac: Fraction of galaxies in the training set.
        max_val_galaxies: Keep at most this many validation galaxies,
            a random subset.
        pre_transform_kwargs: kwargs of `build_transformation`.
        position: NLE position input, see `compute_field_norm`.
        norm_dict: Normalization stats. Measured on the training stars,
            with `seed`, if None.
        norm_max_stars: Measure `norm_dict` on at most this many
            training stars.
        train_batch_size: Training batch size.
        eval_batch_size: Validation batch size.
        deterministic_val: Pass the validation stars through the
            pipeline once, with seed + 1.
        seed: Seed of the split, the normalization and the validation
            pipeline.
        device: Device holding the tensors.
        norm_chunk: Stars per chunk when measuring `norm_dict`.

    Raises:
        ValueError: If `apply_rotation` is set and `data` has no
            `log_jscale`.

    Returns:
        train_loader: StarLoader of raw training stars.
        val_loader: StarLoader of the validation stars, transformed
            once if `deterministic_val`.
        norm_dict: Normalization stats.
    """
    pre_transform_kwargs = pre_transform_kwargs or {}

    # split the dataset into train/val
    star_gal_idx, train_gal_idx, train_star_idx, val_star_idx = _split_stars(
        num_stars=data['num_stars'],
        train_frac=train_frac,
        max_val_galaxies=max_val_galaxies,
        seed=seed,
    )

    # move the dataset to the device
    data['pos'] = data['pos'].to(device)
    data['vel'] = data['vel'].to(device)
    data['theta'] = data['theta'].to(device)
    if data['cond'] is not None:
        data['cond'] = data['cond'].to(device)

    # log_jscale is only needed if there is rotation augmentation
    if pre_transform_kwargs.get('apply_rotation', False):
        if data['log_jscale'] is None:
            raise ValueError('apply_rotation needs the dataset column stellar_log_jscale')
        data['log_jscale'] = data['log_jscale'].to(device)
        log_jscale = data['log_jscale']
    else:
        log_jscale = None

    star_batch = StarBatch(pos=data['pos'], vel=data['vel'])
    gal_fields = {
        'theta': data['theta'],
        'cond': data['cond'],
        'log_jscale': log_jscale
    }
    star_gal_idx = star_gal_idx.to(torch.int32).to(device)
    train_gal_idx = train_gal_idx.to(device)
    train_star_idx = train_star_idx.to(device)
    val_star_idx = val_star_idx.to(device)

    # compute the norm dict
    # because the training features are computed on the fly (e.g. projection augmentation), we need
    # to pass the dataset through the pre_transform pipeline
    if norm_dict is None:
        norm_dict = _measure_norm(
            star_batch=star_batch,
            gal_fields=gal_fields,
            star_gal_idx=star_gal_idx,
            train_star_idx=train_star_idx,
            train_gal_idx=train_gal_idx,
            pre_transform_kwargs=pre_transform_kwargs,
            position=position,
            max_stars=norm_max_stars,
            seed=seed,
            chunk_size=norm_chunk,
        )

    # create the data loader
    train_loader = StarLoader(
        star_batch,
        batch_size=train_batch_size,
        shuffle=True,
        star_idx=train_star_idx,
        gal_fields=gal_fields,
        star_gal_idx=star_gal_idx,
    )
    if deterministic_val:
        # pre_transform can be random; this option gives the same validation set every epoch
        val_batch = _fixed_val_batch(
            star_batch=star_batch,
            gal_fields=gal_fields,
            star_gal_idx=star_gal_idx,
            val_star_idx=val_star_idx,
            pre_transform_kwargs=pre_transform_kwargs,
            seed=seed + 1,
        )
        val_loader = StarLoader(val_batch, batch_size=eval_batch_size)
    else:
        val_loader = StarLoader(
            star_batch,
            batch_size=eval_batch_size,
            star_idx=val_star_idx,
            gal_fields=gal_fields,
            star_gal_idx=star_gal_idx,
        )

    return train_loader, val_loader, norm_dict

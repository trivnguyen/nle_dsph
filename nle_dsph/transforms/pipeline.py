"""Build the observation pipeline and measure normalization stats."""

import torch

from ..data.batch import StarBatch
from .projection import RandomProjection
from .rotation import AddRotation
from .uncertainty import UncertaintySampler
from .features import radius_features


class Compose:
    """Apply transforms to a StarBatch in order.

    Args:
        transforms: List of callables mapping StarBatch to StarBatch.
    """

    def __init__(self, transforms: list):
        self.transforms = transforms

    def __call__(self, batch: StarBatch) -> StarBatch:
        for transform in self.transforms:
            batch = transform(batch)
        return batch


def apply_in_chunks(pipeline, batch: StarBatch, chunk_size: int):
    """Apply `pipeline` to consecutive chunks of `batch`.

    Args:
        pipeline: Callable mapping a StarBatch to a StarBatch.
        batch: StarBatch, one row per star.
        chunk_size: Stars per call of `pipeline`.

    Yields:
        The transformed chunks, in order.
    """
    for start in range(0, len(batch.pos), chunk_size):
        yield pipeline(batch[start:start + chunk_size])


def build_transformation(
    apply_projection: bool = True,
    projection_args: dict = None,
    apply_uncertainty: bool = False,
    uncertainty_args=None,
    apply_rotation: bool = False,
    rotation_args: dict = None,
) -> Compose:
    """
    Build the observation pipeline: rotation, projection, uncertainty.

    Args:
        apply_projection: Add `RandomProjection`.
        projection_args: kwargs of `RandomProjection`.
        apply_uncertainty: Add `UncertaintySampler`.
        uncertainty_args: kwargs of `UncertaintySampler`, a dict or a
            list of dicts, one per perturbed velocity component.
        apply_rotation: Prepend `AddRotation`.
        rotation_args: kwargs of `AddRotation`.

    Returns:
        Compose of the transforms, in the order above.

    Raises:
        ValueError: If `apply_rotation` is set without a projection
            along axis 2, or `apply_uncertainty` without
            `uncertainty_args`.
    """
    transforms = []

    if apply_rotation:
        projection_axis = (projection_args or {}).get('axis', None)
        if not apply_projection or projection_axis != 2:
            raise ValueError(
                'apply_rotation sets the viewing angle itself; use '
                "apply_projection=True with projection_args['axis'] = 2. "
                'A random projection would discard the inclination.')
        transforms.append(AddRotation(**(rotation_args or {})))

    if apply_projection:
        transforms.append(RandomProjection(**(projection_args or {})))

    if apply_uncertainty:
        if uncertainty_args is None:
            raise ValueError(
                '`uncertainty_args` must be provided when '
                '`apply_uncertainty` is True.')
        if not isinstance(uncertainty_args, (list, tuple)):
            uncertainty_args = [uncertainty_args]
        for args in uncertainty_args:
            transforms.append(UncertaintySampler(**args))

    return Compose(transforms)


def compute_field_norm(
    batch: StarBatch, position: str = 'target', chunk_size: int = 4096,
    **pre_transform_kwargs
) -> dict:
    """Measure the loc/scale normalization of each StarBatch field.

    Each field is mapped to ~[-1, 1]: loc is the midrange and scale the
    half-range of each component, floored at 1e-6. pos, vel and
    vel_error are measured after the observation pipeline, pos as the
    radius features for a radius model, theta and cond on the input.

    Args:
        batch: Raw StarBatch with `pos`, `vel` and `theta` set. theta
            and cond may be given per galaxy.
        position: NLE position input. For 'radius' and 'radius_angle'
            the pos stats are those of the radius features.
        chunk_size: Stars per call of the pipeline.
        **pre_transform_kwargs: kwargs of `build_transformation`.

    Returns:
        Dict of `<field>_loc` and `<field>_scale` lists for pos, vel,
        vel_error, theta and cond (if `batch.cond` is set). theta
        includes the labels appended by the transforms.
    """
    pipeline = build_transformation(**pre_transform_kwargs)
    features = radius_features(position)

    # the per-star fields; theta and cond may be per galaxy
    stars = StarBatch(pos=batch.pos, vel=batch.vel, log_jscale=batch.log_jscale)

    lo, hi = {}, {}

    def _update(name, value):
        v_min, v_max = value.min(dim=0)[0], value.max(dim=0)[0]
        lo[name] = v_min if name not in lo else torch.minimum(lo[name], v_min)
        hi[name] = v_max if name not in hi else torch.maximum(hi[name], v_max)

    # running per-component min/max over the transformed chunks
    for out in apply_in_chunks(pipeline, stars, chunk_size):
        if features is not None:
            out = features(out)
        _update('pos', out.pos)
        _update('vel', out.vel)
        _update('vel_error',
                torch.zeros_like(out.vel) if out.vel_error is None
                else out.vel_error)

    _floor = lambda scale: scale.clamp_min(1e-6)  # avoid divide-by-zero

    for name in ('theta', 'cond'):
        field = getattr(batch, name, None)
        if field is not None:
            _update(name, field)

    # labels appended by a transform: use their prior range
    for transform in pipeline.transforms:
        extra_min = getattr(transform, 'theta_min', None)
        if extra_min is None or 'theta' not in lo:
            continue
        extra_max = transform.theta_max
        lo['theta'] = torch.cat([lo['theta'], torch.tensor(
            extra_min, dtype=lo['theta'].dtype, device=lo['theta'].device)])
        hi['theta'] = torch.cat([hi['theta'], torch.tensor(
            extra_max, dtype=hi['theta'].dtype, device=hi['theta'].device)])

    norm = {}
    for name in ('pos', 'vel', 'vel_error', 'theta', 'cond'):
        if name not in lo:
            continue
        f_min, f_max = lo[name], hi[name]
        norm[f'{name}_loc'] = ((f_max + f_min) / 2).tolist()
        norm[f'{name}_scale'] = _floor((f_max - f_min) / 2).tolist()

    return norm

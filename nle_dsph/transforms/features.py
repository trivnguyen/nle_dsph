"""Model features computed from the sky positions."""

import dataclasses

import torch
import torch.nn as nn

from ..data.batch import StarBatch


class RadiusFeatures:
    """Replace sky positions by log10 R, optionally with X/R and Y/R.

    Args:
        with_direction: Also return the direction (X/R, Y/R).
    """

    def __init__(self, with_direction: bool = False):
        self.with_direction = with_direction

    def __call__(self, batch: StarBatch) -> StarBatch:
        """Radius features of a batch of projected stars.

        Args:
            batch: StarBatch with (B, 2) sky positions in kpc.

        Returns:
            StarBatch whose `pos` is (B, 1) log10(R / kpc), or (B, 3)
            with X/R and Y/R appended.
        """
        radius = batch.pos.norm(dim=1, keepdim=True)
        log_r = torch.log10(radius + 1e-6)
        if self.with_direction:
            direction = batch.pos / radius.clamp_min(1e-12)
            pos = torch.cat([log_r, direction], dim=1)
        else:
            pos = log_r
        return dataclasses.replace(batch, pos=pos)


def radius_features(position: str):
    """The radius features of an NLE position input.

    Args:
        position: NLE position input, e.g. 'radius'.

    Returns:
        `RadiusFeatures` for 'radius' and 'radius_angle', None for
        position inputs that use (x, y) directly.
    """
    if position == 'radius':
        return RadiusFeatures(with_direction=False)
    if position == 'radius_angle':
        return RadiusFeatures(with_direction=True)
    return None


class Standardize(nn.Module):
    """(value - loc) / scale for each field, from a norm_dict.

    loc and scale are buffers, so they move with the module and are
    saved with it.

    Args:
        norm_dict: `<field>_loc` and `<field>_scale` for each field.
        fields: Names of the fields to standardize.
    """

    def __init__(self, norm_dict: dict, fields):
        super().__init__()
        self.fields = tuple(fields)
        for field in self.fields:
            loc = torch.tensor(norm_dict[f'{field}_loc'], dtype=torch.float32)
            scale = torch.tensor(norm_dict[f'{field}_scale'], dtype=torch.float32)
            self.register_buffer(f'{field}_loc', loc)
            self.register_buffer(f'{field}_scale', scale)

    def forward(self, batch: StarBatch) -> StarBatch:
        """Standardize every field of `batch`; fields that are None stay None."""
        standardized = {}
        for field in self.fields:
            value = getattr(batch, field)
            if value is None:
                standardized[field] = None
                continue
            loc = getattr(self, f'{field}_loc')
            scale = getattr(self, f'{field}_scale')
            standardized[field] = (value - loc) / scale
        return dataclasses.replace(batch, **standardized)

    def inverse(self, fields, values: torch.Tensor) -> torch.Tensor:
        """Undo the standardization of concatenated fields.

        Args:
            fields: Names of the fields concatenated in `values`.
            values: (..., total columns) standardized values.

        Returns:
            `values` in the units of the fields.
        """
        loc = torch.cat([getattr(self, f'{field}_loc') for field in fields])
        scale = torch.cat([getattr(self, f'{field}_scale') for field in fields])
        return values * scale + loc

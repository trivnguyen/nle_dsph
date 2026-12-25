"""Batch of stars passed between the readers, the pipeline and the NLE."""

import dataclasses

import torch
from torch import Tensor


@dataclasses.dataclass
class StarBatch:
    """A batch of stars, one per row, in unnormalized units.

    `compute_field_norm` also takes theta and cond with one row per
    galaxy.

    Attributes:
        pos: (B, 3) Cartesian positions; (B, 2) sky positions after
            `RandomProjection`.
        vel: (B, 3) Cartesian velocities; (B, k) after projection,
            v_los first, then the proper motions if kept.
        vel_error: (B, k) measurement sigma of each velocity. None
            until set.
        theta: (B, n_params) inferred parameters. None for observed
            data.
        cond: (B, n_cond) measured conditioning variables, e.g. the
            stellar half-light radius. None when unused.
        transformed: True once the observation pipeline has been
            applied.
        log_jscale: (B, 1) log10 of the host galaxy's angular-momentum
            scale R_h sigma_3D [kpc km/s]. None unless the rotation
            augmentation is on.
    """

    pos: Tensor
    vel: Tensor
    vel_error: Tensor | None = None
    theta: Tensor | None = None
    cond: Tensor | None = None
    transformed: bool = False
    log_jscale: Tensor | None = None

    def _map(self, function) -> "StarBatch":
        """New StarBatch with `function` applied to every tensor field."""
        values = {}
        for field in dataclasses.fields(self):
            value = getattr(self, field.name)
            if isinstance(value, Tensor):
                value = function(value)
            values[field.name] = value
        return StarBatch(**values)

    def clone(self) -> "StarBatch":
        """Return a deep copy."""
        return self._map(lambda value: value.clone())

    def to(self, device) -> "StarBatch":
        """Move all present tensor fields to `device`.

        Args:
            device: Target torch device.

        Returns:
            New StarBatch on `device`.
        """
        return self._map(lambda value: value.to(device))

    def __getitem__(self, rows) -> "StarBatch":
        """Select rows of every present tensor field.

        Args:
            rows: Index, slice or boolean mask over the stars.

        Returns:
            New StarBatch with the selected stars.
        """
        return self._map(lambda value: value[rows])

    @classmethod
    def cat(cls, batches) -> "StarBatch":
        """Join batches along the stars, like torch.cat.

        Args:
            batches: StarBatches with the same fields set.

        Returns:
            New StarBatch with the stars of all batches, in order, and
            the `transformed` flag of the first.
        """
        values = {}
        for field in dataclasses.fields(cls):
            first = getattr(batches[0], field.name)
            if isinstance(first, Tensor):
                values[field.name] = torch.cat([getattr(batch, field.name) for batch in batches])
            else:
                values[field.name] = first
        return cls(**values)

    def concat(self, fields) -> Tensor:
        """Concatenate the named fields along columns.

        Args:
            fields: Field names, e.g. ['pos', 'theta', 'cond'].

        Returns:
            (B, total columns) tensor, fields in the given order.

        Raises:
            ValueError: If a named field is None.
        """
        columns = []
        for field in fields:
            value = getattr(self, field)
            if value is None:
                raise ValueError(f'batch.{field} is required but was None')
            columns.append(value)
        return torch.cat(columns, dim=1)

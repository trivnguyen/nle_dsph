"""Batch of stars passed between the readers, the pipeline and the NLE."""

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass
class StarBatch:
    """A batch of stars, one per row, in unnormalized units.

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
            scale R_h sigma_3D [kpc km/s]. None when unused.
    """

    pos: Tensor
    vel: Tensor
    vel_error: Tensor | None = None
    theta: Tensor | None = None
    cond: Tensor | None = None
    transformed: bool = False
    log_jscale: Tensor | None = None

    def clone(self) -> "StarBatch":
        """Return a deep copy."""
        return StarBatch(
            pos=self.pos.clone(),
            vel=self.vel.clone(),
            vel_error=(None if self.vel_error is None
                       else self.vel_error.clone()),
            theta=None if self.theta is None else self.theta.clone(),
            cond=None if self.cond is None else self.cond.clone(),
            transformed=self.transformed,
            log_jscale=(None if self.log_jscale is None
                        else self.log_jscale.clone()),
        )

    def to(self, device) -> "StarBatch":
        """Move all present tensor fields to `device`.

        Args:
            device: Target torch device.

        Returns:
            New StarBatch on `device`.
        """
        return StarBatch(
            pos=self.pos.to(device),
            vel=self.vel.to(device),
            vel_error=(None if self.vel_error is None
                       else self.vel_error.to(device)),
            theta=None if self.theta is None else self.theta.to(device),
            cond=None if self.cond is None else self.cond.to(device),
            transformed=self.transformed,
            log_jscale=(None if self.log_jscale is None
                        else self.log_jscale.to(device)),
        )

    def __getitem__(self, rows) -> "StarBatch":
        """Select rows of every present tensor field.

        Args:
            rows: Index, slice or boolean mask over the stars.

        Returns:
            New StarBatch with the selected stars.
        """
        return StarBatch(
            pos=self.pos[rows],
            vel=self.vel[rows],
            vel_error=None if self.vel_error is None else self.vel_error[rows],
            theta=None if self.theta is None else self.theta[rows],
            cond=None if self.cond is None else self.cond[rows],
            transformed=self.transformed,
            log_jscale=None if self.log_jscale is None else self.log_jscale[rows],
        )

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

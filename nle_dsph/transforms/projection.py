"""Random line-of-sight projection of Cartesian phase space."""

import torch

from ..data.batch import StarBatch


class RandomProjection:
    """Project stars onto the sky along a line-of-sight axis.

    Given the line-of-sight ``axis``, the sky-plane axes are
    ``(axis + 1) % 3, (axis + 2) % 3``, for ``pos`` and for the proper
    motions. ``vel`` holds v_los first, then the proper motions if kept.

    Args:
        axis: Line-of-sight axis, 0, 1 or 2. If None, one random
            rotation is drawn per batch, shared by all its stars, and
            the line of sight is the rotated z axis.
        use_proper_motions: Also keep the two sky-plane velocities
            (proper motions [km/s]).
        components: Velocity columns to keep, in order, out of
            (v_los, pm_1, pm_2), e.g. ``(1, 2)`` for proper motions
            only. Implies ``use_proper_motions``.
    """

    def __init__(self, axis=None, use_proper_motions: bool = False,
                 components=None):
        self.axis = axis
        self.components = None if components is None else tuple(components)
        self.use_proper_motions = use_proper_motions or (
            self.components is not None)

    def __call__(self, batch: StarBatch) -> StarBatch:
        batch = batch.clone()

        if self.axis is None:
            R = _random_rotation_matrix().to(batch.pos.device)
            pos = torch.matmul(batch.pos, R)
            vel = torch.matmul(batch.vel, R)
            axis = 2
        else:
            pos = batch.pos
            vel = batch.vel
            axis = self.axis

        other1 = (axis + 1) % 3
        other2 = (axis + 2) % 3

        pos_proj = torch.stack([pos[:, other1], pos[:, other2]], dim=1)

        if self.use_proper_motions:
            vel_proj = torch.stack(
                [vel[:, axis], vel[:, other1], vel[:, other2]], dim=1
            )
            if self.components is not None:
                vel_proj = vel_proj[:, list(self.components)]
        else:
            vel_proj = vel[:, axis].unsqueeze(1)

        batch.pos = pos_proj
        batch.vel = vel_proj
        return batch


def _random_rotation_matrix() -> torch.Tensor:
    """Draw a uniformly random rotation from a random unit quaternion.

    Returns:
        (3, 3) rotation matrix.
    """
    q = torch.randn(4)
    q /= torch.norm(q)

    q0, q1, q2, q3 = q.unbind()
    R = torch.tensor([
        [1 - 2*q2**2 - 2*q3**2, 2*q1*q2 - 2*q3*q0, 2*q1*q3 + 2*q2*q0],
        [2*q1*q2 + 2*q3*q0, 1 - 2*q1**2 - 2*q3**2, 2*q2*q3 - 2*q1*q0],
        [2*q1*q3 - 2*q2*q0, 2*q2*q3 + 2*q1*q0, 1 - 2*q1**2 - 2*q2**2]
    ])
    return R

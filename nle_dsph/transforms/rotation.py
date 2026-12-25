"""Rotation and viewing inclination as a training augmentation."""

import numpy as np
import torch

from ..data.batch import StarBatch


class AddRotation:
    """Rotate non-rotating stars by v_phi reflection, then incline them.

    Each retrograde star (L_z < 0) has its v_phi reflected, at fixed
    position, with probability q = k tanh(|L_z| / J0), so that

        P(L_z > 0 | |L_z|) = (1 + k tanh(|L_z| / J0)) / 2,

    agama's rotating COM DF with rotFrac = k and Jphi0 = J0. The
    reflection keeps E, |L| and |L_z|, so the result is a steady state
    in spherical and axisymmetric potentials. J0 = j0 10**log_jscale,
    with log_jscale = log10(R_h V) [kpc km/s], so j0 is dimensionless.

    The stars are then viewed at inclination i (agama Euler angles
    alpha = gamma = 0, beta = i), with Z along the line of sight:

        X = x,  Y = y cos i + z sin i,  Z = -y sin i + z cos i.

    Each star draws its own (k, log10 j0, cos i), appended to
    `batch.theta`, if present, in the order of `LABELS`.

    Args:
        rot_frac_range: Uniform range of k (agama's rotFrac), in [0, 1].
        log_j0_range: Uniform range of log10 j0.
        cos_inc_range: Uniform range of cos i, in [0, 1].
    """

    LABELS = ('rot_frac', 'rot_log_j0', 'cos_inc')

    def __init__(self, rot_frac_range=(0.0, 1.0), log_j0_range=(-1.0, 1.0),
                 cos_inc_range=(0.0, 1.0)):
        rot_frac_lo, rot_frac_hi = rot_frac_range
        log_j0_lo, log_j0_hi = log_j0_range
        cos_inc_lo, cos_inc_hi = cos_inc_range
        if not 0.0 <= rot_frac_lo <= rot_frac_hi <= 1.0:
            raise ValueError(f'rot_frac_range must lie in [0, 1], got '
                             f'{rot_frac_range}')
        if not 0.0 <= cos_inc_lo <= cos_inc_hi <= 1.0:
            raise ValueError(f'cos_inc_range must lie in [0, 1], got '
                             f'{cos_inc_range}')
        if log_j0_lo > log_j0_hi:
            raise ValueError(f'log_j0_range is reversed: {log_j0_range}')
        self.theta_min = (rot_frac_lo, log_j0_lo, cos_inc_lo)
        self.theta_max = (rot_frac_hi, log_j0_hi, cos_inc_hi)

    def _uniform(self, n, lo, hi, like):
        return lo + (hi - lo) * torch.rand(n, device=like.device,
                                           dtype=like.dtype)

    def __call__(self, batch: StarBatch) -> StarBatch:
        if batch.pos.shape[1] != 3 or batch.vel.shape[1] != 3:
            raise ValueError('AddRotation needs raw 3-D pos/vel; it must '
                             'run before the projection.')
        if batch.log_jscale is None:
            raise ValueError('AddRotation needs batch.log_jscale (the '
                             'galaxy angular-momentum scale); set '
                             'jscale_column in the data config.')
        batch = batch.clone()
        n = batch.pos.shape[0]
        pos, vel = batch.pos, batch.vel

        rot_frac = self._uniform(n, self.theta_min[0], self.theta_max[0], pos)
        log_j0 = self._uniform(n, self.theta_min[1], self.theta_max[1], pos)
        cos_inc = self._uniform(n, self.theta_min[2], self.theta_max[2], pos)

        # reflect v_phi of retrograde stars with probability q
        x, y = pos[:, 0], pos[:, 1]
        lz = x * vel[:, 1] - y * vel[:, 0]
        j0 = 10.0 ** (log_j0 + batch.log_jscale[:, 0])
        prob_reflect = rot_frac * torch.tanh(lz.abs() / j0)
        flip = (lz < 0) & (torch.rand(n, device=pos.device) < prob_reflect)
        # v - 2 v_phi phi_hat, with v_phi phi_hat = L_z (-y, x) / R^2
        radius_sq = (x * x + y * y).clamp_min(1e-30)
        factor = torch.where(flip, 2.0 * lz / radius_sq,
                             torch.zeros_like(lz))
        vel = vel.clone()
        vel[:, 0] = vel[:, 0] + factor * y
        vel[:, 1] = vel[:, 1] - factor * x

        sin_inc = torch.sqrt((1.0 - cos_inc * cos_inc).clamp_min(0.0))
        batch.pos = _incline(pos, cos_inc, sin_inc)
        batch.vel = _incline(vel, cos_inc, sin_inc)

        if batch.theta is not None:
            drawn = torch.stack([rot_frac, log_j0, cos_inc], dim=1)
            batch.theta = torch.cat([batch.theta, drawn.to(batch.theta)],
                                    dim=1)
        return batch


def log_jscale(vel: np.ndarray, num_stars: np.ndarray,
               log_r_kpc: np.ndarray) -> np.ndarray:
    """log10(R sigma_3D) [kpc km/s] of each galaxy, the scale of J0.

    sigma_3D is the root-sum-square of the three velocity dispersions
    (ddof = 0) of the galaxy's stars.

    Args:
        vel: (S, 3) velocities [km/s] of the stars of G galaxies, each
            galaxy's stars in one consecutive block.
        num_stars: (G,) number of stars of each galaxy.
        log_r_kpc: (G,) log10 R [kpc] of each galaxy.

    Returns:
        (G,) log10(R sigma_3D).
    """
    starts = np.concatenate([[0], np.cumsum(num_stars)[:-1]])
    counts = num_stars[:, None].astype(np.float64)
    vel64 = vel.astype(np.float64)
    mean = np.add.reduceat(vel64, starts, axis=0) / counts
    mean_sq = np.add.reduceat(vel64 * vel64, starts, axis=0) / counts
    sigma_3d = np.sqrt(np.clip(mean_sq - mean * mean, 0, None).sum(axis=1))
    return log_r_kpc + np.log10(sigma_3d)


def _incline(vec: torch.Tensor, cos_inc: torch.Tensor,
             sin_inc: torch.Tensor) -> torch.Tensor:
    """Intrinsic (x, y, z) to observer (X, Y, Z), Z along the LOS."""
    out = torch.empty_like(vec)
    out[:, 0] = vec[:, 0]
    out[:, 1] = cos_inc * vec[:, 1] + sin_inc * vec[:, 2]
    out[:, 2] = -sin_inc * vec[:, 1] + cos_inc * vec[:, 2]
    return out

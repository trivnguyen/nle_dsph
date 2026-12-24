"""Rotation and viewing inclination as a training-time augmentation.

The stored 6-D samples are non-rotating: their DF is even in L_z. Agama's
rotating COM DF (QuasiSpherical with rotFrac, Jphi0) multiplies that DF
by [1 + k tanh(L_z / J0)], an odd-in-L_z part that leaves the density and
every even velocity moment unchanged. The same distribution follows from
a non-rotating sample by reflecting the azimuthal velocity of each
retrograde star (L_z < 0), at fixed position, with probability
q = k tanh(|L_z| / J0). Prograde stars are left alone. Since the
non-rotating DF is symmetric in L_z and the reflection keeps E, |L| and
|L_z|, the result has

    P(L_z > 0 | |L_z|) = (1 + q) / 2 = (1 + k tanh(|L_z| / J0)) / 2,

exactly agama's DF, and k = 0 leaves the sample untouched (the
equivalence was checked against agama to |z| <= 2.1 in binned moments,
claude/rotation_projection/flip_vs_rotfrac.py). L_z is an integral of
motion in spherical and axisymmetric potentials, so the result is a
steady state in both.

The galaxy is then viewed at inclination i with agama's Euler convention
(alpha = gamma = 0): X = x, Y = y cos i + z sin i, Z = -y sin i + z cos i,
Z along the line of sight. The rotation axis z projects onto the sky Y
axis; the observer frame must then be projected with a fixed axis 2
(`RandomProjection(axis=2)`), never a random one.

Every star draws its own (k, log10 j0, cos i). For the per-star NLE this
is a valid training pair: given theta and the rotation parameters, stars
are independent draws, so nothing ties the draws of one galaxy's stars.
"""

import torch

from .basic import StarBatch


class AddRotation:
    """Rotate the stored stars by v_phi reflection, then incline them.

    J0 = j0 * 10**log_jscale, with `batch.log_jscale` the host galaxy's
    log10(R_h * V) in kpc km/s (V: halo circular velocity at R_h or the
    stars' sigma_3D, see `datasets.read_datasets_f32`), so j0 is
    dimensionless. The three
    drawn values are appended to `batch.theta` (when present) in the
    order of `LABELS`.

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
        # Reason: the norm reads these to extend theta's loc/scale, since
        # the appended labels never exist in the stored per-galaxy table.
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

        # reflect v_phi of retrograde stars with q = k tanh(|L_z| / J0)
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

        # view at inclination i: rotate about the x axis (agama Euler beta)
        sin_inc = torch.sqrt((1.0 - cos_inc * cos_inc).clamp_min(0.0))
        batch.pos = _incline(pos, cos_inc, sin_inc)
        batch.vel = _incline(vel, cos_inc, sin_inc)

        if batch.theta is not None:
            drawn = torch.stack([rot_frac, log_j0, cos_inc], dim=1)
            batch.theta = torch.cat([batch.theta, drawn.to(batch.theta)],
                                    dim=1)
        return batch


def _incline(vec: torch.Tensor, cos_inc: torch.Tensor,
             sin_inc: torch.Tensor) -> torch.Tensor:
    """Intrinsic (x, y, z) -> observer (X, Y, Z), Z along the sightline."""
    out = torch.empty_like(vec)
    out[:, 0] = vec[:, 0]
    out[:, 1] = cos_inc * vec[:, 1] + sin_inc * vec[:, 2]
    out[:, 2] = -sin_inc * vec[:, 1] + cos_inc * vec[:, 2]
    return out

"""Kinematic catalogue of one observed galaxy."""

from dataclasses import dataclass

import numpy as np


@dataclass
class Observation:
    """One galaxy's observed stars.

    Attributes:
        vlos_kms: Line-of-sight velocities, (n_stars,) in km/s,
            heliocentric or systemic-subtracted.
        vlos_err_kms: Velocity uncertainties sigma, (n_stars,) in km/s,
            linear, not log10.
        log_rstar_kpc: log10 r_star [kpc], the model's `cond`.
        pos_kpc: Tangent-plane positions, (n_stars, 2) in kpc, or None.
        R_proj_kpc: Projected radii, (n_stars,) in kpc, or None.
        use: 'position' or 'radius', the geometry given to the model.
            Inferred when only one is set, required when both are.
        log_rstar_err_dex: Uncertainty on `log_rstar_kpc` in dex.
            Required unless log r_star is pinned.
        name: Output file name.
        theta_true: True labels of a simulated galaxy, (n_labels,), in
            label units (radii in units of r_star). None for real data.

    Raises:
        ValueError: If neither `pos_kpc` nor `R_proj_kpc` is given, if
            both are given without `use`, if `use` names a field that
            is None, or if an array's shape does not match `vlos_kms`.
    """

    vlos_kms: np.ndarray
    vlos_err_kms: np.ndarray
    log_rstar_kpc: float
    pos_kpc: np.ndarray | None = None
    R_proj_kpc: np.ndarray | None = None
    use: str | None = None
    log_rstar_err_dex: float | None = None
    name: str = 'unnamed'
    theta_true: np.ndarray | None = None

    def __post_init__(self):
        has_pos = self.pos_kpc is not None
        has_radius = self.R_proj_kpc is not None

        if not (has_pos or has_radius):
            raise ValueError('give pos_kpc (n_stars, 2) or R_proj_kpc (n_stars,); neither was set')

        if self.use is None:
            if has_pos and has_radius:
                raise ValueError("pos_kpc and R_proj_kpc are both set; choose one with "
                                 "use='position' or use='radius'")
            self.use = 'position' if has_pos else 'radius'

        if self.use not in ('position', 'radius'):
            raise ValueError(f"use={self.use!r}; expected 'position' or 'radius'")
        if self.use == 'position' and not has_pos:
            raise ValueError("use='position' but pos_kpc is None")
        if self.use == 'radius' and not has_radius:
            raise ValueError("use='radius' but R_proj_kpc is None")

        n = len(self.vlos_kms)
        if np.shape(self.vlos_err_kms) != (n,):
            raise ValueError(f'vlos_err_kms has shape {np.shape(self.vlos_err_kms)}, '
                             f'expected ({n},) to match {n} velocities')
        if has_pos and np.shape(self.pos_kpc) != (n, 2):
            raise ValueError(f'pos_kpc has shape {np.shape(self.pos_kpc)}, '
                             f'expected ({n}, 2) to match {n} velocities')
        if has_radius and np.shape(self.R_proj_kpc) != (n,):
            raise ValueError(f'R_proj_kpc has shape {np.shape(self.R_proj_kpc)}, '
                             f'expected ({n},) to match {n} velocities')

    @property
    def n_stars(self) -> int:
        """Number of stars in the catalogue."""
        return len(self.vlos_kms)

    def model_positions(self) -> np.ndarray:
        """Positions as the array the NLE takes as `pos`.

        Returns:
            (n_stars, 2) float32 array in kpc: `pos_kpc`, or (R, 0)
            for `use='radius'`.
        """
        if self.use == 'position':
            return np.asarray(self.pos_kpc, dtype=np.float32)
        packed = np.zeros((self.n_stars, 2), dtype=np.float32)
        packed[:, 0] = np.asarray(self.R_proj_kpc, dtype=np.float32)
        return packed

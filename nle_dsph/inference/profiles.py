"""Analytic Zhao (generalized NFW) density profile."""

import numpy as np

__all__ = ['ZHAO_LABELS', 'log_rho_150', 'zhao_logrho']

# Label names of the Zhao halo parameters, in the order the functions take them.
ZHAO_LABELS = ('dm_alpha', 'dm_beta', 'dm_gamma', 'dm_log_rdm', 'dm_log_rho0')


def zhao_logrho(theta, r_kpc):
    """log10 of the Zhao density [Msun kpc^-3].

    Args:
        theta: (n_samples, >=5) array whose first five columns are
            alpha, beta, gamma, log10 r_dm [kpc], log10 rho0.
        r_kpc: (n_radii,) radii [kpc].

    Returns:
        (n_samples, n_radii) array of log10 rho.

    Example:
        >>> theta = np.array([[1.0, 3.0, 1.0, 0.0, 7.0]])
        >>> round(float(zhao_logrho(theta, np.array([1.0]))[0, 0]), 6)
        6.39794
    """
    theta = np.atleast_2d(np.asarray(theta, dtype=float))
    alpha = theta[:, 0:1]
    beta = theta[:, 1:2]
    gamma = theta[:, 2:3]
    log_rdm = theta[:, 3:4]
    log_rho0 = theta[:, 4:5]
    x = np.asarray(r_kpc, dtype=float)[None, :] / 10 ** log_rdm
    return (log_rho0 - gamma * np.log10(x)
            + (gamma - beta) / alpha * np.log10(1 + x ** alpha))


def log_rho_150(theta, log_rstar):
    """log10 of the Zhao density at 150 pc [Msun kpc^-3].

    Args:
        theta: (n_samples, >=5) array in label space, whose first five
            columns are `ZHAO_LABELS`: alpha, beta, gamma, `dm_log_rdm`
            (log10 of the scale radius in units of r_star) and
            `dm_log_rho0`.
        log_rstar: log10 r_star [kpc], scalar or (n_samples,).

    Returns:
        (n_samples,) array of log10 rho(150 pc).
    """
    theta = np.atleast_2d(np.asarray(theta, dtype=float))
    theta_kpc = theta[:, :5].copy()
    theta_kpc[:, 3] += log_rstar
    return zhao_logrho(theta_kpc, np.array([0.15]))[:, 0]

"""Posterior sampling of one galaxy with pocomc, and the posterior file."""

import json
from pathlib import Path

import numpy as np
import pocomc as pc

from nle_dsph.inference.likelihood import galaxy_log_prob
from nle_dsph.inference.profiles import ZHAO_LABELS, log_rho_150


def sample_posterior(model, obs, prior, labels, fit_v_sys=True,
                     sample_log_rstar=True, n_effective=2048, n_active=512,
                     n_total=2048, seed=0, progress=True, pool=None):
    """Sample p(theta, log r_star | galaxy) with pocomc.

    Args:
        model: Trained NLE.
        obs: The observed galaxy.
        prior: A `pocomc.Prior` over [labels..., v_sys, log_rstar],
            with `v_sys` only if `fit_v_sys` and `log_rstar` only if
            `sample_log_rstar`.
        labels: Label names, in the model's order.
        fit_v_sys: Fit the systemic velocity as a nuisance parameter.
        sample_log_rstar: Sample log r_star. False pins it at
            `obs.log_rstar_kpc`.
        n_effective: Effective particle number of pocomc.
        n_active: Particles moved per step.
        n_total: Posterior samples drawn, also pocomc's `n_evidence`.
        seed: pocomc's random state.
        progress: Show the pocomc progress bar.
        pool: Optional worker pool.

    Returns:
        Dict with `posterior` (N, n_labels + 1) in label units with
        log_rstar last, `labels` naming those columns, `nuisance`
        (N, 1) holding v_sys in km/s, `nuisance_labels`,
        `log_evidence`, `log_evidence_err` and `sampler_stats`.

    Raises:
        ValueError: If `prior.dim` does not match these columns.
    """
    labels = list(labels)
    n_labels = len(labels)
    expected = n_labels + int(fit_v_sys) + int(sample_log_rstar)
    if prior.dim != expected:
        raise ValueError(f'prior has {prior.dim} dimensions, expected {expected}: '
                         f'{n_labels} labels, then v_sys if fit_v_sys, then log_rstar '
                         'if sample_log_rstar')

    def log_likelihood(theta):
        """Vectorized galaxy log-likelihood."""
        theta = np.atleast_2d(theta)
        log_like = galaxy_log_prob(
            model, obs, theta[:, :n_labels],
            v_sys=theta[:, n_labels] if fit_v_sys else 0.0,
            log_rstar=theta[:, -1] if sample_log_rstar else None)
        # pocomc's importance weights go NaN if a whole batch is -inf.
        return np.where(np.isfinite(log_like), log_like, -1e10)

    sampler = pc.Sampler(
        prior=prior,
        likelihood=log_likelihood,
        vectorize=True,
        n_effective=n_effective,
        n_active=n_active,
        random_state=seed,
        pool=pool,
    )
    sampler.run(n_total=n_total, n_evidence=n_total, progress=progress)

    chain, _, _ = sampler.posterior(resample=True)
    log_evidence, log_evidence_err = sampler.evidence()

    if fit_v_sys:
        nuisance = chain[:, n_labels:n_labels + 1]
    else:
        nuisance = np.zeros((len(chain), 1))
    if sample_log_rstar:
        log_rstar = chain[:, -1]
    else:
        log_rstar = np.full(len(chain), obs.log_rstar_kpc)
    posterior = np.column_stack([chain[:, :n_labels], log_rstar])

    return {
        'posterior': posterior,
        'labels': labels + ['log_rstar'],
        'nuisance': nuisance,
        'nuisance_labels': ['v_sys_kms'],
        'log_evidence': float(log_evidence),
        'log_evidence_err': float(log_evidence_err),
        'sampler_stats': {
            'sampler': 'pocomc',
            'n_effective': n_effective,
            'n_active': n_active,
            'n_total': n_total,
        },
    }


def save_posterior(out_dir, obs, result):
    """Write the posterior and its log_rho_150 to an npz file.

    `log_rho_150` is evaluated at each row's own log r_star.

    Args:
        out_dir: Directory to write into, created if missing.
        obs: The observed galaxy the posterior belongs to.
        result: Return value of `sample_posterior`.

    Returns:
        Path of the written file, `<out_dir>/<obs.name>.npz`.

    Raises:
        ValueError: If the first five labels are not `ZHAO_LABELS`.
    """
    first_labels = tuple(result['labels'][:5])
    if first_labels != ZHAO_LABELS:
        raise ValueError(f'log_rho_150 needs the labels {ZHAO_LABELS} first, got {first_labels}')

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f'{obs.name}.npz'

    posterior = result['posterior']
    density = log_rho_150(posterior[:, :5], posterior[:, -1])

    np.savez(
        out_path,
        posterior_model_units=posterior,
        labels=np.array(result['labels']),
        nuisance=result['nuisance'],
        nuisance_labels=np.array(result['nuisance_labels']),
        log_rho_150=density,
        n_stars=obs.n_stars,
        log_evidence=result['log_evidence'],
        log_evidence_err=result['log_evidence_err'],
        sampler_stats=json.dumps(result['sampler_stats']),
        theta_true=(np.array([]) if obs.theta_true is None
                    else obs.theta_true),
    )
    return out_path

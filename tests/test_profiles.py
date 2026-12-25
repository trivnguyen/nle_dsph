"""Tests for the analytic Zhao profile."""

import numpy as np

from nle_dsph.inference.profiles import log_rho_150, zhao_logrho
from run_tests import close
from scripts.diagnostics.profiles import zhao_slope


def test_density_equals_rho0_at_the_scale_radius():
    """At r = r_dm the Zhao form reduces to rho0 * 2^((gamma-beta)/alpha)."""
    alpha, beta, gamma, log_rdm, log_rho0 = 1.5, 4.0, 0.8, 0.3, 7.2
    theta = np.array([[alpha, beta, gamma, log_rdm, log_rho0]])

    got = zhao_logrho(theta, np.array([10 ** log_rdm]))[0, 0]

    expected = log_rho0 + (gamma - beta) / alpha * np.log10(2.0)
    assert close(got, expected, rel=1e-9), (got, expected)


def test_slope_runs_from_minus_gamma_to_minus_beta():
    """The log slope tends to -gamma inside and -beta outside."""
    gamma, beta = 0.7, 4.5
    theta = np.array([[1.0, beta, gamma, 0.0]])

    inner, outer = zhao_slope(theta, np.array([1e-8, 1e8]))[0]

    assert close(inner, -gamma, abs_=1e-6), inner
    assert close(outer, -beta, abs_=1e-6), outer


def test_slope_matches_numerical_derivative_of_log_density():
    """zhao_slope equals d ln rho / d ln r of zhao_logrho."""
    theta = np.array([[1.3, 3.6, 1.1, -0.2, 6.5]])
    r, h = 0.4, 1e-5

    log_rho = zhao_logrho(theta, np.array([r * np.exp(-h), r * np.exp(h)]))
    numerical = np.log(10) * (log_rho[0, 1] - log_rho[0, 0]) / (2 * h)
    analytic = zhao_slope(theta, np.array([r]))[0, 0]

    assert close(analytic, numerical, rel=1e-5), (analytic, numerical)


def test_log_rho_150_agrees_with_zhao_logrho_at_150_pc():
    """log_rho_150 equals zhao_logrho at 0.15 kpc, r_dm in kpc."""
    log_rstar = -0.55
    theta = np.array([[1.2, 3.9, 1.4, 0.6, 6.1, -0.3, 0.1]])

    theta_kpc = theta[:, :5].copy()
    theta_kpc[:, 3] += log_rstar
    want = zhao_logrho(theta_kpc, np.array([0.15]))[0, 0]

    assert close(log_rho_150(theta, log_rstar)[0], want, rel=1e-12)


def test_log_rho_150_ignores_columns_past_the_fifth():
    """log_rho_150 ignores theta columns past the fifth."""
    base = [1.2, 3.9, 1.4, 0.6, 6.1]
    with_df = np.array([base + [-0.3, 0.1]])
    without_df = np.array([base])

    assert close(log_rho_150(with_df, -0.5)[0],
                 log_rho_150(without_df, -0.5)[0], rel=1e-12)


def test_log_rho_150_does_not_mutate_its_input():
    """log_rho_150 leaves its input unchanged."""
    theta = np.array([[1.2, 3.9, 1.4, 0.6, 6.1, -0.3, 0.1]])
    before = theta.copy()

    first = log_rho_150(theta, -0.5)[0]
    second = log_rho_150(theta, -0.5)[0]

    assert np.array_equal(theta, before), 'input was modified'
    assert close(first, second, rel=1e-12), (first, second)


def test_log_rho_150_is_vectorised_over_samples():
    """log_rho_150 on many rows equals row-by-row calls."""
    rng = np.random.default_rng(0)
    theta = rng.uniform([0.5, 2.5, -0.5, 0.0, 5.0],
                        [3.0, 10.0, 2.0, 2.5, 10.0], size=(32, 5))

    got = log_rho_150(theta, -0.5)

    assert got.shape == (32,), got.shape
    for i in range(32):
        assert close(got[i], log_rho_150(theta[i:i + 1], -0.5)[0], rel=1e-12)


def test_steeper_inner_slope_means_more_mass_well_inside_the_scale_radius():
    """A larger gamma gives a higher density at r << r_dm."""
    shallow = np.array([[1.0, 3.0, 0.5, 0.0, 7.0]])
    steep = np.array([[1.0, 3.0, 1.5, 0.0, 7.0]])
    r = np.array([0.01])

    assert zhao_logrho(steep, r)[0, 0] > zhao_logrho(shallow, r)[0, 0]


def test_log_rho_150_accepts_one_rstar_per_row():
    """log_rho_150 accepts one r_star per theta row."""
    theta = np.array([[1.2, 3.9, 1.4, 0.6, 6.1],
                      [1.2, 3.9, 1.4, 0.6, 6.1]])
    log_rstar = np.array([-0.60, -0.50])

    got = log_rho_150(theta, log_rstar)

    assert got.shape == (2,), got.shape
    for i in range(2):
        want = log_rho_150(theta[i:i + 1], log_rstar[i])[0]
        assert close(got[i], want, rel=1e-12), (got[i], want)
    assert got[0] != got[1], 'different r_star must give different density'

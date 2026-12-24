"""Tests for the geometry handling of Observation."""

import numpy as np

from nle_dsph.api import Observation
from run_tests import raises

N = 12
VLOS = np.zeros(N)
VERR = np.ones(N)
POS = np.random.default_rng(0).normal(size=(N, 2))
RADII = np.hypot(POS[:, 0], POS[:, 1])
BASE = dict(vlos_kms=VLOS, vlos_err_kms=VERR, log_rstar_kpc=-0.5)


def test_positions_alone_select_position_mode():
    """Positions alone select position mode and leave R_proj unset."""
    obs = Observation(pos_kpc=POS, **BASE)

    assert obs.use == 'position'
    assert obs.R_proj_kpc is None, 'R must not be derived from pos'


def test_radii_alone_select_radius_mode():
    """Radii alone select radius mode and leave positions unset."""
    obs = Observation(R_proj_kpc=RADII, **BASE)

    assert obs.use == 'radius'
    assert obs.pos_kpc is None


def test_both_without_use_is_refused():
    """Positions and radii without `use` raise ValueError."""
    assert raises(ValueError, 'use=', Observation,
                  pos_kpc=POS, R_proj_kpc=RADII, **BASE)


def test_both_with_use_keeps_both_arrays_untouched():
    """`use` selects one geometry and keeps both arrays unchanged."""
    obs = Observation(pos_kpc=POS, R_proj_kpc=RADII, use='radius', **BASE)

    assert obs.use == 'radius'
    assert np.array_equal(obs.pos_kpc, POS)
    assert np.array_equal(obs.R_proj_kpc, RADII)


def test_neither_geometry_is_refused():
    """An observation without positions or radii raises ValueError."""
    assert raises(ValueError, 'neither was set', Observation, **BASE)


def test_use_naming_an_absent_field_is_refused():
    """`use` naming an absent field raises ValueError."""
    assert raises(ValueError, 'pos_kpc is None', Observation,
                  R_proj_kpc=RADII, use='position', **BASE)


def test_unknown_use_is_refused():
    assert raises(ValueError, "expected 'position' or 'radius'",
                  Observation, pos_kpc=POS, use='xy', **BASE)


def test_mismatched_lengths_are_refused():
    """Arrays of different lengths raise ValueError."""
    assert raises(ValueError, 'to match', Observation,
                  pos_kpc=POS[:-1], **BASE)
    assert raises(ValueError, 'to match', Observation,
                  pos_kpc=POS, R_proj_kpc=RADII[:-1], use='position', **BASE)


def test_model_positions_packs_radii_so_the_norm_is_R():
    """model_positions packs radii as (R, 0)."""
    packed = Observation(R_proj_kpc=RADII, **BASE).model_positions()

    assert packed.shape == (N, 2)
    assert np.allclose(np.hypot(packed[:, 0], packed[:, 1]), RADII)
    assert np.all(packed[:, 1] == 0.0)


def test_model_positions_passes_positions_through():
    packed = Observation(pos_kpc=POS, **BASE).model_positions()

    assert np.allclose(packed, POS.astype(np.float32))


class _FakeModel:
    """Stand-in model with only the `condition_on_radius` flag."""

    def __init__(self, condition_on_radius):
        self.condition_on_radius = condition_on_radius


def test_radius_model_refuses_position_when_a_radius_was_measured():
    """A radius model rejects positions when R_proj was measured."""
    from nle_dsph.api import galaxy_log_prob

    obs = Observation(pos_kpc=POS, R_proj_kpc=RADII, use='position', **BASE)
    assert raises(ValueError, 'ignore your measured', galaxy_log_prob,
                  _FakeModel(condition_on_radius=True), obs,
                  np.zeros((1, 7)))


def test_radius_model_accepts_positions_when_no_radius_was_measured():
    """A radius model accepts positions when no R_proj was given."""
    from nle_dsph.api import galaxy_log_prob

    obs = Observation(pos_kpc=POS, **BASE)
    try:
        galaxy_log_prob(_FakeModel(condition_on_radius=True), obs,
                        np.zeros((1, 7)))
    except ValueError as error:          # the geometry guard fired
        raise AssertionError(f'should have been allowed: {error}')
    except AttributeError:
        pass                             # past the guard, stub has no net


def test_position_model_still_refuses_a_radius_only_observation():
    from nle_dsph.api import galaxy_log_prob

    obs = Observation(R_proj_kpc=RADII, **BASE)
    assert raises(ValueError, 'needs sky positions', galaxy_log_prob,
                  _FakeModel(condition_on_radius=False), obs,
                  np.zeros((1, 7)))

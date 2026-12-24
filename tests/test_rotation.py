"""Unit tests for `AddRotation` and its wiring into the pipeline."""

import math

import numpy as np
import torch

from nle_dsph.datasets import _apply_pipeline_fixed, _shard_log_jscale
from nle_dsph.transforms import (
    AddRotation, StarBatch, build_transformation, compute_field_norm,
)
from run_tests import close, raises

PROJECTION_ARGS = {'axis': 2, 'use_proper_motions': False}


def make_batch(n_stars=4096, seed=0):
    """Raw 3-D stars with a per-star angular-momentum scale of 10."""
    generator = torch.Generator().manual_seed(seed)
    return StarBatch(
        pos=torch.randn(n_stars, 3, generator=generator),
        vel=10.0 * torch.randn(n_stars, 3, generator=generator),
        theta=torch.randn(n_stars, 7, generator=generator),
        log_jscale=torch.ones(n_stars, 1),
    )


def lz_of(batch):
    return batch.pos[:, 0] * batch.vel[:, 1] - batch.pos[:, 1] * batch.vel[:, 0]


def test_no_rotation_face_on_returns_the_input():
    """k = 0 and i = 0: nothing may change."""
    batch = make_batch()
    out = AddRotation(rot_frac_range=(0.0, 0.0),
                      cos_inc_range=(1.0, 1.0))(batch)

    assert torch.allclose(out.pos, batch.pos, atol=1e-6)
    assert torch.allclose(out.vel, batch.vel, atol=1e-6)


def test_reflection_keeps_the_integrals_and_the_positions():
    """Only the sign of v_phi changes: |v|, |L|, |L_z|, v_R, v_z stay."""
    batch = make_batch()
    # Reason: tiny J0 makes tanh a step, so every star ends with L_z > 0.
    out = AddRotation(rot_frac_range=(1.0, 1.0), log_j0_range=(-6.0, -6.0),
                      cos_inc_range=(1.0, 1.0))(batch)

    assert torch.equal(out.pos, batch.pos)
    assert (lz_of(out) >= -1e-4).all()
    assert torch.allclose(lz_of(out).abs(), lz_of(batch).abs(), atol=1e-3)
    assert torch.allclose(out.vel.norm(dim=1), batch.vel.norm(dim=1),
                          atol=1e-4)
    assert torch.allclose(out.vel[:, 2], batch.vel[:, 2])
    l_in = torch.linalg.cross(batch.pos, batch.vel).norm(dim=1)
    l_out = torch.linalg.cross(out.pos, out.vel).norm(dim=1)
    assert torch.allclose(l_out, l_in, rtol=1e-4, atol=1e-3)
    radial_in = (batch.pos[:, :2] * batch.vel[:, :2]).sum(dim=1)
    radial_out = (out.pos[:, :2] * out.vel[:, :2]).sum(dim=1)
    assert torch.allclose(radial_out, radial_in, atol=1e-3)


def test_fraction_with_positive_lz_follows_the_tanh_law():
    """P(L_z > 0) = (1 + k tanh(|L_z| / J0)) / 2 at fixed |L_z|."""
    n = 200_000
    generator = torch.Generator().manual_seed(1)
    sign = torch.where(torch.rand(n, generator=generator) < 0.5, 1.0, -1.0)
    pos = torch.tensor([[1.0, 0.0, 0.0]]).repeat(n, 1)
    vel = torch.zeros(n, 3)
    vel[:, 1] = 0.7 * sign                  # |L_z| = 0.7
    batch = StarBatch(pos=pos, vel=vel, log_jscale=torch.zeros(n, 1))

    out = AddRotation(rot_frac_range=(0.8, 0.8), log_j0_range=(0.0, 0.0),
                      cos_inc_range=(1.0, 1.0))(batch)

    want = 0.5 * (1 + 0.8 * math.tanh(0.7))
    got = float((lz_of(out) > 0).double().mean())
    assert close(got, want, abs_=4 * math.sqrt(want * (1 - want) / n)), got


def test_inclination_uses_agama_euler_convention():
    """agama.makeRotationMatrix(0, i, 0): X = x, Y = c y + s z, Z = -s y + c z."""
    i = 0.3
    batch = make_batch(64)
    out = AddRotation(rot_frac_range=(0.0, 0.0),
                      cos_inc_range=(math.cos(i), math.cos(i)))(batch)

    matrix = torch.tensor([[1.0, 0.0, 0.0],
                           [0.0, math.cos(i), math.sin(i)],
                           [0.0, -math.sin(i), math.cos(i)]])
    assert torch.allclose(out.pos, batch.pos @ matrix.T, atol=1e-5)
    assert torch.allclose(out.vel, batch.vel @ matrix.T, atol=1e-4)


def test_three_labels_are_appended_in_range():
    batch = make_batch(512)
    out = AddRotation()(batch)

    assert out.theta.shape == (512, 10), out.theta.shape
    assert torch.equal(out.theta[:, :7], batch.theta)
    rot_frac, log_j0, cos_inc = out.theta[:, 7], out.theta[:, 8], out.theta[:, 9]
    assert (rot_frac >= 0).all() and (rot_frac <= 1).all()
    assert (log_j0 >= -1).all() and (log_j0 <= 1).all()
    assert (cos_inc >= 0).all() and (cos_inc <= 1).all()


def test_rotation_needs_the_fixed_projection_axis():
    """A random projection would destroy the inclination label."""
    assert raises(ValueError, 'axis', build_transformation,
                  apply_rotation=True, apply_projection=True,
                  projection_args={'use_proper_motions': False})


def test_rotation_needs_the_angular_momentum_scale():
    batch = make_batch(8)
    batch.log_jscale = None
    assert raises(ValueError, 'log_jscale', AddRotation(), batch)


def test_norm_extends_theta_with_the_prior_ranges():
    """Appended labels get midrange/half-range of their uniform priors."""
    batch = make_batch(2048)
    norm = compute_field_norm(
        batch, batch_size=512, apply_projection=True,
        projection_args=PROJECTION_ARGS, apply_rotation=True,
        rotation_args={'rot_frac_range': (0.0, 1.0),
                       'log_j0_range': (-1.0, 1.0),
                       'cos_inc_range': (0.0, 1.0)})

    assert len(norm['theta_loc']) == 10
    assert np.allclose(norm['theta_loc'][7:], [0.5, 0.0, 0.5])
    assert np.allclose(norm['theta_scale'][7:], [0.5, 1.0, 0.5])
    assert len(norm['pos_loc']) == 2 and len(norm['vel_loc']) == 1


def test_fixed_validation_pipeline_carries_the_appended_labels():
    batch = make_batch(1000)
    pipeline = build_transformation(
        apply_projection=True, projection_args=PROJECTION_ARGS,
        apply_rotation=True)
    out = _apply_pipeline_fixed(
        pipeline, batch.pos, batch.vel, batch.theta, None, seed=3,
        chunk=300, log_jscale=batch.log_jscale)

    assert out.theta.shape == (1000, 10)
    assert out.pos.shape == (1000, 2) and out.vel.shape == (1000, 1)
    assert out.transformed


def test_shard_log_jscale_matches_numpy():
    rng = np.random.default_rng(0)
    num_stars = np.array([50, 120, 7])
    vel = rng.normal(0.0, [3.0, 5.0, 8.0], size=(num_stars.sum(), 3))
    log_rhalf = np.array([-1.0, -0.5, 0.2])

    got = _shard_log_jscale(vel, num_stars, log_rhalf)

    starts = np.concatenate([[0], np.cumsum(num_stars)[:-1]])
    for g, (a, n) in enumerate(zip(starts, num_stars)):
        sigma = np.sqrt(np.var(vel[a:a + n], axis=0).sum())
        assert close(got[g], log_rhalf[g] + np.log10(sigma), rel=1e-10)

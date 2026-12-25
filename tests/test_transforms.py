"""Tests for StarBatch and the observation pipeline."""

import numpy as np
import torch

from nle_dsph.data import StarBatch
from nle_dsph.transforms import (
    RadiusFeatures, RandomProjection, build_transformation, compute_field_norm,
)
from run_tests import close, raises

UNCERTAINTY_ARGS = {
    'distribution_type': 'jeffreys_varied',
    'vel_idx': 0,
    'low_range': (0.01, 0.1),
    'width_range': (5.0, 30.0),
}


def make_batch(n_stars=256, seed=0):
    """A raw Cartesian batch, as the dataloaders yield it."""
    generator = torch.Generator().manual_seed(seed)
    return StarBatch(
        pos=torch.randn(n_stars, 3, generator=generator),
        vel=10.0 * torch.randn(n_stars, 3, generator=generator),
        theta=torch.randn(n_stars, 7, generator=generator),
        cond=torch.randn(n_stars, 1, generator=generator),
    )


def test_clone_does_not_alias_the_original():
    """clone copies the tensors rather than sharing them."""
    batch = make_batch(8)
    copy = batch.clone()

    copy.pos[0, 0] = 999.0
    copy.vel[0, 0] = 999.0

    assert batch.pos[0, 0] != 999.0
    assert batch.vel[0, 0] != 999.0


def test_clone_preserves_none_fields():
    """clone keeps None fields as None."""
    copy = StarBatch(pos=torch.zeros(4, 3), vel=torch.zeros(4, 3)).clone()

    assert copy.vel_error is None
    assert copy.theta is None
    assert copy.cond is None


def test_projection_does_not_mutate_the_input_batch():
    """RandomProjection leaves the input batch unchanged."""
    batch = make_batch(32)
    before = batch.pos.clone()

    RandomProjection()(batch)

    assert torch.equal(batch.pos, before)


def test_projected_radius_never_exceeds_the_three_d_radius():
    """The projected radius never exceeds the 3-D radius."""
    batch = make_batch(256)

    out = RandomProjection()(batch)

    assert (out.pos.norm(dim=1) <= batch.pos.norm(dim=1) + 1e-4).all()


def test_projection_with_proper_motions_preserves_the_speed():
    """With proper motions, the projection preserves |v|."""
    batch = make_batch(256)

    out = RandomProjection(use_proper_motions=True)(batch)

    assert torch.allclose(
        out.vel.norm(dim=1), batch.vel.norm(dim=1), atol=1e-4)


def test_projection_drops_one_velocity_component_by_default():
    """The projection keeps v_los only unless proper motions are set."""
    batch = make_batch(16)

    los_only = RandomProjection()(batch)
    with_pm = RandomProjection(use_proper_motions=True)(batch)

    assert los_only.pos.shape == (16, 2), los_only.pos.shape
    assert los_only.vel.shape == (16, 1), los_only.vel.shape
    assert with_pm.vel.shape == (16, 3), with_pm.vel.shape


def test_pipeline_sets_vel_error_and_perturbs_only_that_component():
    """The noise model sets vel_error and perturbs only its column."""
    batch = make_batch(512)

    torch.manual_seed(0)
    projected = RandomProjection(use_proper_motions=True)(batch)
    torch.manual_seed(0)
    noised = build_transformation(
        apply_projection=True,
        projection_args={'use_proper_motions': True},
        apply_uncertainty=True,
        uncertainty_args=UNCERTAINTY_ARGS)(batch)

    assert noised.vel_error is not None
    assert (noised.vel_error[:, 0] > 0).all()
    # Columns 1 and 2 have no sampler of their own, so they are untouched.
    assert torch.allclose(noised.vel[:, 1:], projected.vel[:, 1:], atol=1e-4)
    assert not torch.allclose(noised.vel[:, 0], projected.vel[:, 0])


def test_uncertainty_requires_its_arguments():
    """apply_uncertainty without uncertainty_args raises ValueError."""
    assert raises(ValueError, 'uncertainty_args', build_transformation,
                  apply_uncertainty=True, uncertainty_args=None)


def test_norm_dict_has_a_loc_and_a_positive_scale_for_every_field():
    """The norm dict has a loc and a positive scale for every field."""
    norm = compute_field_norm(
        make_batch(1024), chunk_size=256, apply_projection=True,
        apply_uncertainty=True, uncertainty_args=UNCERTAINTY_ARGS)

    for field in ('pos', 'vel', 'vel_error', 'theta', 'cond'):
        assert f'{field}_loc' in norm, field
        assert np.all(np.asarray(norm[f'{field}_scale']) > 0), field


def test_norm_dict_scale_is_floored_for_an_unperturbed_component():
    """vel_error_scale is positive without a noise model."""
    norm = compute_field_norm(
        make_batch(256), chunk_size=128, apply_projection=True,
        apply_uncertainty=False)

    assert np.all(np.asarray(norm['vel_error_scale']) > 0)


def test_norm_dict_maps_theta_onto_minus_one_to_one():
    """The theta norm maps the sampled box onto [-1, 1]."""
    batch = make_batch(2048)
    norm = compute_field_norm(
        batch, chunk_size=512, apply_projection=True,
        apply_uncertainty=True, uncertainty_args=UNCERTAINTY_ARGS)

    scaled = ((batch.theta - torch.tensor(norm['theta_loc']))
              / torch.tensor(norm['theta_scale']))

    assert close(float(scaled.abs().max()), 1.0, abs_=1e-5)


def test_norm_dict_is_chunk_size_independent():
    """The norm dict does not depend on the chunk size."""
    batch = make_batch(1024)
    kwargs = dict(apply_projection=False, apply_uncertainty=False)

    small = compute_field_norm(batch, chunk_size=64, **kwargs)
    large = compute_field_norm(batch, chunk_size=1024, **kwargs)

    for key in small:
        assert np.allclose(small[key], large[key], atol=1e-6), key


def test_concat_keeps_field_order_and_refuses_missing_fields():
    batch = make_batch(n_stars=8)
    joined = batch.concat(['theta', 'cond'])
    assert joined.shape == (8, 8)
    assert torch.equal(joined[:, :7], batch.theta)
    assert torch.equal(joined[:, 7:], batch.cond)
    assert raises(ValueError, 'vel_error', batch.concat, ['vel_error'])


def test_radius_features():
    batch = StarBatch(pos=torch.tensor([[3.0, 4.0]]), vel=torch.zeros(1, 1))
    log_r = RadiusFeatures()(batch).pos
    with_direction = RadiusFeatures(with_direction=True)(batch).pos
    assert close(float(log_r[0, 0]), float(np.log10(5.0 + 1e-6)))
    assert torch.allclose(with_direction[0, 1:], torch.tensor([0.6, 0.8]))


def test_radius_norm_is_measured_on_log_r():
    """For a radius model the pos stats are those of log10 R."""
    batch = make_batch(512)
    norm = compute_field_norm(batch, chunk_size=128, apply_projection=False,
                              position='radius')
    log_r = torch.log10(batch.pos.norm(dim=1) + 1e-6)
    midrange = float((log_r.max() + log_r.min()) / 2)
    assert len(norm['pos_loc']) == 1
    assert close(norm['pos_loc'][0], midrange, rel=1e-6)

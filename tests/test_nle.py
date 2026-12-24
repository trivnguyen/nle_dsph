"""Tests for the NLE position input and checkpoint loading."""

import tempfile
from pathlib import Path

import numpy as np
import pytorch_lightning as pl
import torch

from nle_dsph.nle import NLE
from nle_dsph.transforms import StarBatch
from run_tests import raises

NORM_DICT = {
    'pos_loc': [0.0, 0.0], 'pos_scale': [1.0, 1.0],
    'vel_loc': [0.0], 'vel_scale': [10.0],
    'vel_error_loc': [1.0], 'vel_error_scale': [1.0],
    'theta_loc': [0.0, 0.0], 'theta_scale': [1.0, 1.0],
    'cond_loc': [-0.5], 'cond_scale': [0.5],
}
FLOWS_ARGS = {'num_transforms': 1, 'hidden_features': (8,)}


def make_model(position):
    """A small untrained NLE."""
    torch.manual_seed(0)
    return NLE(norm_dict=NORM_DICT, position=position,
               flows_args=FLOWS_ARGS).eval()


def make_batch(n_stars=16):
    """Random stars with two theta labels and one cond."""
    generator = torch.Generator().manual_seed(1)
    return StarBatch(
        pos=torch.rand(n_stars, 2, generator=generator) + 0.1,
        vel=torch.randn(n_stars, 1, generator=generator),
        vel_error=torch.ones(n_stars, 1),
        theta=torch.randn(n_stars, 2, generator=generator),
        cond=torch.full((n_stars, 1), -0.6),
    )


def test_old_flags_map_to_position():
    """The old flag combinations map to the four position inputs."""
    old_flags = {'condition_on_position': True}
    assert NLE._position_from_flags({}) == 'target'
    assert NLE._position_from_flags(old_flags) == 'xy'
    old_flags['condition_on_radius'] = True
    assert NLE._position_from_flags(old_flags) == 'radius'
    old_flags['condition_on_angle'] = True
    assert NLE._position_from_flags(old_flags) == 'radius_angle'


def test_invalid_old_flags_are_rejected():
    """Radius without position is not a valid old combination."""
    assert raises(ValueError, 'invalid', NLE._position_from_flags,
                  {'condition_on_radius': True})


def test_unknown_position_is_rejected():
    assert raises(ValueError, 'use one of', NLE,
                  norm_dict=NORM_DICT, position='angle')


def test_position_sets_target_and_context():
    """'target' models positions, the others condition on them."""
    assert make_model('target').target_fields == ['pos', 'vel']
    for position in ('xy', 'radius', 'radius_angle'):
        model = make_model(position)
        assert model.target_fields == ['vel']
        assert model.context_fields[0] == 'pos'


def test_checkpoint_with_old_flags_loads():
    """A checkpoint saved with the old flags loads with `position`."""
    model = make_model('radius_angle')
    hparams = dict(model.hparams)
    del hparams['position']
    hparams.update(condition_on_position=True, condition_on_radius=True,
                   condition_on_angle=True)
    checkpoint = {
        'state_dict': model.state_dict(),
        'hyper_parameters': hparams,
        'pytorch-lightning_version': pl.__version__,
    }
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / 'old.ckpt'
        torch.save(checkpoint, path)
        loaded = NLE.load_from_checkpoint(path, map_location='cpu')

    assert loaded.position == 'radius_angle'
    batch = make_batch()
    assert np.allclose(loaded.log_prob(batch).numpy(),
                       model.log_prob(batch).numpy())


def test_unknown_flow_setting_is_rejected():
    """A misspelled flows_args key raises instead of being ignored."""
    assert raises(TypeError, 'num_bin', NLE, norm_dict=NORM_DICT,
                  flows_args={'num_bin': 4})

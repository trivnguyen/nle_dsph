"""Tests for the conversion of 1.x checkpoints."""

import tempfile
from pathlib import Path

import pytorch_lightning as pl
import torch

from nle_dsph.legacy import POSITION_FROM_FLAGS, convert_checkpoint
from nle_dsph.nle import NLE
from run_tests import raises
from test_nle import make_batch, make_model

FLAG_NAMES = ('condition_on_position', 'condition_on_radius', 'condition_on_angle')


def old_checkpoint(model):
    """A 1.x checkpoint of `model`, a 'radius_angle' NLE.

    1.x names, and (x, y) pos stats with the fixed log10 R + 1 scaling.
    """
    hparams = dict(model.hparams)
    del hparams['position']
    for name in FLAG_NAMES:
        hparams[name] = True
    hparams['flows_args'] = {'num_transforms': 1, 'hidden_features': (8,),
                             'activation': 'tanh'}
    hparams['context_embedding_args'] = {'hidden_sizes': (8,), 'output_size': 4,
                                         'act_name': 'tanh'}
    hparams['norm_dict'] = dict(hparams['norm_dict'])
    hparams['norm_dict']['pos_loc'] = [0.3, -0.2]
    hparams['norm_dict']['pos_scale'] = [30.0, 31.0]

    state_dict = {}
    for key, value in model.state_dict().items():
        state_dict[key.removeprefix('standardize.')] = value
    state_dict['pos_loc'] = torch.tensor([0.3, -0.2])
    state_dict['pos_scale'] = torch.tensor([30.0, 31.0])
    return {
        'state_dict': state_dict,
        'hyper_parameters': hparams,
        'pytorch-lightning_version': pl.__version__,
    }


def save_and_load(checkpoint):
    """NLE.load_from_checkpoint of `checkpoint` written to a file."""
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / 'model.ckpt'
        torch.save(checkpoint, path)
        return NLE.load_from_checkpoint(path, map_location='cpu')


def test_converted_checkpoint_gives_the_same_model():
    """A converted 1.x checkpoint loads to the model it was saved from."""
    model = make_model('radius_angle')
    old = old_checkpoint(model)
    assert raises(Exception, '', save_and_load, old), 'a 1.x checkpoint must not load'

    loaded = save_and_load(convert_checkpoint(old))

    assert loaded.position == 'radius_angle'
    batch = make_batch()
    assert torch.allclose(loaded.log_prob(batch), model.log_prob(batch))


def test_flags_map_to_position():
    """Each valid flag combination maps to its position input."""
    for flags, position in POSITION_FROM_FLAGS.items():
        checkpoint = {
            'hyper_parameters': dict(zip(FLAG_NAMES, flags),
                                     norm_dict={'pos_loc': [0.0, 0.0]}),
            'state_dict': {},
        }
        converted = convert_checkpoint(checkpoint)['hyper_parameters']
        assert converted['position'] == position
        assert not any(name in converted for name in FLAG_NAMES)


def test_invalid_flags_are_rejected():
    """Radius without position is not a valid 1.x combination."""
    checkpoint = {
        'hyper_parameters': {'condition_on_radius': True, 'norm_dict': {'pos_loc': [0.0]}},
        'state_dict': {},
    }
    assert raises(ValueError, 'invalid', convert_checkpoint, checkpoint)


def test_current_checkpoint_is_unchanged_and_input_untouched():
    """Converting leaves a 2.0 checkpoint as it is and copies a 1.x one."""
    model = make_model('radius')
    current = {'state_dict': model.state_dict(), 'hyper_parameters': dict(model.hparams)}
    converted = convert_checkpoint(current)
    assert converted['hyper_parameters'] == current['hyper_parameters']
    assert converted['state_dict'].keys() == current['state_dict'].keys()

    old = old_checkpoint(make_model('radius_angle'))
    convert_checkpoint(old)
    assert old['hyper_parameters']['condition_on_angle'] is True
    assert 'pos_loc' in old['state_dict']

"""Conversion of NLE checkpoints saved by nle_dsph 1.x to the 2.0 format."""

import copy

import torch

from nle_dsph.nle import NLE

# 1.x (condition_on_position, condition_on_radius, condition_on_angle)
POSITION_FROM_FLAGS = {
    (False, False, False): 'target',
    (True, False, False): 'xy',
    (True, True, False): 'radius',
    (True, True, True): 'radius_angle',
}


def convert_checkpoint(checkpoint: dict) -> dict:
    """Convert a 1.x checkpoint to the 2.0 format, with identical weights.

    - The position flags become `position`.
    - `num_transforms` and `num_bins` (flow) become `transforms` and
      `bins`, `act_name` (context MLP) becomes `activation`.
    - The `<field>_loc/_scale` buffers move to `standardize.`.
    - Radius models, which scaled log10 R as log10 R + 1 inside the
      model, get the equivalent pos stats of their radius features:
      loc -1 and scale 1 for log10 R, loc 0 and scale 1 for X/R and
      Y/R.

    A 2.0 checkpoint is returned unchanged.

    Args:
        checkpoint: Loaded Lightning checkpoint dict. Not modified.

    Returns:
        The converted checkpoint.

    Raises:
        ValueError: If the position flags form an invalid combination.
    """
    checkpoint = copy.deepcopy(checkpoint)
    hparams = checkpoint['hyper_parameters']
    state_dict = checkpoint['state_dict']

    old_flag_names = ('condition_on_position', 'condition_on_radius', 'condition_on_angle')
    if any(name in hparams for name in old_flag_names):
        flags = tuple(bool(hparams.pop(name, False)) for name in old_flag_names)
        if flags not in POSITION_FROM_FLAGS:
            raise ValueError(f'invalid position flags {flags}')
        hparams['position'] = POSITION_FROM_FLAGS[flags]

    flows_args = hparams.get('flows_args') or {}
    if 'num_transforms' in flows_args:
        flows_args['transforms'] = flows_args.pop('num_transforms')
    if 'num_bins' in flows_args:
        flows_args['bins'] = flows_args.pop('num_bins')

    mlp_args = hparams.get('context_embedding_args') or {}
    if 'act_name' in mlp_args:
        mlp_args['activation'] = mlp_args.pop('act_name')

    for field in NLE.NORMALIZED_FIELDS:
        for name in (f'{field}_loc', f'{field}_scale'):
            if name in state_dict:
                state_dict[f'standardize.{name}'] = state_dict.pop(name)

    norm_dict = hparams['norm_dict']
    position = hparams.get('position', 'target')
    is_old_radius_model = position in NLE.RADIUS_INPUTS and len(norm_dict['pos_loc']) == 2
    if is_old_radius_model:
        if position == 'radius':
            pos_loc = [-1.0]
            pos_scale = [1.0]
        else:
            pos_loc = [-1.0, 0.0, 0.0]
            pos_scale = [1.0, 1.0, 1.0]
        norm_dict['pos_loc'] = pos_loc
        norm_dict['pos_scale'] = pos_scale
        state_dict['standardize.pos_loc'] = torch.tensor(pos_loc, dtype=torch.float32)
        state_dict['standardize.pos_scale'] = torch.tensor(pos_scale, dtype=torch.float32)

    return checkpoint

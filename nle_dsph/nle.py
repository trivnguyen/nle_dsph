"""Neural likelihood estimator for single stars."""

import io

import pytorch_lightning as pl
import torch
import torch.nn as nn
import zuko

from nle_dsph.data import StarBatch
from nle_dsph.transforms import Standardize, radius_features
from nle_dsph.utils import MLP, configure_optimizers, get_activation


class NLE(pl.LightningModule):
    """Conditional flow likelihood p(target | context) of one star.

    Args:
        norm_dict: Normalization dictionary from
            `transforms.compute_field_norm`.
        position: How the sky position enters, one of
            `POSITION_INPUTS`:
            'target': p(x, y, v | theta, cond, err).
            'xy': p(v | x, y, theta, cond, err).
            'radius': p(v | log10 R, theta, cond, err).
            'radius_angle': p(v | log10 R, X/R, Y/R, theta, cond, err).
        condition_on_error: Include the velocity uncertainty
            `vel_error` in the context. False for a model trained on
            noiseless velocities, which takes batches with
            `vel_error=None`.
        flows_args: Keyword arguments of the zuko flow, e.g.
            'transforms', 'bins', 'hidden_features', plus 'flow_type'
            ('spline' for NSF, the default, or 'maf') and 'activation'
            (a name for `get_activation`, default 'relu').
        context_embedding_args: If given, keyword arguments of `MLP`
            that embeds the context before the flow, with 'activation'
            as a name (default 'relu').
        optimizer_args: Optimizer config for `configure_optimizers`.
        scheduler_args: LR scheduler config for
            `configure_optimizers`.
        pre_transforms: Augmentation pipeline applied to raw training
            batches.

    Raises:
        ValueError: If `position` is not one of `POSITION_INPUTS`, or
            `flows_args['flow_type']` is unknown.
    """

    # Batch fields with a location and scale in norm_dict.
    NORMALIZED_FIELDS = ('pos', 'vel', 'vel_error', 'theta', 'cond')
    POSITION_INPUTS = ('target', 'xy', 'radius', 'radius_angle')
    RADIUS_INPUTS = ('radius', 'radius_angle')

    # Old boolean for backward compatibility
    _POSITION_FLAGS = ('condition_on_position', 'condition_on_radius', 'condition_on_angle')
    _POSITION_FROM_FLAGS = {
        (False, False, False): 'target',
        (True, False, False): 'xy',
        (True, True, False): 'radius',
        (True, True, True): 'radius_angle',
    }

    def __init__(
        self,
        norm_dict: dict,
        position: str = 'target',
        condition_on_error: bool = True,
        flows_args: dict = None,
        context_embedding_args: dict = None,
        optimizer_args: dict = None,
        scheduler_args: dict = None,
        pre_transforms=None,
    ):
        super().__init__()
        if position not in self.POSITION_INPUTS:
            raise ValueError(f'position={position!r}, use one of {self.POSITION_INPUTS}')
        self.norm_dict = norm_dict
        self.position = position
        self.condition_on_error = condition_on_error
        self.flows_args = flows_args or {}
        self.context_embedding_args = context_embedding_args
        self.optimizer_args = optimizer_args or {}
        self.scheduler_args = scheduler_args or {}
        self.pre_transforms = pre_transforms

        self.save_hyperparameters(ignore=['pre_transforms'])

        # Radius models standardize the radius features, not (x, y).
        self.radius_features = radius_features(position)
        if position == 'radius' and len(norm_dict['pos_loc']) != 1:
            raise ValueError("position='radius' needs pos stats of log10 R (1 column)")
        if position == 'radius_angle' and len(norm_dict['pos_loc']) != 3:
            raise ValueError("position='radius_angle' needs pos stats of "
                             "(log10 R, X/R, Y/R) (3 columns)")

        self.standardize = Standardize(norm_dict, self.NORMALIZED_FIELDS)
        self._setup_model()

    @property
    def vel_scale(self) -> torch.Tensor:
        """Velocity scale of the standardization, (k,) in km/s.

        `log_prob` is a density per standardized velocity; subtract
        log(vel_scale) for a density per km/s.
        """
        return self.standardize.vel_scale

    @classmethod
    def _position_from_flags(cls, settings) -> str:
        """Position input equivalent to the old boolean flags.

        For backward compatibility with old configs and checkpoints.

        Args:
            settings: Mapping with the old `condition_on_position`,
                `condition_on_radius` and `condition_on_angle` flags.

        Returns:
            One of `POSITION_INPUTS`.

        Raises:
            ValueError: If the flags form an invalid combination.
        """
        flags = (
            bool(settings.get('condition_on_position', False)),
            bool(settings.get('condition_on_radius', False)),
            bool(settings.get('condition_on_angle', False)),
        )
        if flags not in cls._POSITION_FROM_FLAGS:
            raise ValueError(f'invalid old position flags {flags}')
        return cls._POSITION_FROM_FLAGS[flags]

    @classmethod
    def _rename_old_settings(cls, hparams: dict) -> bool:
        """Rename settings of older configs and checkpoints, in place.

        The position flags become `position`, and `num_transforms`,
        `num_bins` (flow) and `act_name` (context MLP) take the names
        of the arguments they are passed to.

        Args:
            hparams: `NLE` keyword arguments.

        Returns:
            True if any setting was renamed.
        """
        renamed = False

        has_old_flags = any(name in hparams for name in cls._POSITION_FLAGS)
        if has_old_flags:
            hparams['position'] = cls._position_from_flags(hparams)
            for name in cls._POSITION_FLAGS:
                hparams.pop(name, None)
            renamed = True

        flows_args = hparams.get('flows_args') or {}
        if 'num_transforms' in flows_args:
            flows_args['transforms'] = flows_args.pop('num_transforms')
            renamed = True
        if 'num_bins' in flows_args:
            flows_args['bins'] = flows_args.pop('num_bins')
            renamed = True

        mlp_args = hparams.get('context_embedding_args') or {}
        if 'act_name' in mlp_args:
            mlp_args['activation'] = mlp_args.pop('act_name')
            renamed = True

        return renamed

    @classmethod
    def _set_fixed_radius_norm(cls, checkpoint: dict) -> bool:
        """Give an old radius-model checkpoint its fixed radius stats.

        Old radius models scaled log10 R as log10 R + 1 inside the
        model and stored the (x, y) stats as pos stats. The equivalent
        pos stats of the radius features are loc -1 and scale 1 for
        log10 R, loc 0 and scale 1 for X/R and Y/R. Both
        `hyper_parameters['norm_dict']` and the pos buffers of
        `standardize` are set, in place. Run after
        `_move_old_norm_buffers`.

        Args:
            checkpoint: Loaded Lightning checkpoint dict.

        Returns:
            True if the checkpoint was changed.
        """
        hparams = checkpoint['hyper_parameters']
        norm_dict = hparams['norm_dict']
        is_old_radius_model = (hparams['position'] in cls.RADIUS_INPUTS
                               and len(norm_dict['pos_loc']) == 2)
        if not is_old_radius_model:
            return False

        if hparams['position'] == 'radius':
            pos_loc = [-1.0]
            pos_scale = [1.0]
        else:
            pos_loc = [-1.0, 0.0, 0.0]
            pos_scale = [1.0, 1.0, 1.0]
        norm_dict['pos_loc'] = pos_loc
        norm_dict['pos_scale'] = pos_scale
        state_dict = checkpoint['state_dict']
        state_dict['standardize.pos_loc'] = torch.tensor(pos_loc, dtype=torch.float32)
        state_dict['standardize.pos_scale'] = torch.tensor(pos_scale, dtype=torch.float32)
        return True

    @classmethod
    def _move_old_norm_buffers(cls, checkpoint: dict) -> bool:
        """Rename `<field>_loc/scale` buffers to `standardize.<...>`, in place.

        Args:
            checkpoint: Loaded Lightning checkpoint dict.

        Returns:
            True if any buffer was renamed.
        """
        state_dict = checkpoint['state_dict']
        moved = False
        for field in cls.NORMALIZED_FIELDS:
            for name in (f'{field}_loc', f'{field}_scale'):
                if name in state_dict:
                    state_dict[f'standardize.{name}'] = state_dict.pop(name)
                    moved = True
        return moved

    @classmethod
    def _convert_old_checkpoint(cls, checkpoint: dict) -> bool:
        """Bring a checkpoint saved by older code to the current format.

        Renames old settings, moves the normalization buffers into
        `standardize`, and gives old radius models their fixed radius
        stats. In place, and a no-op for a current checkpoint.

        Args:
            checkpoint: Loaded Lightning checkpoint dict.

        Returns:
            True if anything was changed.
        """
        renamed = cls._rename_old_settings(checkpoint['hyper_parameters'])
        moved = cls._move_old_norm_buffers(checkpoint)
        radius_fixed = cls._set_fixed_radius_norm(checkpoint)
        return renamed or moved or radius_fixed

    @classmethod
    def load_from_checkpoint(cls, checkpoint_path, map_location=None, **kwargs):
        """Load a checkpoint, including ones saved in the old format.

        Args:
            checkpoint_path: Path to a Lightning checkpoint.
            map_location: Passed to `torch.load`.
            **kwargs: Passed to Lightning's `load_from_checkpoint`.

        Returns:
            The loaded `NLE`.
        """
        checkpoint = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
        cls._convert_old_checkpoint(checkpoint)
        buffer = io.BytesIO()
        torch.save(checkpoint, buffer)
        buffer.seek(0)
        return super().load_from_checkpoint(buffer, map_location=map_location, **kwargs)

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        """Lightning hook: convert an old checkpoint before its weights load.

        Covers `Trainer.fit(ckpt_path=...)`, which does not go through
        `load_from_checkpoint`.
        """
        self._convert_old_checkpoint(checkpoint)

    def _setup_model(self):
        """Set up the field layout, optional context MLP, and flow."""
        if self.position == 'target':
            self.target_fields = ['pos', 'vel']
            self.context_fields = ['theta', 'cond']
        else:
            self.target_fields = ['vel']
            self.context_fields = ['pos', 'theta', 'cond']
        if self.condition_on_error:
            self.context_fields.append('vel_error')

        target_size = sum(len(self.norm_dict[f'{field}_loc']) for field in self.target_fields)
        context_size = sum(len(self.norm_dict[f'{field}_loc']) for field in self.context_fields)

        # Set up the context embedding MLP
        if self.context_embedding_args:
            mlp_args = dict(self.context_embedding_args)
            mlp_args['activation'] = get_activation(mlp_args.get('activation', 'relu'))
            self.context_embedding = MLP(input_size=context_size, **mlp_args)
            flow_context_size = self.context_embedding.output_size
        else:
            self.context_embedding = nn.Identity()
            flow_context_size = context_size

        # Set up the flow
        flow_args = dict(self.flows_args)
        flow_type = flow_args.pop('flow_type', 'spline')
        flow_args['activation'] = get_activation(flow_args.get('activation', 'relu'))
        if flow_type == 'spline':
            self.flow = zuko.flows.NSF(target_size, flow_context_size, **flow_args)
        elif flow_type == 'maf':
            self.flow = zuko.flows.MAF(target_size, flow_context_size, **flow_args)
        else:
            raise ValueError(f"Unknown flow_type: {flow_type!r} (use 'spline'/'maf')")

        # Print out some dimensions
        target_names = ','.join(self.target_fields)
        context_names = ','.join(self.context_fields)
        n_flow = sum(p.numel() for p in self.flow.parameters())
        if self.context_embedding_args:
            n_ctx = sum(p.numel() for p in self.context_embedding.parameters())
            print(f"[NLE] Context MLP {context_size} -> {flow_context_size} "
                  f"with {n_ctx:,} parameters")
        print(f"[NLE] Modeling p({target_names} | {context_names})")
        print(f"[NLE] Flow built with {n_flow:,} parameters")

    def _normalize(self, batch: StarBatch) -> StarBatch:
        """Radius features (radius models), then standardization."""
        if self.radius_features is not None and batch.pos is not None:
            batch = self.radius_features(batch)
        return self.standardize(batch)

    def _flow_log_prob(self, norm_batch: StarBatch) -> torch.Tensor:
        """log p(target | context) for a normalized StarBatch."""
        target = norm_batch.concat(self.target_fields)
        context = self.context_embedding(norm_batch.concat(self.context_fields))
        return self.flow(context).log_prob(target)

    def _loss(self, batch: StarBatch) -> torch.Tensor:
        """Mean negative log-likelihood of a raw training batch.

        The augmentation pipeline runs first, unless the batch is
        flagged `transformed`.
        """
        if self.pre_transforms is not None and not batch.transformed:
            batch = self.pre_transforms(batch)
        return -self._flow_log_prob(self._normalize(batch)).mean()

    def training_step(self, batch, batch_idx):
        """Lightning training step: log and return the loss."""
        loss = self._loss(batch)
        self.log('train/loss', loss, on_step=True, on_epoch=True, prog_bar=True, logger=True,
                 batch_size=batch.pos.shape[0], sync_dist=True)
        return loss

    def validation_step(self, batch, batch_idx):
        """Lightning validation step: log and return the loss in fp32."""
        with torch.autocast(device_type=self.device.type, enabled=False):
            loss = self._loss(batch)
        self.log('val/loss', loss, on_step=False, on_epoch=True, prog_bar=True, logger=True,
                 batch_size=batch.pos.shape[0], sync_dist=True)
        return loss

    def configure_optimizers(self):
        """Lightning hook: build the optimizer and LR scheduler."""
        return configure_optimizers(self.parameters(), self.optimizer_args, self.scheduler_args)

    @torch.no_grad()
    def log_prob(self, batch: StarBatch) -> torch.Tensor:
        """log p(observables | theta, cond) for an unnormalized batch
        with no data augmentation applied.

        Args:
            batch: `pos`, `vel`, `vel_error`, `theta` and `cond`, one
                row per star.

        Returns:
            (n_stars,) tensor of log densities.
        """
        self.eval()
        return self._flow_log_prob(self._normalize(batch.to(self.device)))

    @torch.no_grad()
    def sample(self, batch: StarBatch, num_samples: int = 1) -> torch.Tensor:
        """Sample observables from p(target | context) for each star.

        Args:
            batch: Context fields, unnormalized, one row per star.
            num_samples: Samples per star.

        Returns:
            Unnormalized samples, (n_stars, num_samples, target_dim).
        """
        self.eval()
        norm_batch = self._normalize(batch.to(self.device))
        context = self.context_embedding(norm_batch.concat(self.context_fields))
        samples = self.flow(context).sample((num_samples,))
        samples = self.standardize.inverse(self.target_fields, samples)
        return samples.transpose(0, 1)

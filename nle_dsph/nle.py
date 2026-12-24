"""Neural likelihood estimator for single stars."""

import io

import pytorch_lightning as pl
import torch
import torch.nn as nn
import zuko

from nle_dsph.transforms import StarBatch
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
        flows_args: Settings of the conditional zuko flow:
            'flow_type' ('spline' for NSF, the default, or 'maf'),
            'num_transforms', 'num_bins' (spline only), 'activation'
            (a name for `get_activation`). Other keys, such as
            'hidden_features', are passed to the zuko flow.
        context_embedding_args: If given, keyword arguments of an MLP
            that embeds the context before the flow.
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

        for field in self.NORMALIZED_FIELDS:
            loc = torch.tensor(norm_dict[f'{field}_loc'], dtype=torch.float32)
            scale = torch.tensor(norm_dict[f'{field}_scale'], dtype=torch.float32)
            self.register_buffer(f'{field}_loc', loc)
            self.register_buffer(f'{field}_scale', scale)

        self._setup_model()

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
    def load_from_checkpoint(cls, checkpoint_path, map_location=None, **kwargs):
        """Load a checkpoint, including ones saved with the old flags.

        Args:
            checkpoint_path: Path to a Lightning checkpoint.
            map_location: Passed to `torch.load`.
            **kwargs: Passed to Lightning's `load_from_checkpoint`.

        Returns:
            The loaded `NLE`.
        """
        checkpoint = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
        hparams = checkpoint['hyper_parameters']
        if 'position' not in hparams:
            hparams['position'] = cls._position_from_flags(hparams)
            for name in cls._POSITION_FLAGS:
                hparams.pop(name, None)
        buffer = io.BytesIO()
        torch.save(checkpoint, buffer)
        buffer.seek(0)
        return super().load_from_checkpoint(buffer, map_location=map_location, **kwargs)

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

        target_size = sum(self._field_size(field) for field in self.target_fields)
        context_size = sum(self._field_size(field) for field in self.context_fields)

        if self.context_embedding_args:
            args = dict(self.context_embedding_args)
            act = get_activation(args.pop('act_name', 'relu'), args.pop('act_args', None))
            self.context_embedding = MLP(input_size=context_size, act=act, **args)
            flow_context_size = self.context_embedding.output_size
        else:
            self.context_embedding = nn.Identity()
            flow_context_size = context_size

        args = dict(self.flows_args)
        flow_type = args.pop('flow_type', 'spline')
        num_bins = args.pop('num_bins', None)
        if 'num_transforms' in args:
            args['transforms'] = args.pop('num_transforms')
        activation = args.pop('activation', None)
        if activation is not None:
            args['activation'] = get_activation(activation, return_instance=False)
        if flow_type == 'spline':
            if num_bins is not None:
                args['bins'] = num_bins
            self.flow = zuko.flows.NSF(target_size, flow_context_size, **args)
        elif flow_type == 'maf':
            self.flow = zuko.flows.MAF(target_size, flow_context_size, **args)
        else:
            raise ValueError(f"Unknown flow_type: {flow_type!r} (use 'spline'/'maf')")

        if self.context_embedding_args:
            n_ctx = sum(p.numel() for p in self.context_embedding.parameters())
            print(f"[NLE] Context MLP {context_size} -> {flow_context_size} "
                  f"with {n_ctx:,} parameters")
        target_names = ','.join(self.target_fields)
        context_names = ','.join(self.context_fields)
        print(f"[NLE] Modeling p({target_names} | {context_names})")
        n_flow = sum(p.numel() for p in self.flow.parameters())
        print(f"[NLE] Flow built with {n_flow:,} parameters")

    def _field_size(self, field: str) -> int:
        """Number of columns of `field` as it enters the flow."""
        if field == 'pos' and self.position == 'radius':
            return 1  # log10 R
        if field == 'pos' and self.position == 'radius_angle':
            return 3  # log10 R, X/R, Y/R
        return len(self.norm_dict[f'{field}_loc'])

    def _normalize(self, batch: StarBatch) -> StarBatch:
        """Normalize every present field to the training scale."""
        def norm(field, value):
            if value is None:
                return None
            if field == 'pos' and self.position in self.RADIUS_INPUTS:
                # Fixed scaling of log10(R / kpc), not from norm_dict.
                radius = value.norm(dim=1, keepdim=True)
                log_r = torch.log10(radius + 1e-6)
                if self.position == 'radius':
                    return (log_r + 1.0) / 1.0
                direction = value / radius.clamp_min(1e-12)
                return torch.cat([(log_r + 1.0) / 1.0, direction], dim=1)
            loc = getattr(self, f'{field}_loc')
            scale = getattr(self, f'{field}_scale')
            return (value - loc) / scale

        return StarBatch(
            pos=norm('pos', batch.pos),
            vel=norm('vel', batch.vel),
            vel_error=norm('vel_error', batch.vel_error),
            theta=norm('theta', batch.theta),
            cond=norm('cond', batch.cond),
        )

    def _assemble(self, batch: StarBatch, fields) -> torch.Tensor:
        cols = []
        for field in fields:
            value = getattr(batch, field)
            if value is None:
                raise ValueError(f'batch.{field} is required but was None')
            cols.append(value)
        return torch.cat(cols, dim=1)

    def _flow_log_prob(self, norm_batch: StarBatch) -> torch.Tensor:
        """log p(target | context) for a normalized StarBatch."""
        target = self._assemble(norm_batch, self.target_fields)
        context = self.context_embedding(self._assemble(norm_batch, self.context_fields))
        return self.flow(context).log_prob(target)

    def _prepare_batch(self, batch: StarBatch) -> StarBatch:
        """Augment (projection, noise) and normalize a training batch.

        Batches flagged `transformed` are only normalized.
        """
        if self.pre_transforms is not None and not batch.transformed:
            batch = self.pre_transforms(batch)
        return self._normalize(batch)

    def training_step(self, batch, batch_idx):
        """Lightning training step on the negative log-likelihood.

        Each batch is first passed through the transformation pipeline.
        """
        loss = -self._flow_log_prob(self._prepare_batch(batch)).mean()
        self.log('train/loss', loss, on_step=True, on_epoch=True, prog_bar=True, logger=True,
                 batch_size=batch.pos.shape[0], sync_dist=True)
        return loss

    def validation_step(self, batch, batch_idx):
        """Lightning validation step on the negative log-likelihood.

        Each batch is first passed through the transformation pipeline.
        """
        with torch.autocast(device_type=self.device.type, enabled=False):
            loss = -self._flow_log_prob(self._prepare_batch(batch)).mean()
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
        context = self.context_embedding(self._assemble(norm_batch, self.context_fields))
        samples = self.flow(context).sample((num_samples,))

        loc = torch.cat([getattr(self, f'{f}_loc') for f in self.target_fields])
        scale = torch.cat([getattr(self, f'{f}_scale') for f in self.target_fields])
        samples = samples * scale + loc
        return samples.transpose(0, 1)

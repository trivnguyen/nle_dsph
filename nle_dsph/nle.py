"""Neural likelihood estimator for single stars."""

import io

import pytorch_lightning as pl
import torch
import torch.nn as nn
import zuko

from nle_dsph.transforms import StarBatch
from nle_dsph.utils import MLP, configure_optimizers, get_activation

# How the sky position enters the model.
POSITION_INPUTS = ('target', 'xy', 'radius', 'radius_angle')
RADIUS_INPUTS = ('radius', 'radius_angle')

# Old boolean settings (condition_on_position, condition_on_radius,
# condition_on_angle) of earlier configs and checkpoints.
_POSITION_FROM_FLAGS = {
    (False, False, False): 'target',
    (True, False, False): 'xy',
    (True, True, False): 'radius',
    (True, True, True): 'radius_angle',
}
_POSITION_FLAGS = (
    'condition_on_position', 'condition_on_radius', 'condition_on_angle')


def position_input(settings) -> str:
    """Read the position input from model settings.

    Args:
        settings: Mapping with `position`, or with the old
            `condition_on_position`, `condition_on_radius` and
            `condition_on_angle` flags.

    Returns:
        One of `POSITION_INPUTS`.

    Raises:
        ValueError: If the old flags form an invalid combination.
    """
    if 'position' in settings:
        return settings['position']
    flags = tuple(bool(settings.get(name, False))
                  for name in _POSITION_FLAGS)
    if flags not in _POSITION_FROM_FLAGS:
        raise ValueError(
            f'invalid {dict(zip(_POSITION_FLAGS, flags))}')
    return _POSITION_FROM_FLAGS[flags]


def build_flow(
    features: int,
    context: int,
    flow_type: str = 'spline',
    num_transforms: int = 3,
    hidden_features=(64, 64),
    num_bins: int = 8,
    activation: str = None,
):
    """Build a conditional zuko flow for p(target | context).

    Args:
        features: Dimension of the target.
        context: Dimension of the context.
        flow_type: 'spline' (NSF) or 'maf'.
        num_transforms: Number of flow transforms.
        hidden_features: Hidden layer sizes of each transform.
        num_bins: Number of spline bins for `flow_type='spline'`.
        activation: Activation name. None to use zuko default.

    Returns:
        The conditional zuko flow.
    """
    kwargs = dict(transforms=num_transforms, hidden_features=hidden_features)
    if activation is not None:
        kwargs['activation'] = get_activation(
            activation, return_instance=False)

    if flow_type == 'spline':
        return zuko.flows.NSF(features, context, bins=num_bins, **kwargs)
    if flow_type == 'maf':
        return zuko.flows.MAF(features, context, **kwargs)
    raise ValueError(f"Unknown flow_type: {flow_type!r} (use 'spline'/'maf')")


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
        flows_args: Keyword arguments for `build_flow`.
        context_embedding_args: If given, keyword arguments of an MLP
            that embeds the context before the flow.
        optimizer_args: Optimizer config for `configure_optimizers`.
        scheduler_args: LR scheduler config for
            `configure_optimizers`.
        pre_transforms: Augmentation pipeline applied to raw training
            batches.

    Raises:
        ValueError: If `position` is not one of `POSITION_INPUTS`.
    """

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
        if position not in POSITION_INPUTS:
            raise ValueError(
                f'position={position!r}, use one of {POSITION_INPUTS}')
        self.norm_dict = norm_dict
        self.position = position
        self.condition_on_error = condition_on_error
        self.flows_args = flows_args or {}
        self.context_embedding_args = context_embedding_args
        self.optimizer_args = optimizer_args or {}
        self.scheduler_args = scheduler_args or {}
        self.pre_transforms = pre_transforms

        self.save_hyperparameters(ignore=['pre_transforms'])

        self._register_norm(norm_dict)
        self._setup_model()

    @classmethod
    def load_from_checkpoint(cls, checkpoint_path, map_location=None,
                             **kwargs):
        """Load a checkpoint, including ones saved with the old flags.

        Args:
            checkpoint_path: Path to a Lightning checkpoint.
            map_location: Passed to `torch.load`.
            **kwargs: Passed to Lightning's `load_from_checkpoint`.

        Returns:
            The loaded `NLE`.
        """
        checkpoint = torch.load(
            checkpoint_path, map_location=map_location, weights_only=False)
        hparams = checkpoint['hyper_parameters']
        if 'position' not in hparams:
            hparams['position'] = position_input(hparams)
            for name in _POSITION_FLAGS:
                hparams.pop(name, None)
        buffer = io.BytesIO()
        torch.save(checkpoint, buffer)
        buffer.seek(0)
        return super().load_from_checkpoint(
            buffer, map_location=map_location, **kwargs)

    def _register_norm(self, norm_dict: dict):
        self.has_cond = 'cond_loc' in norm_dict
        fields = ['pos', 'vel', 'vel_error', 'theta']
        if self.has_cond:
            fields.append('cond')
        for field in fields:
            self.register_buffer(
                f'{field}_loc',
                torch.tensor(norm_dict[f'{field}_loc'], dtype=torch.float32))
            self.register_buffer(
                f'{field}_scale',
                torch.tensor(norm_dict[f'{field}_scale'], dtype=torch.float32))

    def _setup_model(self):
        """Set up the field layout, optional context MLP, and flow."""
        dims = {f: len(self.norm_dict[f'{f}_loc'])
                for f in ('pos', 'vel', 'vel_error', 'theta')}
        if self.has_cond:
            dims['cond'] = len(self.norm_dict['cond_loc'])

        # Context order: [pos], theta, [cond], [vel_error].
        context = ['theta'] + (['cond'] if self.has_cond else [])
        if self.condition_on_error:
            context.append('vel_error')
        if self.position == 'target':
            self.target_fields = ['pos', 'vel']
            self.context_fields = context
        else:
            self.target_fields = ['vel']
            self.context_fields = ['pos'] + context
        if self.position == 'radius':
            dims['pos'] = 1
        elif self.position == 'radius_angle':
            dims['pos'] = 3

        target_size = sum(dims[f] for f in self.target_fields)
        context_size = sum(dims[f] for f in self.context_fields)

        if self.context_embedding_args:
            args = dict(self.context_embedding_args)
            act = get_activation(
                args.pop('act_name', 'relu'), args.pop('act_args', None))
            self.context_embedding = MLP(
                input_size=context_size, act=act, **args)
            flow_context_size = self.context_embedding.output_size
            n_ctx = sum(p.numel()
                        for p in self.context_embedding.parameters())
            print(f"[NLE] Context MLP {context_size} -> {flow_context_size} "
                  f"with {n_ctx:,} parameters")
        else:
            self.context_embedding = nn.Identity()
            flow_context_size = context_size

        self.flow = build_flow(
            target_size, flow_context_size, **self.flows_args)
        print(f"[NLE] Modeling p({','.join(self.target_fields)} | "
              f"{','.join(self.context_fields)})")
        n_flow = sum(p.numel() for p in self.flow.parameters())
        print(f"[NLE] Flow built with {n_flow:,} parameters")

    def _normalize(self, batch: StarBatch) -> StarBatch:
        """Normalize every present field to the training scale."""
        def norm(field, value):
            if value is None:
                return None
            if field == 'pos' and self.position in RADIUS_INPUTS:
                # Fixed scaling of log10(R / kpc), not from norm_dict.
                radius = value.norm(dim=1, keepdim=True)
                log_r = torch.log10(radius + 1e-6)
                if self.position == 'radius':
                    return (log_r + 1.0) / 1.0
                direction = value / radius.clamp_min(1e-12)
                return torch.cat([(log_r + 1.0) / 1.0, direction], dim=1)
            return (value - getattr(self, f'{field}_loc')) / getattr(
                self, f'{field}_scale')

        return StarBatch(
            pos=norm('pos', batch.pos),
            vel=norm('vel', batch.vel),
            vel_error=norm('vel_error', batch.vel_error),
            theta=norm('theta', batch.theta),
            cond=norm('cond', batch.cond) if self.has_cond else None,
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
        context = self.context_embedding(
            self._assemble(norm_batch, self.context_fields))
        return self.flow(context).log_prob(target)

    def _prepare_batch(self, batch: StarBatch) -> StarBatch:
        """Augment (projection, noise) and normalize a training batch.

        Batches flagged `transformed` are only normalized.
        """
        if self.pre_transforms is not None and not batch.transformed:
            batch = self.pre_transforms(batch)
        return self._normalize(batch)

    def training_step(self, batch, batch_idx):
        """Pytorch Lightning training step. Train on the flow log-likelihood.
        Each batch is first past through the transformation pipeline """
        loss = -self._flow_log_prob(self._prepare_batch(batch)).mean()
        self.log(
            'train/loss', loss, on_step=True, on_epoch=True, prog_bar=True,
            logger=True, batch_size=batch.pos.shape[0], sync_dist=True)
        return loss

    def validation_step(self, batch, batch_idx):
        """Pytorch Lightning validation step. Evaluate on the flow log-likelihood.
        Each batch is first past through the transformation pipeline """
        with torch.autocast(device_type=self.device.type, enabled=False):
            loss = -self._flow_log_prob(self._prepare_batch(batch)).mean()
        self.log(
            'val/loss', loss, on_step=False, on_epoch=True, prog_bar=True,
            logger=True, batch_size=batch.pos.shape[0], sync_dist=True)
        return loss

    def configure_optimizers(self):
        """Pytorch Lighting function for initializing the optimizer and LR scheduler."""
        return configure_optimizers(
            self.parameters(), self.optimizer_args, self.scheduler_args)

    def transfer_batch_to_device(self, batch, device, dataloader_idx):
        return batch.to(device)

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
        context = self.context_embedding(
            self._assemble(norm_batch, self.context_fields))
        samples = self.flow(context).sample((num_samples,))

        loc = torch.cat(
            [getattr(self, f'{f}_loc') for f in self.target_fields])
        scale = torch.cat(
            [getattr(self, f'{f}_scale') for f in self.target_fields])
        samples = samples * scale + loc
        return samples.transpose(0, 1)

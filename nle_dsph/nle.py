"""Neural likelihood estimator for single stars."""

import pytorch_lightning as pl
import torch
import torch.nn as nn
import zuko

from nle_dsph.data import StarBatch
from nle_dsph.optim import configure_optimizers
from nle_dsph.transforms import Standardize, radius_features


def get_activation(name: str) -> type:
    """Activation class by name.

    Args:
        name: Activation name, e.g. 'relu' or 'leaky_relu'.

    Returns:
        The activation class, e.g. `nn.ReLU`.

    Raises:
        ValueError: If `name` is unknown.
    """
    key = name.lower().replace('-', '').replace('_', '')
    mapping = {
        'identity': nn.Identity,
        'relu': nn.ReLU,
        'tanh': nn.Tanh,
        'sigmoid': nn.Sigmoid,
        'gelu': nn.GELU,
        'silu': nn.SiLU,
        'leakyrelu': nn.LeakyReLU,
        'elu': nn.ELU,
        'prelu': nn.PReLU,
        'selu': nn.SELU,
    }
    if key not in mapping:
        raise ValueError(f'Unknown activation function: {name}')
    return mapping[key]


class MLP(nn.Module):
    """MLP with optional batch normalization and dropout.

    Args:
        input_size: Number of input features.
        output_size: Number of output features.
        hidden_sizes: Sizes of the hidden layers.
        activation: Activation class, e.g. `nn.ReLU`, instantiated for
            each layer.
        batch_norm: Whether to use batch normalization.
        dropout: Dropout probability.
    """

    def __init__(
        self,
        input_size,
        output_size,
        hidden_sizes=(512,),
        activation=nn.ReLU,
        batch_norm=False,
        dropout=0.0,
    ):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.hidden_sizes = hidden_sizes

        layer_sizes = [input_size] + list(hidden_sizes) + [output_size]
        layers = []
        for i in range(len(layer_sizes) - 1):
            layers.append(nn.Linear(layer_sizes[i], layer_sizes[i + 1]))
            layers.append(activation())
            if batch_norm:
                layers.append(nn.BatchNorm1d(layer_sizes[i + 1]))
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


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

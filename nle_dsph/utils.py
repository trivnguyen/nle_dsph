"""Model construction helpers: activation, MLP, optimizer, scheduler."""

import math
from functools import partial

import torch
import torch.nn as nn


def get_activation(act, act_args=None, return_instance=True):
    """Get an activation by name, as a class or an instance.

    Args:
        act: Activation name, e.g. 'relu' or 'leaky_relu'.
        act_args: Optional keyword arguments of the activation.
        return_instance: If False, return the class (or a partial
            binding `act_args`).

    Returns:
        The activation instance, or its class.

    Raises:
        ValueError: If `act` is unknown.
    """
    key = act.lower().replace('-', '').replace('_', '')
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
    act_cls = mapping.get(key)
    if act_cls is None:
        raise ValueError(f'Unknown activation function: {act}')

    if return_instance:
        return act_cls(**act_args) if act_args else act_cls()
    return partial(act_cls, **act_args) if act_args else act_cls


class MLP(nn.Module):
    """MLP with optional batch normalization and dropout.

    Args:
        input_size: Number of input features.
        output_size: Number of output features.
        hidden_sizes: Sizes of the hidden layers.
        act: Activation instance, e.g. `nn.ReLU()`.
        batch_norm: Whether to use batch normalization.
        dropout: Dropout probability.
    """

    def __init__(
        self,
        input_size,
        output_size,
        hidden_sizes=(512,),
        act=nn.ReLU(),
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
            layers.append(act)
            if batch_norm:
                layers.append(nn.BatchNorm1d(layer_sizes[i + 1]))
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


class WarmUpCosineAnnealingLR(torch.optim.lr_scheduler.LambdaLR):
    """Cosine annealing learning rate scheduler with warmup.

    Args:
        optimizer: Wrapped optimizer.
        decay_steps: Steps in the first cosine cycle (T_0).
        warmup_steps: Linear warmup steps at the start of each cycle.
        eta_min: Minimum learning rate multiplier.
        last_epoch: Index of the last epoch.
        restart: Whether to restart the cosine after `decay_steps`.
        T_mult: Cycle-length multiplier after each restart.
    """

    def __init__(self, optimizer, decay_steps, warmup_steps, eta_min=0,
                 last_epoch=-1, restart=False, T_mult=1):
        self.T_0 = decay_steps
        self.decay_steps = decay_steps
        self.warmup_steps = warmup_steps
        self.eta_min = eta_min
        self.restart = restart
        self.T_mult = T_mult
        super().__init__(optimizer, self.lr_lambda, last_epoch=last_epoch)

    def _get_cycle_length(self, cycle_idx):
        if self.T_mult == 1:
            return self.T_0
        return int(self.T_0 * (self.T_mult ** cycle_idx))

    def _find_cycle(self, step):
        if not self.restart or self.T_mult == 1:
            return step // self.T_0, step % self.T_0, self.T_0

        cumulative_steps = 0
        cycle_idx = 0
        while True:
            cycle_length = self._get_cycle_length(cycle_idx)
            if cumulative_steps + cycle_length > step:
                return cycle_idx, step - cumulative_steps, cycle_length
            cumulative_steps += cycle_length
            cycle_idx += 1

    def lr_lambda(self, step):
        """Learning rate multiplier at `step`.

        Args:
            step: Scheduler step.

        Returns:
            Multiplier of the base learning rate.
        """
        if not self.restart and step >= self.decay_steps:
            step_in_cycle = self.decay_steps
            cycle_length = self.decay_steps
        else:
            _, step_in_cycle, cycle_length = self._find_cycle(step)

        if step_in_cycle < self.warmup_steps:
            return float(step_in_cycle) / float(max(1, self.warmup_steps))

        progress = ((step_in_cycle - self.warmup_steps) /
                    (cycle_length - self.warmup_steps))
        return self.eta_min + 0.5 * (1 + math.cos(math.pi * progress))


def configure_optimizers(parameters, optimizer_args, scheduler_args=None):
    """Configure optimizer and (optional) LR scheduler for Lightning.

    Args:
        parameters: Model parameters to optimize.
        optimizer_args: Optimizer config (dict or ConfigDict) with
            keys 'name' (Adam or AdamW), 'lr' and 'weight_decay'.
        scheduler_args: Scheduler config (dict or ConfigDict). 'name'
            selects the scheduler (None for no scheduler), the other
            keys are scheduler-specific.

    Returns:
        The optimizer, or a dict with 'optimizer' and 'lr_scheduler'.

    Raises:
        NotImplementedError: If the optimizer or scheduler name is
            unknown.
    """
    optimizer_args = optimizer_args or {}
    scheduler_args = scheduler_args or {}

    name = optimizer_args.get('name', 'Adam')
    lr = optimizer_args.get('lr', 1e-3)
    weight_decay = optimizer_args.get('weight_decay', 0.0)

    if name == 'Adam':
        optimizer = torch.optim.Adam(
            parameters, lr=lr, weight_decay=weight_decay)
    elif name == 'AdamW':
        optimizer = torch.optim.AdamW(
            parameters, lr=lr, weight_decay=weight_decay)
    else:
        raise NotImplementedError(f'Optimizer {name} not implemented')

    if scheduler_args.get('name') is None:
        return optimizer

    sched_name = scheduler_args['name']
    if sched_name == 'ReduceLROnPlateau':
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, 'min',
            factor=scheduler_args['factor'],
            patience=scheduler_args['patience'])
        monitor = scheduler_args.get('monitor', 'val/loss')
    elif sched_name == 'CosineAnnealingLR':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=scheduler_args['T_max'],
            eta_min=scheduler_args['eta_min'])
        monitor = None
    elif sched_name == 'WarmUpCosineAnnealingLR':
        scheduler = WarmUpCosineAnnealingLR(
            optimizer,
            decay_steps=scheduler_args['decay_steps'],
            warmup_steps=scheduler_args['warmup_steps'],
            eta_min=scheduler_args['eta_min'],
            restart=scheduler_args.get('restart', False),
            T_mult=scheduler_args.get('T_mult', 1))
        monitor = None
    else:
        raise NotImplementedError(f'Scheduler {sched_name} not implemented')

    lr_scheduler_config = {
        'scheduler': scheduler,
        'interval': scheduler_args.get('interval', 'step'),
        'frequency': 1,
    }
    if monitor is not None:
        lr_scheduler_config['monitor'] = monitor

    return {'optimizer': optimizer, 'lr_scheduler': lr_scheduler_config}

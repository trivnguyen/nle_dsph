"""Gaussian measurement noise on the velocities."""

import math

import torch

from ..data.batch import StarBatch


class UncertaintySampler:
    """Add Gaussian measurement noise to one velocity component.

    Each star draws its measurement sigma from a Jeffreys distribution,
    log-uniform between a lower and an upper edge, and the sigma is
    recorded in `batch.vel_error`.

    Args:
        distribution_type: 'jeffreys', with fixed edges `low` and
            `high`, or 'jeffreys_varied', whose lower edge and width are
            drawn once per batch, uniformly from `low_range` and
            `width_range`.
        vel_idx: Column of `batch.vel` and `batch.vel_error` to perturb,
            e.g. 0 for v_los.
        low: Lower edge [km/s], for 'jeffreys'.
        high: Upper edge [km/s], for 'jeffreys'.
        low_range: (min, max) of the lower edge [km/s], for
            'jeffreys_varied'.
        width_range: (min, max) of the width [km/s], for
            'jeffreys_varied'.

    Raises:
        ValueError: If `distribution_type` is unknown, or its edges are
            missing, not positive, or reversed.
    """

    def __init__(self, distribution_type: str, vel_idx: int, low: float = None,
                 high: float = None, low_range=None, width_range=None):
        if distribution_type == 'jeffreys':
            if low is None or high is None:
                raise ValueError("'jeffreys' needs low and high")
            if low <= 0 or high <= 0 or low > high:
                raise ValueError(f'low and high must be positive with low <= high, '
                                 f'got {low} and {high}')
        elif distribution_type == 'jeffreys_varied':
            if low_range is None or width_range is None:
                raise ValueError("'jeffreys_varied' needs low_range and width_range")
            low_min, low_max = low_range
            if low_min <= 0 or low_max <= 0 or low_min > low_max:
                raise ValueError(f'low_range must be positive with min <= max, got {low_range}')
            width_min, width_max = width_range
            if width_min <= 0 or width_max <= 0 or width_min > width_max:
                raise ValueError(f'width_range must be positive with min <= max, '
                                 f'got {width_range}')
        else:
            raise ValueError(f"distribution_type={distribution_type!r}; use 'jeffreys' or "
                             "'jeffreys_varied'")
        self.distribution_type = distribution_type
        self.vel_idx = vel_idx
        self.low = low
        self.high = high
        self.low_range = low_range
        self.width_range = width_range

    def sample_sigma(self, n_stars: int) -> torch.Tensor:
        """(n_stars,) measurement sigmas [km/s] for one batch."""
        if self.distribution_type == 'jeffreys':
            log_low = math.log(self.low)
            log_high = math.log(self.high)
        else:
            low_min, low_max = self.low_range
            width_min, width_max = self.width_range
            low = torch.rand(1) * (low_max - low_min) + low_min
            width = torch.rand(1) * (width_max - width_min) + width_min
            log_low = torch.log(low)
            log_high = torch.log(low + width)
        log_sigma = torch.rand(n_stars) * (log_high - log_low) + log_low
        return torch.exp(log_sigma)

    def __call__(self, batch: StarBatch) -> StarBatch:
        """Add Gaussian noise to one velocity component.

        Args:
            batch: StarBatch with projected (B, k) `vel`.

        Returns:
            New StarBatch with `vel[:, vel_idx]` noised and
            `vel_error[:, vel_idx]` set to the drawn sigma. `vel_error`
            starts as zeros if it was None.

        Raises:
            ValueError: If `vel` is not 2-D or has no column `vel_idx`.
        """
        batch = batch.clone()
        vel = batch.vel
        if vel.dim() != 2:
            raise ValueError(f'expected a 2-D vel (B, k), got {vel.dim()}-D')
        if not 0 <= self.vel_idx < vel.shape[1]:
            raise ValueError(f'vel_idx {self.vel_idx} out of range for vel with '
                             f'{vel.shape[1]} columns')

        sigma = self.sample_sigma(vel.shape[0]).to(vel.device)
        vel[:, self.vel_idx] += torch.normal(0, sigma)

        if batch.vel_error is None:
            batch.vel_error = torch.zeros_like(vel)
        batch.vel_error[:, self.vel_idx] = sigma

        batch.vel = vel
        return batch

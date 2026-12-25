"""Gaussian measurement noise on the velocities."""

import torch
import numpy as np
from scipy.stats import truncnorm

from ..data.batch import StarBatch

class UncertaintySampler:
    """
    Draw a measurement sigma for each star, add Gaussian noise of that
    sigma to one velocity component, and record it in `batch.vel_error`.
    """
    def __init__(self, distribution_type, vel_idx, **params):
        """
        Args:
            distribution_type: Distribution of sigma: 'uniform',
                'gaussian', 'jeffreys', 'gamma', 'uniform_varied' or
                'jeffreys_varied'.
            vel_idx: Column of `batch.vel` and `batch.vel_error` to
                perturb, e.g. 0 for v_los.
            **params: Parameters of the distribution.
                'uniform': low, high.
                'gaussian': mean, std, truncated at sigma = 0.
                'jeffreys': low, high, with p(sigma) ∝ 1 / sigma.
                'gamma': alpha, beta, x0, with
                p(sigma) ∝ sigma^alpha exp[-(sigma / x0)^beta].
                'uniform_varied', 'jeffreys_varied': low_range,
                width_range. low and width are drawn once per batch,
                then sigma in [low, low + width].

        Raises:
            ValueError: If the distribution is unknown or its
                parameters are missing or out of range.
        """
        self.distribution_type = distribution_type
        self.vel_idx = vel_idx
        self.params = params

        if distribution_type == 'uniform':
            if 'low' not in params or 'high' not in params:
                raise ValueError("Uniform distribution requires 'low' and 'high' parameters")
            if params['low'] < 0 or params['high'] < 0:
                raise ValueError("Uncertainty parameters must be non-negative")
            if params['low'] > params['high']:
                raise ValueError("'low' must be <= 'high' for uniform distribution")
        elif distribution_type == 'gaussian':
            if 'mean' not in params or 'std' not in params:
                raise ValueError("Gaussian distribution requires 'mean' and 'std' parameters")
            if params['mean'] < 0 or params['std'] < 0:
                raise ValueError("Uncertainty parameters must be non-negative")
        elif distribution_type == 'jeffreys':
            if 'low' not in params or 'high' not in params:
                raise ValueError("Jeffreys prior requires 'low' and 'high' parameters")
            if params['low'] <= 0 or params['high'] <= 0:
                raise ValueError("'low' and 'high' must be positive for Jeffreys prior")
            if params['low'] > params['high']:
                raise ValueError("'low' must be <= 'high' for Jeffreys prior")
        elif distribution_type == 'gamma':
            if 'alpha' not in params or 'beta' not in params or 'x0' not in params:
                raise ValueError("Gamma distribution requires 'alpha', 'beta', and 'x0' parameters")
            if params['alpha'] < -1:
                raise ValueError("'alpha' must be > -1")
            if params['beta'] <= 0:
                raise ValueError("'beta' must be > 0")
            if params['x0'] <= 0:
                raise ValueError("'x0' must be > 0")
        elif distribution_type == 'uniform_varied':
            if 'low_range' not in params or 'width_range' not in params:
                raise ValueError("Uniform distribution requires 'low_range' and 'width_range' parameters")
            if params['low'][0] < 0 or params['low'][1] < 0:
                raise ValueError("`low_range` values must be non-negative")
            if params['width_range'][0] <= 0 or params['width_range'][1] <= 0:
                raise ValueError("`width_range` values must be positive")
            if params['low'][0] > params['low'][1]:
                raise ValueError("'low_range[0]' must be <= 'low_range[1]'")
            if params['width_range'][0] > params['width_range'][1]:
                raise ValueError("'width_range[0]' must be <= 'width_range[1]'")
        elif distribution_type == 'jeffreys_varied':
            if 'low_range' not in params or 'width_range' not in params:
                raise ValueError("Uniform distribution requires 'low_range' and 'width_range' parameters")
            if params['low_range'][0] <= 0 or params['low_range'][1] <= 0:
                raise ValueError("`low_range` values must be positive")
            if params['width_range'][0] <= 0 or params['width_range'][1] <= 0:
                raise ValueError("`width_range` values must be positive")
            if params['low_range'][0] > params['low_range'][1]:
                raise ValueError("'low_range[0]' must be <= 'low_range[1]'")
            if params['width_range'][0] > params['width_range'][1]:
                raise ValueError("'width_range[0]' must be <= 'width_range[1]'")
        else:
            raise ValueError(f"Unknown distribution type: {distribution_type}")

    def sample_uncertainty_std(self, n_samples=1):
        """
        Draw measurement sigmas.

        Args:
            n_samples: Number of sigmas.

        Returns:
            (n_samples,) tensor of sigma, detached.
        """
        if self.distribution_type == 'uniform':
            low = self.params['low']
            high = self.params['high']
            std_values = torch.rand(n_samples) * (high - low) + low
        elif self.distribution_type == 'gaussian':
            mean = self.params['mean']
            std = self.params['std']

            # Gaussian truncated at sigma = 0, bounds in units of std
            a = (0 - mean) / std  # Lower bound in standardized form
            b = float('inf')      # Upper bound (no upper limit)

            samples = truncnorm.rvs(a, b, loc=mean, scale=std, size=n_samples)
            std_values = torch.tensor(samples, dtype=torch.float32)
        elif self.distribution_type == 'jeffreys':
            low = self.params['low']
            high = self.params['high']
            if low <= 0 or high <= 0:
                raise ValueError("Jeffreys prior requires 'low' and 'high' to be positive")

            # log sigma uniform: p(sigma) ∝ 1 / sigma
            log_low = np.log(low)
            log_high = np.log(high)
            log_std_values = torch.rand(n_samples) * (log_high - log_low) + log_low
            std_values = torch.exp(log_std_values)
        elif self.distribution_type == 'gamma':
            alpha = self.params['alpha']
            beta = self.params['beta']
            x0 = self.params['x0']

            # sigma = x0 z^(1 / beta), z ~ Gamma((alpha + 1) / beta, 1)
            k = (alpha + 1) / beta

            gamma_dist = torch.distributions.Gamma(k, 1)
            z = gamma_dist.sample((n_samples,))
            std_values = x0 * torch.pow(z, 1 / beta)
        elif self.distribution_type == 'uniform_varied':
            low_range = self.params['low_range']
            width_range = self.params['width_range']

            # one (low, width) per batch
            low_samples = torch.rand(1) * (low_range[1] - low_range[0]) + low_range[0]
            width_samples = torch.rand(1) * (width_range[1] - width_range[0]) + width_range[0]
            std_values = low_samples + torch.rand(n_samples) * width_samples
        elif self.distribution_type == 'jeffreys_varied':
            low_range = self.params['low_range']
            width_range = self.params['width_range']

            # one (low, width) per batch
            low_samples = torch.rand(1) * (low_range[1] - low_range[0]) + low_range[0]
            width_samples = torch.rand(1) * (width_range[1] - width_range[0]) + width_range[0]
            log_low_samples = torch.log(low_samples)
            log_high_samples = torch.log(low_samples + width_samples)

            log_std_values = torch.rand(n_samples) * (log_high_samples - log_low_samples) + log_low_samples
            std_values = torch.exp(log_std_values)
        else:
            raise ValueError(f"Unknown distribution type: {self.distribution_type}")

        return std_values.detach()

    def __call__(self, batch: StarBatch) -> StarBatch:
        """
        Add Gaussian noise to one velocity component.

        Args:
            batch: StarBatch with projected `vel` of shape (B, k).

        Returns:
            New StarBatch with `vel[:, vel_idx]` noised and
            `vel_error[:, vel_idx]` set to the drawn sigma.
            `vel_error` starts as zeros if it was None.
        """
        batch = batch.clone()  # Ensure we don't modify the original batch
        vel = batch.vel

        if vel.dim() != 2:
            raise ValueError(
                f"Expected 2D vel [N_batch, k], got {vel.dim()}D")
        if self.vel_idx >= vel.shape[1] or self.vel_idx < 0:
            raise ValueError(
                f"vel_idx {self.vel_idx} out of range for vel with "
                f"{vel.shape[1]} components")

        std_values = self.sample_uncertainty_std(vel.shape[0]).to(vel.device)
        vel[:, self.vel_idx] += torch.normal(0, std_values)

        if batch.vel_error is None:
            batch.vel_error = torch.zeros_like(vel)
        batch.vel_error[:, self.vel_idx] = std_values

        batch.vel = vel
        return batch

    def get_distribution_info(self):
        """Return the distribution type and its parameters."""
        return {
            'distribution_type': self.distribution_type,
            'parameters': self.params
        }


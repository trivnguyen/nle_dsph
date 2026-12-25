"""Inference of one galaxy with a trained NLE: likelihood, sampling, profiles."""

from nle_dsph.inference.likelihood import cond_box, galaxy_log_prob
from nle_dsph.inference.observation import Observation
from nle_dsph.inference.sampling import sample_posterior, save_posterior

__all__ = [
    'Observation',
    'cond_box',
    'galaxy_log_prob',
    'sample_posterior',
    'save_posterior',
]

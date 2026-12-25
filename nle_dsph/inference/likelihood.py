"""Galaxy log-likelihood of a trained NLE."""

import numpy as np
import torch

from nle_dsph.data import StarBatch
from nle_dsph.nle import NLE


@torch.no_grad()
def galaxy_log_prob(model, obs, theta, v_sys=0.0, log_rstar=None):
    """Galaxy log-likelihood, the sum of log p(star | theta) over stars.

    Args:
        model: Trained NLE.
        obs: The observed galaxy.
        theta: Labels, not normalized, (n_labels,) or
            (n_candidates, n_labels).
        v_sys: Systemic velocity in km/s, scalar or (n_candidates,).
        log_rstar: log10(r_star / kpc), scalar or (n_candidates,).
            None uses `obs.log_rstar_kpc`.

    Returns:
        (n_candidates,) array of log-likelihoods, -inf where any star's
        density is non-finite.

    Raises:
        ValueError: If the observation's geometry does not match the
            model: radii under a position model, or `use='position'`
            with `R_proj_kpc` set under a radius model.
    """
    radius_model = model.position in NLE.RADIUS_INPUTS
    if obs.use == 'radius' and not radius_model:
        raise ValueError(f'{obs.name} gives projected radii, but this model '
                         f'(position={model.position!r}) needs sky positions (pos_kpc)')
    if radius_model and obs.use == 'position' and obs.R_proj_kpc is not None:
        raise ValueError(f"{obs.name} has use='position', which would ignore your measured "
                         "R_proj_kpc; set use='radius', or drop R_proj_kpc")

    theta = np.atleast_2d(np.asarray(theta, dtype=np.float32))
    n_cand = theta.shape[0]
    n_stars = obs.n_stars
    v_sys = np.broadcast_to(np.asarray(v_sys, dtype=np.float64), (n_cand,))
    if log_rstar is None:
        log_rstar = obs.log_rstar_kpc
    # torch warns on wrapping the read-only view from broadcast_to.
    log_rstar = np.broadcast_to(
        np.asarray(log_rstar, dtype=np.float32), (n_cand,)).copy()

    # One row per (candidate, star): stars tile, candidates repeat.
    vel = (obs.vlos_kms[None, :] - v_sys[:, None]).reshape(-1, 1)
    batch = StarBatch(
        pos=torch.from_numpy(obs.model_positions()).repeat(n_cand, 1),
        vel=torch.from_numpy(vel).float(),
        vel_error=torch.from_numpy(obs.vlos_err_kms).float().repeat(
            n_cand).view(-1, 1),
        theta=torch.from_numpy(theta).repeat_interleave(n_stars, dim=0),
        cond=torch.from_numpy(log_rstar).repeat_interleave(
            n_stars).view(-1, 1))

    log_p = model.log_prob(batch).view(n_cand, n_stars)
    total = log_p.sum(dim=1)
    total[~torch.isfinite(log_p).all(dim=1)] = -np.inf
    return total.cpu().numpy()


def cond_box(model):
    """Range of log10(r_star / kpc) the model was trained on.

    Args:
        model: Trained NLE.

    Returns:
        (low, high) = `cond_loc` -/+ `cond_scale`, in
        log10(r_star / kpc).
    """
    loc = float(model.norm_dict['cond_loc'][0])
    scale = float(model.norm_dict['cond_scale'][0])
    return loc - scale, loc + scale

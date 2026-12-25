"""Train and load NLEs and sample galaxy posteriors."""

import importlib.util
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pocomc as pc
import pytorch_lightning as pl
import torch

from nle_dsph import training
from nle_dsph.nle import NLE
from nle_dsph.profiles import log_rho_150
from nle_dsph.transforms import StarBatch, build_transformation

__all__ = [
    'Observation',
    'cond_box',
    'galaxy_log_prob',
    'load_config',
    'load_model',
    'log_rho_150',
    'sample_posterior',
    'save_posterior',
    'train',
]

LOG_LIKE_FLOOR = -1e10


# Config fields that may be overridden without being declared.
OPTIONAL_FIELDS = frozenset({
    'checkpoint', 'cond_labels', 'data_on_device', 'debug',
    'deterministic_val', 'enable_progress_bar', 'entity',
    'gradient_clip_val', 'id', 'init', 'matmul_precision',
    'max_val_galaxies', 'name', 'norm_max_stars', 'precision',
    'reset_optimizer', 'save_top_k', 'tags',
    'val_check_interval', 'wandb_mode', 'wandb_project',
})


def load_config(path, **overrides):
    """Load `get_config()` from a config module and apply overrides.

    Args:
        path: Path to a config module defining `get_config()`.
        **overrides: Top-level fields to replace, e.g. `num_steps=2000`.

    Returns:
        The `ConfigDict`.

    Raises:
        KeyError: If an override names neither a declared field nor one
            of `OPTIONAL_FIELDS`.

    Example:
        >>> config = load_config('configs/nle_8p_v4.py', num_steps=2000)
    """
    spec = importlib.util.spec_from_file_location('nle_config', str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = module.get_config()

    for key, value in overrides.items():
        if key not in config and key not in OPTIONAL_FIELDS:
            raise KeyError(
                f'{key!r} is neither a field of {path} nor a known '
                'optional field (api.OPTIONAL_FIELDS)')
        config[key] = value
    return config


def train(config, config_path=None):
    """Train an NLE from a config.

    Args:
        config: Config from `load_config`. With `checkpoint` set,
            training resumes from it with its `norm_dict`.
        config_path: Optional path to the config file, for the snapshot.

    Returns:
        The run directory, holding `checkpoints/` and
        `config_snapshot.json`.

    Raises:
        RuntimeError: If no checkpoint was written because validation
            never ran within `num_steps`.
    """
    logger, project_dir = training.create_wandb_logger(config, tag='nle')

    # The resumed weights were fitted to the checkpoint's norm_dict.
    checkpoint_path, norm_dict = None, None
    if config.get('checkpoint'):
        checkpoint_path = training.get_checkpoint_path(config, project_dir)
        reset = config.get('reset_optimizer', False)
        print(f'[Checkpoint] Resuming from: {checkpoint_path}')
        print(f'[Checkpoint] Reset optimizer: {reset}')
        resumed = torch.load(checkpoint_path, map_location='cpu',
                             weights_only=False)
        NLE._convert_old_checkpoint(resumed)
        norm_dict = resumed['hyper_parameters']['norm_dict']
        print('[Checkpoint] Reusing norm_dict from resumed checkpoint')

    train_loader, val_loader, norm_dict = training.prepare_data(
        config, norm_dict=norm_dict)
    pre_transforms = build_transformation(**config.pre_transforms.to_dict())
    # Seed before building the model so the flow initialization is
    # reproducible.
    pl.seed_everything(config.seed_training, workers=True)
    model = training.create_model(config, pre_transforms, norm_dict)

    trainer_kwargs = dict(num_sanity_val_steps=0)
    val_check_interval = config.get('val_check_interval', None)
    if val_check_interval is not None:
        # Lightning requires the interval to fit inside one epoch.
        val_check_interval = min(int(val_check_interval), len(train_loader))
        trainer_kwargs['val_check_interval'] = val_check_interval
        print(f'[Trainer] Validation every {val_check_interval} steps')

    trainer = training.build_trainer(
        config, project_dir, training.create_base_callbacks(config), logger,
        **trainer_kwargs)

    # Snapshot before fitting, so a crashed run still has one.
    training.save_config_snapshot(config, project_dir, config_path)

    pl.seed_everything(config.seed_training, workers=True)
    training.fit(trainer, model, train_loader, val_loader,
                 checkpoint_path=checkpoint_path,
                 reset_optimizer=config.get('reset_optimizer', False))

    # Lightning can put the checkpoints outside project_dir (with
    # debug=True wandb reports project 'dummy').
    run_dir = Path(trainer.checkpoint_callback.dirpath).parent
    if run_dir != project_dir:
        print(f'[Setup] Checkpoints went to {run_dir}, not {project_dir}; '
              'writing the snapshot there too')
        training.save_config_snapshot(config, run_dir, config_path)

    if not list((run_dir / 'checkpoints').glob('*.ckpt')):
        raise RuntimeError(
            f'training wrote no checkpoint to {run_dir}/checkpoints. The '
            'checkpoint callbacks monitor val/loss, which is only logged '
            'when validation runs; set config.val_check_interval so it '
            'runs before the step budget is spent.')
    return run_dir


def load_model(run_dir, checkpoint='last.ckpt'):
    """Load a trained NLE and its config snapshot from a run directory.

    Args:
        run_dir: Run directory holding `checkpoints/` and
            `config_snapshot.json`.
        checkpoint: File name inside `<run_dir>/checkpoints`.

    Returns:
        Tuple of (NLE in eval mode on the CPU, config snapshot dict).
    """
    run_dir = Path(run_dir)
    model = NLE.load_from_checkpoint(
        str(run_dir / 'checkpoints' / checkpoint), map_location='cpu',
        pre_transforms=None).eval()
    with open(run_dir / 'config_snapshot.json') as f:
        config = json.load(f)
    return model, config


@dataclass
class Observation:
    """One galaxy's observed stars.

    Attributes:
        vlos_kms: Line-of-sight velocities, (n_stars,) in km/s,
            heliocentric or systemic-subtracted.
        vlos_err_kms: Velocity uncertainties sigma, (n_stars,) in km/s,
            linear, not log10.
        log_rstar_kpc: log10 of the half-light radius in kpc, the
            model's `cond`.
        pos_kpc: Tangent-plane positions, (n_stars, 2) in kpc, or None.
        R_proj_kpc: Projected radii, (n_stars,) in kpc, or None.
        use: 'position' or 'radius', the geometry given to the model.
            Inferred when only one is set, required when both are.
        log_rstar_err_dex: Uncertainty on `log_rstar_kpc` in dex.
            Required unless log r_star is pinned.
        name: Output file name.
        theta_true: True labels of a simulated galaxy, (n_labels,), in
            label units (radii in units of r_star). None for real data.

    Raises:
        ValueError: If neither `pos_kpc` nor `R_proj_kpc` is given, if
            both are given without `use`, if `use` names a field that
            is None, or if an array length differs from `vlos_kms`.
    """

    vlos_kms: np.ndarray
    vlos_err_kms: np.ndarray
    log_rstar_kpc: float
    pos_kpc: np.ndarray = None
    R_proj_kpc: np.ndarray = None
    use: str = None
    log_rstar_err_dex: float = None
    name: str = 'unnamed'
    theta_true: np.ndarray = None

    def __post_init__(self):
        has_pos = self.pos_kpc is not None
        has_radius = self.R_proj_kpc is not None

        if not (has_pos or has_radius):
            raise ValueError(
                'give the sky geometry as either pos_kpc (n_stars, 2) '
                'or R_proj_kpc (n_stars,); neither was set')

        if self.use is None:
            if has_pos and has_radius:
                raise ValueError(
                    'both pos_kpc and R_proj_kpc were given, so the '
                    "choice is yours: set use='position' or "
                    "use='radius'. They are separate measurements and "
                    'this container will not pick for you')
            self.use = 'position' if has_pos else 'radius'

        if self.use not in ('position', 'radius'):
            raise ValueError(
                f"use={self.use!r}; expected 'position' or 'radius'")
        if self.use == 'position' and not has_pos:
            raise ValueError("use='position' but pos_kpc is None")
        if self.use == 'radius' and not has_radius:
            raise ValueError("use='radius' but R_proj_kpc is None")

        n = len(self.vlos_kms)
        for field, value, ndim in (('vlos_err_kms', self.vlos_err_kms, 1),
                                   ('pos_kpc', self.pos_kpc, 2),
                                   ('R_proj_kpc', self.R_proj_kpc, 1)):
            if value is None:
                continue
            if np.ndim(value) != ndim or len(value) != n:
                raise ValueError(
                    f'{field} has shape {np.shape(value)}, expected '
                    f'{(n, 2) if ndim == 2 else (n,)} to match '
                    f'{n} velocities')

    @property
    def n_stars(self) -> int:
        """Number of stars in the catalogue."""
        return len(self.vlos_kms)

    def model_positions(self) -> np.ndarray:
        """Positions as the array the NLE takes as `pos`.

        Returns:
            (n_stars, 2) float32 array in kpc: `pos_kpc`, or (R, 0)
            for `use='radius'`.
        """
        if self.use == 'position':
            return np.asarray(self.pos_kpc, dtype=np.float32)
        packed = np.zeros((self.n_stars, 2), dtype=np.float32)
        packed[:, 0] = np.asarray(self.R_proj_kpc, dtype=np.float32)
        return packed

    @classmethod
    def from_dataset(cls, node_feats, graph_feats, index, pre_transforms,
                     labels, cond_label='stellar_log_rstar_kpc',
                     log_rstar_err_dex=0.02, seed=0):
        """Freeze one galaxy of a training dataset as an observation.

        Draws one projection and one noise realization from
        `pre_transforms`.

        Args:
            node_feats: `pos`/`vel` arrays from `datasets.read_datasets`
                with `concat=True`.
            graph_feats: Per-galaxy arrays from the same call.
            index: Index of the galaxy to freeze.
            pre_transforms: Pipeline from `build_transformation`, with
                the model's training arguments.
            labels: Label names, in the model's order.
            cond_label: Name of the conditioning variable.
            log_rstar_err_dex: Uncertainty on log r_star to attach, in
                dex.
            seed: Seed for the projection and noise draw.

        Returns:
            The frozen `Observation`.
        """
        ptr = np.concatenate(
            [[0], np.cumsum(graph_feats['num_stars'])]).astype(int)
        rows = slice(ptr[index], ptr[index + 1])

        torch.manual_seed(seed)
        batch = pre_transforms(StarBatch(
            pos=torch.tensor(node_feats['pos'][rows], dtype=torch.float32),
            vel=torch.tensor(node_feats['vel'][rows], dtype=torch.float32)))

        return cls(
            pos_kpc=batch.pos.numpy(),
            vlos_kms=batch.vel[:, 0].numpy().astype(np.float64),
            vlos_err_kms=batch.vel_error[:, 0].numpy(),
            log_rstar_kpc=float(graph_feats[cond_label][index]),
            log_rstar_err_dex=log_rstar_err_dex,
            name=f'galaxy{index:05d}',
            theta_true=np.array([graph_feats[k][index] for k in labels],
                                dtype=np.float32))

    @classmethod
    def from_npz(cls, path, name=None):
        """Read a `target.npz` written by the NPE inference pipeline.

        Args:
            path: Path to the `target.npz`.
            name: Output name. Defaults to the parent directory's name.

        Returns:
            The `Observation`, with `R_proj_kpc` set and `pos_kpc` None.
        """
        path = Path(path)
        target = np.load(path, allow_pickle=True)

        return cls(
            R_proj_kpc=target['R_proj_kpc'].astype(np.float32),
            vlos_kms=target['vlos_kms'].astype(np.float64),
            vlos_err_kms=target['vlos_err_kms'].astype(np.float32),
            log_rstar_kpc=float(np.log10(float(target['rhalf_kpc']))),
            log_rstar_err_dex=_rhalf_err_dex(target),
            name=name or path.parent.name)


def _rhalf_err_dex(target):
    """Symmetrized r_half error in dex, or None when absent.

    sigma = (em + ep) / 2 / (r_half ln 10), from the LVDB columns
    `rhalf_kpc_em` and `rhalf_kpc_ep`.
    """
    keys = set(getattr(target, 'files', ()) or target.keys())
    if not {'rhalf_kpc_em', 'rhalf_kpc_ep'} <= keys:
        return None
    rhalf = float(target['rhalf_kpc'])
    err = 0.5 * (float(target['rhalf_kpc_em']) + float(target['rhalf_kpc_ep']))
    if not np.isfinite(err) or err <= 0 or rhalf <= 0:
        return None
    return err / (rhalf * np.log(10.0))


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
        raise ValueError(
            f'{obs.name} supplies projected radii, but this model '
            f'(position={model.position!r}) needs sky positions. Build '
            "the Observation with pos_kpc, or use='position' if you "
            'have both')

    if (radius_model and obs.use == 'position'
            and obs.R_proj_kpc is not None):
        raise ValueError(
            f'{obs.name} is radius-conditioned but was built with '
            "use='position' while R_proj_kpc is set. The model would "
            'recompute the radius as |pos| and ignore your measured '
            "R_proj_kpc. Pass use='radius' to use it, or drop "
            'R_proj_kpc to derive the radius from pos_kpc deliberately')

    theta = np.atleast_2d(np.asarray(theta, dtype=np.float32))
    n_cand, n_stars = theta.shape[0], obs.n_stars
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

    Raises:
        ValueError: If the model has no conditioning variable.
    """
    if 'cond_loc' not in model.norm_dict:
        raise ValueError('this model has no conditioning axis')
    loc = float(model.norm_dict['cond_loc'][0])
    scale = float(model.norm_dict['cond_scale'][0])
    return loc - scale, loc + scale


def sample_posterior(model, obs, prior, labels, fit_v_sys=True,
                     sample_log_rstar=True, n_effective=2048, n_active=512,
                     n_total=2048, seed=0, progress=True, pool=None):
    """Sample p(theta, log r_star | galaxy) with pocomc.

    Args:
        model: Trained NLE.
        obs: The observed galaxy.
        prior: A `pocomc.Prior` over [labels..., v_sys, log_rstar],
            with `v_sys` only if `fit_v_sys` and `log_rstar` only if
            `sample_log_rstar`.
        labels: Label names, in the model's order.
        fit_v_sys: Fit the systemic velocity as a nuisance parameter.
        sample_log_rstar: Sample log r_star. False pins it at
            `obs.log_rstar_kpc`.
        n_effective: Effective particle number of pocomc.
        n_active: Particles moved per step.
        n_total: Posterior samples drawn, also pocomc's `n_evidence`.
        seed: pocomc's random state.
        progress: Show the pocomc progress bar.
        pool: Optional worker pool.

    Returns:
        Dict with `posterior` (N, n_labels + 1) in label units with
        log_rstar last, `labels` naming those columns, `nuisance`
        (N, 1) holding v_sys in km/s, `nuisance_labels`,
        `log_evidence`, `log_evidence_err` and `sampler_stats`.

    Raises:
        ValueError: If `prior.dim` does not match these columns.
    """
    labels = list(labels)
    n_labels = len(labels)
    expected = n_labels + int(fit_v_sys) + int(sample_log_rstar)
    if prior.dim != expected:
        raise ValueError(
            f'prior has {prior.dim} dimensions, but the column contract '
            f'[labels..., v_sys, log_rstar] with {n_labels} labels, '
            f'fit_v_sys={fit_v_sys} and '
            f'sample_log_rstar={sample_log_rstar} needs {expected}')

    def log_likelihood(theta):
        """Vectorized galaxy log-likelihood."""
        theta = np.atleast_2d(theta)
        log_like = galaxy_log_prob(
            model, obs, theta[:, :n_labels],
            v_sys=theta[:, n_labels] if fit_v_sys else 0.0,
            log_rstar=theta[:, -1] if sample_log_rstar else None)
        # pocomc's importance weights go NaN if a whole batch is -inf.
        return np.where(np.isfinite(log_like), log_like, LOG_LIKE_FLOOR)

    sampler = pc.Sampler(
        prior=prior,
        likelihood=log_likelihood,
        vectorize=True,
        n_effective=n_effective,
        n_active=n_active,
        random_state=seed,
        pool=pool,
    )
    sampler.run(n_total=n_total, n_evidence=n_total, progress=progress)

    chain, _, _ = sampler.posterior(resample=True)
    log_evidence, log_evidence_err = sampler.evidence()

    nuisance = (chain[:, n_labels:n_labels + 1] if fit_v_sys
                else np.zeros((len(chain), 1)))
    cond = (chain[:, -1] if sample_log_rstar
            else np.full(len(chain), obs.log_rstar_kpc))
    posterior = np.column_stack([chain[:, :n_labels], cond])

    return {
        'posterior': posterior,
        'labels': labels + ['log_rstar'],
        'nuisance': nuisance,
        'nuisance_labels': ['v_sys_kms'],
        'log_evidence': float(log_evidence),
        'log_evidence_err': float(log_evidence_err),
        'sampler_stats': {
            'sampler': 'pocomc',
            'n_effective': n_effective,
            'n_active': n_active,
            'n_total': n_total,
        },
    }


def save_posterior(out_dir, obs, result):
    """Write the posterior and its log_rho_150 to an npz file.

    `log_rho_150` is evaluated at each row's own log r_star.

    Args:
        out_dir: Directory to write into, created if missing.
        obs: The observed galaxy the posterior belongs to.
        result: Return value of `sample_posterior`.

    Returns:
        Path of the written file, `<out_dir>/<obs.name>.npz`.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f'{obs.name}.npz'

    posterior = result['posterior']
    density = log_rho_150(posterior[:, :5], posterior[:, -1])

    np.savez(
        out_path,
        posterior_model_units=posterior,
        labels=np.array(result['labels']),
        nuisance=result['nuisance'],
        nuisance_labels=np.array(result['nuisance_labels']),
        log_rho_150=density,
        log_rstar_measured=obs.log_rstar_kpc,
        n_stars=obs.n_stars,
        log_evidence=result['log_evidence'],
        log_evidence_err=result['log_evidence_err'],
        sampler_stats=json.dumps(result['sampler_stats']),
        theta_true=(np.array([]) if obs.theta_true is None
                    else obs.theta_true),
    )
    return out_path

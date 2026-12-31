"""Inverse problem: recover complex wavefunction, phase winding, and (Omega, beta)
from noisy density-only observations |psi_obs(x, y)|^2.

Why this matters:
  Experiments measure only |psi|^2 (with noise and no phase). Ground-state CG
  is a forward solver and cannot infer unknown (Omega, beta) or hidden phase from
  density images alone. We minimize:
      L = w_data * || rho_pred - rho_obs ||^2 + w_pde * || (H(Omega, beta) - mu) psi ||^2
  Note on identifiability:
    - The eigenvalue residual ||(H - mu) psi||^2 vanishes for ANY stationary eigenstate
      (not only the ground state); matching rho_obs selects the target state.
    - For a real trap V(x, y), (psi, +Omega, beta) and (psi*, -Omega, beta) produce the
      EXACT same density |psi|^2 and zero PDE residual, so density alone identifies |Omega|
      and relative vortex structure up to the global chirality / sign(Omega) convention.

Compares VortexNet (exact winding) vs ControlNet (free complex network) vs
regularized soft winding.
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import hashlib
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import binary_fill_holes, label

import suite

HERE = os.path.dirname(os.path.abspath(__file__))


def load_or_build_reference(omega, beta, gamma_y, n=128, L=6.0):
    """Load a reference keyed by its physical parameters, box, and grid."""
    import make_refs

    if n < 2 or not np.isfinite(L) or L <= 0:
        raise ValueError('reference grid requires n >= 2 and a finite positive box half-width')

    key = make_refs.ref_key(beta, gamma_y, omega, L, n)
    cache_dir = os.path.join(HERE, 'refwork2')
    npy = os.path.join(cache_dir, key + '.npy')
    if os.path.exists(npy):
        psi = np.load(npy)
    elif n == 128 and L == 6.0:
        # Legacy arrays were generated on the original [-6, 6], 128-point grid.
        legacy = os.path.join(HERE, 'refwork', f'b{beta:g}_g{gamma_y:g}_o{omega:.2f}.npy')
        if os.path.exists(legacy):
            psi = np.load(legacy)
        else:
            psi, _, _ = make_refs.solve_reference(
                omega, beta, gamma_y=gamma_y, n=n, inter=L, starts=8
            )
            os.makedirs(cache_dir, exist_ok=True)
            make_refs.atomic_save(npy, psi)
    else:
        psi, _, _ = make_refs.solve_reference(
            omega, beta, gamma_y=gamma_y, n=n, inter=L, starts=8
        )
        os.makedirs(cache_dir, exist_ok=True)
        make_refs.atomic_save(npy, psi)

    psi = np.asarray(psi)
    if psi.shape != (n, n):
        raise ValueError(f'reference {key} has shape {psi.shape}; expected {(n, n)}')
    if not np.isfinite(psi).all():
        raise ValueError(f'reference {key} contains non-finite values')
    h = 2.0 * L / n
    norm = np.sqrt(np.sum(np.abs(psi) ** 2) * h * h)
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError(f'reference {key} has an invalid norm')
    psi = psi / norm
    return psi


def make_noisy_density_observation(psi_ref, noise_level, seed, obs_nx=64, L=6.0, clip_noise=False):
    """Simulate a noisy, finite-resolution density measurement |psi|^2 (no phase).

    Uses the exact periodic FFT grid [-L, L - h] on both fine and coarse grids so
    there is no coordinate shift between rho_obs and the training grid.
    Noise is left unclipped by default so empty exterior pixels keep zero mean
    instead of adding a positive half-normal mass floor that biases beta_hat.
    """
    rng = np.random.default_rng(seed + 9000)
    n_fine = psi_ref.shape[0]
    rho_fine = np.abs(psi_ref) ** 2
    stride = n_fine // obs_nx if (n_fine % obs_nx == 0) else 0
    if stride > 0:
        # Exact subsampling on the matching periodic grid [-L, L - h]
        rho_obs = rho_fine[::stride, ::stride].astype(np.float64)
    else:
        x_fine = -L + (2.0 * L / n_fine) * np.arange(n_fine)
        x_obs = -L + (2.0 * L / obs_nx) * np.arange(obs_nx)
        from scipy.interpolate import RegularGridInterpolator
        interp = RegularGridInterpolator((x_fine, x_fine), rho_fine, bounds_error=False, fill_value=0.0)
        Y_obs, X_obs = np.meshgrid(x_obs, x_obs, indexing='ij')
        rho_obs = interp(np.stack([Y_obs, X_obs], axis=-1))
    h = 2.0 * L / obs_nx
    rho_obs = rho_obs / (np.sum(rho_obs) * h * h)
    if noise_level > 0:
        rho_obs = rho_obs + rng.normal(0.0, noise_level * rho_obs.max(), size=rho_obs.shape)
    if clip_noise:
        rho_obs = np.clip(rho_obs, 0.0, None)
        rho_obs = rho_obs / (np.sum(rho_obs) * h * h)
    return rho_obs


def estimate_cloud_radius(rho_obs, obs_nx, L=6.0):
    """Blind estimate of condensate radius from rho_obs alone (does NOT leak true beta)."""
    h = 2.0 * L / obs_nx
    g = -L + h * np.arange(obs_nx)
    Y, X = np.meshgrid(g, g, indexing='ij')
    r = np.hypot(X, Y)
    mask = rho_obs > 0.1 * rho_obs.max()
    if np.any(mask):
        return float(np.percentile(r[mask], 95))
    return 2.5


def estimate_vortex_count_from_density(rho_obs):
    """Blind estimate of N from enclosed low-density holes in the observed image."""
    low = rho_obs < 0.12 * rho_obs.max()
    holes = binary_fill_holes(~low) & low
    _, n_holes = label(holes)
    return max(1, int(n_holes))


def gpe_pde_residual(model, xy, h, omega_t, beta_t, gamma_y):
    """Normalized eigenvalue residual ||(H(omega, beta) - mu) psi||^2 / ||psi||^2."""
    u, v = model(xy, 0.0)
    du = torch.autograd.grad(u.sum(), xy, create_graph=True)[0]
    dv = torch.autograd.grad(v.sum(), xy, create_graph=True)[0]
    u_xx = torch.autograd.grad(du[:, 0].sum(), xy, create_graph=True)[0][:, 0]
    u_yy = torch.autograd.grad(du[:, 1].sum(), xy, create_graph=True)[0][:, 1]
    v_xx = torch.autograd.grad(dv[:, 0].sum(), xy, create_graph=True)[0][:, 0]
    v_yy = torch.autograd.grad(dv[:, 1].sum(), xy, create_graph=True)[0][:, 1]

    x, y = xy[:, 0].detach(), xy[:, 1].detach()
    rho_raw = u ** 2 + v ** 2
    norm = rho_raw.sum() * h * h + 1e-12
    rho = rho_raw / norm
    V = 0.5 * (x ** 2 + (gamma_y * y) ** 2)

    # H psi = (-1/2 lap + V + beta |psi|^2 - omega Lz) (u + i v)
    hr = -0.5 * (u_xx + u_yy) + (V + beta_t * rho) * u - omega_t * (x * dv[:, 1] - y * dv[:, 0])
    hi = -0.5 * (v_xx + v_yy) + (V + beta_t * rho) * v + omega_t * (x * du[:, 1] - y * du[:, 0])

    mu = (u * hr + v * hi).sum() * h * h / norm
    res_sq = ((hr - mu * u) ** 2 + (hi - mu * v) ** 2).sum() * h * h / norm
    return res_sq, rho, mu


def train_inverse(model, rho_obs_np, omega_init, beta_init, r_est, a, device):
    obs_nx = rho_obs_np.shape[0]
    h = 2.0 * suite.L / obs_nx
    # Exact matching periodic grid [-L, L - h] used by make_noisy_density_observation
    g = -suite.L + h * torch.arange(obs_nx, device=device, dtype=torch.float32)
    Y, X = torch.meshgrid(g, g, indexing='ij')
    xy = torch.stack([X.ravel(), Y.ravel()], dim=1).requires_grad_(True)
    rho_obs = torch.tensor(rho_obs_np.ravel(), dtype=torch.float32, device=device)
    rho_scale = (rho_obs ** 2).mean().clamp(min=1e-8)

    omega_hat = nn.Parameter(torch.tensor(float(omega_init), device=device), requires_grad=not a.known_params)
    log_beta_hat = nn.Parameter(torch.tensor(float(np.log(beta_init)), device=device), requires_grad=not a.known_params)

    has_cores = hasattr(model, 'pos')
    groups = [{'params': [p for n, p in model.named_parameters() if n != 'pos' and p.requires_grad], 'lr': a.lr}]
    if has_cores:
        groups.append({'params': [model.pos], 'lr': a.pos_lr})
    if not a.known_params:
        groups.append({'params': [omega_hat, log_beta_hat], 'lr': a.param_lr})

    opt = torch.optim.Adam(groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(a.steps, 1), eta_min=a.lr * 0.05)

    def map_omega(raw):
        return 0.99 * torch.tanh(raw) if a.allow_signed_omega else 0.99 * torch.sigmoid(raw)

    warmup = int(0.25 * a.steps)
    loop_radius = 0.8 * r_est
    for step in range(a.steps):
        opt.zero_grad()
        om_eff = map_omega(omega_hat) if not a.known_params else torch.tensor(a.omega, device=device)
        beta_eff = torch.exp(log_beta_hat) if not a.known_params else torch.tensor(a.beta, device=device)

        pde_res, rho_pred, _ = gpe_pde_residual(model, xy, h, om_eff, beta_eff, a.gamma_y)
        data_loss = ((rho_pred - rho_obs) ** 2).mean() / rho_scale

        # Stage 1: fit observed density first; Stage 2: enforce GPE PDE + infer (omega, beta)
        w_pde = 0.05 if step < warmup else a.w_pde
        if not a.known_params and step < warmup:
            omega_hat.requires_grad_(False)
            log_beta_hat.requires_grad_(False)
        elif not a.known_params and step == warmup:
            omega_hat.requires_grad_(True)
            log_beta_hat.requires_grad_(True)

        loss = a.w_data * data_loss + w_pde * pde_res
        if a.method == 'soft':
            with torch.no_grad():
                u_g, v_g = model(xy.detach(), 0.0)
                psi_norm = float(torch.sqrt((u_g ** 2 + v_g ** 2).sum() * h * h).clamp(min=1e-6).item())
            circ = suite.circulation(model, 0.0, loop_radius, device, eps=a.soft_eps, norm_scale=psi_norm)
            loss = loss + a.soft_weight * (circ - a.soft_n) ** 2

        loss.backward()
        opt.step()
        sched.step()
        if step % max(1, a.steps // 5) == 0 or step == a.steps - 1:
            print(f'  step {step:5d}  data={data_loss.item():.4f}  pde={pde_res.item():.4f}  '
                  f'om={om_eff.item():.3f}  beta={beta_eff.item():.1f}', flush=True)

    om_final = float(map_omega(omega_hat).item()) if not a.known_params else a.omega
    beta_final = float(torch.exp(log_beta_hat).item()) if not a.known_params else a.beta
    return om_final, beta_final, float(data_loss.item()), float(pde_res.item())


def score_inverse(model, psi_ref, omega_true, beta_true, om_hat, beta_hat, device, n=None):
    n = psi_ref.shape[0] if n is None else n
    if psi_ref.shape != (n, n):
        raise ValueError(f'reference shape {psi_ref.shape} does not match scoring grid {(n, n)}')

    energy, count, _, rho_pred, centers, psi_pred = suite.evaluate(
        model, omega_true, 0.0, device, n=n
    )
    ref_energy, ref_count, _, rho_ref, _, _ = suite.score_psi(psi_ref, omega_true, n=n)
    h = 2 * suite.L / n
    dA = h * h
    psi_pred = psi_pred / np.sqrt(np.sum(np.abs(psi_pred) ** 2) * dA)

    density_rel_l2 = float(np.linalg.norm(rho_pred - rho_ref) / np.linalg.norm(rho_ref))
    overlap = abs(np.vdot(psi_ref, psi_pred) * dA)
    overlap_conj = abs(np.vdot(psi_ref, np.conj(psi_pred)) * dA)
    psi_rel_l2 = float(np.sqrt(max(0.0, 2.0 - 2.0 * overlap)))
    psi_rel_l2_conj = float(np.sqrt(max(0.0, 2.0 - 2.0 * max(overlap, overlap_conj))))

    gap = 100 * (energy - ref_energy) / ref_energy

    return {
        'energy': float(energy),
        'ref_energy': float(ref_energy),
        'gap_percent': float(gap),
        'n_vortices': int(count),
        'ref_N': int(ref_count),
        'density_rel_l2': density_rel_l2,
        'psi_rel_l2': psi_rel_l2,
        'psi_rel_l2_conj': psi_rel_l2_conj,
        'omega_true': float(omega_true),
        'omega_hat': float(om_hat),
        'omega_abs_err': float(abs(om_hat - omega_true)),
        'beta_true': float(beta_true),
        'beta_hat': float(beta_hat),
        'beta_rel_err': float(abs(beta_hat - beta_true) / beta_true),
        'box_L': float(suite.L),
        'grid_n': int(n),
        'score_n': int(n),
        'centers': centers,
    }, psi_pred


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def run_config(a, method, n_est, r_est, device, psi_ref):
    """Return all settings that can affect an inverse result or its scoring."""
    device_name = torch.cuda.get_device_name(device) if device.type == 'cuda' else 'cpu'
    return {
        'schema_version': 2,
        'method': method,
        'methods': list(a.methods),
        'omega': a.omega,
        'beta': a.beta,
        'gamma_y': a.gamma_y,
        'box_L': a.inter,
        'reference_n': a.ref_n,
        'omega_init': a.omega_init,
        'beta_init': a.beta_init,
        'known_params': a.known_params,
        'allow_signed_omega': a.allow_signed_omega,
        'noise_level': a.noise_level,
        'clip_noise': a.clip_noise,
        'obs_nx': a.obs_nx,
        'N': a.N,
        'n_est': n_est,
        'r_est': r_est,
        'steps': a.steps,
        'lr': a.lr,
        'pos_lr': a.pos_lr,
        'param_lr': a.param_lr,
        'w_data': a.w_data,
        'w_pde': a.w_pde,
        'soft_weight': a.soft_weight,
        'soft_eps': a.soft_eps,
        'seed': a.seed,
        'init_seed': a.init_seed,
        'reference_sha256': hashlib.sha256(psi_ref.tobytes()).hexdigest(),
        'inverse_code_sha256': file_sha256(__file__),
        'suite_code_sha256': file_sha256(suite.__file__),
        'torch_version': torch.__version__,
        'numpy_version': np.__version__,
        'device': str(device),
        'device_name': device_name,
    }


def config_tag(config):
    serialized = json.dumps(config, sort_keys=True, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(serialized).hexdigest()[:12]


def plot_inverse(psi_ref, rho_obs, psi_preds, out_dir, tag):
    cols = 2 + len(psi_preds)
    fig, axes = plt.subplots(2, cols, figsize=(3.4 * cols, 6.2))
    axes[0, 0].imshow(np.abs(psi_ref) ** 2, origin='lower')
    axes[0, 0].set_title('True |psi|^2')
    axes[1, 0].imshow(np.angle(psi_ref), origin='lower', cmap='twilight')
    axes[1, 0].set_title('True phase')
    axes[0, 1].imshow(rho_obs, origin='lower')
    axes[0, 1].set_title('Observed noisy |psi|^2')
    axes[1, 1].text(0.5, 0.5, 'Unobserved', ha='center', va='center')
    axes[1, 1].set_axis_off()

    for idx, (m, (res, psi_p)) in enumerate(psi_preds.items(), start=2):
        axes[0, idx].imshow(np.abs(psi_p) ** 2, origin='lower')
        axes[0, idx].set_title(f"{m}\nN={res['n_vortices']}, om={res['omega_hat']:.2f}, b={res['beta_hat']:.0f}")
        axes[1, idx].imshow(np.angle(psi_p), origin='lower', cmap='twilight')
        axes[1, idx].set_title(f"psi L2={res['psi_rel_l2']:.3f}")
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f'inverse_{tag}.png'), dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--methods', nargs='+', default=['vortex', 'control', 'soft'],
                   choices=['vortex', 'control', 'soft'])
    p.add_argument('--omega', type=float, default=0.80)
    p.add_argument('--beta', type=float, default=100.0)
    p.add_argument('--gamma-y', type=float, default=1.0)
    p.add_argument('--inter', type=float, default=6.0, help='half-width L of the box [-L, L]^2')
    p.add_argument('--ref-n', type=int, default=128, help='grid size of the reference state')
    p.add_argument('--omega-init', type=float, default=0.60, help='initial guess for unknown Omega')
    p.add_argument('--beta-init', type=float, default=60.0, help='initial guess for unknown beta')
    p.add_argument('--known-params', action='store_true', help='if set, fix Omega and beta to true values')
    p.add_argument('--allow-signed-omega', action='store_true', help='allow Omega in (-0.99, 0.99) via tanh')
    p.add_argument('--noise-level', type=float, default=0.03)
    p.add_argument('--clip-noise', action='store_true', help='clip negative noise to zero (off by default to avoid mass bias)')
    p.add_argument('--obs-nx', type=int, default=64)
    p.add_argument('--N', type=int, default=0, help='vortex count for VortexNet (0 = blind density hole estimate)')
    p.add_argument('--steps', type=int, default=3001)
    p.add_argument('--lr', type=float, default=0.004)
    p.add_argument('--pos-lr', type=float, default=0.02)
    p.add_argument('--param-lr', type=float, default=0.01)
    p.add_argument('--w-data', type=float, default=10.0)
    p.add_argument('--w-pde', type=float, default=1.0)
    p.add_argument('--soft-weight', type=float, default=0.5)
    p.add_argument('--soft-eps', type=float, default=1e-5)
    p.add_argument('--seed', type=int, default=161)
    p.add_argument('--init-seed', type=int, default=None,
                   help='model initialization seed (defaults to --seed; observation noise stays fixed)')
    p.add_argument('--out-dir', default=os.path.join(HERE, 'outputs', 'q1_inverse'))
    a = p.parse_args()
    if a.init_seed is None:
        a.init_seed = a.seed

    suite.BETA = a.beta
    suite.GAMMA_Y = a.gamma_y
    suite.L = a.inter
    os.makedirs(a.out_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    psi_ref = load_or_build_reference(a.omega, a.beta, a.gamma_y, n=a.ref_n, L=a.inter)
    rho_obs = make_noisy_density_observation(
        psi_ref, a.noise_level, a.seed, obs_nx=a.obs_nx, L=a.inter, clip_noise=a.clip_noise
    )
    n_est = a.N if a.N > 0 else estimate_vortex_count_from_density(rho_obs)
    r_est = estimate_cloud_radius(rho_obs, a.obs_nx, L=a.inter)
    a.soft_n = n_est
    print(f'Reference: omega={a.omega}, beta={a.beta} | Blind N={n_est}, r_est={r_est:.2f} '
          f'(no beta leak, clip_noise={a.clip_noise})', flush=True)

    # Convert omega_init to raw parameter for tanh/sigmoid parameterization
    if a.allow_signed_omega:
        om_init_raw = float(np.arctanh(np.clip(a.omega_init / 0.99, -0.999, 0.999)))
    else:
        om_init_raw = float(np.log((a.omega_init / 0.99) / (1.0 - a.omega_init / 0.99)))

    psi_preds = {}
    for method in a.methods:
        a.method = method
        config = run_config(a, method, n_est, r_est, device, psi_ref)
        tag = config_tag(config)
        name = (f"inv_{method}_om{a.omega:.2f}_b{a.beta:g}_g{a.gamma_y:g}"
                f"_L{a.inter:g}_n{a.ref_n}_obs{a.obs_nx}_s{a.seed}"
                f"_noise{a.noise_level:g}_st{a.steps}_cfg{tag}")
        out_json = os.path.join(a.out_dir, name + '.json')
        psi_path = os.path.join(a.out_dir, name + '_psi.npy')
        if os.path.exists(out_json):
            with open(out_json) as f:
                res = json.load(f)
            if res.get('config') != config:
                raise RuntimeError(f'cached result configuration mismatch: {out_json}')
            if not os.path.exists(psi_path):
                raise RuntimeError(f'cached prediction is missing: {psi_path}')
            psi_pred = np.load(psi_path)
            if psi_pred.shape != psi_ref.shape:
                raise RuntimeError(f'cached prediction has shape {psi_pred.shape}; expected {psi_ref.shape}')
            psi_preds[method] = (res, psi_pred)
            print(f'already done: {out_json}', flush=True)
            continue
        print(f'\n[{name}] on {device}', flush=True)
        torch.manual_seed(a.init_seed)
        np.random.seed(a.init_seed)

        if method == 'vortex':
            model = suite.VortexNet(n_est, init_radius=0.65 * r_est, spread=True).to(device)
        else:
            model = suite.ControlNet().to(device)

        t0 = time.time()
        om_hat, beta_hat, d_loss, p_loss = train_inverse(model, rho_obs, om_init_raw, a.beta_init, r_est, a, device)
        secs = time.time() - t0
        res, psi_p = score_inverse(
            model, psi_ref, a.omega, a.beta, om_hat, beta_hat, device, n=a.ref_n
        )
        res.update({'method': method, 'seed': a.seed, 'init_seed': a.init_seed,
                    'noise_level': a.noise_level,
                    'n_est': n_est, 'r_est': r_est, 'clip_noise': a.clip_noise,
                    'config': config, 'seconds': float(secs), 'final_data_loss': d_loss,
                    'final_pde_loss': p_loss})
        with open(psi_path + '.tmp', 'wb') as f:
            np.save(f, psi_p)
        os.replace(psi_path + '.tmp', psi_path)
        with open(out_json, 'w') as f:
            json.dump(res, f, indent=1)
        psi_preds[method] = (res, psi_p)
        print(f"  psi_L2={res['psi_rel_l2']:.4f} (conj={res['psi_rel_l2_conj']:.4f})  "
              f"rho_L2={res['density_rel_l2']:.4f}  N={res['n_vortices']}/{res['ref_N']}  "
              f"om_hat={om_hat:.3f}  beta_hat={beta_hat:.1f}  {secs:.0f} s", flush=True)

    if psi_preds:
        plot_config = run_config(a, 'plot', n_est, r_est, device, psi_ref)
        plot_inverse(
            psi_ref, rho_obs, psi_preds, a.out_dir,
            f"om{a.omega:.2f}_s{a.seed}_cfg{config_tag(plot_config)}"
        )


if __name__ == '__main__':
    main()

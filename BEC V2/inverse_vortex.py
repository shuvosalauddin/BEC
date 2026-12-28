"""Inverse problem: recover complex wavefunction, phase winding, and (Omega, beta)
from noisy density-only observations |psi_obs(x, y)|^2.

Why this matters:
  Experiments measure only |psi|^2 (with noise and no phase). Ground-state CG
  is a forward solver and cannot infer unknown (Omega, beta) or hidden phase from
  density images alone. We minimize:
      L = w_data * || rho_pred - rho_obs ||^2 + w_pde * || (H(Omega, beta) - mu) psi ||^2
  Minimizing the eigenvalue PDE residual (instead of energy) is bounded below by 0
  and uniquely identifies (Omega, beta) and vortex chirality (+1 vs -1).

Compares VortexNet (exact winding) vs ControlNet (free complex network) vs
regularized soft winding.
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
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


def load_or_build_reference(omega, beta, gamma_y, n=128):
    """Load exact ground state from refwork/*.npy, or compute it if absent."""
    npy = os.path.join(HERE, 'refwork', f'b{beta:g}_g{gamma_y:g}_o{omega:.2f}.npy')
    if os.path.exists(npy):
        psi = np.load(npy)
    else:
        import make_refs  # noqa: E402
        make_refs.a.beta = beta
        make_refs.a.gamma_y = gamma_y
        make_refs.V = 0.5 * (make_refs.X ** 2 + (gamma_y * make_refs.Y) ** 2)
        best_e, psi = 1e9, None
        for i in range(6):
            p_i, e_i, _, _ = make_refs.minimize(make_refs.start(i, omega), omega)
            if e_i < best_e:
                best_e, psi = e_i, p_i
    h = 2 * suite.L / n
    psi = psi / np.sqrt(np.sum(np.abs(psi) ** 2) * h * h)
    return psi


def make_noisy_density_observation(psi_ref, noise_level, seed, obs_nx=64):
    """Simulate a noisy, finite-resolution density measurement |psi|^2 (no phase)."""
    rng = np.random.default_rng(seed + 9000)
    rho_fine = np.abs(psi_ref) ** 2
    t_rho = torch.from_numpy(rho_fine)[None, None, :, :].float()
    rho_obs = F.interpolate(t_rho, size=(obs_nx, obs_nx), mode='bilinear', align_corners=True)[0, 0].numpy()
    if noise_level > 0:
        rho_obs = rho_obs + rng.normal(0.0, noise_level * rho_obs.max(), size=rho_obs.shape)
    rho_obs = np.clip(rho_obs, 0.0, None)
    h = 2 * suite.L / (obs_nx - 1)
    rho_obs = rho_obs / (np.sum(rho_obs) * h * h)
    return rho_obs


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


def train_inverse(model, rho_obs_np, omega_init, beta_init, a, device):
    obs_nx = rho_obs_np.shape[0]
    h = 2 * suite.L / (obs_nx - 1)
    g = torch.linspace(-suite.L, suite.L, obs_nx, device=device)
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

    warmup = int(0.25 * a.steps)
    for step in range(a.steps):
        opt.zero_grad()
        # Keep physical bounds: omega in (0, 0.99), beta > 0
        om_eff = 0.99 * torch.sigmoid(omega_hat) if not a.known_params else torch.tensor(a.omega, device=device)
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
            circ = suite.circulation(model, 0.0, 0.8 * suite.r_cloud(float(om_eff.detach())), device, eps=1e-2)
            loss = loss + 0.5 * (circ - a.soft_n) ** 2

        loss.backward()
        opt.step()
        sched.step()
        if step % max(1, a.steps // 5) == 0 or step == a.steps - 1:
            print(f'  step {step:5d}  data={data_loss.item():.4f}  pde={pde_res.item():.4f}  '
                  f'om={om_eff.item():.3f}  beta={beta_eff.item():.1f}', flush=True)

    om_final = float((0.99 * torch.sigmoid(omega_hat)).item()) if not a.known_params else a.omega
    beta_final = float(torch.exp(log_beta_hat).item()) if not a.known_params else a.beta
    return om_final, beta_final, float(data_loss.item()), float(pde_res.item())


def score_inverse(model, psi_ref, omega_true, beta_true, om_hat, beta_hat, device, n=128):
    energy, count, g, rho_pred, centers, psi_pred = suite.evaluate(model, omega_true, 0.0, device, n=n)
    h = 2 * suite.L / n
    dA = h * h
    psi_pred = psi_pred / np.sqrt(np.sum(np.abs(psi_pred) ** 2) * dA)
    rho_ref = np.abs(psi_ref) ** 2

    density_rel_l2 = float(np.linalg.norm(rho_pred - rho_ref) / np.linalg.norm(rho_ref))
    overlap = abs(np.vdot(psi_ref, psi_pred) * dA)
    psi_rel_l2 = float(np.sqrt(max(0.0, 2.0 - 2.0 * overlap)))
    ref = suite.ref_for(omega_true) if os.path.exists(os.path.join(HERE, 'refs.json')) else None
    gap = 100 * (energy - ref['energy']) / ref['energy'] if ref else float('nan')

    return {
        'energy': float(energy),
        'gap_percent': float(gap),
        'n_vortices': int(count),
        'ref_N': int(ref['N']) if ref else None,
        'density_rel_l2': density_rel_l2,
        'psi_rel_l2': psi_rel_l2,
        'omega_true': float(omega_true),
        'omega_hat': float(om_hat),
        'omega_abs_err': float(abs(om_hat - omega_true)),
        'beta_true': float(beta_true),
        'beta_hat': float(beta_hat),
        'beta_rel_err': float(abs(beta_hat - beta_true) / beta_true),
        'centers': centers,
    }, psi_pred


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
    p.add_argument('--omega-init', type=float, default=0.60, help='initial guess for unknown Omega')
    p.add_argument('--beta-init', type=float, default=60.0, help='initial guess for unknown beta')
    p.add_argument('--known-params', action='store_true', help='if set, fix Omega and beta to true values')
    p.add_argument('--noise-level', type=float, default=0.03)
    p.add_argument('--obs-nx', type=int, default=64)
    p.add_argument('--N', type=int, default=0, help='vortex count for VortexNet (0 = blind density hole estimate)')
    p.add_argument('--steps', type=int, default=3001)
    p.add_argument('--lr', type=float, default=0.004)
    p.add_argument('--pos-lr', type=float, default=0.02)
    p.add_argument('--param-lr', type=float, default=0.01)
    p.add_argument('--w-data', type=float, default=10.0)
    p.add_argument('--w-pde', type=float, default=1.0)
    p.add_argument('--seed', type=int, default=161)
    p.add_argument('--out-dir', default=os.path.join(HERE, 'outputs', 'q1_inverse'))
    a = p.parse_args()

    suite.BETA = a.beta
    suite.GAMMA_Y = a.gamma_y
    os.makedirs(a.out_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    psi_ref = load_or_build_reference(a.omega, a.beta, a.gamma_y)
    rho_obs = make_noisy_density_observation(psi_ref, a.noise_level, a.seed, obs_nx=a.obs_nx)
    n_est = a.N if a.N > 0 else estimate_vortex_count_from_density(rho_obs)
    a.soft_n = n_est
    print(f'Reference: omega={a.omega}, beta={a.beta} | Blind density-hole N estimate = {n_est}', flush=True)

    # Convert omega_init in (0, 0.99) to logit for sigmoid parameterization
    om_init_logit = float(np.log((a.omega_init / 0.99) / (1.0 - a.omega_init / 0.99)))

    psi_preds = {}
    for method in a.methods:
        a.method = method
        name = f"inv_{method}_om{a.omega:.2f}_b{a.beta:g}_s{a.seed}_n{a.noise_level:g}_st{a.steps}"
        out_json = os.path.join(a.out_dir, name + '.json')
        print(f'\n[{name}] on {device}', flush=True)
        torch.manual_seed(a.seed)
        np.random.seed(a.seed)

        if method == 'vortex':
            model = suite.VortexNet(n_est, init_radius=0.65 * suite.r_cloud(a.omega_init), spread=True).to(device)
        else:
            model = suite.ControlNet().to(device)

        t0 = time.time()
        om_hat, beta_hat, d_loss, p_loss = train_inverse(model, rho_obs, om_init_logit, a.beta_init, a, device)
        secs = time.time() - t0
        res, psi_p = score_inverse(model, psi_ref, a.omega, a.beta, om_hat, beta_hat, device)
        res.update({'method': method, 'seed': a.seed, 'noise_level': a.noise_level,
                    'n_est': n_est, 'seconds': float(secs), 'final_data_loss': d_loss,
                    'final_pde_loss': p_loss})
        with open(out_json, 'w') as f:
            json.dump(res, f, indent=1)
        psi_preds[method] = (res, psi_p)
        print(f"  psi_L2={res['psi_rel_l2']:.4f}  rho_L2={res['density_rel_l2']:.4f}  "
              f"N={res['n_vortices']}/{res['ref_N']}  om_hat={om_hat:.3f}  beta_hat={beta_hat:.1f}  {secs:.0f} s", flush=True)

    plot_inverse(psi_ref, rho_obs, psi_preds, a.out_dir, f"om{a.omega:.2f}_s{a.seed}_st{a.steps}")


if __name__ == '__main__':
    main()

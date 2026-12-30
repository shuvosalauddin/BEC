"""Amortized parametric rotating-BEC solver: psi_theta(x, y; Omega).

This script trains ONE wavefunction model over a continuous rotation range
``[omega_min, omega_max]`` and evaluates every requested Omega without
retraining.  It therefore compares two encodings of the parametric solution:

* ``param_vortex`` explicitly inserts n_vortex complex vortex factors.  A
  small core-network predicts how those factors move and how their regularized
  envelope changes with Omega.
* ``param_free`` is a complex MLP that receives normalized Omega as an
  additional input and is not given explicit vortex structure.

The physical model and numerical scoring are shared with ``suite.py``:

* minimize the two-dimensional Gross-Pitaevskii energy functional,
* rotate the trap in the laboratory frame with angular speed Omega,
* represent psi as real and imaginary parts u(x, y) and v(x, y),
* normalize the wavefunction so that integral |psi|^2 dx dy = 1,
* score density and phase on a 128 x 128 Fourier grid, and
* compare the model energy and vortex number with values in ``refs.json``.

Notation used here:

* ``xy``: sampling coordinate tensor with columns x and y.
* ``om`` / ``omega`` / ``Omega``: angular rotation speed.
* ``om_norm``: Omega normalized to approximately [-1, 1] for network stability.
* ``BETA``: dimensionless two-body interaction strength.
* ``GAMMA_Y``: y-axis trap anisotropy relative to x.
* ``L``: half-width of the computational square [-L, L]^2.
* ``rho`` or ``|psi|^2``: condensate density.
* ``lz``: angular-momentum operator ``x p_y - y p_x`` in expectation value.
* ``c``: Gaussian radial exponent; ``log_c`` stores log(c) for positivity.
* ``eps_k``: vortex-core regularization length; ``log_eps[k]`` stores log(eps).
* ``mu``: two-component anisotropy parameter defining elliptical vortex cores.
* ``w_k``: complex, elliptically transformed offset from vortex k.
* ``fx`` / ``fy``: real and imaginary parts of ``w_k / sqrt(|w_k|^2 + eps_k^2)``.
* ``a``: smooth logarithmic-amplitude feature output by the body network.
* ``body``: smooth real-valued MLP that learns amplitude/phase features.
* ``core_net``: Omega -> core displacement hyper-network for ``param_vortex``.
* ``base_pos``: Omega-independent sunflower anchor positions for the cores.
* ``VRA``: virtual/augmented rotation used as a curriculum for ``param_free``.
* ``z``: the Omega argument in older helper APIs; in this file it is omega.
* ``h``: training-grid spacing.
* ``n_vortices``: sum of signed winding charges on grid plaquettes inside the cloud.
* ``energy gap``: 100 * (model energy - reference energy) / reference energy.

For the complete physics and glossary, including derivations and implementation
mapping, see ``BEC_V2_THEORY.md`` in this directory.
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

import suite

HERE = os.path.dirname(os.path.abspath(__file__))


class ParamFreeNet(suite.Net):
    """Free complex network conditioned on normalized Omega."""

    def __init__(self, omega_mid, omega_half, width=64, depth=4):
        super().__init__(width=width, depth=depth)
        self.omega_mid = float(omega_mid)
        self.omega_half = max(float(omega_half), 1e-4)

    def forward(self, xy, omega):
        om_norm = (float(omega) - self.omega_mid) / self.omega_half
        X = torch.cat([xy, torch.full_like(xy[:, :1], om_norm)], dim=1)
        out = torch.tanh(self.body(X))
        return out[:, 0], out[:, 1]


class ParamVortexNet(suite.Net):
    """Vortex-aware parametric ansatz with continuous core trajectories z_k(Omega)."""

    def __init__(self, n_vortex, omega_mid, omega_half, init_radius=3.4,
                 width=64, depth=4, no_ellip=False):
        super().__init__(width=width, depth=depth)
        self.n_vortex = int(n_vortex)
        self.omega_mid = float(omega_mid)
        self.omega_half = max(float(omega_half), 1e-4)
        self.no_ellip = no_ellip

        with torch.no_grad():
            self.linearOut.weight *= 0.1

        # Sunflower anchor positions inside the cloud at max Omega
        k = torch.arange(n_vortex, dtype=torch.float32)
        r = init_radius * torch.sqrt((k + 0.5) / n_vortex)
        t = 2.39996 * k + 2 * np.pi * torch.rand(1)
        self.base_pos = nn.Parameter(torch.stack([r * torch.cos(t), r * torch.sin(t)], dim=1))

        # Core trajectory hyper-network: normalized Omega -> (dx_k, dy_k) + log_c shift
        self.core_net = nn.Sequential(
            nn.Linear(1, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 2 * n_vortex + 1),
        )
        with torch.no_grad():
            self.core_net[-1].weight *= 0.05
            self.core_net[-1].bias.zero_()

        self.log_eps = nn.Parameter(torch.full((n_vortex,), float(np.log(0.5))))
        self.mu = nn.Parameter(torch.zeros(n_vortex, 2), requires_grad=not no_ellip)
        self.log_c = nn.Parameter(torch.tensor(float(np.log(0.15))))

    def core_positions(self, omega):
        """Return (N, 2) vortex positions and envelope exponent c at rotation speed omega."""
        dev = self.base_pos.device
        dtype = self.base_pos.dtype
        om_norm = torch.tensor([[(float(omega) - self.omega_mid) / self.omega_half]],
                               device=dev, dtype=dtype)
        out = self.core_net(om_norm)[0]
        pos = self.base_pos + out[:2 * self.n_vortex].view(self.n_vortex, 2)
        c = torch.exp(self.log_c + 0.3 * torch.tanh(out[-1]))
        return pos, c

    def forward(self, xy, omega):
        om_norm = (float(omega) - self.omega_mid) / self.omega_half
        X = torch.cat([xy, torch.full_like(xy[:, :1], om_norm)], dim=1)
        out = self.body(X)
        pos, c = self.core_positions(omega)

        a = out[:, 0] - c * (xy ** 2).sum(dim=1)
        phase = out[:, 1]
        re, im = torch.cos(phase), torch.sin(phase)

        dx = xy[:, :1] - pos[:, 0]
        dy = xy[:, 1:] - pos[:, 1]
        norm = torch.sqrt((self.mu ** 2).sum(dim=1) + 1.0)
        m1, m2 = 0.9 * self.mu[:, 0] / norm, 0.9 * self.mu[:, 1] / norm
        wx = dx + m1 * dx + m2 * dy
        wy = dy + m2 * dx - m1 * dy
        size = torch.sqrt(wx ** 2 + wy ** 2 + torch.exp(2 * self.log_eps))
        fx, fy = wx / size, wy / size
        for k in range(self.n_vortex):
            re, im = re * fx[:, k] - im * fy[:, k], re * fy[:, k] + im * fx[:, k]

        amp = torch.exp(a - a.max().detach())
        return amp * re, amp * im


def train_parametric(model, a, device):
    h = 2 * suite.L / (a.nx - 1)
    g = torch.linspace(-suite.L, suite.L, a.nx, device=device)
    Y, X = torch.meshgrid(g, g, indexing='ij')
    base = torch.stack([X.ravel(), Y.ravel()], dim=1)

    core_params = [p for n, p in model.named_parameters()
                   if any(k in n for k in ('base_pos', 'core_net')) and p.requires_grad]
    other_params = [p for n, p in model.named_parameters()
                    if not any(k in n for k in ('base_pos', 'core_net')) and p.requires_grad]
    groups = [{'params': other_params, 'lr': a.lr}]
    if core_params:
        groups.append({'params': core_params, 'lr': a.core_lr})
    opt = torch.optim.Adam(groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(a.steps, 1), eta_min=a.lr * 0.05)

    for step in range(a.steps):
        # Stratified sampling across [omega_min, omega_max] so every sub-band gets equal coverage
        edges = np.linspace(a.omega_min, a.omega_max, a.batch_omegas + 1)
        omegas = [float(np.random.uniform(edges[i], edges[i + 1])) for i in range(a.batch_omegas)]
        shift = (torch.rand(2, device=device) - 0.5) * h
        xy = (base + shift).requires_grad_(True)

        opt.zero_grad()
        total_loss = 0.0
        for om in omegas:
            # Optional VRA curriculum only for the free network
            speed = (om ** 2 + 1) / 2 if (a.method == 'param_free' and a.use_vra and step < a.steps // 2) else om
            total_loss = total_loss + suite.energy_on_training_grid(model, xy, h, om, speed, om)
        loss = total_loss / len(omegas)
        loss.backward()
        opt.step()
        sched.step()
        if step % max(1, a.steps // 5) == 0 or step == a.steps - 1:
            print(f'  step {step:5d}  mean_E {loss.item():.5f}', flush=True)


def evaluate_sweep(model, eval_omegas, a, device):
    refs_path = os.path.join(HERE, 'refs.json')
    refs = json.load(open(refs_path)) if os.path.exists(refs_path) else {}
    results = []
    t_eval = 0.0
    for om in eval_omegas:
        t0 = time.time()
        energy, count, _, _, centers, _ = suite.evaluate(model, om, om, device)
        dt = time.time() - t0
        t_eval += dt
        key = f"b{suite.BETA:g}_g{suite.GAMMA_Y:g}_o{om:.2f}"
        ref = refs.get(key)
        gap = 100 * (energy - ref['energy']) / ref['energy'] if ref else float('nan')
        radii = sorted([float(np.hypot(c[0], c[1])) for c in centers])
        results.append({
            'omega': float(om),
            'energy': float(energy),
            'ref_energy': float(ref['energy']) if ref else None,
            'gap_percent': float(gap),
            'n_vortices': int(count),
            'ref_N': int(ref['N']) if ref else None,
            'eval_seconds': float(dt),
            'centers': centers,
            'radii': radii,
        })
        print(f"    Omega={om:.2f}  E={energy:.5f} (gap {gap:+.3f}%)  "
              f"N={count}/{ref['N'] if ref else '?'}  eval={dt*1000:.1f} ms", flush=True)
    return results, t_eval


def plot_sweep(summary_by_method, out_dir, tag):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for method, res in summary_by_method.items():
        oms = [r['omega'] for r in res['eval']]
        gaps = [r['gap_percent'] for r in res['eval']]
        nvs = [r['n_vortices'] for r in res['eval']]
        axes[0].plot(oms, gaps, 'o-', label=method)
        axes[1].plot(oms, nvs, 'o-', label=method)
    if summary_by_method:
        first = next(iter(summary_by_method.values()))['eval']
        ref_pts = [(r['omega'], r['ref_N']) for r in first if r['ref_N'] is not None]
        if ref_pts:
            axes[1].plot([o for o, _ in ref_pts], [n for _, n in ref_pts], 'k--', label='Reference N')
    axes[0].axhline(0.1, color='gray', ls='--', lw=1, label='0.1% threshold')
    axes[0].set_xlabel(r'$\Omega$')
    axes[0].set_ylabel('Energy gap (%)')
    axes[0].set_title('Zero-shot energy error across $\\Omega$')
    axes[0].legend(fontsize=8)
    axes[1].set_xlabel(r'$\Omega$')
    axes[1].set_ylabel('Vortex count inside cloud')
    axes[1].set_title('Topological transitions across $\\Omega$')
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f'parametric_sweep_{tag}.png'), dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--methods', nargs='+', default=['param_vortex', 'param_free'],
                   choices=['param_vortex', 'param_free'])
    p.add_argument('--omega-min', type=float, default=0.60)
    p.add_argument('--omega-max', type=float, default=0.90)
    p.add_argument('--eval-omegas', type=float, nargs='+',
                   default=[0.60, 0.63, 0.64, 0.65, 0.66, 0.67, 0.68, 0.70, 0.80, 0.85, 0.90])
    p.add_argument('--n-max', type=int, default=14, help='number of built-in vortex factors')
    p.add_argument('--nx', type=int, default=64)
    p.add_argument('--steps', type=int, default=4001)
    p.add_argument('--free-steps-mult', type=float, default=1.0,
                   help='multiply training steps for param_free to compute-match param_vortex wall time')
    p.add_argument('--batch-omegas', type=int, default=4)
    p.add_argument('--lr', type=float, default=0.003)
    p.add_argument('--core-lr', type=float, default=0.008)
    p.add_argument('--beta', type=float, default=100.0)
    p.add_argument('--gamma-y', type=float, default=1.0)
    p.add_argument('--seed', type=int, default=161)
    p.add_argument('--use-vra', action='store_true', help='apply VRA during first half for param_free')
    p.add_argument('--no-ellip', action='store_true')
    p.add_argument('--out-dir', default=os.path.join(HERE, 'outputs', 'q1_parametric'))
    a = p.parse_args()

    suite.BETA = a.beta
    suite.GAMMA_Y = a.gamma_y
    os.makedirs(a.out_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    om_mid = 0.5 * (a.omega_min + a.omega_max)
    om_half = 0.5 * (a.omega_max - a.omega_min)

    summary = {}
    base_steps = a.steps
    for method in a.methods:
        a.method = method
        a.steps = int(round(base_steps * a.free_steps_mult)) if method == 'param_free' else base_steps
        name = f"{method}_seed{a.seed}_om{a.omega_min:.2f}-{a.omega_max:.2f}_N{a.n_max}_st{a.steps}"
        out_json = os.path.join(a.out_dir, name + '.json')
        if os.path.exists(out_json):
            summary[method] = json.load(open(out_json))
            continue

        print(f'\n[{name}] on {device}', flush=True)
        torch.manual_seed(a.seed)
        np.random.seed(a.seed)
        if method == 'param_vortex':
            model = ParamVortexNet(
                a.n_max, om_mid, om_half,
                init_radius=0.72 * suite.r_cloud(a.omega_max),
                no_ellip=a.no_ellip,
            ).to(device)
        else:
            model = ParamFreeNet(om_mid, om_half).to(device)

        t0 = time.time()
        train_parametric(model, a, device)
        train_secs = time.time() - t0
        eval_rows, eval_secs = evaluate_sweep(model, a.eval_omegas, a, device)

        pt_path = os.path.join(a.out_dir, name + '.pt')
        torch.save(model.state_dict(), pt_path)
        rec = {
            'method': method,
            'seed': a.seed,
            'omega_min': a.omega_min,
            'omega_max': a.omega_max,
            'n_max': a.n_max,
            'steps': a.steps,
            'beta': a.beta,
            'gamma_y': a.gamma_y,
            'train_seconds': float(train_secs),
            'eval_seconds': float(eval_secs),
            'eval': eval_rows,
            'pt': pt_path,
        }
        with open(out_json, 'w') as f:
            json.dump(rec, f, indent=1)
        summary[method] = rec

    plot_sweep(summary, a.out_dir, f"seed{a.seed}_st{a.steps}")


if __name__ == '__main__':
    main()

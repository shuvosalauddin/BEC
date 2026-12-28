"""Full test suite: vortex ansatz, VRA, controls, soft-winding baseline, ablations, other settings.

Hard-coded vortex ansatz against VRA, both trained on a randomly shifted grid.

  vortex:  psi = exp(a + i b - c r^2) * product_k w_k / sqrt(|w_k|^2 + eps_k^2)
           w_k = (z - z_k) + mu_k conj(z - z_k),  |mu_k| < 1
           The only zeros are at z_k, each with winding +1 (mu_k gives elliptical cores).
  vra:     your free network, warm-started from the Omega = 0.5 model (lr 0.005).

Every run is scored on the 128 x 128 grid with Fourier derivatives.
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import csv
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
BETA, GAMMA_Y, L = 100.0, 1.0, 6.0


def ref_for(omega):
    """Classical reference (energy, vortex number, vortex positions) from refs.json."""
    key = f"b{BETA:g}_g{GAMMA_Y:g}_o{omega:.2f}"
    for _ in range(5):
        try:
            with open(os.path.join(HERE, 'refs.json')) as f:
                refs = json.load(f)
            break
        except (OSError, ValueError):
            time.sleep(1)
    else:
        raise SystemExit('refs.json missing or unreadable')
    if key not in refs:
        raise SystemExit(f'no reference for {key} in refs.json: run make_refs.py first')
    return refs[key]


class Net(nn.Module):
    """Same layers as main_stage0.py, so its saved models can be loaded."""

    def __init__(self, width=64, depth=4):
        super().__init__()
        self.linearIn = nn.Linear(3, width)
        self.linear = nn.ModuleList(nn.Linear(width, width) for _ in range(depth))
        self.linearOut = nn.Linear(width, 2)
        for m in [self.linearIn, *self.linear, self.linearOut]:
            nn.init.xavier_normal_(m.weight)
            nn.init.constant_(m.bias, 0)

    def body(self, X):
        x = torch.sin(self.linearIn(X))
        for layer in self.linear:
            x = torch.sin(layer(x))
        return self.linearOut(x)


class FreeNet(Net):
    def forward(self, xy, z):
        X = torch.cat([xy, torch.full_like(xy[:, :1], z)], dim=1)
        out = torch.tanh(self.body(X))
        return out[:, 0], out[:, 1]


class ControlNet(Net):
    """Same smooth part and Gaussian envelope as VortexNet, but NO vortex factors:
    a free complex wavefunction. Starts as a vortex-free blob. Used to test whether
    the vortex factors are what helps."""

    def __init__(self):
        super().__init__()
        with torch.no_grad():
            self.linearOut.weight *= 0.1
        self.log_c = nn.Parameter(torch.tensor(float(np.log(0.15))))

    def forward(self, xy, z):
        X = torch.cat([xy, torch.zeros_like(xy[:, :1])], dim=1)
        out = self.body(X)
        env = torch.exp(-torch.exp(self.log_c) * (xy ** 2).sum(dim=1))
        return (1.0 + out[:, 0]) * env, out[:, 1] * env


class VortexNet(Net):
    def __init__(self, n_vortex, init_radius=2.5, spread=False, no_ellip=False):
        super().__init__()
        with torch.no_grad():
            self.linearOut.weight *= 0.1
        if spread:   # evenly spread over the disc (sunflower pattern), random turn and wobble
            k = torch.arange(n_vortex, dtype=torch.float32)
            r = init_radius * torch.sqrt((k + 0.5) / n_vortex)
            t = 2.39996 * k + 2 * np.pi * torch.rand(1)
            r = (r + 0.05 * torch.randn(n_vortex)).clamp(min=0.0)
        else:        # random in a disc
            r = init_radius * torch.sqrt(torch.rand(n_vortex))
            t = 2 * np.pi * torch.rand(n_vortex)
        self.pos = nn.Parameter(torch.stack([r * torch.cos(t), r * torch.sin(t)], dim=1))
        self.log_eps = nn.Parameter(torch.full((n_vortex,), float(np.log(0.5))))
        self.mu = nn.Parameter(torch.zeros(n_vortex, 2), requires_grad=not no_ellip)
        self.log_c = nn.Parameter(torch.tensor(float(np.log(0.15))))

    def forward(self, xy, z):
        X = torch.cat([xy, torch.zeros_like(xy[:, :1])], dim=1)
        out = self.body(X)
        a = out[:, 0] - torch.exp(self.log_c) * (xy ** 2).sum(dim=1)
        phase = out[:, 1]
        re, im = torch.cos(phase), torch.sin(phase)

        dx = xy[:, :1] - self.pos[:, 0]                        # (points, vortices)
        dy = xy[:, 1:] - self.pos[:, 1]
        norm = torch.sqrt((self.mu ** 2).sum(dim=1) + 1)
        m1, m2 = 0.9 * self.mu[:, 0] / norm, 0.9 * self.mu[:, 1] / norm
        wx = dx + m1 * dx + m2 * dy
        wy = dy + m2 * dx - m1 * dy
        size = torch.sqrt(wx ** 2 + wy ** 2 + torch.exp(2 * self.log_eps))
        fx, fy = wx / size, wy / size
        for k in range(self.pos.shape[0]):
            re, im = re * fx[:, k] - im * fy[:, k], re * fy[:, k] + im * fx[:, k]

        amp = torch.exp(a - a.max().detach())
        return amp * re, amp * im


def energy_on_training_grid(model, xy, h, omega, speed, z):
    u, v = model(xy, z)
    du = torch.autograd.grad(u.sum(), xy, create_graph=True)[0]
    dv = torch.autograd.grad(v.sum(), xy, create_graph=True)[0]
    x, y = xy[:, 0].detach(), xy[:, 1].detach()
    rho = u ** 2 + v ** 2
    norm = rho.sum() * h * h
    lz = u * (x * dv[:, 1] - y * dv[:, 0]) - v * (x * du[:, 1] - y * du[:, 0])
    linear = 0.5 * (du ** 2 + dv ** 2).sum(dim=1) + 0.5 * (x ** 2 + (GAMMA_Y * y) ** 2) * rho - speed * lz
    return linear.sum() * h * h / norm + 0.5 * BETA * (rho ** 2).sum() * h * h / norm ** 2


def evaluate(model, omega, z, device, n=128):
    """Spectral energy, density, vortex count and vortex positions on a fixed fine grid."""
    h = 2 * L / n
    g = -L + h * np.arange(n)
    X, Y = np.meshgrid(g, g)
    dtype = next(model.parameters()).dtype
    xy = torch.tensor(np.stack([X.ravel(), Y.ravel()], axis=1), dtype=dtype, device=device)
    with torch.no_grad():
        u, v = model(xy, z)
    psi = (u.cpu().numpy().astype(float) + 1j * v.cpu().numpy().astype(float)).reshape(n, n)
    return score_psi(psi, omega, n)


def score_psi(psi, omega, n=128):
    h = 2 * L / n
    g = -L + h * np.arange(n)
    X, Y = np.meshgrid(g, g)
    psi = psi / np.sqrt(np.sum(np.abs(psi) ** 2) * h * h)

    k = 2 * np.pi * np.fft.fftfreq(n, d=h)
    KX, KY = np.meshgrid(k, k)
    ft = np.fft.fft2(psi)
    lap = np.fft.ifft2(-(KX ** 2 + KY ** 2) * ft)
    lz = -1j * (X * np.fft.ifft2(1j * KY * ft) - Y * np.fft.ifft2(1j * KX * ft))
    rho = np.abs(psi) ** 2
    dens = np.conj(psi) * (-0.5 * lap - omega * lz) + 0.5 * (X ** 2 + (GAMMA_Y * Y) ** 2) * rho + 0.5 * BETA * rho ** 2
    energy = float(np.real(dens.sum()) * h * h)

    # phase winding round every grid square, counted only where the cloud is
    ph = np.angle(psi)

    def step(a, b):
        return np.angle(np.exp(1j * (b - a)))

    p00, p01, p11, p10 = ph[:-1, :-1], ph[:-1, 1:], ph[1:, 1:], ph[1:, :-1]
    wind = np.rint((step(p00, p01) + step(p01, p11) + step(p11, p10) + step(p10, p00)) / (2 * np.pi))
    # a core is inside the cloud if the density on a circle of radius 0.6 is not tiny
    t = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    count, centers = 0, []
    for iy, ix in zip(*np.nonzero(wind)):
        cx, cy = g[ix] + h / 2, g[iy] + h / 2
        jx = np.clip(np.rint((cx + 0.6 * np.cos(t) + L) / h).astype(int), 0, n - 1)
        jy = np.clip(np.rint((cy + 0.6 * np.sin(t) + L) / h).astype(int), 0, n - 1)
        if rho[jy, jx].mean() > 0.1 * rho.max():
            count += int(wind[iy, ix])
            centers.append((round(float(cx), 3), round(float(cy), 3), int(wind[iy, ix])))
    return energy, count, g, rho, centers, psi


def rescue_cores(model, base, z, opt, step):
    """Move any core that has left the cloud back to a random spot inside it."""
    with torch.no_grad():
        u, v = model(base, z)
        rho = u ** 2 + v ** 2
        r = base.norm(dim=1)
        edge = r[rho > 0.05 * rho.max()].max()
        out = model.pos.norm(dim=1) > edge - 0.3
        k = int(out.sum())
        if k:
            rr = 0.65 * edge * torch.sqrt(torch.rand(k, device=base.device))
            tt = 2 * np.pi * torch.rand(k, device=base.device)
            model.pos[out] = torch.stack([rr * torch.cos(tt), rr * torch.sin(tt)], dim=1)
            opt.state.pop(model.pos, None)      # forget the old Adam memory for the cores
            print(f'    step {step}: moved {k} core(s) back inside the cloud (edge radius {edge:.1f})', flush=True)


def r_cloud(omega):
    """Thomas-Fermi radius of the cloud, from omega and beta only."""
    return (2 * np.sqrt(BETA / (np.pi * (1 - omega ** 2)))) ** 0.5


def circulation(model, z, radius, device, n_pts=128, center=(0.0, 0.0), eps=1e-2):
    """Phase winding (circulation / 2 pi) of psi round a circle; differentiable and core-regularized."""
    dtype = next(model.parameters()).dtype
    th = torch.linspace(0, 2 * np.pi, n_pts + 1, device=device, dtype=dtype)[:-1]
    xy = torch.stack([center[0] + radius * torch.cos(th), center[1] + radius * torch.sin(th)], dim=1).requires_grad_(True)
    u, v = model(xy, z)
    du = torch.autograd.grad(u.sum(), xy, create_graph=True)[0]
    dv = torch.autograd.grad(v.sum(), xy, create_graph=True)[0]
    tang = torch.stack([-torch.sin(th), torch.cos(th)], dim=1)
    du_t, dv_t = (du * tang).sum(dim=1), (dv * tang).sum(dim=1)
    integrand = (u * dv_t - v * du_t) / (u ** 2 + v ** 2 + eps)
    return integrand.sum() * radius * (2 * np.pi / n_pts) / (2 * np.pi)


def virtual_speed(omega, a):
    paper = (omega ** 2 + 1) / 2
    return min(0.99, omega + a.vra_mult * (paper - omega))


def polish_lbfgs(model, omega, z, a, device, soft_n=None, soft_centers=None):
    """Optional high-precision L-BFGS polish (optionally in float64 on a finer grid)."""
    if a.polish_steps <= 0:
        return
    if a.polish_f64:
        model.double()
    dtype = next(model.parameters()).dtype
    nx_p = a.polish_nx if a.polish_nx > 0 else a.nx
    h = 2 * L / (nx_p - 1)
    g = torch.linspace(-L, L, nx_p, device=device, dtype=dtype)
    Y, X = torch.meshgrid(g, g, indexing='ij')
    xy = torch.stack([X.ravel(), Y.ravel()], dim=1).requires_grad_(True)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.LBFGS(params, lr=0.5, max_iter=20, history_size=20, line_search_fn='strong_wolfe')
    loop_radius = 0.8 * r_cloud(omega)
    soft_eps = getattr(a, 'soft_eps', 1e-2)

    def closure():
        opt.zero_grad()
        loss = energy_on_training_grid(model, xy, h, omega, omega, z)
        if soft_n is not None:
            loss = loss + a.soft_weight * (circulation(model, z, loop_radius, device, eps=soft_eps) - soft_n) ** 2
            for c in (soft_centers or []):
                loss = loss + a.soft_weight * (circulation(model, z, 0.35, device, 48, c, eps=soft_eps) - 1.0) ** 2
        loss.backward()
        return loss

    iters = max(1, (a.polish_steps + 19) // 20)
    for _ in range(iters):
        opt.step(closure)
    print(f'    polish L-BFGS ({nx_p}x{nx_p}, {dtype})  loss {closure().item():.6f}', flush=True)


def train(model, omega, z, lr, use_vra, a, device, soft_n=None, soft_centers=None):
    h = 2 * L / (a.nx - 1)
    g = torch.linspace(-L, L, a.nx, device=device)
    Y, X = torch.meshgrid(g, g, indexing='ij')
    base = torch.stack([X.ravel(), Y.ravel()], dim=1)

    has_cores = hasattr(model, 'pos')
    frozen = has_cores and a.freeze_cores
    if frozen:
        model.pos.requires_grad_(False)
    groups = [{'params': [p for n, p in model.named_parameters() if n != 'pos' and p.requires_grad], 'lr': lr}]
    if has_cores and not frozen:
        groups.append({'params': [model.pos], 'lr': a.pos_lr})
    opt = torch.optim.Adam(groups)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=100, gamma=0.95)
    v_speed = virtual_speed(omega, a)
    loop_radius = 0.8 * r_cloud(omega)
    soft_eps = getattr(a, 'soft_eps', 1e-2)

    for step in range(a.steps):
        shift = (torch.rand(2, device=device) - 0.5) * (0 if a.no_jitter else h)
        xy = (base + shift).requires_grad_(True)
        speed = v_speed if use_vra and step <= a.vra_switch else omega
        if a.rescue and has_cores and not frozen and step in (200, 400, 600):
            rescue_cores(model, base, z, opt, step)
        opt.zero_grad()
        loss = energy_on_training_grid(model, xy, h, omega, speed, z)
        if soft_n is not None:      # soft topology: ask for total winding soft_n round a loop
            loss = loss + a.soft_weight * (circulation(model, z, loop_radius, device, eps=soft_eps) - soft_n) ** 2
            for c in (soft_centers or []):      # oracle variant: winding 1 round every true core
                loss = loss + a.soft_weight * (circulation(model, z, 0.35, device, 48, c, eps=soft_eps) - 1.0) ** 2
        loss.backward()
        opt.step()
        sched.step()
        if step % 1000 == 0:
            print(f'    step {step:5d}  loss {loss.item():.5f}', flush=True)
    polish_lbfgs(model, omega, z, a, device, soft_n=soft_n, soft_centers=soft_centers)


def tags(a):
    t = f"_nx{a.nx}"
    t += "_nojit" if a.no_jitter else ""
    t += "_sf" if a.spread else ""
    t += "_rs" if a.rescue else ""
    t += "_noell" if a.no_ellip else ""
    t += "_frz" if a.freeze_cores else ""
    t += f"_b{BETA:g}" if BETA != 100 else ""
    t += f"_g{GAMMA_Y:g}" if GAMMA_Y != 1 else ""
    t += f"_vlr{a.vra_lr:g}" if a.vra_lr != 0.005 else ""
    t += f"_vsw{a.vra_switch}" if a.vra_switch != 3001 else ""
    t += f"_vm{a.vra_mult:g}" if a.vra_mult != 1.0 else ""
    t += f"_sw{a.soft_weight:g}" if a.soft_weight != 1.0 else ""
    t += f"_se{a.soft_eps:g}" if getattr(a, 'soft_eps', 1e-2) != 1e-2 else ""
    t += "_pos" if a.soft_positions else ""
    t += f"_pl{a.polish_steps}" if getattr(a, 'polish_steps', 0) > 0 else ""
    t += "_f64" if getattr(a, 'polish_f64', False) else ""
    return t


def finish(method, omega, seed, n_vortex, a, device, out, name, model, z, seconds, extra=None):
    energy, count, g, rho, centers, _ = evaluate(model, omega, z, device)
    ref = ref_for(omega)
    result = {'method': method, 'omega': omega, 'seed': seed, 'N': n_vortex, 'energy': energy,
              'gap_percent': 100 * (energy - ref['energy']) / ref['energy'], 'n_vortices': count,
              'centers': centers, 'seconds': seconds, 'steps': a.steps, 'beta': BETA,
              'gamma_y': GAMMA_Y}
    result.update(extra or {})
    print(f"  energy {energy:.5f}  gap {result['gap_percent']:.3f}%  vortices {count}  "
          f"{seconds:.0f} s", flush=True)
    plt.figure(figsize=(4, 4))
    plt.pcolormesh(g, g, rho, shading='auto')
    plt.gca().set_aspect('equal')
    plt.title(f"E={energy:.4f}, {count} vortices")
    plt.tight_layout()
    plt.savefig(os.path.join(out, name + '.png'), dpi=100)
    plt.close()
    pt = os.path.join(out, name + '.pt')
    torch.save(model.state_dict(), pt)
    result['pt'] = pt
    with open(os.path.join(out, name + '.json'), 'w') as f:
        json.dump(result, f)
    return result


def run(method, omega, seed, n_vortex, a, device, out, steps=None, label=None):
    a = argparse.Namespace(**vars(a))
    if steps is not None:
        a.steps = steps
    label = label or method
    name = f"{label}_om{omega:.2f}_seed{seed}" + (f"_N{n_vortex}" if n_vortex is not None else "")
    name += f"_st{a.steps}" + tags(a)
    path = os.path.join(out, name + '.json')
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)

    print(f'\n[{name}]', flush=True)
    torch.manual_seed(seed)
    start = time.time()
    soft_n, soft_centers = None, None
    if method in ('control', 'controlvra', 'soft', 'softvra'):
        use_vra = method.endswith('vra')
        model, z, lr = ControlNet().to(device), 0.0, 0.004
        if method.startswith('soft'):
            soft_n = ref_for(omega)['N']          # the baseline is told the true vortex number
            if a.soft_positions:                  # ... and, in the strongest variant, where the cores are
                soft_centers = [(c[0], c[1]) for c in ref_for(omega)['centers']]
    elif method == 'vortex':
        # cloud radius from the Thomas-Fermi estimate; cores start inside 65% of it
        model = VortexNet(n_vortex, init_radius=0.65 * r_cloud(omega) if a.spread else 2.5,
                          spread=a.spread, no_ellip=a.no_ellip).to(device)
        z, lr, use_vra = 0.0, 0.004, False
    elif method == 'vra':
        src_path = os.path.join(a.start_dir, f"model_om0.500_vra1_seed{seed}_nx64_st5001_pre.pkl")
        if not os.path.exists(src_path):
            print('  missing starting model (run the pretraining first):', src_path)
            return None
        # torch.load runs pickled code: only load files you made yourself
        src = torch.load(src_path, map_location=device, weights_only=False)
        model = FreeNet().to(device)
        model.load_state_dict(src.state_dict())
        z, lr, use_vra = src.params.get('z_in', src.params['omega']), a.vra_lr, True
    else:
        raise SystemExit(f'unknown method {method}')

    train(model, omega, z, lr, use_vra, a, device, soft_n=soft_n, soft_centers=soft_centers)
    return finish(label, omega, seed, n_vortex, a, device, out, name, model, z, time.time() - start)


def refine(best, omega, seed, a, device, scan_seconds, scan_steps):
    """Cheap scan: continue training only the winning N."""
    a2 = argparse.Namespace(**vars(a))
    a2.steps, a2.rescue = a.refine_steps, False
    name = f"vortexcheap_om{omega:.2f}_seed{seed}_N{best['N']}_st{scan_steps}+{a.refine_steps}" + tags(a)
    path = os.path.join(a.out_dir, name + '.json')
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    print(f'\n[{name}]', flush=True)
    torch.manual_seed(seed)
    start = time.time()
    model = VortexNet(best['N'], spread=a.spread, no_ellip=a.no_ellip).to(device)
    model.load_state_dict(torch.load(best['pt'], map_location=device, weights_only=True))
    train(model, omega, 0.0, 0.004 * 0.95 ** (scan_steps // 100), False, a2, device)
    return finish('vortexcheap', omega, seed, best['N'], a2, device, a.out_dir, name, model, 0.0,
                  scan_seconds + time.time() - start, {'scan_steps': scan_steps})


def auto_scan(omega, seed, a, device):
    """Blind choice of N: no reference, no knowledge of the answer.
    Start from a quarter of the Feynman estimate of the vortex number."""
    n = max(1, int(0.25 * omega * 2 * r_cloud(omega) ** 2 / 2 * 1.0))
    cheap = a.scan_steps > 0
    tol = a.tol * min(1.0, 100.0 / BETA) if getattr(a, 'adaptive_tol', False) else a.tol
    tries, best, bad = [], None, 0
    while n <= a.n_max and bad < 2:
        a_scan = argparse.Namespace(**vars(a))
        if cheap:
            a_scan.polish_steps = 0
        r = run('vortex', omega, seed, n, a_scan, device, a.out_dir,
                steps=a.scan_steps if cheap else None, label='vortexscan' if cheap else 'vortex')
        if r is None:
            break
        tries.append(r)
        if best is not None and (best - r['energy']) / abs(best) * 100 < tol:
            bad += 1
        else:
            bad = 0
        best = r['energy'] if best is None else min(best, r['energy'])
        n += 1
    if cheap and tries:
        win = min(tries, key=lambda t: t['energy'])
        return [refine(win, omega, seed, a, device, sum(t['seconds'] for t in tries), a.scan_steps)]
    return tries


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--omegas', type=float, nargs='+', default=[0.80])
    p.add_argument('--seeds', type=int, nargs='+', default=list(range(111, 131)))
    p.add_argument('--methods', nargs='+', default=['vortex', 'vra'], choices=['vortex', 'vra', 'control', 'controlvra', 'soft', 'softvra'])
    p.add_argument('--N', type=int, nargs='+', help='vortex numbers to try (default depends on omega)')
    p.add_argument('--auto', action='store_true',
                   help='choose N without the reference: start low, add one core at a time, '
                        'stop when two additions in a row do not lower the energy')
    p.add_argument('--tol', type=float, default=0.03, help='--auto: smallest useful energy drop, in percent')
    p.add_argument('--n-max', type=int, default=16, help='--auto: largest N tried')
    p.add_argument('--nx', type=int, default=64)
    p.add_argument('--steps', type=int, default=5001)
    p.add_argument('--pos-lr', type=float, default=0.02, help='learning rate of vortex positions')
    p.add_argument('--spread', action='store_true', help='start the vortex cores evenly spread inside the cloud')
    p.add_argument('--rescue', action='store_true', help='move cores that left the cloud back inside (steps 200, 400, 600)')
    p.add_argument('--no-jitter', action='store_true', help='keep the training grid fixed')
    p.add_argument('--beta', type=float, default=100.0)
    p.add_argument('--gamma-y', type=float, default=1.0, help='trap anisotropy: V = (x^2 + (gamma_y y)^2)/2')
    p.add_argument('--no-ellip', action='store_true', help='ablation: round cores only')
    p.add_argument('--freeze-cores', action='store_true', help='ablation: core positions are not trained')
    p.add_argument('--vra-lr', type=float, default=0.005, help='learning rate of the VRA method')
    p.add_argument('--vra-switch', type=int, default=3001, help='step at which VRA returns to the true omega')
    p.add_argument('--vra-mult', type=float, default=1.0, help='1 = paper formula; 2 = twice as far above omega')
    p.add_argument('--soft-weight', type=float, default=1.0, help='weight of the soft winding penalty')
    p.add_argument('--soft-eps', type=float, default=1e-2, help='core regularization epsilon in soft circulation denominator')
    p.add_argument('--soft-positions', action='store_true', help='soft baseline is also told the true core positions')
    p.add_argument('--adaptive-tol', action='store_true', help='scale --tol by 100/beta for high interaction strengths')
    p.add_argument('--polish-steps', type=int, default=0, help='optional L-BFGS polish steps after Adam')
    p.add_argument('--polish-nx', type=int, default=0, help='grid size for L-BFGS polish (0 = same as --nx)')
    p.add_argument('--polish-f64', action='store_true', help='promote model to float64 during L-BFGS polish')
    p.add_argument('--scan-steps', type=int, default=0, help='cheap scan: steps per N (then refine the winner)')
    p.add_argument('--refine-steps', type=int, default=3000)
    p.add_argument('--start-dir', default=os.path.join(HERE, 'outputs', 'stage0'))
    p.add_argument('--out-dir', default=os.path.join(HERE, 'outputs', 'ansatz'))
    a = p.parse_args()
    global BETA, GAMMA_Y
    BETA, GAMMA_Y = a.beta, a.gamma_y
    os.makedirs(a.out_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Device:', device)

    rows = []
    for omega in a.omegas:
        for seed in a.seeds:
            for method in a.methods:
                if method == 'vortex' and a.auto:
                    tries = auto_scan(omega, seed, a, device)
                else:
                    ns = a.N if method == 'vortex' else [None]
                    if ns is None:
                        raise SystemExit('give --N ... or --auto for the vortex method')
                    tries = [run(method, omega, seed, n, a, device, a.out_dir) for n in ns]
                tries = [t for t in tries if t]
                if not tries:
                    continue
                # pick by energy only: this needs no knowledge of the reference
                best = min(tries, key=lambda t: t['energy'])
                rows.append([omega, method, seed, best['energy'], best['gap_percent'],
                             best['n_vortices'], best['N'], sum(t['seconds'] for t in tries)])

    with open(os.path.join(a.out_dir, 'comparison.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['omega', 'method', 'seed', 'energy', 'gap_percent', 'n_vortices',
                    'best_N', 'total_seconds'])
        w.writerows(rows)

    print()
    for omega in a.omegas:
        for method in a.methods:
            g = [r for r in rows if r[0] == omega and r[1] == method]
            if g:
                print(f"Omega={omega:.2f}  {method:6s} within 0.1%: {sum(r[4] <= 0.1 for r in g)}/{len(g)}  "
                      f"within 0.5%: {sum(r[4] <= 0.5 for r in g)}/{len(g)}  "
                      f"median gap {np.median([r[4] for r in g]):.3f}%  "
                      f"mean time {np.mean([r[7] for r in g]):.0f} s")


if __name__ == '__main__':
    main()

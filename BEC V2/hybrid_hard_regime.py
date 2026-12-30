"""Hard-regime testbed + Hybrid VortexNet -> Preconditioned CG polish.

Covers two regimes where standard harmonic-trap CG or free networks get stressed:
  1. Strong trap anisotropy (gamma_y >= 1.8) -> tests elliptical vortex cores (mu) vs --no-ellip.
  2. Quartic-quadratic ("anharmonic") fast rotation (lambda4 > 0, e.g. Omega >= 1.0) or high beta.

And evaluates a Hybrid pipeline:
  VortexNet (short training to lock in vortex lattice topology) -> 128x128 Preconditioned CG polish
vs blind multi-start Preconditioned CG on the exact same potential.
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import json
import time

import numpy as np
import torch
from scipy.fft import fft2, ifft2

import suite

HERE = os.path.dirname(os.path.abspath(__file__))


def trap_potential_np(X, Y, gamma_y, lambda4):
    r2 = X ** 2 + (gamma_y * Y) ** 2
    return 0.5 * r2 + lambda4 * (X ** 2 + Y ** 2) ** 2


def trap_potential_torch(xy, gamma_y, lambda4):
    x, y = xy[:, 0], xy[:, 1]
    return 0.5 * (x ** 2 + (gamma_y * y) ** 2) + lambda4 * (x ** 2 + y ** 2) ** 2


def build_classical_solver(beta, gamma_y, lambda4, n=128, L=6.0):
    h = 2 * L / n
    x = -L + h * np.arange(n)
    X, Y = np.meshgrid(x, x)
    k = 2 * np.pi * np.fft.fftfreq(n, d=h)
    KX, KY = np.meshgrid(k, k)
    K2 = KX ** 2 + KY ** 2
    V = trap_potential_np(X, Y, gamma_y, lambda4)
    dA = h * h

    def dot(f, g):
        return np.real(np.vdot(f, g)) * dA

    def normalize(f):
        return f / np.sqrt(dot(f, f))

    def H_linear(psi, omega):
        ft = fft2(psi)
        lap = ifft2(-K2 * ft)
        lz = -1j * (X * ifft2(1j * KY * ft) - Y * ifft2(1j * KX * ft))
        return -0.5 * lap + V * psi - omega * lz

    def energy(psi, omega):
        rho = np.abs(psi) ** 2
        return dot(psi, H_linear(psi, omega)) + 0.5 * beta * np.sum(rho ** 2) * dA

    def minimize(psi, omega, max_iter=10000):
        psi = normalize(psi)
        E = energy(psi, omega)
        r_old = z_old = d = None
        step = 0.5
        res = 1.0
        it = 0
        for it in range(max_iter):
            Hpsi = H_linear(psi, omega) + beta * np.abs(psi) ** 2 * psi
            mu = dot(psi, Hpsi)
            r = Hpsi - mu * psi
            res = float(np.sqrt(dot(r, r)))
            if res < 1e-5:
                break
            z = ifft2(fft2(r) / (0.5 * K2 + max(mu, 1.0)))
            z -= dot(psi, z) * psi
            beta_cg = 0.0 if d is None else max(0.0, dot(z, r - r_old) / dot(z_old, r_old))
            d = -z if d is None else -z + beta_cg * d
            d -= dot(psi, d) * psi
            if dot(d, r) >= 0:
                d = -z
            t = min(step * 2, 2.0)
            while True:
                trial = normalize(psi + t * d)
                E_trial = energy(trial, omega)
                if E_trial < E or t < 1e-8:
                    break
                t *= 0.5
            if E_trial >= E:
                break
            psi, E, step = trial, E_trial, t
            r_old, z_old = r, z
        return psi, float(E), res, it

    def random_start(seed_idx, omega):
        rng = np.random.default_rng(2000 + seed_idx)
        n_est = max(4, int(omega * 8 / max(gamma_y, 1.0)))
        n_lo = 0 if gamma_y > 1.3 else max(2, n_est // 2)
        pts = rng.uniform(-3.0, 3.0, size=(int(rng.integers(n_lo, n_est + 5)), 2))
        if gamma_y > 1.0 and len(pts) > 0:
            pts[:, 1] /= gamma_y
        psi = np.exp(-(X ** 2 + (gamma_y * Y) ** 2) / 8).astype(complex)
        for x0, y0 in pts:
            w = (X - x0) + 1j * (Y - y0)
            psi *= w / np.sqrt(np.abs(w) ** 2 + 0.5 ** 2)
        return psi * (1 + 0.05 * rng.standard_normal(X.shape))

    return minimize, random_start, energy


def energy_hard_torch(model, xy, h, omega, beta, gamma_y, lambda4):
    u, v = model(xy, 0.0)
    du = torch.autograd.grad(u.sum(), xy, create_graph=True)[0]
    dv = torch.autograd.grad(v.sum(), xy, create_graph=True)[0]
    x, y = xy[:, 0].detach(), xy[:, 1].detach()
    rho = u ** 2 + v ** 2
    norm = rho.sum() * h * h
    lz = u * (x * dv[:, 1] - y * dv[:, 0]) - v * (x * du[:, 1] - y * du[:, 0])
    pot = trap_potential_torch(xy.detach(), gamma_y, lambda4)
    linear = 0.5 * (du ** 2 + dv ** 2).sum(dim=1) + pot * rho - omega * lz
    return linear.sum() * h * h / norm + 0.5 * beta * (rho ** 2).sum() * h * h / norm ** 2


def train_vortex_hard(n_vortex, a, device):
    h = 2 * suite.L / (a.nx - 1)
    g = torch.linspace(-suite.L, suite.L, a.nx, device=device)
    Y, X = torch.meshgrid(g, g, indexing='ij')
    base = torch.stack([X.ravel(), Y.ravel()], dim=1)

    if a.lambda4 > 0:
        r_init = 2.8
    else:
        rx, ry = suite.r_cloud_xy(min(a.omega, 0.96))
        r_init = (0.65 * rx, 0.65 * ry)
    model = suite.VortexNet(n_vortex, init_radius=r_init, spread=True, no_ellip=a.no_ellip).to(device)
    opt = torch.optim.Adam([
        {'params': [p for n, p in model.named_parameters() if n != 'pos' and p.requires_grad], 'lr': 0.004},
        {'params': [model.pos], 'lr': 0.02},
    ])
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=100, gamma=0.95)
    for step in range(a.steps):
        shift = (torch.rand(2, device=device) - 0.5) * h
        xy = (base + shift).requires_grad_(True)
        if step in (200, 400, 600):
            suite.rescue_cores(model, base, 0.0, opt, step)
        opt.zero_grad()
        loss = energy_hard_torch(model, xy, h, a.omega, a.beta, a.gamma_y, a.lambda4)
        loss.backward()
        opt.step()
        sched.step()
        if step % max(1, a.steps // 5) == 0 or step == a.steps - 1:
            print(f'    N={n_vortex} step {step:5d}  loss {loss.item():.5f}', flush=True)
    return model


def eval_grid_psi(model, device, n=128):
    h = 2 * suite.L / n
    g = -suite.L + h * np.arange(n)
    X, Y = np.meshgrid(g, g)
    xy = torch.tensor(np.stack([X.ravel(), Y.ravel()], axis=1), dtype=torch.float32, device=device)
    with torch.no_grad():
        u, v = model(xy, 0.0)
    psi = (u.cpu().numpy().astype(float) + 1j * v.cpu().numpy().astype(float)).reshape(n, n)
    return psi / np.sqrt(np.sum(np.abs(psi) ** 2) * h * h)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--omega', type=float, default=1.05)
    p.add_argument('--beta', type=float, default=200.0)
    p.add_argument('--gamma-y', type=float, default=1.0)
    p.add_argument('--lambda4', type=float, default=0.05, help='quartic trap coefficient lambda4*(x^2+y^2)^2')
    p.add_argument('--inter', type=float, default=6.0, help='box half-width L for [-L, L]^2')
    p.add_argument('--score-n', type=int, default=128, help='FFT solver/scoring grid resolution (match reference grid_n)')
    p.add_argument('--N-list', type=int, nargs='+', default=[10, 12, 14, 16])
    p.add_argument('--cg-starts', type=int, default=8, help='multi-start classical CG reference runs')
    p.add_argument('--cg-max-iter', type=int, default=10000, help='max iterations per CG run')
    p.add_argument('--ref-starts', type=int, default=0,
                   help='independent classical CG starts to establish ref_e (0 = check refs.json or fall back to CG best)')
    p.add_argument('--nx', type=int, default=64)
    p.add_argument('--steps', type=int, default=1501)
    p.add_argument('--no-ellip', action='store_true')
    p.add_argument('--seed', type=int, default=161)
    p.add_argument('--out-dir', default=os.path.join(HERE, 'outputs', 'q1_hybrid'))
    a = p.parse_args()

    suite.BETA = a.beta
    suite.GAMMA_Y = a.gamma_y
    suite.L = a.inter
    os.makedirs(a.out_dir, exist_ok=True)
    tag = f"om{a.omega:.2f}_b{a.beta:g}_g{a.gamma_y:g}_l4{a.lambda4:g}_s{a.seed}" + (f"_L{a.inter:g}" if a.inter != 6.0 else "") + ("_noell" if a.no_ellip else "")
    out_json = os.path.join(a.out_dir, f'hybrid_{tag}.json')
    if os.path.exists(out_json):
        print(f'already done: {out_json}', flush=True)
        return
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    minimize_cg, random_start_cg, energy_cg = build_classical_solver(
        a.beta, a.gamma_y, a.lambda4, n=a.score_n, L=a.inter
    )

    # Independent reference (optional: from --ref-starts or refs.json when lambda4 == 0 and grid/box match)
    indep_ref_e = None
    if a.lambda4 == 0.0 and os.path.exists(os.path.join(HERE, 'refs.json')):
        refs = json.load(open(os.path.join(HERE, 'refs.json')))
        rk = f"b{a.beta:g}_g{a.gamma_y:g}_o{a.omega:.2f}"
        if (rk in refs and abs(refs[rk].get('box_L', 6.0) - a.inter) < 1e-6
                and int(refs[rk].get('grid_n', 128)) == a.score_n):
            indep_ref_e = float(refs[rk]['energy'])
    if indep_ref_e is None and a.ref_starts > 0:
        ref_es = []
        for i in range(a.ref_starts):
            _, e_r, _, _ = minimize_cg(random_start_cg(500 + i, a.omega), a.omega, max_iter=a.cg_max_iter)
            ref_es.append(e_r)
        indep_ref_e = float(min(ref_es))
        print(f'[Independent Ref ({a.ref_starts} starts)] E={indep_ref_e:.5f}', flush=True)

    # 1. Multi-start classical CG benchmark
    cg_runs = []
    for i in range(a.cg_starts):
        t0 = time.time()
        psi_i, e_i, res_i, it_i = minimize_cg(random_start_cg(i, a.omega), a.omega, max_iter=a.cg_max_iter)
        dt = time.time() - t0
        _, nv_i, _, _, _, _ = suite.score_psi(psi_i, a.omega, n=a.score_n)
        conv = bool(res_i < 1e-5)
        cg_runs.append({'start': i, 'energy': e_i, 'n_vortices': nv_i, 'res': res_i,
                        'iters': it_i, 'converged': conv, 'seconds': dt})
        print(f'[CG start {i}] E={e_i:.5f}  N={nv_i}  res={res_i:.1e}  iters={it_i}  {dt:.1f} s', flush=True)
    best_cg_e = min(r['energy'] for r in cg_runs)
    cg_ref_e = indep_ref_e if indep_ref_e is not None else best_cg_e
    cg_succ = sum(r['energy'] <= cg_ref_e * 1.001 for r in cg_runs)
    cg_conv = sum(r['converged'] for r in cg_runs)

    # 2. Blind VortexNet scan + Hybrid CG polish on best VortexNet
    torch.manual_seed(a.seed)
    t_nn_total = 0.0
    nn_candidates = []
    for n_v in a.N_list:
        t0 = time.time()
        model = train_vortex_hard(n_v, a, device)
        dt_nn = time.time() - t0
        t_nn_total += dt_nn
        psi_nn = eval_grid_psi(model, device, n=a.score_n)
        e_nn = energy_cg(psi_nn, a.omega)
        _, nv_nn, _, _, _, _ = suite.score_psi(psi_nn, a.omega, n=a.score_n)
        nn_candidates.append((e_nn, n_v, nv_nn, dt_nn, psi_nn))
        print(f'[VortexNet N={n_v}] E={e_nn:.5f}  nv={nv_nn}  {dt_nn:.1f} s', flush=True)

    best_nn = min(nn_candidates, key=lambda t: t[0])
    t0 = time.time()
    psi_hyb, e_hyb, res_hyb, it_hyb = minimize_cg(best_nn[4], a.omega, max_iter=a.cg_max_iter)
    dt_polish = time.time() - t0
    _, nv_hyb, _, rho_hyb, _, _ = suite.score_psi(psi_hyb, a.omega, n=a.score_n)
    edge_rho = float(max(rho_hyb[0, :].max(), rho_hyb[-1, :].max(), rho_hyb[:, 0].max(), rho_hyb[:, -1].max()) / rho_hyb.max())

    # Never define the reference using e_hyb when an independent reference exists
    ref_e = indep_ref_e if indep_ref_e is not None else best_cg_e
    out = {
        'omega': a.omega,
        'beta': a.beta,
        'gamma_y': a.gamma_y,
        'lambda4': a.lambda4,
        'box_L': a.inter,
        'score_n': int(a.score_n),
        'edge_density_frac': edge_rho,
        'no_ellip': a.no_ellip,
        'seed': a.seed,
        'ref_energy': float(ref_e),
        'ref_is_independent': indep_ref_e is not None,
        'cg_best_energy': float(best_cg_e),
        'cg_success_rate': float(cg_succ / max(len(cg_runs), 1)),
        'cg_converged_rate': float(cg_conv / max(len(cg_runs), 1)),
        'cg_mean_seconds': float(np.mean([r['seconds'] for r in cg_runs])),
        'cg_mean_iters': float(np.mean([r['iters'] for r in cg_runs])),
        'vortex_best_N': int(best_nn[1]),
        'vortex_energy': float(best_nn[0]),
        'vortex_gap_percent': float(100 * (best_nn[0] - ref_e) / ref_e),
        'vortex_nv': int(best_nn[2]),
        'vortex_scan_seconds': float(t_nn_total),
        'hybrid_energy': float(e_hyb),
        'hybrid_gap_percent': float(100 * (e_hyb - ref_e) / ref_e),
        'hybrid_nv': int(nv_hyb),
        'hybrid_cg_iters': int(it_hyb),
        'hybrid_converged': bool(res_hyb < 1e-5),
        'hybrid_polish_seconds': float(dt_polish),
        'hybrid_total_seconds': float(t_nn_total + dt_polish),
    }
    with open(out_json, 'w') as f:
        json.dump(out, f, indent=1)
    print(f"\n[SUMMARY {tag}] CG_succ={cg_succ}/{len(cg_runs)} (conv {cg_conv}/{len(cg_runs)}, {out['cg_mean_iters']:.0f} iters) | "
          f"NN gap={out['vortex_gap_percent']:.3f}% ({t_nn_total:.1f}s) | "
          f"Hybrid gap={out['hybrid_gap_percent']:.4f}% ({it_hyb} CG iters, polish {dt_polish:.1f}s, total {t_nn_total + dt_polish:.1f}s) | "
          f"indep_ref={out['ref_is_independent']}", flush=True)


if __name__ == '__main__':
    main()

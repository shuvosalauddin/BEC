"""Classical reference states (no neural network) for the 2D rotating GPE.

    python make_refs.py --self-test                     (beta = 0, exact E = 1)
    python make_refs.py --omegas 0.8 0.9 --starts 60
    python make_refs.py --beta 200 --omegas 0.8 --starts 60 --inter 8 --n 172
    python make_refs.py --gamma-y 2 --omegas 0.85 --starts 60 --inter 8 --n 172
    python make_refs.py --beta 200 --lambda4 0.05 --omegas 1.05 --starts 60 --inter 8 --n 172

E = int [ |grad psi|^2/2 + V|psi|^2 + beta|psi|^4/2 - Omega psi* Lz psi ],  int |psi|^2 = 1
V = (x^2 + (gamma_y y)^2)/2 + quartic_coef * lambda4 * (x^2 + y^2)^2
CHECK that V matches the network's trap, especially quartic_coef (default 1: lambda4*r^4).

Output: refs_v2.json and refwork2/ (CSV of every start, .npy of the lowest converged state).
Reference keys include the box half-width and grid size.
These are lowest states FOUND, not proven global minima. Restarting resumes.
Do not reuse a work folder after changing tol, max-iter or the code.
"""
import argparse
import json
import os
import time

import numpy as np
from scipy.fft import fft2, ifft2
from scipy.ndimage import map_coordinates

HERE = os.path.dirname(os.path.abspath(__file__))
TOL = 1e-5          # stop when the stationary-GPE residual is below this
ACCEPT = 1.1e-5     # a start counts as converged below this
SAME = 2e-4         # same state: same vortex number and energy within 0.02 %


def ref_key(beta, gamma_y, omega, inter=6.0, n=128):
    return f"b{beta:g}_g{gamma_y:g}_o{omega:.2f}_L{inter:g}_n{n}"


def make_grid(n=128, inter=6.0, gamma_y=1.0):
    L = float(inter)
    h = 2.0 * L / n
    x = -L + h * np.arange(n)
    X, Y = np.meshgrid(x, x)
    k = 2.0 * np.pi * np.fft.fftfreq(n, d=h)
    KX, KY = np.meshgrid(k, k)
    K2 = KX ** 2 + KY ** 2
    V = 0.5 * (X ** 2 + (gamma_y * Y) ** 2)
    return L, h, x, X, Y, KX, KY, K2, V, h * h


def make_ops(beta, gamma_y, n=128, inter=6.0, max_iter=20000, lambda4=0.0, quartic_coef=1.0):
    L, h, x, X, Y, KX, KY, K2, V, dA = make_grid(n=n, inter=inter, gamma_y=gamma_y)
    V = V + quartic_coef * lambda4 * (X ** 2 + Y ** 2) ** 2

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

    def minimize(psi, omega):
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
            if res < TOL:
                break
            z = ifft2(fft2(r) / (0.5 * K2 + max(mu, 1.0)))
            z -= dot(psi, z) * psi
            beta_cg = 0.0 if d is None else max(0.0, dot(z, r - r_old) / dot(z_old, r_old))
            d = -z if d is None else -z + beta_cg * d
            d -= dot(psi, d) * psi
            if dot(d, r) >= 0:
                d = -z
            d_was_steepest = beta_cg == 0.0
            t = min(step * 2, 2.0)
            while True:
                trial = normalize(psi + t * d)
                E_trial = energy(trial, omega)
                # allow rounding-level noise, otherwise the search stalls above TOL
                if E_trial <= E + 1e-14 * abs(E) or t < 1e-8:
                    break
                t *= 0.5
            if E_trial > E + 1e-14 * abs(E):
                if d_was_steepest:
                    break
                r_old = z_old = d = None  # restart conjugate gradient once
                continue
            psi, E, step = trial, E_trial, t
            r_old, z_old = r, z
        return psi, float(E), res, it

    def with_vortices(points):
        psi = np.exp(-(X ** 2 + (gamma_y * Y) ** 2) / 8).astype(complex)
        for x0, y0 in points:
            w = (X - x0) + 1j * (Y - y0)
            psi *= w / np.sqrt(np.abs(w) ** 2 + 0.5 ** 2)
        return psi

    def ring(m, radius, phase=0.1):
        t = phase + 2 * np.pi * np.arange(m) / m
        return list(zip(radius * np.cos(t), radius * np.sin(t)))

    def lattice(spacing, ox, oy, angle, radius):
        pts = []
        for i in range(-8, 9):
            for j in range(-8, 9):
                px = spacing * (i + 0.5 * j) + ox
                py = spacing * (np.sqrt(3) / 2 * j) + oy
                if np.hypot(px, py) < radius:
                    c, s = np.cos(angle), np.sin(angle)
                    pts.append((c * px - s * py, s * px + c * py))
        return pts

    def cloud_r2(omega):
        """Thomas-Fermi cloud radius squared (used only to shape the starting guesses)."""
        if lambda4 == 0:
            om = min(abs(omega), 0.99)
            return 2 * np.sqrt(beta / (np.pi * max(1 - om ** 2, 1e-3)))
        r = np.linspace(0, 20, 4001)
        veff = 0.5 * (1 - omega ** 2) * r ** 2 + quartic_coef * lambda4 * r ** 4
        lo, hi = veff.min(), veff.min() + 1e4
        for _ in range(80):
            mu = 0.5 * (lo + hi)
            norm = np.sum(np.maximum(mu - veff, 0) / max(beta, 1e-9) * 2 * np.pi * r) * (r[1] - r[0])
            lo, hi = (mu, hi) if norm < 1 else (lo, mu)
        return float(r[veff < mu].max() ** 2)

    def tf_vortices(omega):
        om = abs(omega) if lambda4 > 0 else min(abs(omega), 0.99)
        return om * cloud_r2(omega) / max(gamma_y, 1.0)  # Feynman estimate

    def start(i, omega):
        rng = np.random.default_rng(1000 + i)
        n_est = max(1.0, 0.5 * tf_vortices(omega))
        kind = i % 3
        if kind == 0:
            d = np.sqrt(np.pi * cloud_r2(omega) / (n_est * 0.866 * 2)) * rng.uniform(0.85, 1.2)
            d = float(np.clip(d, 1.0, 3.0))
            ox, oy = rng.choice([0, 0.5]) * d, rng.choice([0, 0.29]) * d
            pts = lattice(d, ox, oy, rng.uniform(0, 1), rng.uniform(2.0, 4.6))
        elif kind == 1:
            inner = int(rng.integers(0, min(6, max(2, int(n_est) + 2))))
            pts = ring(inner, 1.4, rng.uniform(0, 6)) if inner > 1 else [(0, 0)] * inner
            outer_hi = max(4, min(12, int(2 * n_est) + 4))
            pts = list(pts) + ring(int(rng.integers(1, outer_hi)), rng.uniform(1.4, 3.4), rng.uniform(0, 6))
        else:
            n_lo = 0 if gamma_y > 1.3 else 2
            n_hi = max(n_lo + 2, int(2 * n_est) + 3)
            pts = rng.uniform(-3, 3, size=(int(rng.integers(n_lo, n_hi)), 2))
            if gamma_y > 1.0 and len(pts) > 0:
                pts[:, 1] /= gamma_y
        psi = with_vortices(pts)
        if omega < 0:
            psi = psi.conj()
        return psi * (1 + 0.05 * rng.standard_normal(X.shape))

    def cores(psi):
        """Vortex cores inside the cloud: list of (x, y, winding)."""
        rho = np.abs(psi) ** 2
        ph = np.angle(psi)

        def st(u, v):
            return np.angle(np.exp(1j * (v - u)))

        p00, p01, p11, p10 = ph[:-1, :-1], ph[:-1, 1:], ph[1:, 1:], ph[1:, :-1]
        w = np.rint((st(p00, p01) + st(p01, p11) + st(p11, p10) + st(p10, p00)) / (2 * np.pi))
        t = np.linspace(0, 2 * np.pi, 32, endpoint=False)
        out = []
        for iy, ix in zip(*np.nonzero(w)):
            cx, cy = x[ix] + h / 2, x[iy] + h / 2
            jx = np.clip(np.rint((cx + 0.6 * np.cos(t) + L) / h).astype(int), 0, n - 1)
            jy = np.clip(np.rint((cy + 0.6 * np.sin(t) + L) / h).astype(int), 0, n - 1)
            if rho[jy, jx].mean() > 0.1 * rho.max():
                out.append((round(float(cx), 3), round(float(cy), 3), int(w[iy, ix])))
        return out

    return minimize, start, cores, energy


def mixed_start(omega, gamma_y, n, inter):
    """Bao's initial data: (1-Omega) phi_ho + Omega phi_ho_vortex."""
    X, Y = make_grid(n=n, inter=inter, gamma_y=gamma_y)[3:5]
    g = np.exp(-(X ** 2 + gamma_y * Y ** 2) / 2)
    w = min(abs(omega), 1.0)
    return ((1 - w) + w * (X + 1j * np.sign(omega or 1) * gamma_y * Y)) * g


def solve_reference(omega, beta, gamma_y=1.0, n=128, inter=6.0, starts=8, max_iter=20000,
                    lambda4=0.0, quartic_coef=1.0):
    """Lowest converged state: (psi, E, cores). Raises if nothing converged."""
    minimize, start, cores, _ = make_ops(beta, gamma_y, n, inter, max_iter, lambda4, quartic_coef)
    best_e, best_psi = np.inf, None
    for i in range(-1, starts):
        guess = mixed_start(omega, gamma_y, n, inter) if i < 0 else start(i, omega)
        psi, e, res, _ = minimize(guess, omega)
        if res < ACCEPT and e < best_e:
            best_e, best_psi = e, psi
    if best_psi is None:
        raise RuntimeError("no start converged")
    return best_psi, best_e, cores(best_psi)


def atomic_save(path, array):
    with open(path + '.tmp', 'wb') as f:
        np.save(f, array)
    os.replace(path + '.tmp', path)


def refine(psi, a, omega):
    """Re-minimise on a 1.5x larger box with a 1.25x finer grid."""
    L2 = 1.5 * a.inter
    n2 = int(np.ceil(a.n * 1.875 / 2) * 2)
    X2, Y2 = make_grid(n=n2, inter=L2)[3:5]
    h = 2 * a.inter / a.n
    coords = [(Y2 + a.inter) / h, (X2 + a.inter) / h]
    guess = (map_coordinates(psi.real, coords, order=3)
             + 1j * map_coordinates(psi.imag, coords, order=3))
    minimize, _, cores, _ = make_ops(a.beta, a.gamma_y, n2, L2, a.max_iter, a.lambda4, a.quartic_coef)
    psi2, e2, res2, _ = minimize(guess, omega)
    return {'box_L': L2, 'grid_n': n2, 'energy': e2, 'N': len(cores(psi2)),
            'residual': res2, 'converged': bool(res2 < ACCEPT)}


def main():
    t0 = time.time()
    p = argparse.ArgumentParser()
    p.add_argument('--omegas', type=float, nargs='+')
    p.add_argument('--beta', type=float, default=100)
    p.add_argument('--gamma-y', type=float, default=1.0)
    p.add_argument('--lambda4', type=float, default=0.0)
    p.add_argument('--quartic-coef', type=float, default=1.0,
                   help='c in V_quartic = c*lambda4*r^4; 1 (default) means lambda4*r^4')
    p.add_argument('--n', type=int, default=128)
    p.add_argument('--inter', type=float, default=6)
    p.add_argument('--starts', type=int, default=60)
    p.add_argument('--max-iter', type=int, default=20000)
    p.add_argument('--time-limit', type=float, default=1e9)
    p.add_argument('--no-refine', action='store_true')
    p.add_argument('--self-test', action='store_true')
    p.add_argument('--out', default=os.path.join(HERE, 'refs_v2.json'))
    a = p.parse_args()

    if a.self_test:
        minimize = make_ops(0.0, 1.0)[0]
        _, e, res, _ = minimize(mixed_start(0.5, 1.0, 128, 6.0), 0.5)
        ok = abs(e - 1) < 1e-6 and res < ACCEPT
        print(f"beta=0: E={e:.10f} res={res:.1e} {'PASS' if ok else 'FAIL'}")
        raise SystemExit(0 if ok else 1)
    if not a.omegas:
        p.error('--omegas is required')
    if a.lambda4 == 0 and max(abs(o) for o in a.omegas) >= min(1.0, a.gamma_y):
        p.error('no ground state: need |Omega| < min(1, gamma_y) without a quartic term')

    work = os.path.join(HERE, 'refwork2')
    os.makedirs(work, exist_ok=True)
    minimize, start, cores, energy = make_ops(a.beta, a.gamma_y, a.n, a.inter, a.max_iter,
                                              a.lambda4, a.quartic_coef)
    for omega in a.omegas:
        key = ref_key(a.beta, a.gamma_y, omega, a.inter, a.n)
        if a.lambda4:
            key += f"_q{a.lambda4:g}_c{a.quartic_coef:g}"
        csv_path = os.path.join(work, key + '.csv')
        npy_path = os.path.join(work, key + '.npy')

        def read_rows():
            if not os.path.exists(csv_path):
                return {}
            parts = [l.strip().split(',') for l in open(csv_path) if l.endswith('\n')]
            return {int(r[0]): r for r in parts if len(r) == 7}

        done = read_rows()
        # the energy always comes from the saved array, so the two cannot disagree
        best_e = energy(np.load(npy_path), omega) if os.path.exists(npy_path) else np.inf
        for i in range(-1, a.starts):  # -1 is the mixed start
            if i in done:
                continue
            if time.time() - t0 > a.time_limit:
                break
            t1 = time.time()
            guess = mixed_start(omega, a.gamma_y, a.n, a.inter) if i < 0 else start(i, omega)
            psi, E, res, it = minimize(guess, omega)
            ok = res < ACCEPT
            if ok and E < best_e:
                best_e = E
                atomic_save(npy_path, psi)  # before the CSV row
            with open(csv_path, 'a') as f:
                f.write(f'{i},{E},{len(cores(psi))},{res},{it},{time.time() - t1},{int(ok)}\n')
            print(f"{key} start {i}: E={E:.6f} res={res:.1e} {'' if ok else 'NOT CONVERGED'}", flush=True)

        done = read_rows()
        if not os.path.exists(npy_path):
            print(f"{key}: nothing converged, no reference written")
            continue
        psi = np.load(npy_path)
        best = float(energy(psi, omega))
        c = cores(psi)

        def same(r):
            return int(r[2]) == len(c) and abs(float(r[1]) / best - 1) <= SAME

        rand = [r for i, r in done.items() if i >= 0]
        others = [float(r[1]) for r in done.values() if r[6] == '1' and not same(r)]
        rho = np.abs(psi) ** 2
        edge = float(max(rho[0].max(), rho[-1].max(), rho[:, 0].max(), rho[:, -1].max()) / rho.max())
        entry = {
            'energy': best, 'N': len(c), 'centers': c, 'psi_file': os.path.relpath(npy_path, HERE),
            'beta': a.beta, 'omega': omega, 'gamma_y': a.gamma_y, 'lambda4': a.lambda4,
            'quartic_coef': a.quartic_coef, 'box_L': a.inter, 'grid_n': a.n,
            'method': 'Fourier pseudospectral, preconditioned nonlinear CG, multi-start',
            'residual_tolerance': TOL, 'accepted_residual': ACCEPT, 'same_state_rel_energy': SAME,
            'starts': len(rand),
            'unconverged_starts': sum(r[6] == '0' for r in rand),
            # unconverged starts count as failures
            'start_success_rate': float(np.mean([r[6] == '1' and same(r) for r in rand])) if rand else None,
            'mixed_start_found_it': bool(-1 in done and done[-1][6] == '1' and same(done[-1])),
            'seconds_per_start': float(np.mean([float(r[5]) for r in rand])) if rand else None,
            'edge_density_frac': edge,
            'energy_next_state_percent': 100 * (min(others) / best - 1) if others else None,
        }
        if not a.no_refine:
            entry['refined'] = refine(psi, a, omega)
            entry['refined']['energy_change_percent'] = 100 * (entry['refined']['energy'] / best - 1)
        refs = json.load(open(a.out)) if os.path.exists(a.out) else {}
        refs[key] = entry
        with open(a.out + '.tmp', 'w') as f:
            json.dump(refs, f, indent=1)
        os.replace(a.out + '.tmp', a.out)
        print(f"{key}: E={best:.6f} N={len(c)} success={entry['start_success_rate']} "
              f"unconverged={entry['unconverged_starts']} next={entry['energy_next_state_percent']}")
        if 'refined' in entry:
            print(f"  refined: {entry['refined']}")
        if edge > 1e-4:
            print("  WARNING: density at the box edge is high; increase --inter and --n")


if __name__ == '__main__':
    main()

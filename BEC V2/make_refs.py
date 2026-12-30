"""Classical reference states (no neural network) for any beta, trap anisotropy and Omega.

    python make_refs.py --omegas 0.8 0.9 --starts 40          (beta 100, isotropic)
    python make_refs.py --beta 200 --omegas 0.8 --starts 40
    python make_refs.py --gamma-y 1.2 --omegas 0.8 --starts 40

Each start is saved as it finishes, so you can stop and restart. Results go to refs.json
(energy, vortex number and vortex positions of the lowest state) and refwork/*.csv
(every start, with its time: this is the classical solver's success rate and cost).
Add --time-limit SECONDS to stop politely after that long.
"""
import argparse
import json
import os
import time

import numpy as np
from scipy.fft import fft2, ifft2
from scipy.ndimage import binary_fill_holes, label  # noqa: F401  (kept for parity with reference.py)

HERE = os.path.dirname(os.path.abspath(__file__))


def ref_key(beta, gamma_y, omega):
    return f"b{beta:g}_g{gamma_y:g}_o{omega:.2f}"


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


def make_ops(beta, gamma_y, n=128, inter=6.0, max_iter=6000):
    L, h, x, X, Y, KX, KY, K2, V, dA = make_grid(n=n, inter=inter, gamma_y=gamma_y)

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

    def tf_vortices(omega):
        om_eff = min(abs(omega), 0.99)
        r2 = 2.0 * np.sqrt(beta / (np.pi * max(1.0 - om_eff ** 2, 1e-3))) / max(gamma_y, 1.0)
        return om_eff * r2  # anisotropic Feynman estimate

    def start(i, omega):
        rng = np.random.default_rng(1000 + i)
        n_est = max(1.0, 0.5 * tf_vortices(omega))
        kind = i % 3
        if kind == 0:
            om_eff = min(abs(omega), 0.99)
            d = np.sqrt(np.pi * (2 * np.sqrt(beta / (np.pi * max(1 - om_eff ** 2, 1e-3)))) /
                        (n_est * 0.866 * 2)) * rng.uniform(0.85, 1.2)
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


def solve_reference(omega, beta, gamma_y=1.0, n=128, inter=6.0, starts=8, max_iter=6000):
    """Programmatic entry point for building a reference state without CLI parsing."""
    minimize, start, cores, _ = make_ops(beta, gamma_y, n=n, inter=inter, max_iter=max_iter)
    best_e, best_psi = 1e9, None
    for i in range(starts):
        psi_i, e_i, _, _ = minimize(start(i, omega), omega)
        if e_i < best_e:
            best_e, best_psi = e_i, psi_i
    return best_psi, best_e, cores(best_psi)


def main():
    t0 = time.time()
    p = argparse.ArgumentParser()
    p.add_argument('--omegas', type=float, nargs='+', required=True)
    p.add_argument('--beta', type=float, default=100)
    p.add_argument('--gamma-y', type=float, default=1.0)
    p.add_argument('--n', type=int, default=128)
    p.add_argument('--inter', type=float, default=6)
    p.add_argument('--starts', type=int, default=40)
    p.add_argument('--max-iter', type=int, default=6000)
    p.add_argument('--time-limit', type=float, default=1e9)
    p.add_argument('--out', default=os.path.join(HERE, 'refs.json'))
    a = p.parse_args()

    os.makedirs(os.path.join(HERE, 'refwork'), exist_ok=True)
    minimize, start, cores, _ = make_ops(a.beta, a.gamma_y, n=a.n, inter=a.inter, max_iter=a.max_iter)

    def key(omega):
        return ref_key(a.beta, a.gamma_y, omega)

    def work_stem(omega):
        stem = key(omega)
        if a.inter != 6.0 or a.n != 128:
            stem += f"_L{a.inter:g}_n{a.n}"
        return stem

    def load_refs():
        return json.load(open(a.out)) if os.path.exists(a.out) else {}

    for omega in a.omegas:
        csv_path = os.path.join(HERE, 'refwork', work_stem(omega) + '.csv')
        npy_path = os.path.join(HERE, 'refwork', work_stem(omega) + '.npy')
        done = sum(1 for _ in open(csv_path)) if os.path.exists(csv_path) else 0
        best_e = min([float(l.split(',')[1]) for l in open(csv_path)], default=1e9) if done else 1e9
        for i in range(done, a.starts):
            if time.time() - t0 > a.time_limit:
                break
            t1 = time.time()
            psi, E, res, it = minimize(start(i, omega), omega)
            with open(csv_path, 'a') as f:
                f.write(f'{i},{E},{len(cores(psi))},{res},{it},{time.time() - t1}\n')
            if E < best_e:
                best_e = E
                np.save(npy_path, psi)
        rows = [l.strip().split(',') for l in open(csv_path)] if os.path.exists(csv_path) else []
        if not rows:
            continue
        es = np.array([float(r[1]) for r in rows])
        ts = np.array([float(r[5]) for r in rows])
        best = es.min()
        psi = np.load(npy_path)
        rho = np.abs(psi) ** 2
        edge_rho = float(max(rho[0, :].max(), rho[-1, :].max(), rho[:, 0].max(), rho[:, -1].max()) / rho.max())
        c = cores(psi)
        refs = load_refs()
        refs[key(omega)] = {
            'energy': float(best), 'N': int(len(c)), 'centers': c, 'starts': int(len(rows)),
            'start_success_rate': float(np.mean(es <= best * 1.001)),
            'seconds_per_start': float(ts.mean()),
            'box_L': float(a.inter),
            'grid_n': int(a.n),
            'edge_density_frac': edge_rho,
            'energy_next_state_percent': float(100 * (np.min(es[es > best * 1.0002]) / best - 1))
            if np.any(es > best * 1.0002) else None,
        }
        json.dump(refs, open(a.out, 'w'), indent=1)
        print(f"{key(omega)}: E={best:.5f} N={len(c)} starts={len(rows)} "
              f"edge={100 * edge_rho:.3f}% L={a.inter:g} "
              f"classical success/start={refs[key(omega)]['start_success_rate']:.2f} "
              f"{ts.mean():.1f} s/start", flush=True)


if __name__ == '__main__':
    main()

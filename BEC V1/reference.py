"""Classical reference for the 2D rotating GPE (no neural network).

Minimizes  E = int [ |grad psi|^2/2 + V|psi|^2 + beta|psi|^4/2 - Omega psi* Lz psi ]
with ||psi|| = 1, using Fourier derivatives and preconditioned conjugate gradient,
from many different starting states.
"""
import argparse
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.fft import fft2, ifft2
from scipy.ndimage import binary_fill_holes, label

p = argparse.ArgumentParser()
p.add_argument('--omegas', type=float, nargs='+', default=[0.5, 0.66, 0.70])
p.add_argument('--beta', type=float, default=100)
p.add_argument('--inter', type=float, default=6)
p.add_argument('--n', type=int, default=128)
p.add_argument('--random', type=int, default=6, help='random starts per omega')
p.add_argument('--max-iter', type=int, default=6000)
a = p.parse_args()

h = 2 * a.inter / a.n
x = -a.inter + h * np.arange(a.n)
X, Y = np.meshgrid(x, x)
k = 2 * np.pi * np.fft.fftfreq(a.n, d=h)
KX, KY = np.meshgrid(k, k)
K2 = KX ** 2 + KY ** 2
V = 0.5 * (X ** 2 + Y ** 2)
dA = h * h


def dot(f, g):
    return np.real(np.vdot(f, g)) * dA


def normalize(f):
    return f / np.sqrt(dot(f, f))


def H_linear(psi, omega):
    """Kinetic + trap + rotation operator applied to psi."""
    ft = fft2(psi)
    lap = ifft2(-K2 * ft)
    px = ifft2(1j * KX * ft)
    py = ifft2(1j * KY * ft)
    lz = -1j * (X * py - Y * px)
    return -0.5 * lap + V * psi - omega * lz


def energy(psi, omega):
    rho = np.abs(psi) ** 2
    return dot(psi, H_linear(psi, omega)) + 0.5 * a.beta * np.sum(rho ** 2) * dA


def minimize(psi, omega):
    psi = normalize(psi)
    E = energy(psi, omega)
    r_old = z_old = d = None
    step = 0.5
    for it in range(a.max_iter):
        Hpsi = H_linear(psi, omega) + a.beta * np.abs(psi) ** 2 * psi
        mu = dot(psi, Hpsi)
        r = Hpsi - mu * psi
        res = np.sqrt(dot(r, r))
        if res < 1e-5:
            break
        z = ifft2(fft2(r) / (0.5 * K2 + max(mu, 1.0)))
        z -= dot(psi, z) * psi
        beta_cg = 0.0 if d is None else max(0.0, dot(z, r - r_old) / dot(z_old, r_old))
        d = -z if d is None else -z + beta_cg * d
        d -= dot(psi, d) * psi
        if dot(d, r) >= 0:
            d = -z
        # backtracking line search on the unit sphere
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
    return psi, E, res, it


def with_vortices(points):
    psi = np.exp(-(X ** 2 + Y ** 2) / 8).astype(complex)
    for x0, y0 in points:
        w = (X - x0) + 1j * (Y - y0)
        psi *= w / np.sqrt(np.abs(w) ** 2 + 0.5 ** 2)
    return psi


def ring(m, radius, phase=0.1):
    t = phase + 2 * np.pi * np.arange(m) / m
    return list(zip(radius * np.cos(t), radius * np.sin(t)))


def count_vortices(psi):
    rho = np.abs(psi) ** 2
    low = rho < 0.05 * rho.max()
    lab, n = label(binary_fill_holes(~low) & low)
    count = 0
    for i in range(1, n + 1):
        iy, ix = np.where(lab == i)
        cx, cy = x[ix].mean(), x[iy].mean()
        t = np.linspace(0, 2 * np.pi, 65)
        jx = np.rint((cx + 0.35 * np.cos(t) + a.inter) / h).astype(int)
        jy = np.rint((cy + 0.35 * np.sin(t) + a.inter) / h).astype(int)
        ph = np.unwrap(np.angle(psi[jy, jx]))
        count += abs(int(round((ph[-1] - ph[0]) / (2 * np.pi))))
    return count


starts = {'0 vortex': with_vortices([])}
for m in range(1, 7):
    starts[f'ring {m}'] = with_vortices([(0.02, 0.01)] if m == 1 else ring(m, 1.4))
for m in (3, 4, 5):
    starts[f'centre+{m}'] = with_vortices([(0, 0)] + ring(m, 1.9))
rng = np.random.default_rng(1)
for i in range(a.random):
    pts = rng.uniform(-2.5, 2.5, size=(rng.integers(2, 8), 2))
    starts[f'random {i}'] = with_vortices(pts) * (1 + 0.1 * rng.standard_normal(X.shape))

rows, best = [], {}
for omega in a.omegas:
    print(f'\nOmega = {omega}', flush=True)
    for name, psi0 in starts.items():
        psi, E, res, it = minimize(psi0.copy(), omega)
        nv = count_vortices(psi)
        rows.append([omega, name, E, nv, res, it])
        print(f'  {name:10s} E={E:.5f}  N={nv}  residual={res:.1e}  iterations={it}', flush=True)
        if omega not in best or E < best[omega][0]:
            best[omega] = (E, nv, psi)
    print(f'  BEST: E={best[omega][0]:.5f} with N={best[omega][1]}', flush=True)

with open('reference_all.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['omega', 'start', 'energy', 'n_vortices', 'residual', 'iterations'])
    w.writerows(rows)

fig, axes = plt.subplots(1, len(a.omegas), figsize=(4.5 * len(a.omegas), 4.5), squeeze=False)
for ax, omega in zip(axes[0], a.omegas):
    E, nv, psi = best[omega]
    ax.pcolormesh(x, x, np.abs(psi) ** 2, shading='auto')
    ax.set_aspect('equal')
    ax.set_title(rf'$\Omega={omega}$: E={E:.4f}, N={nv}')
fig.tight_layout()
fig.savefig('reference_best.png', dpi=150)

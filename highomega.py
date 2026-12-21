"""Stress test of the best recipe (VRA, warm start from Omega = 0.5, lr 0.005).

Energies are recomputed from each saved model with Fourier derivatives on a
128 x 128 grid, the same way as the classical reference. Run warmstart.py first.
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import csv
import json
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.fft import fft2, ifft2

HERE = os.path.dirname(os.path.abspath(__file__))

# Classical reference: energy, number of vortices
REF = {0.68: (3.58086, 3), 0.80: (3.19037, 7), 0.90: (2.64849, 12)}
BETA, L, N = 100.0, 6.0, 128


class Net(torch.nn.Module):
    """Only needed so that models saved by main_stage0.py can be loaded."""

    def forward(self, X):
        x = torch.sin(self.linearIn(X))
        for layer in self.linear:
            x = torch.sin(layer(x))
        return torch.tanh(self.linearOut(x))


h = 2 * L / N
grid = -L + h * np.arange(N)
X, Y = np.meshgrid(grid, grid)
k = 2 * np.pi * np.fft.fftfreq(N, d=h)
KX, KY = np.meshgrid(k, k)


def spectral_energy(psi, omega):
    psi = psi / np.sqrt(np.sum(np.abs(psi) ** 2) * h * h)
    ft = fft2(psi)
    lap = ifft2(-(KX ** 2 + KY ** 2) * ft)
    lz = -1j * (X * ifft2(1j * KY * ft) - Y * ifft2(1j * KX * ft))
    rho = np.abs(psi) ** 2
    dens = np.conj(psi) * (-0.5 * lap - omega * lz) + 0.5 * (X ** 2 + Y ** 2) * rho
    return float(np.real(np.sum(dens + 0.5 * BETA * rho ** 2)) * h * h)


def rescore(model_path, omega):
    # torch.load runs pickled code: only load files you made yourself
    model = torch.load(model_path, map_location='cpu', weights_only=False)
    z = model.params.get('z_in', model.params['omega'])
    pts = np.stack([X.ravel(), Y.ravel(), np.full(X.size, z)], axis=1)
    with torch.no_grad():
        out = model(torch.from_numpy(pts).float()).numpy().astype(float)
    return spectral_energy((out[:, 0] + 1j * out[:, 1]).reshape(N, N), omega)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seeds', type=int, nargs='+', default=list(range(111, 131)))
    p.add_argument('--omegas', type=float, nargs='+', default=[0.68, 0.80, 0.90], choices=list(REF))
    p.add_argument('--nx', type=int, default=64)
    p.add_argument('--steps', type=int, default=5001)
    p.add_argument('--out-dir', default=os.path.join(HERE, 'outputs', 'stage0'))
    a = p.parse_args()
    out = os.path.expanduser(a.out_dir)
    os.makedirs(os.path.join(out, 'plots'), exist_ok=True)
    base = f"nx{a.nx}_st{a.steps}"

    rows = []
    for omega in a.omegas:
        e_ref, _ = REF[omega]
        for seed in a.seeds:
            start = os.path.join(out, f"model_om0.500_vra1_seed{seed}_{base}_pre.pkl")
            t = f"om{omega:.3f}_vra1_seed{seed}_{base}_lr0.005_high"
            result = os.path.join(out, f'result_{t}.json')
            model = os.path.join(out, f'model_{t}.pkl')
            if not (os.path.exists(result) and os.path.exists(model)):
                if not os.path.exists(start):
                    print('Missing starting model (run warmstart.py):', start)
                    continue
                cmd = [sys.executable, os.path.join(HERE, 'main_stage0.py'),
                       '--omega', str(omega), '--seed', str(seed), '--lr', '0.005',
                       '--nx', str(a.nx), '--steps', str(a.steps), '--tag', 'high',
                       '--init-from', start, '--out-dir', out, '--no-plot', '--vra',
                       '--log-path', os.path.join(out, 'results_high.csv')]
                if subprocess.run(cmd).returncode != 0:
                    print('FAILED:', t)
                    continue
            with open(result) as f:
                r = json.load(f)
            e = rescore(model, omega)
            rows.append([omega, seed, e, 100 * (e - e_ref) / e_ref, r['n_vortices']])

    if not rows:
        sys.exit('No finished runs.')
    with open(os.path.join(out, 'highomega.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['omega', 'seed', 'energy', 'gap_percent', 'n_vortices'])
        w.writerows(rows)

    print()
    fig, ax = plt.subplots(figsize=(7, 5))
    done = [o for o in a.omegas if any(r[0] == o for r in rows)]
    for i, omega in enumerate(done):
        g = [r for r in rows if r[0] == omega]
        gaps = [r[3] for r in g]
        print(f"Omega={omega:.2f}  within 0.1%: {sum(x <= 0.1 for x in gaps)}/{len(g)}  "
              f"within 0.5%: {sum(x <= 0.5 for x in gaps)}/{len(g)}  median gap {np.median(gaps):.3f}%  "
              f"vortices {[r[4] for r in g]} (reference {REF[omega][1]})")
        ax.scatter([i] * len(g), np.maximum(gaps, 1e-4), alpha=0.6)
    ax.axhline(0.1, color='gray', ls='--', label='0.1% success line')
    ax.set_yscale('log')
    ax.set_xticks(range(len(done)), [rf'$\Omega={o:.2f}$' for o in done])
    ax.set_ylabel('Energy above reference (%)')
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'plots', 'highomega_gap.png'), dpi=150)


if __name__ == "__main__":
    main()

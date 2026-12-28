"""Run VRA vs no-VRA with main_stage0.py and draw comparison graphs."""
import argparse
import csv
import json
import os
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

p = argparse.ArgumentParser()
p.add_argument('--omegas', type=float, nargs='+', default=[0.5, 0.66, 0.70])
p.add_argument('--seeds', type=int, nargs='+', default=[111, 112, 113])
p.add_argument('--nx', type=int, default=64)
p.add_argument('--steps', type=int, default=5001)
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
p.add_argument('--out-dir', default=os.path.join(PROJECT_DIR, 'outputs', 'stage0'))
p.add_argument('--plot-only', action='store_true', help='Only draw graphs from finished runs')
a = p.parse_args()

OUT = os.path.expanduser(a.out_dir)
PLOT_DIR = os.path.join(OUT, 'plots')
os.makedirs(PLOT_DIR, exist_ok=True)
SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'main_stage0.py')
METHODS = {True: ('VRA', 'tab:blue', -0.004), False: ('No VRA', 'tab:red', 0.004)}


def tag(omega, vra, seed):
    return f"om{omega:.3f}_vra{int(vra)}_seed{seed}_nx{a.nx}_st{a.steps}"


runs = {}
for omega in a.omegas:
    for vra in METHODS:
        for seed in a.seeds:
            path = os.path.join(OUT, f'result_{tag(omega, vra, seed)}.json')
            if not os.path.exists(path) and not a.plot_only:
                cmd = [sys.executable, SCRIPT, '--omega', str(omega), '--seed', str(seed),
                       '--nx', str(a.nx), '--steps', str(a.steps), '--out-dir', OUT,
                       '--log-path', os.path.join(OUT, 'results.csv'), '--no-plot',
                       '--vra' if vra else '--no-vra']
                if subprocess.run(cmd).returncode != 0:
                    print('FAILED:', tag(omega, vra, seed))
            if os.path.exists(path):
                with open(path) as f:
                    runs[(omega, vra, seed)] = json.load(f)

if not runs:
    sys.exit('No finished runs found.')


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, name), dpi=150)
    plt.close(fig)


# 1 and 2: energy and vortex count against omega (every seed shown)
for key, label, name in [('energy', 'Final energy', 'compare_energy.png'),
                         ('n_vortices', 'Number of vortices', 'compare_vortices.png')]:
    fig, ax = plt.subplots(figsize=(7, 5))
    for vra, (mname, color, shift) in METHODS.items():
        xs, means = [], []
        for omega in a.omegas:
            vals = [r[key] for (o, v, s), r in runs.items() if o == omega and v == vra]
            if vals:
                ax.scatter([omega + shift] * len(vals), vals, color=color, alpha=0.5)
                xs.append(omega + shift)
                means.append(np.mean(vals))
        ax.plot(xs, means, 'o-', color=color, label=f'{mname} (line = mean)')
    ax.set_xlabel(r'$\Omega$')
    ax.set_ylabel(label)
    ax.legend()
    save(fig, name)

# 3: energy during training, always evaluated at the true omega
for omega in a.omegas:
    fig, ax = plt.subplots(figsize=(7, 5))
    used = set()
    for (o, vra, seed), r in runs.items():
        if o != omega:
            continue
        step, e = zip(*r['history'])
        mname, color, _ = METHODS[vra]
        ax.plot(step, e, color=color, alpha=0.7, label=None if vra in used else mname)
        used.add(vra)
    if used:
        if a.steps > 3002:
            ax.axvline(3002, color='gray', ls='--', label='VRA switches off')
        ax.set_xlabel('Training step')
        ax.set_ylabel(r'Energy at true $\Omega$')
        ax.set_title(rf'$\Omega={omega}$')
        ax.legend()
        save(fig, f'compare_training_om{omega:.3f}.png')
    else:
        plt.close(fig)

# 4: densities side by side (rows: method, columns: seed)
for omega in a.omegas:
    fig, axes = plt.subplots(2, len(a.seeds), figsize=(4 * len(a.seeds), 8), squeeze=False)
    for row, (vra, (mname, _, _)) in enumerate(METHODS.items()):
        for col, seed in enumerate(a.seeds):
            ax = axes[row][col]
            ax.set_aspect('equal')
            r = runs.get((omega, vra, seed))
            if r is None:
                ax.set_title(f'{mname}, seed {seed}: missing')
                continue
            d = np.load(os.path.join(OUT, f'density_{tag(omega, vra, seed)}.npz'))
            ax.pcolormesh(d['x'], d['y'], d['density'], cmap='viridis', shading='auto')
            for cx, cy, _ in r['centers']:
                ax.plot(cx, cy, 'rx')
            ax.set_title(f"{mname}, seed {seed}\nE={r['energy']:.4f}, N={r['n_vortices']}")
    fig.suptitle(rf'$\Omega={omega}$')
    save(fig, f'compare_density_om{omega:.3f}.png')

with open(os.path.join(OUT, 'summary.csv'), 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['omega', 'method', 'runs', 'best_energy', 'mean_energy', 'vortex_counts'])
    for omega in a.omegas:
        for vra, (mname, _, _) in METHODS.items():
            rs = [r for (o, v, s), r in runs.items() if o == omega and v == vra]
            if rs:
                es = [r['energy'] for r in rs]
                w.writerow([omega, mname, len(rs), min(es), np.mean(es),
                            ' '.join(str(r['n_vortices']) for r in rs)])

print('Graphs and summary.csv saved in', OUT)

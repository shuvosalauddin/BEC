"""VRA with the warm starts of Kong et al., scored against the classical reference.

For each seed:
  1. Omega = 0, random start, no VRA
  2. Omega = 0.5 from (1), with VRA
  3. Omega = 0.66 from (1), with VRA, lr 0.005
  4. Omega = 0.70 from (2), with VRA, lr 0.005
"""
import argparse
import csv
import json
import os
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
p = argparse.ArgumentParser()
p.add_argument('--seeds', type=int, nargs='+', default=list(range(111, 131)))
p.add_argument('--nx', type=int, default=64)
p.add_argument('--steps', type=int, default=5001)
p.add_argument('--out-dir', default=os.path.join(HERE, 'outputs', 'stage0'))
a = p.parse_args()
OUT = os.path.expanduser(a.out_dir)
os.makedirs(os.path.join(OUT, 'plots'), exist_ok=True)

REF = {0.66: (3.62760, 3), 0.70: (3.52852, 4)}   # energy, vortices (reference.py)


def tag(omega, vra, seed, lr, name):
    t = f"om{omega:.3f}_vra{int(vra)}_seed{seed}_nx{a.nx}_st{a.steps}"
    if lr != 0.004:
        t += f"_lr{lr:g}"
    return t + (f"_{name}" if name else "")


def run(omega, vra, seed, lr, name, start=None):
    """Train one model unless its result exists. Returns (model path, result) or None."""
    t = tag(omega, vra, seed, lr, name)
    result = os.path.join(OUT, f'result_{t}.json')
    model = os.path.join(OUT, f'model_{t}.pkl')
    if not (os.path.exists(result) and os.path.exists(model)):
        cmd = [sys.executable, os.path.join(HERE, 'main_stage0.py'),
               '--omega', str(omega), '--seed', str(seed), '--lr', str(lr),
               '--nx', str(a.nx), '--steps', str(a.steps), '--tag', name,
               '--out-dir', OUT, '--no-plot', '--vra' if vra else '--no-vra',
               '--log-path', os.path.join(OUT, 'results_warm.csv')]
        if start:
            cmd += ['--init-from', start]
        if subprocess.run(cmd).returncode != 0:
            print('FAILED:', t)
            return None
    with open(result) as f:
        return model, json.load(f)


warm = {0.66: {}, 0.70: {}}
for seed in a.seeds:
    pre0 = run(0.0, False, seed, 0.004, 'pre')
    if pre0 is None:
        continue
    r = run(0.66, True, seed, 0.005, 'warm', pre0[0])
    if r:
        warm[0.66][seed] = r[1]
    pre05 = run(0.5, True, seed, 0.004, 'pre', pre0[0])
    if pre05:
        r = run(0.70, True, seed, 0.005, 'warm', pre05[0])
        if r:
            warm[0.70][seed] = r[1]


def random_start(omega):
    """Earlier VRA runs from random weights (made by compare.py)."""
    found = {}
    for seed in a.seeds:
        path = os.path.join(OUT, f"result_{tag(omega, True, seed, 0.004, '')}.json")
        if os.path.exists(path):
            with open(path) as f:
                found[seed] = json.load(f)
    return found


rows = []
for omega, (e_ref, n_ref) in REF.items():
    for method, runs in (('random start', random_start(omega)), ('warm start', warm[omega])):
        if not runs:
            continue
        ok = sum(r['n_vortices'] == n_ref and r['energy'] <= e_ref * 1.001 for r in runs.values())
        rows.append([omega, method, ok, len(runs), min(r['energy'] for r in runs.values()),
                     ' '.join(str(r['n_vortices']) for r in runs.values())])

with open(os.path.join(OUT, 'success.csv'), 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['omega', 'method', 'successes', 'runs', 'best_energy', 'vortex_counts'])
    w.writerows(rows)

for omega, method, ok, n, best, _ in rows:
    print(f'Omega={omega:.2f}  {method:13s} {ok}/{n} successful   best E={best:.4f}')

if rows:
    fig, ax = plt.subplots(figsize=(7, 5))
    labels = [f'$\\Omega$={r[0]:.2f}\n{r[1]}' for r in rows]
    bars = ax.bar(labels, [100 * r[2] / r[3] for r in rows])
    ax.bar_label(bars, labels=[f'{r[2]}/{r[3]}' for r in rows])
    ax.set_ylabel('VRA success rate (%)')
    ax.set_ylim(0, 110)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'plots', 'success_rate.png'), dpi=150)

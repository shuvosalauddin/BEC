"""Which part of the warm-start recipe matters? Run warmstart.py first."""
import argparse
import csv
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
p = argparse.ArgumentParser()
p.add_argument('--seeds', type=int, nargs='+', default=list(range(111, 131)))
p.add_argument('--nx', type=int, default=64)
p.add_argument('--steps', type=int, default=5001)
p.add_argument('--out-dir', default=os.path.join(HERE, 'outputs', 'stage0'))
a = p.parse_args()
OUT = os.path.expanduser(a.out_dir)

REF = {0.66: (3.62760, 3), 0.70: (3.52852, 4)}   # energy, vortices (reference.py)


def tag(omega, vra, seed, lr, name):
    t = f"om{omega:.3f}_vra{int(vra)}_seed{seed}_nx{a.nx}_st{a.steps}"
    if lr != 0.004:
        t += f"_lr{lr:g}"
    return t + f"_{name}"


# Starting models made by warmstart.py
START0 = {s: os.path.join(OUT, f"model_{tag(0.0, False, s, 0.004, 'pre')}.pkl") for s in a.seeds}
START05 = {s: os.path.join(OUT, f"model_{tag(0.5, True, s, 0.004, 'pre')}.pkl") for s in a.seeds}

missing = [f for f in [*START0.values(), *START05.values()] if not os.path.exists(f)]
if missing:
    sys.exit(f'{len(missing)} starting models not found, e.g. {missing[0]}\n'
             'Run warmstart.py first with the same --seeds, --nx, --steps and --out-dir.')

# (test name, omega, VRA on, lr, output label, starting models)
TESTS = [
    ('lr 0.004', 0.66, True, 0.004, 'warm', START0),
    ('lr 0.004', 0.70, True, 0.004, 'warm', START05),
    ('no VRA', 0.66, False, 0.005, 'warm', START0),
    ('no VRA', 0.70, False, 0.005, 'warm', START05),
    ('start from 0.5', 0.66, True, 0.005, 'warm05', START05),
]

rows = []
for test, omega, vra, lr, name, starts in TESTS:
    e_ref, n_ref = REF[omega]
    done = []
    for seed in a.seeds:
        t = tag(omega, vra, seed, lr, name)
        result = os.path.join(OUT, f'result_{t}.json')
        if not os.path.exists(result):
            cmd = [sys.executable, os.path.join(HERE, 'main_stage0.py'),
                   '--omega', str(omega), '--seed', str(seed), '--lr', str(lr),
                   '--nx', str(a.nx), '--steps', str(a.steps), '--tag', name,
                   '--init-from', starts[seed], '--out-dir', OUT, '--no-plot',
                   '--vra' if vra else '--no-vra',
                   '--log-path', os.path.join(OUT, 'results_ablation.csv')]
            if subprocess.run(cmd).returncode != 0:
                print('FAILED:', t)
                continue
        with open(result) as f:
            done.append(json.load(f))
    if done:
        ok = sum(r['n_vortices'] == n_ref and r['energy'] <= e_ref * 1.001 for r in done)
        rows.append([omega, test, ok, len(done), min(r['energy'] for r in done),
                     ' '.join(str(r['n_vortices']) for r in done)])

with open(os.path.join(OUT, 'ablation.csv'), 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['omega', 'test', 'successes', 'runs', 'best_energy', 'vortex_counts'])
    w.writerows(rows)

print()
for omega, test, ok, n, best, _ in rows:
    print(f'Omega={omega:.2f}  {test:16s} {ok}/{n} successful   best E={best:.4f}')

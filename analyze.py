"""Summarise every finished run in outputs\\final_* (ansatz, VRA, control)."""
import glob
import itertools
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PREFIX = sys.argv[1] if len(sys.argv) > 1 else 'final'
runs = []
for f in glob.glob(os.path.join(HERE, 'outputs', PREFIX + '_*', '*.json')):
    with open(f) as h:
        r = json.load(h)
    r['steps'] = int(re.search(r'_st(\d+)', os.path.basename(f)).group(1))
    runs.append(r)
if not runs:
    sys.exit(f'No finished runs found in outputs\\{PREFIX}_*')

OK = 0.1
print('Success = within 0.1% of the reference energy.\n')
for omega in sorted({r['omega'] for r in runs}):
    print(f'=== Omega = {omega:.2f} ===')
    sub = [r for r in runs if r['omega'] == omega]
    seeds = sorted({r['seed'] for r in sub})

    # ansatz: blind choice of N = lowest energy
    pick = {}
    for s in seeds:
        v = [r for r in sub if r['method'] == 'vortex' and r['seed'] == s]
        if v:
            pick[s] = min(v, key=lambda r: r['energy'])
    if pick:
        ok = sum(p['gap_percent'] <= OK for p in pick.values())
        ok5 = sum(p['gap_percent'] <= 0.5 for p in pick.values())
        secs = np.mean([sum(r['seconds'] for r in sub if r['method'] == 'vortex' and r['seed'] == s)
                        for s in pick])
        cost = np.mean([sum(r['steps'] for r in sub if r['method'] == 'vortex' and r['seed'] == s)
                        for s in pick])
        print(f'Ansatz (lowest energy over scanned N): {ok}/{len(pick)} within 0.1%, {ok5}/{len(pick)} within 0.5%   '
              f'training steps per seed: {cost:.0f}, time per seed: {secs:.0f} s')
        for s, p in sorted(pick.items()):
            print(f"   seed {s}: chosen N={p['N']}, gap {p['gap_percent']:.3f}%, {p['n_vortices']} vortices")

    for method, name, extra in (('vra', 'VRA (warm start)', 2 * 5001),
                                ('controlvra', 'Free network + VRA, random start', 0)):
        m = {r['seed']: r for r in sub if r['method'] == method}
        if m:
            ok = sum(r['gap_percent'] <= OK for r in m.values())
            ok5 = sum(r['gap_percent'] <= 0.5 for r in m.values())
            print(f'{name}: {ok}/{len(m)} within 0.1%, {ok5}/{len(m)} within 0.5%   '
                  f'training steps per try: {5001 + extra}, run time: {np.mean([r["seconds"] for r in m.values()]):.0f} s  '
                  f'(counts {sorted(r["n_vortices"] for r in m.values())})')
            # chance that the best of k independent tries succeeds
            p1 = ok / len(m)
            print('   best of k tries (estimated from the single-try rate): ' +
                  ', '.join(f'k={k}: {100 * (1 - (1 - p1) ** k):.0f}%' for k in (1, 2, 3, 5)))
    print()
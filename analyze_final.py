"""Summarise everything run_final.py produced.   python analyze_final.py     (or --smoke)

Writes final_report.txt and final_plot.png. Success = within 0.1% of the classical reference
energy AND the right number of vortices. Reference values are read from refs.json.
"""
import glob
import json
import os
import re
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import beta as beta_dist
from scipy.stats import fisher_exact

HERE = os.path.dirname(os.path.abspath(__file__))
PREFIX = 'smoke' if '--smoke' in sys.argv else 'fin4'
REFS = json.load(open(os.path.join(HERE, 'refs.json')))
OUT = []


def say(*a):
    line = ' '.join(str(x) for x in a)
    print(line)
    OUT.append(line)


def load(sub):
    rows = []
    for f in glob.glob(os.path.join(HERE, 'outputs', f'{PREFIX}_{sub}', '**', '*.json'), recursive=True):
        try:
            r = json.load(open(f))
        except ValueError:
            continue
        r['file'] = os.path.basename(f)
        rows.append(r)
    return rows


def ref(r):
    return REFS.get(f"b{r.get('beta', 100):g}_g{r.get('gamma_y', 1.0):g}_o{r['omega']:.2f}")


def gap(r):
    rf = ref(r)
    return 100 * (r['energy'] - rf['energy']) / rf['energy'] if rf else float('nan')


def ok(r):
    rf = ref(r)
    return rf is not None and gap(r) <= 0.1 and r['n_vortices'] == rf['N']


def ci(k, n):
    if n == 0:
        return (float('nan'),) * 2
    lo = beta_dist.ppf(0.025, k, n - k + 1) if k else 0.0
    hi = beta_dist.ppf(0.975, k + 1, n - k) if k < n else 1.0
    return lo, hi


def frac(k, n):
    lo, hi = ci(k, n)
    return f'{k}/{n}  ({100 * k / max(n, 1):.0f}%, 95% CI {100 * lo:.0f}-{100 * hi:.0f}%)'


def best_over_N(rows, method):
    """Blind choice of N: the lowest-energy model per (setting, omega, seed)."""
    groups = defaultdict(list)
    for r in rows:
        if r['method'] == method:
            groups[(r.get('beta', 100), r.get('gamma_y', 1.0), r['omega'], r['seed'])].append(r)
    return [min(v, key=lambda t: t['energy']) | {'total_seconds': sum(t['seconds'] for t in v),
                                                  'total_steps': sum(t['steps'] for t in v)}
            for v in groups.values()]


def pos_error(r):
    rf = ref(r)
    if rf is None or r['n_vortices'] != rf['N'] or not r.get('centers'):
        return None
    A = np.array([c[:2] for c in r['centers']])
    B = np.array([c[:2] for c in rf['centers']])
    if len(A) != len(B):
        return None
    angles = np.radians(np.arange(0, 360, 1.0)) if r.get('gamma_y', 1.0) == 1.0 else [0.0, np.pi]
    best = 1e9
    for t in angles:
        R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        D = np.linalg.norm((A @ R.T)[:, None, :] - B[None, :, :], axis=2)
        i, j = linear_sum_assignment(D)
        best = min(best, float(np.sqrt(np.mean(D[i, j] ** 2))))
    return best


ans = load('ansatz')
base = load('base')
kong = load('kong')
ablate = load('ablate')
cheap = load('cheap')
tune = load('tune')
tuned = load('tuned')

# ---------------------------------------------------------------- 1. headline
say('=' * 78)
say('1. HEADLINE: fresh seeds, beta = 100, isotropic trap')
say('   success = within 0.1% of the reference energy with the right number of vortices')
say('=' * 78)
methods = [('Ansatz, N chosen blindly', best_over_N(ans, 'vortex')),
           ('VRA, Kong recipe (warm start)', [r for r in base if r['method'] == 'vra']),
           ('VRA, best tuned setting', [r for r in tuned if r['method'] == 'vra']),
           ('Free network + VRA, random start', [r for r in base if r['method'] == 'controlvra']),
           ('Soft winding penalty + VRA (told N)', [r for r in base if r['method'] == 'softvra' and '_pos' not in r['file']]),
           ('Soft penalty + VRA (told N and positions)', [r for r in base if r['method'] == 'softvra' and '_pos' in r['file']]),
           ('Kong released code, as published', kong)]
omegas = sorted({r['omega'] for _, rows in methods for r in rows if r.get('beta', 100) == 100 and r.get('gamma_y', 1) == 1})
table = {}
for om in omegas:
    n_ref = REFS.get(f'b100_g1_o{om:.2f}', {}).get('N', '?')
    say(f'\nOmega = {om:.2f}   (reference: {n_ref} vortices)')
    for name, rows in methods:
        sub = [r for r in rows if r['omega'] == om and r.get('beta', 100) == 100 and r.get('gamma_y', 1) == 1]
        if not sub:
            continue
        k = sum(ok(r) for r in sub)
        table[(name, om)] = (k, len(sub))
        within = sum(gap(r) <= 0.1 for r in sub)
        secs = np.mean([r.get('total_seconds', r['seconds']) for r in sub])
        say(f'   {name:45s} {frac(k, len(sub)):44s} energy-only {within}/{len(sub)}   time/run {secs:6.0f} s')
    a_k, a_n = table.get(('Ansatz, N chosen blindly', om), (0, 0))
    for name, _ in methods[1:]:
        if (name, om) in table and a_n:
            b_k, b_n = table[(name, om)]
            pv = fisher_exact([[a_k, a_n - a_k], [b_k, b_n - b_k]], alternative='greater')[1]
            say(f'      ansatz vs {name}: one-sided Fisher p = {pv:.3f}')
pooled = {}
for name, _ in methods:
    k = sum(v[0] for (n_, o), v in table.items() if n_ == name)
    n = sum(v[1] for (n_, o), v in table.items() if n_ == name)
    if n:
        pooled[name] = (k, n)
say('\nAll speeds pooled:')
for name, (k, n) in pooled.items():
    say(f'   {name:45s} {frac(k, n)}')
a_k, a_n = pooled.get('Ansatz, N chosen blindly', (0, 0))
for name, (k, n) in pooled.items():
    if name != 'Ansatz, N chosen blindly' and a_n:
        say(f'      ansatz vs {name}: p = {fisher_exact([[a_k, a_n - a_k], [k, n - k]], alternative="greater")[1]:.4f}')

# ---------------------------------------------------------------- 2. positions
say('\n' + '=' * 78)
say('2. VORTEX POSITIONS (rms distance to the reference lattice, modulo rotation; trap units)')
say('=' * 78)
for name, rows in methods:
    errs = [e for e in (pos_error(r) for r in rows) if e is not None]
    if errs:
        say(f'   {name:45s} median {np.median(errs):.3f}   worst {np.max(errs):.3f}   (runs with the right count: {len(errs)})')

# ---------------------------------------------------------------- 3. cost
say('\n' + '=' * 78)
say('3. COST (seconds on this computer; two streams shared the GPU, so absolute times are inflated)')
say('=' * 78)
for om in omegas:
    arow = [r for r in best_over_N(ans, 'vortex') if r['omega'] == om]
    vrow = [r for r in base if r['method'] == 'vra' and r['omega'] == om]
    ctime = REFS.get(f'b100_g1_o{om:.2f}', {})
    if arow:
        say(f"   Omega {om:.2f}: ansatz scan {np.mean([r['total_seconds'] for r in arow]):6.0f} s per seed "
            f"({np.mean([r['total_steps'] for r in arow]):.0f} steps);  "
            + (f"VRA one try {np.mean([r['seconds'] for r in vrow]):.0f} s (+ two pretraining runs);  " if vrow else '')
            + (f"classical: {ctime['seconds_per_start']:.0f} s per start, "
               f"{100 * ctime['start_success_rate']:.0f}% of starts reach the ground state" if ctime else ''))
if os.path.exists(os.path.join(HERE, 'refs_timing.json')):
    T = json.load(open(os.path.join(HERE, 'refs_timing.json')))
    say('   Classical solver timed on THIS computer (single thread):')
    for k_, v in sorted(T.items()):
        say(f"      {k_}: {v['seconds_per_start']:.1f} s per start, {100 * v['start_success_rate']:.0f}% of starts succeed")

# ---------------------------------------------------------------- 4. ablations
say('\n' + '=' * 78)
say('4. ABLATIONS at Omega = 0.80, N = 8, 2001 steps (success = within 0.1% and 7 vortices)')
say('=' * 78)
full = [r for r in ans if r['method'] == 'vortex' and r['omega'] == 0.8 and r['N'] == 8 and r['steps'] == 2001]
variants = {'full model (spread start + rescue + ellipticity)': full}
for r in ablate:
    f = r['file']
    key = ('no ellipticity' if '_noell' in f else 'cores frozen at their start' if '_frz' in f else
           'no rescue (spread start only)' if ('_sf' in f and '_rs' not in f) else
           'no spread start (rescue only)' if ('_rs' in f and '_sf' not in f) else 'neither spread nor rescue')
    variants.setdefault(key, []).append(r)
for name, rows in variants.items():
    rows = [r for r in rows if r['omega'] == 0.8]
    if rows:
        say(f'   {name:50s} {frac(sum(ok(r) for r in rows), len(rows))}')

# ---------------------------------------------------------------- 5. cheap scan
say('\n' + '=' * 78)
say('5. CHEAPER N SCAN (short runs for every N, then train only the winner)')
say('=' * 78)
for om in sorted({r['omega'] for r in cheap}):
    c = [r for r in cheap if r['omega'] == om and r['method'] == 'vortexcheap']
    full_rows = [r for r in best_over_N(ans, 'vortex') if r['omega'] == om and r['seed'] in {x['seed'] for x in c}]
    if c:
        say(f'   Omega {om:.2f}: cheap scan {frac(sum(ok(r) for r in c), len(c))}, '
            f'{np.mean([r["seconds"] for r in c]):.0f} s per seed')
    if full_rows:
        say(f'              full scan  {frac(sum(ok(r) for r in full_rows), len(full_rows))}, '
            f'{np.mean([r["total_seconds"] for r in full_rows]):.0f} s per seed (same seeds)')

# ---------------------------------------------------------------- 6. VRA tuning
say('\n' + '=' * 78)
say('6. VRA TUNING (old seeds 112, 114, 116) and the chosen setting on fresh seeds')
say('=' * 78)
byc = defaultdict(list)
for r in tune:
    cfg = re.search(r'_tune[\\/]+([^\\/]+)', ''.join(glob.glob(os.path.join(HERE, 'outputs', f'{PREFIX}_tune', '**', r['file']), recursive=True)))
    byc[(cfg.group(1) if cfg else '?', r['omega'])].append(r)
for (cfg, om), rows in sorted(byc.items(), key=lambda t: (t[0][1], t[0][0])):
    say(f'   Omega {om:.2f}  {cfg:12s} {sum(ok(r) for r in rows)}/{len(rows)} successes, median gap {np.median([gap(r) for r in rows]):.3f}%')
for om in sorted({r['omega'] for r in tuned}):
    rows = [r for r in tuned if r['omega'] == om]
    say(f'   fresh seeds, chosen setting, Omega {om:.2f}: {frac(sum(ok(r) for r in rows), len(rows))}')

# ---------------------------------------------------------------- 7. other settings
say('\n' + '=' * 78)
say('7. OTHER SETTINGS (Omega = 0.80)')
say('=' * 78)
for name in ('beta50', 'beta200', 'gamma1.2'):
    rows = load(f'other_{name}')
    if not rows:
        continue
    say(f'   {name}:')
    a_rows = best_over_N(rows, 'vortex')
    for label, rr in (('ansatz, blind N', a_rows), ('VRA', [r for r in rows if r['method'] == 'vra']),
                      ('free network + VRA', [r for r in rows if r['method'] == 'controlvra'])):
        if rr:
            say(f'      {label:22s} {frac(sum(ok(r) for r in rr), len(rr))}')

# ---------------------------------------------------------------- plot
fig, ax = plt.subplots(figsize=(9, 5))
shown = [m for m in ('Ansatz, N chosen blindly', 'VRA, Kong recipe (warm start)', 'VRA, best tuned setting',
                     'Free network + VRA, random start', 'Kong released code, as published') if any(k[0] == m for k in table)]
w = 0.8 / max(len(shown), 1)
for i, m in enumerate(shown):
    xs, ys, lo, hi = [], [], [], []
    for j, om in enumerate(omegas):
        if (m, om) in table:
            k, n = table[(m, om)]
            l, h = ci(k, n)
            xs.append(j + i * w)
            ys.append(100 * k / n)
            lo.append(100 * (k / n - l))
            hi.append(100 * (h - k / n))
    ax.bar(xs, ys, w * 0.9, yerr=[lo, hi], capsize=2, label=m)
ax.set_xticks(np.arange(len(omegas)) + 0.4 - w / 2, [f'{o:.2f}' for o in omegas])
ax.set_xlabel('Omega')
ax.set_ylabel('success rate (%)')
ax.set_ylim(0, 105)
ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(os.path.join(HERE, 'final_plot.png'), dpi=150)
open(os.path.join(HERE, 'final_report.txt'), 'w', encoding='utf-8').write('\n'.join(OUT))
print('\nSaved final_report.txt and final_plot.png')

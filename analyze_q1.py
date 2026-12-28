"""Analyze all Q1 experiments from run_q1.py into q1_report.txt and q1_summary.png.

Includes:
  1. Part A: fixed Kong baseline, calibrated softvra, float64 L-BFGS polish at beta=200,
             strong-anisotropy ellipticity test, and empirical compute-matched best-of-k VRA.
  2. Option 1: Amortized parametric solver across unseen Omega values.
  3. Option 2: Inverse density-only recovery of phase, chirality, and (Omega, beta).
  4. Option 3: Hard-regime hybrid VortexNet -> Preconditioned CG polish.
"""
import glob
import json
import os
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import beta as beta_dist

HERE = os.path.dirname(os.path.abspath(__file__))
PREFIX = 'q1_smoke' if '--smoke' in sys.argv else 'q1'
REFS = json.load(open(os.path.join(HERE, 'refs.json'))) if os.path.exists(os.path.join(HERE, 'refs.json')) else {}
OUT = []


def say(*args):
    line = ' '.join(str(x) for x in args)
    print(line)
    OUT.append(line)


def load_json(sub):
    rows = []
    for f in glob.glob(os.path.join(HERE, 'outputs', f'{PREFIX}_{sub}', '**', '*.json'), recursive=True):
        try:
            r = json.load(open(f))
            r['_file'] = os.path.basename(f)
            rows.append(r)
        except ValueError:
            continue
    return rows


def ref_of(r):
    return REFS.get(f"b{r.get('beta', 100):g}_g{r.get('gamma_y', 1.0):g}_o{r['omega']:.2f}")


def is_ok(r):
    rf = ref_of(r)
    if rf is None:
        return False
    gap = 100 * (r['energy'] - rf['energy']) / rf['energy']
    return gap <= 0.1 and r['n_vortices'] == rf['N']


def frac(k, n):
    if n == 0:
        return '0/0'
    lo = beta_dist.ppf(0.025, k, n - k + 1) if k else 0.0
    hi = beta_dist.ppf(0.975, k + 1, n - k) if k < n else 1.0
    return f'{k}/{n} ({100*k/n:.0f}%, 95% CI {100*lo:.0f}-{100*hi:.0f}%)'


def best_ansatz(rows):
    """Pick the refined cheap-scan result per seed, or lowest-energy N for full scans."""
    cheap = [r for r in rows if r.get('method') == 'vortexcheap']
    if cheap:
        return cheap
    groups = defaultdict(list)
    for r in rows:
        if r.get('method') == 'vortex':
            groups[(r.get('beta', 100), r.get('gamma_y', 1.0), r['omega'], r['seed'])].append(r)
    return [min(v, key=lambda t: t['energy']) | {'total_seconds': sum(t['seconds'] for t in v)}
            for v in groups.values()]


# ---------------------------------------------------------------- PART A
say('=' * 78)
say('PART A: FIXED BASELINES, COMPUTE-MATCHED VRA, AND PRECISION')
say('=' * 78)
ans = best_ansatz(load_json('ansatz'))
vra = load_json('vra')
soft = load_json('soft')
kong = load_json('kong')

for om in sorted({r['omega'] for r in ans + vra + soft + kong}):
    say(f'\nOmega = {om:.2f}:')
    for label, rows in (('Ansatz (cheap scan + f64 polish)', [r for r in ans if r['omega'] == om]),
                        ('VRA (single try)', [r for r in vra if r['omega'] == om]),
                        ('Soft winding (calibrated)', [r for r in soft if r['omega'] == om]),
                        ('Kong released (fixed)', [r for r in kong if r['omega'] == om])):
        if not rows:
            continue
        k = sum(is_ok(r) for r in rows)
        t_mean = np.mean([r.get('total_seconds', r['seconds']) for r in rows])
        say(f'  {label:38s} {frac(k, len(rows)):32s} mean time {t_mean:6.1f} s')

    # Compute-matched multi-start VRA (grouping sequential VRA runs up to ansatz mean time)
    a_rows = [r for r in ans if r['omega'] == om]
    v_rows = sorted([r for r in vra if r['omega'] == om], key=lambda x: x['seed'])
    if a_rows and len(v_rows) >= 2:
        t_ans = np.mean([r.get('total_seconds', r['seconds']) for r in a_rows])
        t_vra = np.mean([r['seconds'] for r in v_rows])
        k_match = max(1, int(round(t_ans / max(t_vra, 1e-3))))
        blocks = [v_rows[i:i + k_match] for i in range(0, len(v_rows) - k_match + 1, k_match)]
        if blocks:
            b_ok = sum(is_ok(min(b, key=lambda x: x['energy'])) for b in blocks)
            say(f'  {"VRA (compute-matched best-of-" + str(k_match) + ")":38s} {frac(b_ok, len(blocks)):32s} '
                f'budget ~{k_match * t_vra:6.1f} s')

for sub, desc in (('beta200', 'beta=200 (f64 polish)'), ('g2_ellip', 'gamma_y=2.0 (with mu)'),
                  ('g2_noell', 'gamma_y=2.0 (no mu)')):
    rows = best_ansatz(load_json(sub))
    if rows:
        gaps = [100 * (r['energy'] - ref_of(r)['energy']) / ref_of(r)['energy'] for r in rows if ref_of(r)]
        say(f'  {desc:38s} {frac(sum(is_ok(r) for r in rows), len(rows)):32s} '
            f'median gap {np.median(gaps) if gaps else float("nan"):.4f}%')

# ---------------------------------------------------------------- OPTION 1: PARAMETRIC
say('\n' + '=' * 78)
say('OPTION 1: AMORTIZED PARAMETRIC SOLVER psi(x, y; Omega)')
say('=' * 78)
param_rows = load_json('parametric')
by_m = defaultdict(list)
for r in param_rows:
    by_m[r['method']].append(r)

for m, rows in by_m.items():
    all_eval = [e for r in rows for e in r['eval']]
    ok_e = sum((e['gap_percent'] <= 0.1 and e['n_vortices'] == e['ref_N']) for e in all_eval if e['ref_N'] is not None)
    n_e = sum(1 for e in all_eval if e['ref_N'] is not None)
    gaps = [e['gap_percent'] for e in all_eval if not np.isnan(e['gap_percent'])]
    say(f'  {m:15s}: {frac(ok_e, n_e):32s} median gap {np.median(gaps) if gaps else float("nan"):.3f}%  '
        f'train {np.mean([r["train_seconds"] for r in rows]):.0f} s  '
        f'eval/Omega {np.mean([e["eval_seconds"] for e in all_eval])*1000:.1f} ms')

# ---------------------------------------------------------------- OPTION 2: INVERSE
say('\n' + '=' * 78)
say('OPTION 2: INVERSE PHASE & PARAMETER RECOVERY FROM NOISY |psi|^2')
say('=' * 78)
inv_rows = load_json('inverse')
by_inv = defaultdict(list)
for r in inv_rows:
    by_inv[(r['omega_true'], r['method'])].append(r)
for (om, m), rows in sorted(by_inv.items()):
    n_ok = sum(r['n_vortices'] == r['ref_N'] for r in rows)
    say(f'  Omega={om:.2f} {m:10s}: count {n_ok}/{len(rows)}  '
        f'median psi_L2={np.median([r["psi_rel_l2"] for r in rows]):.3f}  '
        f'omega_err={np.median([r["omega_abs_err"] for r in rows]):.3f}  '
        f'beta_rel_err={100*np.median([r["beta_rel_err"] for r in rows]):.1f}%')

# ---------------------------------------------------------------- OPTION 3: HYBRID
say('\n' + '=' * 78)
say('OPTION 3: HARD REGIMES + HYBRID VortexNet -> CG POLISH')
say('=' * 78)
hyb_rows = load_json('hybrid')
for r in hyb_rows:
    say(f"  om={r['omega']:.2f} b={r['beta']:g} g={r['gamma_y']:g} l4={r['lambda4']:g} s={r['seed']}: "
        f"CG {100*r['cg_success_rate']:.0f}% ({r['cg_mean_iters']:.0f} iters, {r['cg_mean_seconds']:.1f}s/start) | "
        f"NN gap={r['vortex_gap_percent']:.3f}% -> Hybrid gap={r['hybrid_gap_percent']:.4f}% "
        f"({r['hybrid_cg_iters']} CG iters, {r['hybrid_polish_seconds']:.1f}s)")

# ---------------------------------------------------------------- PLOT
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
# Panel 1: Parametric sweep gaps
ax = axes[0]
for m, rows in by_m.items():
    by_om = defaultdict(list)
    for r in rows:
        for e in r['eval']:
            by_om[e['omega']].append(e['gap_percent'])
    oms = sorted(by_om)
    ax.plot(oms, [np.median(by_om[o]) for o in oms], 'o-', label=m)
ax.axhline(0.1, color='gray', ls='--', lw=1)
ax.set_title('Option 1: Parametric Omega Sweep')
ax.set_xlabel('Omega')
ax.set_ylabel('Median energy gap (%)')
if by_m:
    ax.legend(fontsize=8)

# Panel 2: Inverse psi L2 error
ax = axes[1]
methods_inv = sorted({r['method'] for r in inv_rows})
if methods_inv:
    vals = [np.median([r['psi_rel_l2'] for r in inv_rows if r['method'] == m]) for m in methods_inv]
    ax.bar(methods_inv, vals)
ax.set_title('Option 2: Inverse Wavefunction Error')
ax.set_ylabel('Median relative L2(psi)')

# Panel 3: Hybrid CG iteration reduction
ax = axes[2]
if hyb_rows:
    ax.bar(['Random CG', 'Hybrid polish'],
           [np.mean([r['cg_mean_iters'] for r in hyb_rows]),
            np.mean([r['hybrid_cg_iters'] for r in hyb_rows])])
ax.set_title('Option 3: CG Iterations to Converge')
ax.set_ylabel('Mean CG iterations')

fig.tight_layout()
fig.savefig(os.path.join(HERE, 'q1_summary.png'), dpi=150)
open(os.path.join(HERE, 'q1_report.txt'), 'w', encoding='utf-8').write('\n'.join(OUT))
print('\nSaved q1_report.txt and q1_summary.png')

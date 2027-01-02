"""Analyze all Q1 experiments from run_q1.py into versioned report and plot files.

Includes:
  1. Part A: fixed Kong baseline, calibrated softvra, float64 L-BFGS polish at beta=200,
             strong-anisotropy ellipticity test, and empirical compute-matched best-of-k VRA.
  2. Option 1: Amortized parametric solver across unseen Omega values.
  3. Option 3: Hard-regime hybrid VortexNet -> Preconditioned CG polish.
"""
import argparse
import glob
import json
import os
from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import beta as beta_dist

HERE = os.path.dirname(os.path.abspath(__file__))
parser = argparse.ArgumentParser(description='Analyze Q1 experiment outputs.')
parser.add_argument('--smoke', action='store_true', help='Analyze the smoke-test outputs.')
parser.add_argument('--ansatz-dir', help='Override the ansatz output folder.')
parser.add_argument('--vra-dir', help='Override the VRA output folder.')
parser.add_argument('--stage0-dir', help='Folder containing VRA pretraining result JSON files.')
parser.add_argument('--report-tag', help='Suffix for generated report and plot files.')
args = parser.parse_args()
PREFIX = 'q1_smoke_v2' if args.smoke else 'q1_v2'
REPORT_TAG = args.report_tag or ('smoke_v2' if args.smoke else 'v2')
REFS = json.load(open(os.path.join(HERE, 'refs.json'))) if os.path.exists(os.path.join(HERE, 'refs.json')) else {}
OUT = []


def say(*args):
    line = ' '.join(str(x) for x in args)
    print(line)
    OUT.append(line)


def load_json(sub, directory=None):
    rows = []
    search_dir = os.path.abspath(directory) if directory else os.path.join(HERE, 'outputs', f'{PREFIX}_{sub}')
    for f in glob.glob(os.path.join(search_dir, '**', '*.json'), recursive=True):
        try:
            r = json.load(open(f))
            r['_file'] = os.path.basename(f)
            rows.append(r)
            edge_density = r.get('edge_density_frac')
            if edge_density is not None and edge_density > 1e-4:
                say(f'EDGE WARN {sub}/{r["_file"]}: edge_density_frac={edge_density:.2e} > 1e-4')
        except ValueError:
            continue
    return rows


def ref_of(r):
    return REFS.get(f"b{r.get('beta', 100):g}_g{r.get('gamma_y', 1.0):g}_o{r['omega']:.2f}")


def gap_threshold(rf):
    """Use tighter threshold when the gap to the next competing state is < 0.2%."""
    nxt = rf.get('energy_next_state_percent') if rf else None
    if nxt is not None and nxt > 0:
        return min(0.1, 0.5 * nxt)
    return 0.1


def is_ok(r):
    rf = ref_of(r)
    if rf is None:
        return False
    gap = 100 * (r['energy'] - rf['energy']) / rf['energy']
    return gap <= gap_threshold(rf) and r['n_vortices'] == rf['N']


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
        groups = defaultdict(list)
        for r in cheap:
            key = (r.get('beta', 100), r.get('gamma_y', 1.0), r['omega'], r['seed'],
                   r.get('scan_steps'), r.get('steps'), r.get('box_L'), r.get('score_n'))
            groups[key].append(r)
        return [
            min(group, key=lambda r: r['energy']) |
            {'total_seconds': sum(r.get('seconds', 0.0) for r in group)}
            for group in groups.values()
        ]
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
ans = best_ansatz(load_json('ansatz', args.ansatz_dir))
vra = load_json('vra', args.vra_dir)
if args.ansatz_dir and not ans:
    raise SystemExit(f'No valid ansatz results found under {os.path.abspath(args.ansatz_dir)}')
if args.vra_dir and not vra:
    raise SystemExit(f'No valid VRA results found under {os.path.abspath(args.vra_dir)}')
soft = load_json('soft')
kong = load_json('kong')

stage0_dir = os.path.abspath(args.stage0_dir) if args.stage0_dir else os.path.join(HERE, 'outputs', 'stage0')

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
        counts = ', '.join(f'{n}:{count}' for n, count in sorted(Counter(r['n_vortices'] for r in rows).items()))
        gaps = [100 * (r['energy'] - ref_of(r)['energy']) / ref_of(r)['energy']
                for r in rows if ref_of(r)]
        say(f'    vortex counts N={counts}; median gap {np.median(gaps):.4f}%')

    # Compute-matched multi-start VRA: show both shared-pretrain and full-pipeline budgets
    a_rows = [r for r in ans if r['omega'] == om]
    v_rows = sorted([r for r in vra if r['omega'] == om], key=lambda x: x['seed'])
    if a_rows and len(v_rows) >= 2:
        t_ans = np.mean([r.get('total_seconds', r['seconds']) for r in a_rows])
        t_vra = np.mean([r['seconds'] for r in v_rows])
        p_single = sum(is_ok(r) for r in v_rows) / len(v_rows)
        # 1) Assuming one shared pretrain (target run only)
        k_shared = max(1, int(round(t_ans / max(t_vra, 1e-3))))
        p_shared = 1.0 - (1.0 - p_single) ** k_shared
        blocks = [v_rows[i:i + k_shared] for i in range(0, len(v_rows) - k_shared + 1, k_shared)]
        b_str = f"blocks {sum(is_ok(min(b, key=lambda x: x['energy'])) for b in blocks)}/{len(blocks)}" if blocks else "blocks 0/0"
        say(f'  {"VRA (shared pretrain, k=" + str(k_shared) + ")":38s} est {100*p_shared:4.0f}% ({b_str:10s})      '
            f'budget ~{k_shared * t_vra:6.1f} s')
        # 2) Independent full pipeline (use measured pretrain seconds when logged in stage0 JSONs)
        full_rows = []
        for s_row in v_rows:
            s_id = s_row['seed']
            p0 = os.path.join(stage0_dir, f'result_om0.000_vra0_seed{s_id}_nx64_st5001_pre.json')
            p5 = os.path.join(stage0_dir, f'result_om0.500_vra1_seed{s_id}_nx64_st5001_pre.json')
            if os.path.exists(p0) and os.path.exists(p5):
                t0_s = json.load(open(p0)).get('seconds')
                t5_s = json.load(open(p5)).get('seconds')
                if t0_s is not None and t5_s is not None:
                    full_rows.append(s_row | {'total_seconds': float(t0_s) + float(t5_s) + s_row['seconds']})
        if full_rows:
            t_full = float(np.mean([r['total_seconds'] for r in full_rows]))
            pre_tag = "measured"
        else:
            t_full = 3.0 * t_vra
            pre_tag = "est."
        k_full = max(1, int(round(t_ans / max(t_full, 1e-3))))
        p_full = 1.0 - (1.0 - p_single) ** k_full
        blocks = [full_rows[i:i + k_full] for i in range(0, len(full_rows) - k_full + 1, k_full)]
        block_passes = sum(is_ok(min(block, key=lambda x: x['energy'])) for block in blocks)
        block_text = f'blocks {block_passes}/{len(blocks)}' if blocks else 'blocks 0/0'
        say(f'  {"VRA (full pipeline, k=" + str(k_full) + ")":38s} est {100*p_full:4.0f}% '
            f'({block_text}, p={p_single:.2f}, {pre_tag}) '
            f'budget ~{k_full * t_full:6.1f} s')

    rf = REFS.get(f'b100_g1_o{om:.2f}')
    if rf and rf.get('starts'):
        refined = rf.get('refined', {})
        residual = refined.get('residual', rf.get('accepted_residual'))
        say(f'  Reference: E={rf["energy"]:.9f}, N={rf["N"]}, {rf["starts"]} starts, '
            f'success rate {100 * rf.get("start_success_rate", 0):.1f}%, '
            f'refined L={refined.get("box_L", rf.get("box_L")):g}, '
            f'n={refined.get("grid_n", rf.get("grid_n"))}, residual={residual:.2e}')
        say(f'  Success criterion: correct N and gap <= {gap_threshold(rf):.4f}% '
            f'(half the next-state gap of {rf.get("energy_next_state_percent", float("nan")):.4f}%).')
        say('  Caveat: this is the best-found multi-start reference, not a proof of the global minimum; '
            'validate with additional independent classical starts before making a global-ground-state claim.')
    say('  Interpretation: observed seed/block rates are finite-sample results; zero observed successes '
        'does not establish a zero underlying success probability.')

softtune = load_json('softtune')
if softtune:
    say('\nSoft-winding calibration (old seeds):')
    by_sw = defaultdict(list)
    for r in softtune:
        by_sw[r.get('soft_weight', r['_file'])].append(r)
    for sw, rows in sorted(by_sw.items(), key=lambda t: str(t[0])):
        gaps = [100 * (r['energy'] - ref_of(r)['energy']) / ref_of(r)['energy'] for r in rows if ref_of(r)]
        say(f'  {str(sw):20s} ok {sum(is_ok(r) for r in rows)}/{len(rows)}  median gap {np.median(gaps) if gaps else float("nan"):.3f}%')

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
    # Report seed-level pass rates (independent units = seeds, NOT seeds x Omegas)
    seed_rates = []
    all_eval = []
    for r in rows:
        ev = [e for e in r['eval'] if e['ref_N'] is not None]
        all_eval.extend(ev)
        if ev:
            ok_s = 0
            for e in ev:
                rf = REFS.get(f"b{r.get('beta', 100):g}_g{r.get('gamma_y', 1.0):g}_o{e['omega']:.2f}")
                thr = gap_threshold(rf)
                if e['gap_percent'] <= thr and e['n_vortices'] == e['ref_N']:
                    ok_s += 1
            seed_rates.append(ok_s / len(ev))
    gaps = [e['gap_percent'] for e in all_eval if not np.isnan(e['gap_percent'])]
    sr_mean = 100 * np.mean(seed_rates) if seed_rates else float('nan')
    sr_std = 100 * np.std(seed_rates, ddof=1) if len(seed_rates) > 1 else 0.0
    say(f'  {m:15s}: {len(rows)} seeds, per-seed pass {sr_mean:.0f}% +/- {sr_std:.0f}%  '
        f'median gap {np.median(gaps) if gaps else float("nan"):.3f}%  '
        f'train {np.mean([r["train_seconds"] for r in rows]):.0f} s  '
        f'eval/Omega {np.mean([e["eval_seconds"] for e in all_eval])*1000:.1f} ms')

# ---------------------------------------------------------------- OPTION 3: HYBRID
say('\n' + '=' * 78)
say('OPTION 3: HARD REGIMES + HYBRID VortexNet -> CG POLISH')
say('=' * 78)
hyb_rows = load_json('hybrid')
for r in hyb_rows:
    conv_s = f", conv {100*r['cg_converged_rate']:.0f}%" if 'cg_converged_rate' in r else ""
    ref_s = "" if r.get('ref_is_independent', True) else " [SELF-REF]"
    nn_s = f"{r.get('vortex_scan_seconds', 0.0):.1f}s"
    tot_s = f"{r.get('hybrid_total_seconds', r['hybrid_polish_seconds']):.1f}s"
    say(f"  om={r['omega']:.2f} b={r['beta']:g} g={r['gamma_y']:g} l4={r['lambda4']:g} L={r.get('box_L', 6):g} s={r['seed']}{ref_s}: "
        f"CG {100*r['cg_success_rate']:.0f}%{conv_s} ({r['cg_mean_iters']:.0f} iters, {r['cg_mean_seconds']:.1f}s/start) | "
        f"NN gap={r['vortex_gap_percent']:.3f}% ({nn_s}) -> Hybrid gap={r['hybrid_gap_percent']:.4f}% "
        f"({r['hybrid_cg_iters']} CG iters, polish {r['hybrid_polish_seconds']:.1f}s, total {tot_s})")

# ---------------------------------------------------------------- PLOT
report_path = os.path.join(HERE, f'q1_report_{REPORT_TAG}.txt')
open(report_path, 'w', encoding='utf-8').write('\n'.join(OUT))
if by_m or hyb_rows:
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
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

    # Panel 2: Hybrid CG iteration reduction
    ax = axes[1]
    if hyb_rows:
        ax.bar(['Random CG', 'Hybrid polish'],
               [np.mean([r['cg_mean_iters'] for r in hyb_rows]),
                np.mean([r['hybrid_cg_iters'] for r in hyb_rows])])
    ax.set_title('Option 3: CG Iterations to Converge')
    ax.set_ylabel('Mean CG iterations')

    fig.tight_layout()
    summary_path = os.path.join(HERE, f'q1_summary_{REPORT_TAG}.png')
    fig.savefig(summary_path, dpi=150)
    print(f'\nSaved {os.path.basename(report_path)} and {os.path.basename(summary_path)}')
else:
    print(f'\nSaved {os.path.basename(report_path)}; no plot data was available.')

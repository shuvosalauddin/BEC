"""Master Q1 experiment runner: Part A (baseline & precision fixes) + Options 1-3.

Usage:
    python run_q1.py --smoke                 # fast end-to-end sanity check (~2 min)
    python run_q1.py --dry                   # print all commands without running
    python run_q1.py --only part_a           # run only Part A fixes & compute-matched eval
    python run_q1.py --only parametric       # run only Option 1 (amortized Omega sweep)
    python run_q1.py --only inverse          # run only Option 2 (density-only inverse)
    python run_q1.py --only hybrid           # run only Option 3 (hard regime + CG polish)
    python run_q1.py                         # run everything (skipping finished outputs)
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
PY = sys.executable


def S(*args):
    return [PY, 'suite.py', *map(str, args)]


def M(*args):
    return [PY, 'main_stage0.py', *map(str, args)]


def rng(lo, hi):
    return list(range(lo, hi + 1))


def build_tasks(a):
    # Keep this revised experiment set separate from legacy q1 results. Repeated
    # invocations still resume from this directory, while analysis won't mix runs.
    out = os.path.join('outputs', 'q1_smoke_v2' if a.smoke else 'q1_v2')
    tasks = []
    want = set(a.only) if a.only else {'part_a', 'parametric', 'inverse', 'hybrid'}

    # ------------------------------------------------------------------ PART A
    if 'part_a' in want:
        # 1. Fixed Kong released baseline
        if not a.smoke:
            tasks.append([PY, 'kong_released.py', '--omegas', 0.68, 0.80, 0.85, 0.90,
                          '--out-dir', f'{out}_kong'])

            # 2. Pretrain stage0 starting models for seeds 161..175 (for n=10 holdout + multi-start VRA)
            for s in rng(161, 175):
                pre00 = os.path.join('outputs', 'stage0', f'model_om0.000_vra0_seed{s}_nx64_st5001_pre.pkl')
                pre05 = os.path.join('outputs', 'stage0', f'model_om0.500_vra1_seed{s}_nx64_st5001_pre.pkl')
                if not os.path.exists(pre05):
                    tasks.append(M('--omega', 0, '--seed', s, '--lr', 0.004, '--steps', 5001, '--nx', 64,
                                   '--tag', 'pre', '--no-vra', '--no-plot'))
                    tasks.append(M('--omega', 0.5, '--seed', s, '--lr', 0.004, '--steps', 5001, '--nx', 64,
                                   '--tag', 'pre', '--vra', '--no-plot', '--init-from', pre00))

            # 3. Tune softvra weight fairly on old seeds 112, 114, 116 with normalized circulation
            soft_weights = (0.1, 0.5, 1.0, 5.0)
            for sw in soft_weights:
                tasks.append(S('--omegas', 0.80, '--seeds', 112, 114, 116, '--methods', 'softvra',
                               '--soft-weight', sw, '--soft-eps', 1e-5,
                               '--out-dir', os.path.join(f'{out}_softtune', f'sw{sw:g}')))

            # 4. References for high anisotropy (gamma_y=2.0) in a larger L=9 box (Rx ~ 6.3 > 6)
            tasks.append([PY, 'make_refs.py', '--gamma-y', 2.0, '--omegas', 0.85,
                          '--inter', 9, '--n', 192, '--starts', 40])

        # 5. Holdout n=10 seeds (161..170) at Omega 0.80, 0.90 + cheap scan + float64 polish
        seeds_10 = [161] if a.smoke else rng(161, 170)
        steps_ans = 61 if a.smoke else 800
        ref_steps = 40 if a.smoke else 2500
        pol_steps = 20 if a.smoke else 150
        for om in ([0.80] if a.smoke else [0.80, 0.90]):
            for s in seeds_10:
                tasks.append(S('--omegas', om, '--seeds', s, '--methods', 'vortex', '--auto',
                               '--scan-steps', steps_ans, '--refine-steps', ref_steps,
                               '--polish-steps', pol_steps, '--polish-nx', 64 if a.smoke else 96,
                               '--polish-f64', '--adaptive-tol', '--spread', '--rescue',
                               '--out-dir', f'{out}_ansatz'))
                if not a.smoke:
                    tasks.append(S('--omegas', om, '--seeds', s, '--methods', 'vra',
                                   '--out-dir', f'{out}_vra'))

        # Select best softvra weight from q1_softtune instead of hardcoding 0.5
        if not a.smoke:
            def tuned_soft_phase():
                import numpy as np
                best_sw, best_key = 0.5, None
                for sw in (0.1, 0.5, 1.0, 5.0):
                    files = glob.glob(os.path.join(f'{out}_softtune', f'sw{sw:g}', 'softvra_om0.80_*.json'))
                    if len(files) < 3:
                        continue
                    rows = [json.load(open(f)) for f in files]
                    gaps = [r['gap_percent'] for r in rows]
                    key = (-sum(g <= 0.1 for g in gaps), float(np.median(gaps)))
                    if best_key is None or key < best_key:
                        best_sw, best_key = sw, key
                print(f'Selected calibrated soft-winding weight: {best_sw:g} (score {best_key})', flush=True)
                out_tasks = []
                for om in (0.80, 0.90):
                    for s in seeds_10:
                        out_tasks.append(S('--omegas', om, '--seeds', s, '--methods', 'softvra',
                                           '--soft-weight', best_sw, '--soft-eps', 1e-5,
                                           '--out-dir', f'{out}_soft'))
                return out_tasks
            tasks.append(tuned_soft_phase)

        # Extra VRA starts (171..175) for empirical compute-matched multi-start blocks
        if not a.smoke:
            for om in (0.80, 0.90):
                for s in rng(171, 175):
                    tasks.append(S('--omegas', om, '--seeds', s, '--methods', 'vra',
                                   '--out-dir', f'{out}_vra'))

        # 6. High-beta precision fix (beta=200) + strong anisotropy ellipticity test (gamma_y=2.0, L=9)
        if not a.smoke:
            for s in rng(161, 166):
                tasks.append(S('--omegas', 0.80, '--seeds', s, '--methods', 'vortex', '--auto',
                               '--beta', 200, '--scan-steps', 800, '--refine-steps', 2500,
                               '--polish-steps', 150, '--polish-nx', 96, '--polish-f64',
                               '--adaptive-tol', '--spread', '--rescue',
                               '--out-dir', f'{out}_beta200'))
                for ell_flag, sub in (([], 'g2_ellip'), (['--no-ellip'], 'g2_noell')):
                    tasks.append(S('--omegas', 0.85, '--seeds', s, '--methods', 'vortex', '--auto',
                                   '--gamma-y', 2.0, '--inter', 9, '--nx', 96, '--score-n', 192, '--n-min', 0,
                                   '--polish-steps', 150, '--polish-nx', 96, '--polish-f64',
                                   '--steps', 2001, '--spread', '--rescue',
                                   *ell_flag, '--out-dir', f'{out}_{sub}'))

    # ------------------------------------------------------------ OPTION 1: PARAMETRIC
    if 'parametric' in want:
        seeds_p = [161] if a.smoke else rng(161, 165)
        steps_p = 41 if a.smoke else 4001
        eval_oms = [0.68, 0.80] if a.smoke else [0.60, 0.63, 0.64, 0.65, 0.66, 0.67, 0.68, 0.70, 0.80, 0.85, 0.90]
        for s in seeds_p:
            tasks.append([PY, 'parametric_vortex.py', '--seed', s, '--steps', steps_p,
                          '--free-steps-mult', 1.0 if a.smoke else 6.8,
                          '--nx', 48 if a.smoke else 64, '--eval-omegas', *map(str, eval_oms),
                          '--use-vra', '--out-dir', f'{out}_parametric'])

    # ------------------------------------------------------------ OPTION 2: INVERSE
    if 'inverse' in want:
        seeds_i = [161] if a.smoke else rng(161, 165)
        steps_i = 41 if a.smoke else 3001
        oms_i = [0.80] if a.smoke else [0.80, 0.90]
        for om in oms_i:
            for s in seeds_i:
                tasks.append([PY, 'inverse_vortex.py', '--omega', om, '--seed', s,
                              '--steps', steps_i, '--noise-level', 0.03,
                              '--soft-eps', 1e-5, '--out-dir', f'{out}_inverse'])

    # ------------------------------------------------------------ OPTION 3: HYBRID / HARD
    if 'hybrid' in want:
        seeds_h = [161] if a.smoke else rng(161, 163)
        steps_h = 41 if a.smoke else 1501
        for s in seeds_h:
            tasks.append([PY, 'hybrid_hard_regime.py', '--omega', 1.05, '--beta', 200,
                          '--lambda4', 0.05, '--N-list', *(['10', '12'] if a.smoke else ['10', '12', '14', '16']),
                          '--cg-starts', 2 if a.smoke else 8, '--cg-max-iter', 10000,
                          '--ref-starts', 0 if a.smoke else 40, '--steps', steps_h, '--seed', s,
                          '--out-dir', f'{out}_hybrid'])
            if not a.smoke:
                tasks.append([PY, 'hybrid_hard_regime.py', '--omega', 0.85, '--beta', 100,
                              '--gamma-y', 2.0, '--inter', 9, '--nx', 96, '--score-n', 192, '--lambda4', 0.0,
                              '--N-list', '0', '1', '2', '3', '4',
                              '--cg-starts', 8, '--cg-max-iter', 10000, '--ref-starts', 40,
                              '--steps', steps_h, '--seed', s, '--out-dir', f'{out}_hybrid'])
    return tasks


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--smoke', action='store_true', help='fast sanity run of all pipelines')
    p.add_argument('--dry', action='store_true', help='print commands only')
    p.add_argument('--hours', type=float, default=12.0)
    p.add_argument('--only', nargs='+', choices=['part_a', 'parametric', 'inverse', 'hybrid'])
    a = p.parse_args()

    os.makedirs('logs', exist_ok=True)
    tasks = build_tasks(a)
    print(f'Total tasks queued: {len(tasks)}')
    if a.dry:
        for i, t in enumerate(tasks, 1):
            print(f'{i:3d}: {"<callable>" if callable(t) else " ".join(map(str, t))}')
        return

    t0 = time.time()
    log = open(os.path.join('logs', 'q1_run.txt'), 'a', encoding='utf-8')
    queue = list(tasks)
    i = 0
    while queue:
        cmd = queue.pop(0)
        if callable(cmd):
            if time.time() - t0 <= a.hours * 3600:
                extra = list(cmd())
                queue = extra + queue
            continue
        i += 1
        if time.time() - t0 > a.hours * 3600:
            print(f'Time budget reached after {i-1} tasks.')
            break
        s_cmd = [str(x) for x in cmd]
        label = ' '.join(s_cmd[1:9])
        t1 = time.time()
        code = subprocess.run(s_cmd, stdout=log, stderr=subprocess.STDOUT).returncode
        log.flush()
        print(f'[{i}/{i + len(queue)}] {"OK" if code == 0 else f"FAILED({code})"} ({time.time()-t1:.1f}s): {label}', flush=True)
    log.close()
    print('Done. Run: python analyze_q1.py' + (' --smoke' if a.smoke else ''))


if __name__ == '__main__':
    main()

"""Master batch for the paper (about 13 hours, three parallel streams; no new work starts after 12.5 h). One command:

    python run_final.py              the whole batch, then the summary
    python run_final.py --smoke      a 3-minute dry run of the pipeline (do this first)
    python run_final.py --dry        print every command without running anything
    python run_final.py --hours 8    stop starting new work after 8 hours

Finished runs are skipped, so stopping and restarting is safe. Everything is saved in
outputs\\fin4_*. Seeds 161 and above have never been used for any design decision.
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
PY = sys.executable
p = argparse.ArgumentParser()
p.add_argument('--hours', type=float, default=12.5, help='stop starting new work after this long (hours)')
p.add_argument('--dry', action='store_true')
p.add_argument('--smoke', action='store_true')
a = p.parse_args()
os.makedirs('logs', exist_ok=True)
T0 = time.time()
OUT = r'outputs\smoke' if a.smoke else r'outputs\fin4'

if not (a.dry):
    import torch
    if not torch.cuda.is_available() and not a.smoke:
        sys.exit('GPU not visible. Close this window, open a new PowerShell and try again.')


def S(*args):
    return [PY, 'suite.py', *map(str, args)]


def M(*args):
    return [PY, 'main_stage0.py', *map(str, args)]


def rng(lo, hi):
    return list(range(lo, hi + 1))


STEPS = {0.68: 2001, 0.80: 2001, 0.85: 3001, 0.90: 3001}
SEEDS = {0.68: rng(161, 165), 0.80: rng(161, 165), 0.85: rng(161, 164), 0.90: rng(161, 163)}
if a.smoke:
    STEPS = {0.68: 61}
    SEEDS = {0.68: [161]}

# ---------------------------------------------------------------- stream 1: ansatz (GPU)
stream1 = []
for om in ([0.68] if a.smoke else [0.80, 0.85, 0.90, 0.68]):
    for s in SEEDS[om]:
        stream1.append(S('--omegas', om, '--seeds', s, '--methods', 'vortex', '--auto', '--steps', STEPS[om],
                         '--spread', '--rescue', '--out-dir', OUT + '_ansatz'))
if not a.smoke:
    # ablations at Omega 0.80 with N = 8 (the full model at N = 8 comes from the scans above)
    for s in rng(161, 165):
        for flags in (['--spread', '--rescue', '--no-ellip'], ['--spread', '--freeze-cores'],
                      ['--spread'], ['--rescue'], []):
            stream1.append(S('--omegas', 0.80, '--seeds', s, '--methods', 'vortex', '--N', 8, '--steps', 2001,
                             *flags, '--out-dir', OUT + '_ablate'))
    # cheap scan: short training for every N, then train only the winner
    for om, seeds in ((0.80, rng(161, 164)), (0.85, rng(161, 163))):
        for s in seeds:
            stream1.append(S('--omegas', om, '--seeds', s, '--methods', 'vortex', '--auto', '--scan-steps', 800,
                             '--refine-steps', 3000 if om > 0.8 else 2500, '--spread', '--rescue',
                             '--out-dir', OUT + '_cheap'))
else:
    stream1.append(S('--omegas', 0.68, '--seeds', 161, '--methods', 'vortex', '--N', 3, '--steps', 61,
                     '--spread', '--no-ellip', '--out-dir', OUT + '_ablate'))
    stream1.append(S('--omegas', 0.68, '--seeds', 161, '--methods', 'vortex', '--auto', '--scan-steps', 40,
                     '--refine-steps', 40, '--spread', '--out-dir', OUT + '_cheap'))

# ---------------------------------------------------- stream 2: baselines on the same seeds (GPU)
stream2 = []
if not a.smoke:
    for s in rng(161, 165):          # starting models for VRA (Omega 0, then 0.5)
        pre05 = rf'outputs\stage0\model_om0.500_vra1_seed{s}_nx64_st5001_pre.pkl'
        if not os.path.exists(pre05):
            stream2.append(M('--omega', 0, '--seed', s, '--lr', 0.004, '--steps', 5001, '--nx', 64,
                             '--tag', 'pre', '--no-vra', '--no-plot'))
            stream2.append(M('--omega', 0.5, '--seed', s, '--lr', 0.004, '--steps', 5001, '--nx', 64,
                             '--tag', 'pre', '--vra', '--no-plot', '--init-from',
                             rf'outputs\stage0\model_om0.000_vra0_seed{s}_nx64_st5001_pre.pkl'))
for om in ([0.68] if a.smoke else [0.80, 0.85, 0.90, 0.68]):
    for s in SEEDS[om]:
        base = ['--omegas', om, '--seeds', s, '--out-dir', OUT + '_base']
        steps = ['--steps', 61] if a.smoke else []
        if not a.smoke:
            stream2.append(S(*base, '--methods', 'vra'))
        stream2.append(S(*base, *steps, '--methods', 'controlvra'))
        stream2.append(S(*base, *steps, '--methods', 'softvra', '--soft-weight', 1))
        stream2.append(S(*base, *steps, '--methods', 'softvra', '--soft-weight', 1, '--soft-positions'))
if not a.smoke:
    stream2.append([PY, 'kong_released.py', '--omegas', 0.68, 0.80, 0.85, 0.90, '--out-dir', OUT + '_kong'])

    # VRA tuning on OLD seeds, then the best setting on fresh seeds
    TUNE = {'lr0.002': ['--vra-lr', 0.002], 'lr0.008': ['--vra-lr', 0.008], 'switch2000': ['--vra-switch', 2000],
            'switch4000': ['--vra-switch', 4000], 'mult2': ['--vra-mult', 2], 'steps10001': ['--steps', 10001]}
    for om in (0.80, 0.90):
        for name, flags in TUNE.items():
            stream2.append(S('--omegas', om, '--seeds', 112, 114, 116, '--methods', 'vra', *flags,
                             '--out-dir', OUT + f'_tune\\{name}'))

    def tuned_phase():
        """Pick the best tuning setting per speed (most successes, then smallest median gap), run it on fresh seeds."""
        import numpy as np
        for om, seeds in ((0.80, rng(161, 165)), (0.90, rng(161, 163))):
            best, best_key = None, None
            for name, flags in TUNE.items():
                gaps = [json.load(open(f))['gap_percent'] for f in
                        glob.glob(os.path.join(OUT + '_tune', name, f'vra_om{om:.2f}_*.json'))]
                if len(gaps) < 3:
                    continue
                key = (-sum(g <= 0.1 for g in gaps), float(np.median(gaps)))
                if best_key is None or key < best_key:
                    best, best_key = name, key
            if best is None:
                continue
            print(f'tuned VRA at omega {om}: best setting {best}, tuning score {best_key}', flush=True)
            for s in seeds:
                yield S('--omegas', om, '--seeds', s, '--methods', 'vra', *TUNE[best],
                        '--out-dir', OUT + f'_tuned\\om{om:.2f}_{best}')
    stream2.append(tuned_phase)

# ------------------------------------- stream 3: classical solver (CPU) and the other settings
stream3 = []
if not a.smoke:
    for om in (0.68, 0.80, 0.85, 0.90):                 # classical success rate and time on YOUR computer
        stream3.append([PY, 'make_refs.py', '--omegas', om, '--starts', 24, '--out', 'refs_timing.json'])
    stream3.append([PY, 'make_refs.py', '--beta', 200, '--omegas', 0.8, '--starts', 24])
    stream3.append([PY, 'make_refs.py', '--gamma-y', 1.2, '--omegas', 0.8, '--starts', 24])
    stream3.append([PY, 'make_refs.py', '--beta', 50, '--omegas', 0.8, '--starts', 24])

# other settings (GPU, in stream 2 after everything above): pretraining, then all methods on 3 seeds
SETTINGS = [('beta50', ['--beta', 50]), ('beta200', ['--beta', 200]), ('gamma1.2', ['--gamma-y', 1.2])]
if not a.smoke:
    for name, flags in SETTINGS:
        sd = rf'outputs\stage0_{name}'
        for s in rng(161, 163):
            if not os.path.exists(rf'{sd}\model_om0.500_vra1_seed{s}_nx64_st5001_pre.pkl'):
                stream2.append(M('--omega', 0, '--seed', s, '--lr', 0.004, '--steps', 5001, '--nx', 64, '--tag', 'pre',
                                 '--no-vra', '--no-plot', '--out-dir', sd, *flags))
                stream2.append(M('--omega', 0.5, '--seed', s, '--lr', 0.004, '--steps', 5001, '--nx', 64, '--tag', 'pre',
                                 '--vra', '--no-plot', '--init-from', rf'{sd}\model_om0.000_vra0_seed{s}_nx64_st5001_pre.pkl',
                                 '--out-dir', sd, *flags))
            for m in ('vra', 'controlvra'):
                stream2.append(S('--omegas', 0.80, '--seeds', s, '--methods', m, *flags, '--start-dir', sd,
                                 '--out-dir', OUT + f'_other_{name}'))
            stream3.append(S('--omegas', 0.80, '--seeds', s, '--methods', 'vortex', '--auto', '--steps', 2001,
                             '--spread', '--rescue', *flags, '--out-dir', OUT + f'_other_{name}'))

print_lock = threading.Lock()


def run_stream(name, tasks):
    log = open(rf'logs\final_{name}.txt', 'a', encoding='utf-8')
    queue = list(tasks)
    i = 0
    while queue:
        task = queue.pop(0)
        if callable(task):                        # a task that produces more tasks
            if time.time() - T0 < a.hours * 3600 and not a.dry:
                queue = list(task()) + queue
            continue
        i += 1
        label = ' '.join(map(str, task[1:9]))
        if a.dry:
            with print_lock:
                print(f'[{name}] {i}: {" ".join(map(str, task))}')
            continue
        if time.time() - T0 > a.hours * 3600:
            with print_lock:
                print(f'[{name}] time budget used up: skipping the rest ({len(queue) + 1} tasks)', flush=True)
            break
        start = time.time()
        code = subprocess.run([str(x) for x in task], stdout=log, stderr=subprocess.STDOUT).returncode
        log.flush()
        with print_lock:
            print(f'[{name}] {i} {"ok" if code == 0 else f"FAILED ({code})"} after {time.time() - start:.0f} s: {label}',
                  flush=True)
    log.close()


threads = [threading.Thread(target=run_stream, args=(n, t))
           for n, t in (('stream1', stream1), ('stream2', stream2), ('stream3', stream3)) if t]
for t in threads:
    t.start()
for t in threads:
    t.join()
if not a.dry:
    print('\nAll done. Now run:  python analyze_final.py' + (' --smoke' if a.smoke else ''))

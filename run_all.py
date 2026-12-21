"""One command runs the whole batch (two parallel streams) and then the analysis.

    python run_all.py

Finished runs are skipped, so you can stop it and start it again at any time.
"""
import os
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
DRY = '--dry' in sys.argv
os.chdir(HERE)
os.makedirs('logs', exist_ok=True)

if not DRY:
    import torch
    if not torch.cuda.is_available():
        sys.exit('GPU not visible. Close this window, open a new PowerShell and try again.')


def ansatz(*args):
    return [PY, 'ansatz.py', *map(str, args)]


def main_stage0(*args):
    return [PY, 'main_stage0.py', *map(str, args)]


SEEDS = list(range(141, 147))
stream1 = [
    # blind scan of the vortex number, Omega 0.80
    ansatz('--omegas', 0.80, '--seeds', *SEEDS, '--methods', 'vortex', '--N', 5, 6, 7, 8, 9,
           '--steps', 2001, '--spread', '--rescue', '--out-dir', r'outputs\final_a_vortex080'),
    # free-network control with VRA
    ansatz('--omegas', 0.80, '--seeds', *SEEDS, '--methods', 'controlvra',
           '--out-dir', r'outputs\final_e_control080'),
    # Omega 0.68, first half of the seeds
    ansatz('--omegas', 0.68, '--seeds', 141, 142, 143, '--methods', 'vortex', '--N', 2, 3, 4, 5, 6,
           '--steps', 2001, '--spread', '--rescue', '--out-dir', r'outputs\final_c1_vortex068'),
]

stream2 = []
for s in SEEDS:                      # starting models for VRA
    pre0 = rf'outputs\stage0\model_om0.000_vra0_seed{s}_nx64_st5001_pre.pkl'
    pre05 = rf'outputs\stage0\model_om0.500_vra1_seed{s}_nx64_st5001_pre.pkl'
    if not os.path.exists(pre05):
        stream2.append(main_stage0('--omega', 0, '--seed', s, '--lr', 0.004, '--steps', 5001,
                                   '--nx', 64, '--tag', 'pre', '--no-vra', '--no-plot'))
        stream2.append(main_stage0('--omega', 0.5, '--seed', s, '--lr', 0.004, '--steps', 5001,
                                   '--nx', 64, '--tag', 'pre', '--vra', '--no-plot',
                                   '--init-from', pre0))
stream2 += [
    ansatz('--omegas', 0.80, '--seeds', *SEEDS, '--methods', 'vra', '--out-dir', r'outputs\final_b_vra080'),
    ansatz('--omegas', 0.68, '--seeds', *SEEDS, '--methods', 'vra', '--out-dir', r'outputs\final_d_vra068'),
    ansatz('--omegas', 0.68, '--seeds', 144, 145, 146, '--methods', 'vortex', '--N', 2, 3, 4, 5, 6,
           '--steps', 2001, '--spread', '--rescue', '--out-dir', r'outputs\final_c2_vortex068'),
]


def run_stream(name, commands):
    log = open(rf'logs\{name}.txt', 'a', encoding='utf-8')
    for i, cmd in enumerate(commands, 1):
        label = ' '.join(cmd[1:6])
        if DRY:
            print(f'[{name}] {i}/{len(commands)}: {" ".join(cmd)}')
            continue
        start = time.time()
        code = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
        log.flush()
        status = 'ok' if code == 0 else f'FAILED (code {code})'
        print(f'[{name}] {i}/{len(commands)} {status} after {time.time() - start:.0f} s: {label}', flush=True)
    log.close()


threads = [threading.Thread(target=run_stream, args=('stream1', stream1)),
           threading.Thread(target=run_stream, args=('stream2', stream2))]
for t in threads:
    t.start()
for t in threads:
    t.join()

if not DRY:
    print('\nAll runs finished. Summary:\n')
    subprocess.run([PY, 'analyze.py'])

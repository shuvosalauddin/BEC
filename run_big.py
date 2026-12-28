"""Big batch (about 4 hours): blind choice of N at four rotation speeds, against VRA and a control.

    python run_big.py

Two streams run at the same time. Finished runs are skipped, so you can stop it and
start it again. Results: outputs\\fin2_*  and  summary_big.txt
Seeds 151 and above have never been used for any design choice.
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


def scan(omega, seeds, out, steps=2001):
    """Blind scan of N with the stopping rule (no reference used)."""
    return ansatz('--omegas', omega, '--seeds', *seeds, '--methods', 'vortex', '--auto',
                  '--steps', steps, '--spread', '--rescue', '--out-dir', out)


S6 = list(range(151, 157))
S3 = [151, 152, 153]

stream1 = [
    scan(0.80, S6, r'outputs\fin2_s1_080'),
    scan(0.85, S3, r'outputs\fin2_s1_085', steps=3001),
    scan(0.90, [151], r'outputs\fin2_s1_090', steps=3001),
]

stream2 = []
for s in S6:                         # starting models for VRA
    pre0 = rf'outputs\stage0\model_om0.000_vra0_seed{s}_nx64_st5001_pre.pkl'
    pre05 = rf'outputs\stage0\model_om0.500_vra1_seed{s}_nx64_st5001_pre.pkl'
    if not os.path.exists(pre05):
        stream2.append(main_stage0('--omega', 0, '--seed', s, '--lr', 0.004, '--steps', 5001,
                                   '--nx', 64, '--tag', 'pre', '--no-vra', '--no-plot'))
        stream2.append(main_stage0('--omega', 0.5, '--seed', s, '--lr', 0.004, '--steps', 5001,
                                   '--nx', 64, '--tag', 'pre', '--vra', '--no-plot', '--init-from', pre0))
stream2 += [
    ansatz('--omegas', 0.80, '--seeds', *S6, '--methods', 'vra', '--out-dir', r'outputs\fin2_vra'),
    ansatz('--omegas', 0.68, '--seeds', *S6, '--methods', 'vra', '--out-dir', r'outputs\fin2_vra'),
    ansatz('--omegas', 0.85, '--seeds', *S3, '--methods', 'vra', '--out-dir', r'outputs\fin2_vra'),
    ansatz('--omegas', 0.90, '--seeds', *S3, '--methods', 'vra', '--out-dir', r'outputs\fin2_vra'),
    scan(0.68, S6, r'outputs\fin2_s2_068'),
    ansatz('--omegas', 0.68, '--seeds', *S6, '--methods', 'controlvra', '--out-dir', r'outputs\fin2_ctrl'),
    ansatz('--omegas', 0.85, '--seeds', *S3, '--methods', 'controlvra', '--out-dir', r'outputs\fin2_ctrl'),
    scan(0.90, [152, 153], r'outputs\fin2_s2_090', steps=3001),
]


def run_stream(name, commands):
    log = open(rf'logs\{name}_big.txt', 'a', encoding='utf-8')
    for i, cmd in enumerate(commands, 1):
        label = ' '.join(cmd[1:8])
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
    with open('summary_big.txt', 'w', encoding='utf-8') as f:
        subprocess.run([PY, 'analyze.py', 'fin2'], stdout=f)
    print('\nAll runs finished. Summary (also saved in summary_big.txt):\n')
    print(open('summary_big.txt', encoding='utf-8').read())

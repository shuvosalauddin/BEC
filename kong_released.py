"""Run Kong et al.'s RELEASED code (github.com/kongzhizhong/VRA) as published and score it
on our fine grid, so "Kong as released" can sit in the same table as everything else.

Put the downloaded repository in a folder called VRA next to this file, then:

    python kong_released.py --omegas 0.68 0.80 0.85 0.90

What we change in their main.py (nothing else): the rotation speed (the file hard-codes it and
ignores --omega), the path of the saved starting model, the plots (switched off), and one line
that saves the final model so it can be scored. Their learning rate, seed, grid, loss and the
VRA schedule are untouched. Their code is deterministic (fixed seed, saved start), so each
speed needs one run.
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import json
import re
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import suite  # noqa: E402  (scoring and references)

p = argparse.ArgumentParser()
p.add_argument('--omegas', type=float, nargs='+', default=[0.68, 0.80, 0.85, 0.90])
p.add_argument('--repo', default=os.path.join(HERE, 'VRA'))
p.add_argument('--pkl', default='2d_0.pkl', help='their saved starting model inside the repo')
p.add_argument('--steps', type=int, default=5001)
p.add_argument('--out-dir', default=os.path.join(HERE, 'outputs', 'fin4_kong'))
a = p.parse_args()
a.repo = os.path.abspath(a.repo)
a.out_dir = os.path.abspath(a.out_dir)
os.makedirs(a.out_dir, exist_ok=True)


class Net(nn.Module):
    """Same layers as their Net, only so that their saved model can be loaded here."""

    def forward(self, X):
        x = torch.sin(self.linearIn(X))
        for layer in self.linear:
            x = torch.sin(layer(x))
        return torch.tanh(self.linearOut(x))


def patched_source():
    src = open(os.path.join(a.repo, 'main.py'), encoding='utf-8').read().replace('\r\n', '\n')
    n0 = len(src)
    for old, new in [
        ("o_min = 0.5", "o_min = float(os.environ['KONG_OMEGA'])"),
        ("o_max = 0.5", "o_max = float(os.environ['KONG_OMEGA'])"),
        ("torch.load('~/2d_0.pkl', weights_only=False)",
         "torch.load(os.environ['KONG_PKL'], weights_only=False, map_location=device)\n"
         "    model1.device = device\n"
         "    model1 = model1.to(device)"),
        ("def plot_3D(", "def _plots_switched_off("),
        ("plot_3D(model, params, step, num)", "pass"),
        ("plot_3D(model1, params, 0, 0)", "pass"),
        ("train1(model1, device, params, optimizer1, scheduler1, startTime, 1, 5001)",
         "train1(model1, device, params, optimizer1, scheduler1, startTime, 1, int(os.environ['KONG_STEPS']))\n"
         "    torch.save(model1, os.environ['KONG_OUT'])"),
    ]:
        if old not in src:
            sys.exit(f'Their main.py has changed: cannot find  {old}')
        src = src.replace(old, new)
    if 'import os' not in src:
        src = 'import os\n' + src
    return src, n0


src, _ = patched_source()
patched = os.path.join(a.repo, 'main_patched_for_scoring.py')
open(patched, 'w', encoding='utf-8').write(src)
device = torch.device('cpu')
h = 2 * suite.L / 128
g = -suite.L + h * np.arange(128)
X, Y = np.meshgrid(g, g)

for omega in a.omegas:
    out_json = os.path.join(a.out_dir, f'kong_released_om{omega:.2f}_{a.pkl[:-4]}.json')
    if os.path.exists(out_json):
        print('already done:', out_json)
        continue
    model_path = os.path.join(a.out_dir, f'kong_model_om{omega:.2f}_{a.pkl[:-4]}.pkl')
    env = dict(os.environ, KONG_OMEGA=str(omega), KONG_PKL=os.path.join(a.repo, a.pkl),
               KONG_STEPS=str(a.steps), KONG_OUT=model_path)
    t0 = time.time()
    code = subprocess.run([sys.executable, 'main_patched_for_scoring.py'], cwd=a.repo, env=env).returncode
    seconds = time.time() - t0
    if code != 0 or not os.path.exists(model_path):
        print(f'FAILED at omega {omega} (exit code {code})')
        continue
    model = torch.load(model_path, map_location=device, weights_only=False)
    model.device = device
    model = model.to(device)
    pts = np.stack([X.ravel(), Y.ravel(), np.full(X.size, omega)], axis=1)
    with torch.no_grad():
        out = model(torch.from_numpy(pts).float()).numpy().astype(float)
    # their released code uses +Omega*Lz (mirror image of the paper); conjugating psi converts it
    psi = np.conj((out[:, 0] + 1j * out[:, 1]).reshape(128, 128))
    energy, count, _, _, centers, _ = suite.score_psi(psi, omega)
    ref = suite.ref_for(omega)
    result = {'method': 'kong_released', 'omega': omega, 'seed': 111, 'N': None, 'energy': energy,
              'gap_percent': 100 * (energy - ref['energy']) / ref['energy'], 'n_vortices': count,
              'centers': centers, 'seconds': seconds, 'steps': a.steps, 'beta': 100.0, 'gamma_y': 1.0,
              'pkl': a.pkl}
    json.dump(result, open(out_json, 'w'))
    print(f"Omega {omega}: energy {energy:.5f}  gap {result['gap_percent']:.3f}%  "
          f"vortices {count} (reference {ref['N']})  {seconds:.0f} s", flush=True)

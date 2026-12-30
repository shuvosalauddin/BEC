import os

# Conda environments that mix LLVM and Intel OpenMP runtimes can load both DLLs.
# Allow the process to run when this script's dependencies already provide the mixed runtime.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import csv
import json
import random
import shutil
import time

import matplotlib
matplotlib.use("Agg")  # save figures to file, no GUI window needed
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from scipy.ndimage import binary_fill_holes, label
from torch.autograd import grad
from torch.optim.lr_scheduler import StepLR

# Training steps at which to save visualization plots
fig_step = [100, 200, 300, 400, 500, 1000, 2000, 3000, 4000, 5000]

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT_DIR = os.path.join(PROJECT_DIR, 'outputs', 'stage0')

# --- Hyperparameter Parsing ---
parser = argparse.ArgumentParser(description='hyper parameters')
parser.add_argument('--d', type=int, default=4, help='Network depth')
parser.add_argument('--n', type=int, default=64, help='Network width')
parser.add_argument('--beta', type=float, default=100, help='Interaction strength beta')
parser.add_argument('--inter', type=float, default=6, help='Domain interval [-inter, inter]')
parser.add_argument('--nx', type=int, default=64, help='Sampling resolution')
parser.add_argument('--omega', type=float, default=0.9, help='Rotational frequency omega')
parser.add_argument('--gamma-y', type=float, default=1.0, help='Trap anisotropy gamma_y')
parser.add_argument('--steps', type=int, default=5001, help='Number of training steps')

# --- Stage-0 additions ---
parser.add_argument('--seed', type=int, default=111, help='Random seed')
parser.add_argument('--vra', dest='vra', action='store_true', default=True,
                    help='Use the virtual-rotation-acceleration curriculum (default: on)')
parser.add_argument('--no-vra', dest='vra', action='store_false',
                    help='Disable VRA: train at the true omega from step 0')
parser.add_argument('--init-from', type=str, default=None,
                    help='Warm start from a saved model_*.pkl (default: random weights)')
parser.add_argument('--lr', type=float, default=0.004, help='Initial learning rate')
parser.add_argument('--legacy-sign', action='store_true',
                    help='Use the old rotation sign (E + omega<Lz>), e.g. to match an old pickle')
parser.add_argument('--tag', type=str, default='', help='Extra string appended to output filenames')
parser.add_argument('--no-plot', action='store_true', help='Skip PNG plots (faster for sweeps)')
parser.add_argument('--log-path', type=str, default=None,
                    help='CSV file that per-run results get appended to')

parser.add_argument('--out-dir', type=str, default=DEFAULT_OUT_DIR,
                    help='Folder for all outputs')

args = parser.parse_args()
if args.steps < 1:
    parser.error('--steps must be at least 1')

# Seeds depend on --seed
random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
torch.cuda.manual_seed_all(args.seed)

RUN_TAG = f"om{args.omega:.3f}_vra{int(args.vra)}_seed{args.seed}_nx{args.nx}_st{args.steps}"
if args.lr != 0.004:
    RUN_TAG += f"_lr{args.lr:g}"
if args.legacy_sign:
    RUN_TAG += "_legacy"
if args.tag:
    RUN_TAG += f"_{args.tag}"

DATA_DIR = os.path.expanduser(args.out_dir)
PLOT_DIR = os.path.join(DATA_DIR, 'plots')
os.makedirs(PLOT_DIR, exist_ok=True)
LOG_PATH = os.path.expanduser(args.log_path) if args.log_path else os.path.join(DATA_DIR, 'results.csv')

# Use LaTeX text rendering only if LaTeX is actually installed
USE_TEX = shutil.which('latex') is not None and shutil.which('dvipng') is not None


# --- Physics & Helper Functions ---

def get_gradients(f, x):
    """Gradient of f with respect to x using automatic differentiation."""
    return grad(f, x, grad_outputs=torch.ones_like(f), create_graph=True)[0]


def V(X):
    """External harmonic potential V(x,y) = 0.5 * (x^2 + (gamma_y y)^2)."""
    return 0.5 * (X[:, 0] ** 2 + (args.gamma_y * X[:, 1]) ** 2)


# --- Model Architecture ---

class Net(torch.nn.Module):
    def __init__(self, params, device):
        super(Net, self).__init__()
        self.params = params
        self.device = device
        self.linearIn = nn.Linear(params["d"] + 1, params["width"])
        nn.init.xavier_normal_(self.linearIn.weight)
        nn.init.constant_(self.linearIn.bias, 0)

        self.linear = nn.ModuleList()
        for _ in range(params["depth"]):
            layer = nn.Linear(params["width"], params["width"])
            nn.init.xavier_normal_(layer.weight)
            nn.init.constant_(layer.bias, 0)
            self.linear.append(layer)

        self.linearOut = nn.Linear(params["width"], params["dd"])
        nn.init.xavier_normal_(self.linearOut.weight)
        nn.init.constant_(self.linearOut.bias, 0)

    def forward(self, X):
        X = X.to(self.device)
        x = torch.sin(self.linearIn(X))
        for layer in self.linear:
            x = torch.sin(layer(x))
        return torch.tanh(self.linearOut(x))


# --- Evaluation: density, plots, vortices ---

def density_grid(model, params, n):
    """Normalized density |psi|^2 on an n x n grid, plus the coordinate axes."""
    x = np.linspace(-params["interval"], params["interval"], n)
    y = np.linspace(-params["interval"], params["interval"], n)
    X, Y = np.meshgrid(x, y)
    Z = np.full_like(X, params["z_in"])
    pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
    pts = torch.from_numpy(pts).float()

    model.eval()
    with torch.no_grad():
        out = model(pts)
        sq = (out ** 2).sum(dim=1)
        dA = (x[1] - x[0]) * (y[1] - y[0])
        density = (sq / (sq.sum() * dA)).cpu().numpy().reshape(n, n)
    model.train()
    return x, y, density


def plot_density(model, params, step, num, centers=()):
    """Saves a plot of the wave function density."""
    if args.no_plot:
        return

    plt.rcParams.update({
        "text.usetex": USE_TEX,
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "font.size": 20,
    })

    x, y, density = density_grid(model, params, 400)
    L = params["interval"]

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.set_aspect('equal', adjustable='box')
    mesh = ax.pcolormesh(x, y, density, cmap='gist_rainbow', shading='auto')
    ax.set_xticks([-L, 0, L])
    ax.set_yticks([-L, 0, L])
    fig.colorbar(mesh, ax=ax)
    for cx, cy, _ in centers:
        ax.plot(cx, cy, 'kx', markersize=8)
    ax.set_xlabel(r'$x$', fontsize=30, labelpad=-5)
    ax.set_ylabel(r'$y$', fontsize=30, labelpad=-5)

    path = os.path.join(PLOT_DIR, f'exam_{RUN_TAG}_{num}_{step}.png')
    plt.savefig(path, bbox_inches='tight')
    plt.close(fig)


def winding_number(model, params, center, radius=0.3, n_pts=64):
    """Integer winding of the phase around a small loop centered on `center`."""
    theta = np.linspace(0, 2 * np.pi, n_pts, endpoint=False)
    xs = center[0] + radius * np.cos(theta)
    ys = center[1] + radius * np.sin(theta)
    pts = np.stack([xs, ys, np.full_like(xs, params["z_in"])], axis=1)
    model.eval()
    with torch.no_grad():
        out = model(torch.from_numpy(pts).float())
    model.train()
    phase = torch.atan2(out[:, 1], out[:, 0]).cpu().numpy()
    phase = np.unwrap(np.concatenate([phase, phase[:1]]))
    return int(round((phase[-1] - phase[0]) / (2 * np.pi)))


def count_vortices(model, params, density_floor=0.05):
    """
    Heuristic vortex count and positions:
      1. find low-density holes enclosed by the condensate (the outer
         region around the cloud is excluded);
      2. keep the holes that have a nonzero phase winding.
    Meant for comparing runs, not as a publication-grade detector.
    """
    x, y, density = density_grid(model, params, 300)
    low_mask = density < density_floor * density.max()
    holes = binary_fill_holes(~low_mask) & low_mask

    labeled, n_features = label(holes)
    confirmed = []
    for i in range(1, n_features + 1):
        ys_idx, xs_idx = np.where(labeled == i)
        cx, cy = float(x[xs_idx].mean()), float(y[ys_idx].mean())
        w = winding_number(model, params, (cx, cy))
        if w != 0:
            confirmed.append((round(cx, 3), round(cy, 3), w))

    merged = []
    for c in confirmed:
        if all(np.hypot(c[0] - m[0], c[1] - m[1]) > 0.4 for m in merged):
            merged.append(c)

    print(f"[{RUN_TAG}] vortex detector: {n_features} raw blobs -> "
          f"{len(confirmed)} winding-confirmed -> {len(merged)} after merging duplicates")
    return len(merged), merged


def log_result(final_energy, n_vortices, centers):
    log_path = LOG_PATH
    os.makedirs(os.path.dirname(log_path) or '.', exist_ok=True)
    new_file = not os.path.exists(log_path)
    with open(log_path, 'a', newline='') as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(['seed', 'omega', 'vra', 'legacy_sign', 'steps',
                             'final_energy', 'n_vortices', 'centers'])
        writer.writerow([args.seed, args.omega, int(args.vra), int(args.legacy_sign),
                         args.steps, final_energy, n_vortices, centers])


# --- Training Loop ---

def train(model, device, params, optimizer, scheduler, num, trainstep):
    L = params["interval"]
    x = np.linspace(-L, L, params["nx"])
    y = np.linspace(-L, L, params["ny"])
    X, Y = np.meshgrid(x, y)
    Z = np.full_like(X, params["z_in"])
    pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
    X_train = torch.from_numpy(pts).float().to(device).requires_grad_(True)

    px = X_train[:, 0].detach()
    py = X_train[:, 1].detach()
    omega = params["omega"]
    dA = (x[1] - x[0]) * (y[1] - y[0])
    pot = V(X_train).detach()
    rot_sign = -1.0 if args.legacy_sign else 1.0

    total_start = time.time()
    last_log = total_start
    final_energy = None
    history = []

    for step in range(trainstep):
        optimizer.zero_grad()
        U = model(X_train)
        u, v = U[:, 0], U[:, 1]

        du = get_gradients(u, X_train)
        dv = get_gradients(v, X_train)
        u_x, u_y = du[:, 0], du[:, 1]
        v_x, v_y = dv[:, 0], dv[:, 1]

        rho = u ** 2 + v ** 2
        norm2 = torch.sum(rho) * dA

        # VRA: virtual rotation speed (omega^2 + 1) / 2 up to step 3001
        if args.vra and step <= 3001:
            speed = (omega ** 2 + 1) / 2
        else:
            speed = omega

        # <Lz> density: u * (x v_y - y v_x) - v * (x u_y - y u_x)
        lz = u * (px * v_y - py * v_x) - v * (px * u_y - py * u_x)

        kin = 0.5 * (u_x ** 2 + u_y ** 2 + v_x ** 2 + v_y ** 2)
        e_kin = torch.sum(kin) * dA / norm2
        e_pot = torch.sum(pot * rho) * dA / norm2
        e_int = torch.sum(0.5 * params["beta"] * rho ** 2) * dA / norm2 ** 2
        e_rot = -rot_sign * speed * torch.sum(lz) * dA / norm2

        loss = e_kin + e_pot + e_rot + e_int

        is_last = step == trainstep - 1
        if step % params["Writestep"] == 0 or is_last:
            now = time.time()
            print('[%s] Epoch: %d, Time: %.2f, Loss: %.4e, Rot: %.3e, Kin: %.3e, Pot: %.3e, Int: %.3e' %
                  (RUN_TAG, step, now - last_log, loss.item(), e_rot.item(),
                   e_kin.item(), e_pot.item(), e_int.item()))
            last_log = now
            true_e = (e_kin + e_pot + e_int - rot_sign * omega * torch.sum(lz) * dA / norm2).item()
            history.append((step, true_e))

        if step in fig_step:
            plot_density(model, params, step, num)

        if is_last:
            # Energy of the model as it is now, evaluated at the true omega
            true_rot = -rot_sign * omega * torch.sum(lz) * dA / norm2
            final_energy = (e_kin + e_pot + true_rot + e_int).item()
            break  # no further update, so the saved model matches this energy

        loss.backward()
        optimizer.step()
        scheduler.step()

    print('--------final energy: %.6e' % final_energy)
    print('Training cost %.1f seconds.' % (time.time() - total_start))
    return final_energy, history


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}"
          + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    params = {
        "d": 2,
        "dd": 2,
        "interval": args.inter,
        "nx": args.nx,
        "ny": args.nx,
        "width": args.n,
        "depth": args.d,
        "lr": args.lr,
        "beta": args.beta,
        "Writestep": 100,
        "step_size": 100,
        "gamma": 0.95,
        "omega": args.omega,
        "z_in": args.omega,
    }

    model = Net(params, device).to(device)
    if args.init_from:
        # torch.load runs pickled code: only load files you made yourself
        src = torch.load(args.init_from, map_location=device, weights_only=False)
        model.load_state_dict(src.state_dict())
        params["z_in"] = src.params.get("z_in", src.params["omega"])

    print(f"[{RUN_TAG}] init={args.init_from or 'random'} omega={args.omega} vra={args.vra} seed={args.seed}")
    print(params)

    optimizer = torch.optim.Adam(model.parameters(), lr=params["lr"])
    scheduler = StepLR(optimizer, step_size=params["step_size"], gamma=params["gamma"])

    t_run_start = time.time()
    final_energy, history = train(model, device, params, optimizer, scheduler, 1, args.steps)
    train_seconds = float(time.time() - t_run_start)

    torch.save(model, os.path.join(DATA_DIR, f'model_{RUN_TAG}.pkl'))
    n_vortices, centers = count_vortices(model, params)
    plot_density(model, params, args.steps - 1, 0, centers)

    x, y, density = density_grid(model, params, 300)
    np.savez_compressed(os.path.join(DATA_DIR, f'density_{RUN_TAG}.npz'),
                        x=x, y=y, density=density)
    result = {"omega": args.omega, "vra": args.vra, "seed": args.seed, "nx": args.nx,
              "steps": args.steps, "beta": args.beta, "energy": final_energy,
              "n_vortices": n_vortices, "centers": centers, "history": history,
              "seconds": train_seconds}
    with open(os.path.join(DATA_DIR, f'result_{RUN_TAG}.json'), 'w') as f:
        json.dump(result, f)
    print(f"[{RUN_TAG}] final_energy={final_energy:.6e}  n_vortices={n_vortices}  centers={centers}")
    log_result(final_energy, n_vortices, centers)


if __name__ == "__main__":
    main()

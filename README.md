# Rotating Bose–Einstein Condensate (BEC) Neural Solver — VortexNet

A PyTorch research framework for computing 2D rotating Bose–Einstein condensate (BEC) ground states and amortized parametric families across rotation speed $\Omega$ using an explicit **VortexNet** topological ansatz, benchmarked against Virtual Rotation Augmentation (VRA), soft-winding penalties, and a classical preconditioned conjugate-gradient (CG) solver.

## Overview

A rotating 2D interacting condensate is modeled at mean-field level by minimizing the dimensionless rotating-frame Gross–Pitaevskii energy functional:

$$
E[\psi] = \int \left[
\frac{1}{2}|\nabla\psi|^2
+ V(x,y)|\psi|^2
- \Omega\,\psi^* L_z \psi
+ \frac{1}{2}\beta|\psi|^4
\right] dx\,dy,
\qquad
\int |\psi|^2\,dx\,dy = 1,
$$

where $L_z = -i(x\partial_y - y\partial_x)$, $\Omega$ is the rotation frequency, $\beta$ is the repulsive interaction strength, and the trap potential is

$$
V(x,y) = \frac{1}{2}\left(x^2 + \gamma_y^2 y^2\right) + \lambda_4\left(x^2 + y^2\right)^2
$$

(with $\lambda_4 = 0$ for the standard harmonic trap and $\gamma_y$ controlling trap anisotropy).

### VortexNet Ansatz

Instead of asking an unconstrained MLP to discover phase singularities from scratch, **VortexNet** encodes quantized $+1$ vortices explicitly in a smooth product ansatz:

$$
\psi(x,y) = \exp\!\left(a + i b - c r^2\right) \prod_{k=1}^{N} \frac{w_k}{\sqrt{|w_k|^2 + \epsilon_k^2}},
\qquad
w_k = (z - z_k) + \mu_k\,\overline{(z - z_k)},
$$

where $(a, b)$ come from a smooth neural body, $c = e^{\log c} > 0$ sets the Gaussian envelope, $z_k$ are trainable vortex core positions, $\epsilon_k = e^{\log \epsilon_k} > 0$ regularizes each core singularity, and $|\mu_k| < 1$ allows elliptical vortex cores in anisotropic traps.

All models are evaluated on a fixed Fourier spectral grid (`128 × 128` by default) to compute energy gaps relative to classical reference states (`refs.json` / `refs_v2.json`) and signed vortex winding counts inside the condensate cloud.

## Key Modules (`BEC V2/`)

| File | Description |
| :--- | :--- |
| `suite.py` | Core test suite comparing VortexNet, VRA, controls, soft-winding baselines, ablations, and optional float64 L-BFGS polish. |
| `parametric_vortex.py` | Amortized parametric solver $\psi_\theta(x, y; \Omega)$ trained once over $[\Omega_{\min}, \Omega_{\max}]$ and evaluated zero-shot across unseen $\Omega$. |
| `hybrid_hard_regime.py` | Hard-regime testbed (strong anisotropy $\gamma_y \ge 1.8$, quartic trap $\lambda_4 > 0$, high $\beta$) and hybrid VortexNet $\to$ preconditioned CG polish. |
| `make_refs.py` | Classical multi-start preconditioned conjugate-gradient reference solver (no neural network). |
| `main_stage0.py` | Fixed-$\Omega$ baseline training and stage-0 VRA pretraining. |
| `kong_released.py` | Runner that scores the bundled Kong et al. VRA baseline (`BEC V2/VRA/`) on the same spectral grid. |
| `run_q1.py` | Master experiment runner covering Part A baselines plus `parametric` and `hybrid` pipelines. |
| `analyze_q1.py` | Aggregates JSON outputs into summary reports (`q1_report.txt`) and figures (`q1_summary.png`). |

## Installation

Requires Python 3 with:

```bash
pip install torch numpy scipy matplotlib
```

## Quick Start

Run commands from inside the `BEC V2/` directory:

```bash
cd "BEC V2"

# Verify the classical CG reference solver (beta = 0, exact E = 1)
python make_refs.py --self-test

# Print all planned benchmark commands without running
python run_q1.py --dry

# Fast end-to-end smoke check
python run_q1.py --smoke

# Run specific experiment groups
python run_q1.py --only part_a
python run_q1.py --only parametric
python run_q1.py --only hybrid

# Run the full suite (resumes by skipping completed outputs)
python run_q1.py

# Summarize results and generate plots
python analyze_q1.py
```

## Summary of Logged Results (`BEC V2/q1_report.txt`)

- **Fixed-$\Omega$ ground states ($\Omega = 0.80$, $\beta = 100$, $\gamma_y = 1$)** — success rate within 0.1% of reference energy:
  - VortexNet (cheap scan + float64 polish): `10/10` (`100%`)
  - VRA (single try): `4/15` (`27%`)
  - Soft winding (calibrated): `1/10` (`10%`)
  - Kong released (fixed): `0/1` (`0%`)
- **Strong anisotropy ($\gamma_y = 2.0$)**: VortexNet reached `6/6` (`100%`) both with elliptical cores (`mu`, median gap `0.0030%`) and without (`0.0042%`).
- **Amortized parametric solver (5 seeds)**: `param_vortex` achieved `65% ± 4%` per-seed pass rate with `0.027%` median energy gap (`8.4 ms`/$\Omega$ eval), compared to `param_free` at `45% ± 6%` and `0.098%` median gap (`5.2 ms`/$\Omega$ eval).
- **Fast rotation ($\Omega = 0.90$, $L = 6$ box)**: all methods scored `0%` in the logged $L = 6$ report, where edge-density warnings indicated the cloud approached the box boundary (motivating the larger $L = 8$ sweep experiments in progress).

## Third-Party Code

`BEC V2/VRA/` contains the reference implementation from Kong et al. ([github.com/kongzhizhong/VRA](https://github.com/kongzhizhong/VRA)), included strictly for baseline comparison via `kong_released.py`. That subdirectory remains subject to its original upstream terms.

## License

This project is licensed under the [MIT License](LICENSE).

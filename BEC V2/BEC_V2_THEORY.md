# BEC V2: Complete Theory and Terminology Guide

This document explains the physical problem, numerical equations, network
architectures, training terms, and output quantities used by BEC V2.

## 1. What the Project Solves

A Bose-Einstein condensate (BEC) is a dilute quantum gas in which a large
fraction of bosons occupy one macroscopic quantum state.  BEC V2 computes the
two-dimensional stationary ground state of a rotating, interacting condensate.
The unknown is the complex condensate wavefunction

\[
\psi(x,y) = u(x,y) + i v(x,y),
\qquad \rho(x,y)=|\psi(x,y)|^2.
\]

The phase of `psi` determines the condensate velocity and circulation.  The
density `rho` determines where bosons are located.  The wavefunction is
normalized over the full computational domain:

\[
\int |\psi|^2\,dx\,dy = 1.
\]

`u` and `v` are real arrays in the code.  The code commonly forms `rho` as
`u**2 + v**2`.

## 2. Gross-Pitaevskii Equation and Energy

The condensate is described at mean-field level by the Gross-Pitaevskii
equation (GPE).  In BEC V2, an equivalent variational statement is to minimize
the dimensionless rotating-frame energy functional

\[
E[\psi]=\int
\left[
\frac12(|\nabla\psi|^2)
+\frac12(x^2+\gamma_y^2y^2)|\psi|^2
-\Omega\,\psi^* L_z\psi
+\frac12\beta|\psi|^4
\right]dx\,dy.
\]

The terms are:

* **kinetic energy**: `0.5 * (|grad u|^2 + |grad v|^2)`;
* **external trap**: `0.5 * (x^2 + gamma_y^2 y^2) * rho`;
* **rotational term**: `-speed * lz`;
* **interaction energy**: `0.5 * beta * rho^2`.

The code therefore avoids the commonly written GPE time derivative and instead
optimizes the energy by gradient descent.  A stationary solution must make the
normalized energy stationary with respect to variations of `u` and `v`.

The `lz` term is

\[
L_z=-i(x\partial_y-y\partial_x),
\]

and the code computes

\[
L_z\rho\text{-weighted expectation}
=u(xv_y-yv_x)-v(xu_y-yu_x).
\]

The notation `lz` in `suite.py` and `parametric_vortex.py` is this
expectation quantity, not the differential operator alone.

## 3. Dimensionless Parameters

### Omega

`Omega` is the dimensionless angular frequency of the trap/container
rotation.  It is passed to the model and to the energy calculation.  Larger
Omega favors states with more angular momentum and usually more vortices.

In the parametric range

\[
\Omega_{\min}\leq\Omega\leq\Omega_{\max},
\]

the normalized input is

\[
\Omega_{\mathrm{norm}}
=\frac{\Omega-\Omega_{\rm mid}}{\Omega_{\rm half}},
\]

where

\[
\Omega_{\rm mid}=(\Omega_{\max}+\Omega_{\min})/2,\qquad
\Omega_{\rm half}=(\Omega_{\max}-\Omega_{\min})/2.
\]

Normalization prevents raw Omega scales from dominating MLP weights.

### beta

`BETA` is a dimensionless repulsive interaction strength:

\[
g=\beta
\]

in the code's convention.  Larger beta makes the condensate wider and makes
particle repulsion more important.  A reference and a model must use the same
beta to be directly comparable.

### gamma_y

`GAMMA_Y` multiplies y in the trap potential:

\[
V_{\rm trap}=\frac12(x^2+\gamma_y^2y^2).
\]

`gamma_y = 1` is isotropic.  Values larger than one make the trap stronger
and narrower along y.  The term is sometimes called the anisotropy ratio.

### L

`L` is the half-side length of the square domain `[-L,L] x [-L,L]`.
It is 6.0 by default.  The condensate must be small enough at the boundary that
the domain is not an active physical constraint.

## 4. Physical Length and Cloud Size

### Thomas-Fermi approximation

The Thomas-Fermi approximation neglects or reduces the kinetic term in the
bulk of a strong-interacting condensate.  It gives an approximate cloud radius
from

\[
R_{\rm TF}
\approx
\left(
\frac{2\sqrt{\beta/(\pi(1-\Omega^2))}}{}
\right)^{1/2}.
\]

More precisely, `suite.r_cloud(omega)` implements

```text
RTF = sqrt(2 * sqrt(beta / (pi * (1 - omega^2))))
```

This quantity is valid as a scale estimate, not as an exact boundary.

### Healing length

The healing length is the characteristic distance over which a condensate
recovers density around an obstacle or vortex core.  In this ansatz,
`eps_k` approximately controls the vortex-core smoothing length.  The code
parameterizes it as `eps = exp(log_eps)` so it remains positive.

## 5. Vortices and Topological Charge

A vortex is a density node around which the phase rotates by an integer
multiple of `2*pi`.  For a positive unit vortex:

\[
\psi \sim z-z_k,
\qquad z=x+iy.
\]

Moving once around the core changes the phase by `+2*pi`, giving winding
number `+1`.  The code labels a numerical winding cell only if it has positive
or negative integer charge.

### Winding number

The phase-winding score on every grid square is

\[
N_{\rm wind}
=\frac{1}{2\pi}
\sum_{\rm square}
\angle(e^{i(\phi_j-\phi_i)}).
\]

Each jump is unwrapped to its principal phase difference.  Positive values
identify vortices of positive circulation and negative values identify
opposite circulation.

### Vortex count

`evaluate_sweep` reports `n_vortices`, and `suite.score_psi` reports
`count`.  The value is the sum of signed winding charges, not merely the
number of positive cells.  A winding cell contributes only if a circle of radius
0.6 around the cell has density above 10% of the maximum density.  This filter
tries to exclude phase singularities outside the physical condensate cloud.

### Circulation

Circulation is the integral of phase velocity around a closed loop.  In units
of `2*pi`, a unit positive vortex gives circulation `+1`.  BEC V2 can also use
circulation as a soft constraint or diagnostic.

## 6. VortexNet Ansatz

The vortex ansatz in `ParamVortexNet` and `suite.VortexNet` is

\[
\psi(x,y)=
\exp\left(a-c(x^2+y^2)\right)
\exp(i\phi)
\prod_k
\frac{w_k}{\sqrt{|w_k|^2+\epsilon_k^2}}.
\]

This is a product ansatz:

* the smooth body supplies `a` and `phi`;
* the Gaussian term gives a positive density envelope;
* each factor supplies one regularized vortex core.

### Smooth body

The MLP `body` takes normalized `(x,y,Omega)` inputs for parametric models.
It outputs two values, which the code interprets as amplitude feature `a_body`
and phase feature `b`.  The body represents background shape and phase.

The free-network ansatz keeps this body and uses a tanh activation on both
outputs.  The vortex ansatz retains only the smooth body features and then
multiplies with explicit vortex factors.

### Gaussian envelope

The radial amplitude envelope is

\[
|\psi| \propto \exp(a-c r^2),
\qquad c=e^{\log c}.
\]

Therefore `log_c` is learned in log-space.  The exponent is always positive,
preventing an unbounded Gaussian with a negative width parameter.

For the parametric network, the final expression subtracts the maximum
amplitude before exponentiation:

\[
\operatorname{amp}=\exp(a-a_{\max}^{\rm detached}),
\]

so that the normalization later fixes the absolute scale.

### Complex vortex factor

The code defines

\[
w_k=
\begin{pmatrix}
dx+m_1 dx+m_2dy\\
dy+m_2 dx-m_1dy
\end{pmatrix},
\]

with

\[
dx=x-x_k,\qquad dy=y-y_k.
\]

The factor is

\[
f_k=\frac{w_{k,x}+i w_{k,y}}
{\sqrt{w_{k,x}^2+w_{k,y}^2+\epsilon_k^2}}.
\]

When `mu = 0`, it becomes a circular unit winding factor.  When `mu` is
nonzero, `w_k` maps the position relative to the core through an anisotropic
linear transformation, creating an elliptical core.

`mu` is constrained indirectly by

\[
m_{1,2}=\frac{0.9\,\mu_{1,2}}
{\sqrt{\mu_1^2+\mu_2^2+1}},
\]

so `m1` and `m2` remain in a bounded range.  The square root plus 1 also
avoids division by zero.

The regularization parameter `eps_k` does not replace the vortex.  It only
removes a pure singularity and keeps gradients finite.  At the exact center,
the factor tends to zero divided by a finite epsilon-scaled norm.

### Sunflower initialization

Initial vortex positions are arranged in a sunflower pattern:

\[
r_k=r_0\sqrt{\frac{k+0.5}{N}},\qquad
\theta_k=2.39996k+\mathrm{random\ offset}.
\]

The sunflower spacing distributes cores approximately uniformly in a disc.
`2.39996` is the golden-angle-like arrangement used to avoid a regular grid.
The parametric anchors are set from the cloud radius at maximum Omega.

## 7. Parametric VortexNet

The key difference from a fixed-rotation vortex network is

\[
(x_k,y_k,c)
\rightarrow
(x_k(\Omega),y_k(\Omega),c(\Omega)),
\]

while the core-regularization parameters $\epsilon_k = \exp(\log \epsilon_k)$ are
trainable per vortex but shared across $\Omega$ (not output by `core_net`).

In BEC V2, base positions are trainable, and `core_net` predicts their
Omega-dependent displacement:

\[
z_k(\Omega)=z_{k,\rm base}
+\operatorname{MLP}_k(\Omega_{\rm norm}),
\]

where the output is reshaped into `N x 2`.

The same core network returns a scalar feature for the envelope exponent:

\[
c(\Omega)
=e^{\log c+0.3\tanh(q_c(\Omega))}.
\]

The hyperbolic tangent limits the size of each Omega-dependent shift.

Only the core-network and base-position parameters use `core_lr`; all smooth
and scalar parameters use `lr`.  This two-group Adam setup allows vortex
trajectory parameters to train at a separate speed.

## 8. ParamFreeNet

`ParamFreeNet` has no explicit vortex factors.  It receives
`(x,y,Omega_norm)` and produces real and imaginary components:

\[
\psi_\theta(x,y,\Omega)
=u_\theta(x,y,\Omega)+iv_\theta(x,y,\Omega).
\]

It is "free" because its function space is controlled by the MLP rather than
by a prescribed vortex-factor product.

This comparison tests whether explicit vortex topology is valuable.  In the
reported sweep, `param_vortex` has substantially lower median energy gap than
`param_free`, although the free network is faster to train and evaluate.

## 9. Network Mechanics

### MLP

An MLP, or multilayer perceptron, applies affine maps and nonlinear activation
functions.  BEC V2 uses width 64, depth 4 as its default:

\[
h_{\ell+1}=\sigma(W_\ell h_\ell+b_\ell).
\]

The smooth `suite.Net` body uses sine activations in hidden layers.  The
parametric output of `ParamFreeNet` passes through tanh.  The vortex ansatz
does not apply tanh to the body output in the same way; it uses body features
as logarithmic amplitude and phase.

### Xavier initialization

Xavier/Glorot initialization scales random weights to keep signal variance
stable across a dense layer.  BEC V2 initializes the shared base network with
Xavier-normal weights.

### Tanh

Tanh is bounded between -1 and 1 and can reduce large changes.  It is used
as a hyperbolic-network activation and also for the Omega-dependent envelope
and free-network output.

### Sine activation

Sine hidden activations allow a network to represent periodic or oscillatory
features.  They are used in `Net.body`.

### Trainable parameters

A learnable parameter is an array stored by PyTorch and updated by
optimization.  Examples are:

* MLP weights and biases;
* `base_pos`;
* `core_net` weights;
* `log_eps`;
* `mu`;
* `log_c`.

### Zero-shot evaluation

Zero-shot means evaluating a trained parametric model at an Omega that was
not itself retrained separately.  It may still lie inside the Omega interval
seen during training.  The sweep is called "zero-shot" because it creates no
new optimization for those Omega values.

### Extrapolation versus interpolation

An evaluation Omega inside `[omega_min, omega_max]` is interpolation.  An
Omega outside the interval would be extrapolation and is not guaranteed to
work.  BEC V2 reports the training range and every evaluation Omega separately.

## 10. Training

### Strata and stratified Omega sampling

For each training step, the interval is divided into `batch_omegas` equal
segments.  One Omega value is sampled uniformly in each segment:

\[
\Omega_i\sim U[\Omega_i^{\rm edge},\Omega_{i+1}^{\rm edge}].
\]

This prevents random batching from overrepresenting one side of the range.
The final loss averages the losses at all sampled Omegas.

### Grid sampling

The base grid is a regular `nx x nx` mesh on `[-L,L]^2`.  Every batch uses a
small random shift on the order of half a grid spacing:

\[
(x,y)_{\rm new}=(x,y)_{\rm base}+s,\qquad
s_i\sim U[-h/2,h/2].
\]

This stratified shift is another regularization technique and also reduces
sensitivity to a fixed grid.

### Finite grid spacing

`h = 2L/(nx-1)` is the spacing of the training grid.  A 64 x 64 grid has
smaller spacing than a 48 x 48 grid and can better represent derivatives.

### Automatic differentiation

PyTorch `autograd.grad` computes exact numerical derivatives of the network
with respect to input coordinates.  `du/dx`, `du/dy`, `dv/dx`, and `dv/dy`
are obtained this way for the energy calculation instead of finite differences.

### Normalized energy loss

`suite.energy_on_training_grid` computes

\[
E_{\rm train}
=
\frac{\sum L_{\rm density}\,h^2}{\sum\rho\,h^2}
+
\frac{\beta}{2}
\frac{\sum\rho^2\,h^2}{(\sum\rho\,h^2)^2}.
\]

The first term is the trap-plus-kinetic-plus-rotation density integral divided
by particle number.  The denominator normalizes the state and removes arbitrary
wavefunction scale.  The interaction term also uses the particle-number
normalization.

### Adam

Adam is a first-order stochastic gradient optimizer that maintains moving
averages of first and second gradients.  BEC V2 uses:

* `lr` for body and scalar parameters;
* `core_lr` for base core positions and trajectory network.

Separate core learning is important because explicit vortex parameters have
different geometry and sensitivity from smooth MLP weights.

### Cosine annealing

The learning-rate scheduler follows a cosine schedule from `lr` to
`0.05*lr` over the requested steps.  This reduces step size near convergence.
The first scheduled parameter state is at the initial maximum, and later rates
decline smoothly.

### Loss backpropagation

`loss.backward()` propagates derivatives of the scalar mean energy through
every differentiable parameter and coordinate derivative.  `opt.step()` updates
the parameters.  `opt.zero_grad()` clears gradients between steps.

### VRA

VRA means virtual rotation augmentation or a virtual-rotation curriculum.
For `param_free` only, the first half of training can replace Omega in the
physical rotation term with

\[
\Omega_{\rm speed}=\frac{\Omega^2+1}{2}.
\]

The network input `om` remains the sampled Omega.  The extra variable `speed`
decouples the curriculum rotation strength from the conditioning argument.
VRA is intended to help the unstructured network discover rotation states.
The vortex ansatz does not use this special first-half curriculum.

## 11. Evaluation

### Fixed spectral grid

After training, `suite.evaluate` places the model on a fixed 128 x 128 grid
over `[-L,L]^2`.  A larger grid makes reported energy and vortex counts
consistent between methods.

### Fourier derivatives

Fourier derivatives use FFT multiplication in frequency space.  For a Fourier
transform `ft`, the code obtains the Laplacian as

\[
\nabla^2\psi
\leftrightarrow-(k_x^2+k_y^2)\hat\psi.
\]

The FFT method assumes periodic transforms of the selected grid, but the
domain is chosen large enough that the condensate is nearly zero at the edges.

### Spectral energy

`suite.score_psi` normalizes the evaluated state, transforms psi to Fourier
space, evaluates the Laplacian and angular momentum, and integrates the
physical energy density.

### Energy gap

For a reference energy `E_ref`,

\[
\mathrm{gap}(\%)=
100\frac{E_{\rm model}-E_{\rm ref}}{E_{\rm ref}}.
\]

A negative value is a model value lower than the reference and a positive
value is higher.  Because numerical references may differ slightly, BEC V2
also treats a 0.1% energy gap in the plots as a visual threshold.

### Reference

`refs.json` contains classical/reference solutions for fixed `(beta,gamma,Omega)`
combinations.  It stores at least reference energy and vortex number.  The
reference key is

\[
{\tt b<beta>\_g<gamma>\_o<omega>}
\]

For example, `b100_g1_o0.80` means beta 100, gamma 1, Omega 0.80.

If a reference is missing, the script records `NaN` gap and has no reference
vortex count.  The reference's absence must not be interpreted as model failure.

### Vortex count and topological transitions

As Omega increases, the ground state can change vortex number.  A plot of
model versus reference vortex count is a topological-transition measurement.
The state can exhibit the wrong energy while having the right count, or the
right count while having shifted or extra cores.

### State and density

The output `psi` is complex and its modulus squared is density.  Two states
can have nearly the same density but different phase structure.  A vortex
factor explicitly controls phase winding, while an unrestricted MLP must learn
it through the phase/real-imaginary representation.

## 17. Other BEC V2 Pipelines

The parametric script is one option in the larger BEC V2 study.  The other
major terms are listed below.

### Inverse problem

An inverse problem asks which physical parameters or hidden state produced an
observation.  In `inverse_vortex.py`, the observation is a noisy 64 x 64
density image `|psi|^2`; phase information is deliberately unavailable.
The network simultaneously recovers:

* the wavefunction,
* Omega,
* beta,
* and, with a vortex ansatz, vortex winding.

The inverse loss combines two terms:

\[
L_{\rm inv}=w_{\rm data}L_{\rm data}+w_{\rm pde}L_{\rm PDE}.
\]

The data term compares predicted and observed density.  The PDE term compares
the model to a normalized Gross-Pitaevskii eigenvalue equation:

\[
(H_{\Omega,\beta}-\mu)\psi=0.
\]

The chemical potential `mu` is the eigenvalue.  It is estimated from

\[
\mu=\frac{\langle\psi,H\psi\rangle}{\langle\psi,\psi\rangle}.
\]

The residual is zero for an exact eigenstate.  A density-only inverse problem
is ill-posed or ambiguous unless phase structure, topology, and the PDE jointly
select the solution.

### Chemical potential

In this context, the chemical potential is the energy cost of adding one
particle to the condensate.  In the nonlinear GPE, it is the eigenvalue
associated with the stationary state.  It should not be confused with the
`mu` ellipticity vector in the vortex ansatz.

### Parameter reparameterization

Inverse recovery keeps physical quantities positive and bounded.  Omega is
encoded through a sigmoid:

\[
\Omega=0.99\,\sigma(q_\Omega),
\]

and beta is encoded through an exponential:

\[
\beta=e^{q_\beta}.
\]

The sigmoid prevents Omega from reaching or exceeding the fixed upper bound
0.99.  The exponential prevents beta from becoming negative.

### Soft winding

A soft-winding baseline supplies an approximate topological constraint without
an exact vortex ansatz.  It adds a penalty for the mismatch between predicted
circulation and a target winding number.

The optional stronger variant also supplies the reference vortex positions.
These are oracle-like information: they test whether topology is the
missing ingredient rather than whether a method can discover topology blindly.

### Warm start

A warm start loads a previously trained model instead of initializing all
weights randomly.  BEC V2 can warm-start the Omega-0.5 VRA model and then
train it at another rotation.

### Stage 0

`main_stage0.py` creates fixed-Omega baseline models and diagnostics.  Its
`z_in`-style or Omega input is used by the network implementation.  Output
figures include density, vortex count, and phase-related measurements.

## 18. Hybrid Hard-Regime Terms

### Strong anisotropy

Strong anisotropy means `gamma_y >= 1.8` or similar, where the trap produces
different confinement in x and y.  Elliptic vortex cores can be represented
with the `mu` parameters.  The `--no-ellip` switch disables that degree of
freedom.

### Quartic trap

In `hybrid_hard_regime.py`, the potential becomes

\[
V(x,y)
=\frac12(x^2+\gamma_y^2y^2)
+\lambda_4(x^2+y^2)^2.
\]

`lambda4` is the quartic coefficient.  It is zero for the standard harmonic
trap and positive for an additional quartic confinement.  It changes the
equilibrium shape and can make convergence more difficult.

### Conjugate-gradient optimization

Conjugate gradient (CG) is an iterative optimizer for quadratic and
non-quadratic problems.  BEC V2's classical solver uses a nonlinear,
preconditioned conjugate-gradient method on a 128 x 128 complex wavefunction.

The preconditioner approximately solves

\[
z=(0.5K^2+\max(\mu,1))^{-1}r,
\]

in Fourier space, where `r` is the residual and `K^2=kx^2+ky^2`.

`cg_success_rate` reports how many random starts reach a state within 0.1%
of the best energy.  `cg_mean_iters` reports mean iterations for the random
starts, and `hybrid_cg_iters` reports iterations needed after initialization
from VortexNet.

### Hybrid VortexNet -> CG

A hybrid pipeline first uses a short VortexNet training scan to select a
vortex number and a lattice topology.  Its best state is then passed to CG
polish.  This combines neural topological initialization with classical
variational optimization.

## 19. Classical Baselines and Precision

### L-BFGS

L-BFGS is a limited-memory quasi-Newton optimizer.  It approximates curvature
and often reaches high precision after Adam.  BEC V2 uses L-BFGS as an optional
post-training polish.

### Float64 polish

Float64 stores twice as many binary digits as float32.  In a precision polish,
the network is promoted to double precision and evaluated on a finer grid.
This reduces discretization and floating-point error after the Adam stage.

### Soft winding penalty

The soft-winding penalty is a continuous term related to phase circulation.
It does not require exact vortex-factor boundaries.  The total loss becomes

\[
L_{\rm total}
=L_{\rm energy}
+w_{\rm soft}(C_{\rm predicted}-C_{\rm target})^2.
\]

### Compute-matched benchmark

A compute-matched benchmark gives competing methods similar wall-clock or
iteration budgets.  It prevents a method with many restarts from appearing
superior only because it consumed much more time.

### Holdout

A holdout seed or Omega is not used to tune or train the compared model.
Holdout evaluation measures generalization.  In BEC V2, fixed holdout seeds
and Omega values are used to estimate success rates over independent random
initializations.

## 12. Parametric-Sweep Outputs

For every Omega, `evaluate_sweep` writes:

* `omega`: evaluated rotation speed;
* `energy`: spectral model energy;
* `ref_energy`: classical reference energy, if available;
* `gap_percent`: relative energy gap;
* `n_vortices`: model vortex count inside the cloud;
* `ref_N`: reference vortex count;
* `eval_seconds`: wall time for the fixed-grid evaluation;
* `centers`: detected vortex centers and winding charges;
* `radii`: sorted radial distance of detected centers.

The saved JSON and `.pt` checkpoint enable reproducible comparison and later
analysis.  The `.pt` file stores PyTorch state values and is not an inference
format for a standalone runtime.

## 13. Important Name Aliases

Several names have historical or cross-file meanings:

* `z` in `suite.evaluate`, `model.forward`, and several helper signatures means
  the Omega/conditioning argument.  It does not mean a complex vortex
  coordinate in these APIs.
* `z_k` or `base_pos` in the vortex ansatz means a 2-D vortex position.
* `speed` can differ from `om` only during VRA.
* `om_norm` means normalized rotation and is always a network input.
* `omega` means the true physical rotation when passed to energy and scoring.
* `n_vortex` / `n_vortices` means maximum number of explicit factors in the
  ansatz or detected topological cells after phase evaluation.

## 14. Amortization

Training a fixed model separately at every Omega is expensive.  Amortization
means one network learns a family of solutions

\[
\{\psi_\theta(\cdot,\Omega):\Omega\in[\Omega_{\min},\Omega_{\max}]\}.
\]

The cost is reduced for subsequent Omega evaluations because no L-BFGS or
Adam optimization is performed during the sweep.  The capacity is shared across
the range, so the model may be less accurate than a separately trained
solution if the range is too large or the solution changes topology sharply.

## 15. Seed and Reproducibility

A random seed controls:

* sunflower anchor perturbations;
* vortex positions;
* Omega sampling;
* grid shifts;
* network initialization;
* NumPy and PyTorch random number generators.

The script does not add cross-process seeds beyond the provided seed.  The
reported success of a stochastic run should therefore be interpreted over
multiple seeds, not as a property of a single training path.

## 16. Precision and Numerical Stability

The model uses float32 in the standard run and float64 may be used by other
solutions in BEC V2.  Stability techniques include:

* normalization of Omega inputs;
* positive log-parameters for epsilon and c;
* bounded mu mapping;
* core regularization;
* detached subtraction of the maximum amplitude;
* domain and grid selection;
* reference-based energy comparison;
* separate core learning rate.

The denominator `norm = rho.sum*h*h` is formed by both numerical integration
and must remain positive.  The model should not collapse to a state at every
grid value of zero, because that gives no valid normalized condensate.

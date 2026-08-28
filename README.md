# Reproducing Figure 1: nonlinear space-time fractional equations

> Python code for reproducing the four spatial sections in **Figure 1(a-d)** from the manuscript  
> **D. O. Zhukov, V. N. Kalinin — _Nonlinear space--time fractional equations on an interval: exact kernel thresholds, matching small-time bounds, exponential scales, and Colombeau-type generalized solutions_.**

This repository provides a reproducible numerical example accompanying the paper. The script solves a finite-dimensional spectral Galerkin model with the `sin(u)` nonlinearity and generates the four panels of Figure 1 for different pairs of spatial and temporal fractional orders.

---

## What the paper studies

The paper considers a nonlinear fractional equation on an interval with homogeneous Dirichlet boundary conditions:

$$
D_{t,C}^{\beta}u + B_{\alpha}u = \lambda F(u),
\qquad
B_{\alpha}=\nu A^{\alpha/2}+\tau I,
\qquad
A=-\frac{d^2}{dx^2}.
$$

Here:

- $D_{t,C}^{\beta}$ is the Caputo derivative of order $\beta$ in time;
- $\alpha$ is the order of the spectral fractional spatial operator;
- $\beta$ is the temporal fractional order;
- $\nu$ and $\tau$ determine the linear part of the model;
- $\lambda$ controls the strength of the nonlinearity;
- the paper studies $F(u)=\sin u$ and the cubic approximation $F_3(u)=u-u^3/6$.

One of the central ideas of the paper is that the qualitative behavior of the problem changes as $\beta$ varies:

| Time regime | Main idea |
|---|---|
| $0<\beta<2$ | The initial-displacement propagator and the Duhamel/source propagator are distinct; exact kernel thresholds and results for solutions with singular initial data are obtained. |
| $\beta=2$ | A critical wave-type case appears: Dirac initial-displacement data no longer produce a standard locally bounded $L^2$ trajectory on a positive time interval. |
| $\beta>2$ | High spectral modes may grow exponentially; exponential scales, filtering, and Colombeau-type generalized solutions become natural. |

The paper also contains estimates for the spectral Galerkin approximation and a separate section with numerical diagnostic experiments. This repository reproduces **only Figure 1**, not all the theorems, tables, and tests from the paper.

---

## What Figure 1 shows

Figure 1 consists of four panels. Each panel shows spatial sections $u(x,t)$ on the interval $0\le x\le1$ at four time instants:

| Line style | Time |
|---|---:|
| solid | $t=0.05$ |
| dashed | $t=0.25$ |
| dash-dot | $t=0.75$ |
| dotted | $t=1.25$ |

### Four regimes

| Panel | `regime`               | $\alpha$ | $\beta$ | $\nu$ | $\tau$ | $\lambda$ |
| ----- | ---------------------- | -------: | ------: | ----: | -----: | --------: |
| **1a** | `subcritical`          |     1.50 |    0.80 | 0.080 |   0.15 |      1.00 |
| **1b** | `diffusion_wave`       |     2.00 |    1.40 | 0.060 |   0.10 |      1.00 |
| **1c** | `supercritical`        |     2.00 |    2.20 | 0.035 |   0.08 |      0.80 |
| **1d** | `strong_supercritical` |     2.50 |    2.60 | 0.020 |   0.06 |      0.70 |

Figures **1a-1b** use a Fejér sum as a finite-dimensional approximation of the delta function at $x_0=1/2$. Figures **1c-1d** use a smooth localized profile with `sigma = 0.05`.

---

## Numerical method used in this script

The script uses the Dirichlet sine basis

$$
\phi_n(x)=\sqrt{2}\sin(\pi n x),
$$

and approximates the solution using the first $N$ spectral modes.

The nonlinearity is evaluated at the physical nodes $x_r=r/(J+1)$, after which `sin(u)` is projected back onto the first $N$ sine modes. In time, the script uses **implicit piecewise-linear product integration** for the integral form of the fractional equation. The implicit equation at each time level is solved by Picard iteration.

Default parameters:

```text
N = 24       spectral sine-Galerkin modes
M = 2400     time intervals
J = 768      nonlinear projection nodes
T = 1.5      final time
x in [0, 1]
nonlinearity = sin(u)
Picard tolerance = 5e-13
```

This matches the size $N=24$ specified for Figure 1 in the paper; the current script uses a dense grid of `J=768` nodes for reprojection of the nonlinearity.

---

## Project structure

```text
.
├── make_figure1.py        # computation and generation of Figure 1a-1d
├── requirements.txt       # Python dependencies
├── input_solutions/       # cache of solution_*.npz files; created automatically
└── output/                # generated results; created automatically
```

After running the script, the following files appear in `output/`:

```text
Figure_1_legend.pdf
Figure_1a.pdf
Figure_1b.pdf
Figure_1c.pdf
Figure_1d.pdf
figure1_slices.csv
figure1_manifest.json
```

- `Figure_1a.pdf` ... `Figure_1d.pdf` — separate two-dimensional panels;
- `Figure_1_legend.pdf` — shared legend for all four panels;
- `figure1_slices.csv` — numerical values `(figure, regime, time, x, u)`;
- `figure1_manifest.json` — run parameters, regimes, line styles, and the list of output files.

---

## Quick start

### 1. Create a virtual environment

Linux / macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If `requirements.txt` is not used:

```bash
pip install numpy scipy matplotlib
```

### 3. Generate Figure 1

```bash
python make_figure1.py
```

On the first run, if no cache is available, all four regimes will be computed. The results are then saved to `input_solutions/`, allowing subsequent runs to proceed directly to PDF generation.

---

## Full recomputation without cache

```bash
python make_figure1.py --force-recompute
```

## Command-line parameters

To see all available options:

```bash
python make_figure1.py --help
```

Main options:

```text
--output PATH          directory for PDF/CSV/JSON files
--cache-dir PATH       directory containing solution_*.npz files
--force-recompute      ignore the existing cache
--n-modes N            number of spectral modes, default: 24
--n-steps M            number of time intervals, default: 2400
--n-nodes J            nodes for nonlinear reprojection, default: 768
--final-time T         final time, default: 1.5
--n-plot-points K      number of x-points used for plotting, default: 1201
```

---

# PdeFiniteDifferenceSolver

A modern C++20 finite-difference PDE solver library for **1D, 2D, and 3D** time-dependent PDEs across both `float` and `double`, built on [`LinearAlgebra`](submodules/LinearAlgebra) and [`ImVis`](submodules/imvis) with symmetric SIMD host and CUDA device kernels.

---

## Visual Showcase (`PdeViewer`)

| 1D Inviscid Burgers: WENO5-Z vs Central2 | 2D Wave Equation: Concentric Gaussian Ring |
| :---: | :---: |
| ![1D Burgers WENO5-Z vs Central2](docs/images/burgers_1d_comparison.png) | ![2D Wave Gaussian Ring](docs/images/wave_2d.png) |
| *Sharp shock capturing (`WENO5-Z`, blue) vs dispersive Gibbs oscillations (`Central2`, orange) with live L∞/L2 difference.* | *2D Wave equation (`Velocity-Verlet` + `Central2`) rendered as a GPU heatmap with contours and 3D surface.* |

| 2D Advection-Diffusion: ADI Scheme Comparison | 3D Parabolic Heat: Orthogonal Slices & GPU Volume |
| :---: | :---: |
| ![2D Advection-Diffusion ADI Comparison](docs/images/advdiff_2d_comparison.png) | ![3D Parabolic Heat Slice3D and VolShow](docs/images/heat_3d.png) |
| *Side-by-side `Hundsdorfer-Verwer ADI` vs `Douglas-Rachford ADI` with pointwise error heatmap.* | *3D Heat equation (`Douglas-Rachford ADI`) rendered with orthogonal `Slice3D` planes and ray-marched `VolShow`.* |

### Live Log2-Log2 Convergence Order Analysis
![Convergence Order Log2-Log2 Linear Regression](docs/images/convergence_order.png)
*Built-in **Convergence Order** tab measuring empirical temporal and spatial convergence rates across all 1D, 2D, and 3D PDEs with OLS linear regression slope `p` and `R^2` fit.*

### Animated Showcase (`--capture-gifs`)
| 1D Inviscid Burgers (Animated) | 2D Wave Equation (Animated) |
| :---: | :---: |
| ![1D Burgers WENO5-Z vs Central2 GIF](docs/images/burgers_1d_comparison.gif) | ![2D Wave Gaussian Ring GIF](docs/images/wave_2d.gif) |

| 2D Advection-Diffusion ADI (Animated) | 3D Parabolic Heat (Animated) |
| :---: | :---: |
| ![2D Advection-Diffusion ADI Comparison GIF](docs/images/advdiff_2d_comparison.gif) | ![3D Parabolic Heat Slice3D and VolShow GIF](docs/images/heat_3d.gif) |

---

## Supported PDEs
- **Parabolic (Heat / Diffusion)**: `ParabolicPde<Dim, Real, Provider>` — $u_t = D \Delta u$
- **1st-Order Hyperbolic (Linear Advection & Inviscid Burgers)**: `AdvectionPde<Dim, Real, Provider, FluxType>` — $u_t + \nabla \cdot f(u) = 0$
- **2nd-Order Hyperbolic (Wave)**: `WavePde<Dim, Real, Provider>` — $u_{tt} = c^2 \Delta u$ (with initial $u_0$ and $v_0$)
- **Advection-Diffusion**: `AdvectionDiffusionPde<Dim, Real, Provider>` — $u_t + a \cdot \nabla u = D \Delta u$

---

## Orthogonal Discretizations

### Spatial Schemes (`PdeSolver/Space/`)
| Category | Schemes | Notes |
| --- | --- | --- |
| **Diffusion / Wave** | `Central2`, `Central4` | `Central2` supports arbitrary uniform & stretched/non-uniform grids; `Central4` is SIMD-vectorized |
| **Advection (Linear & Burgers)** | `Upwind1`, `Central2`, `MusclTvd<Minmod \| VanLeer \| Superbee \| Mc>`, `Weno3`, `Weno5`, `Weno9` | WENO supports both **Jiang-Shu (`JS`)** and **Borges-Z (`Z`)** weighting |
| **Mixed / IMEX** | `SplitSpaceScheme<AdvScheme, DiffScheme>` | Combines any advection scheme with `Central2` or `Central4` diffusion |

### Time Integrators (`PdeSolver/Time/`)
| Family | Integrators |
| --- | --- |
| **Explicit Runge-Kutta** | `ExplicitEuler`, `Rk2`, `RungeKuttaRalston`, `Rk3`, `Rk4`, `RungeKuttaThreeEight`, `SspRk2`, `SspRk3` (Shu-Osher) |
| **Explicit Multistep** | `AdamsBashforth2/3/4` (`Ab2/3/4`, 1 RHS/step with RK4 startup), `Leapfrog` |
| **Adaptive (Explicit & Stiff)** | `RungeKuttaFehlberg45` (`Rkf45`, embedded 4/5), `Sdirk32Adaptive` (`StiffAdaptive32`, L-stable 3rd-order SDIRK3(2)) |
| **Space-Time (Hyperbolic)** | `LaxFriedrichs`, `LaxWendroff`, `MacCormack` (1D + Lie/Strang-split 2D/3D) |
| **Wave (2nd-Order)** | `ExplicitEulerWave`, `VelocityVerlet` (symplectic), `NewmarkBeta` (implicit, energy-conserving) |
| **Implicit Single-Step & Multistep** | `ImplicitEuler`, `TrapezoidalRule` (`CrankNicolson`), `ImplicitMidpoint`, variable-step `Bdf2`, `TrBdf2`, `ImBdf2`, `TrTrBdf3`, `ImImBdf3` (Alexander $\alpha$, 1 factorization/step), `RungeKuttaGaussLegendre4`, `AdamsMoulton2/3/4` (`Am2/3/4`), `RichardsonExtrapolation2/3` |
| **ADI (2D & 3D)** | `PeacemanRachfordAdi` (2D), `DouglasRachfordAdi` (2D/3D), `HundsdorferVerwerAdi` (2D/3D) |
| **IMEX (Advection-Diffusion)** | `ImexArk2` (ARS(2,2,2)), variable-step `ImexSbdf2` |

### Boundary Conditions & Grids (`PdeSolver/Core/`)
- **Per-face BCs**: `Periodic`, `Dirichlet`, `Neumann`, `Robin` ($\alpha u + \beta \partial_n u = g$), `Outflow` (arbitrary combinations per axis/face).
- **Grids**: `Grid<Dim, Real>::Periodic`, `Uniform`, or `FromCoordinates` (arbitrary non-uniform / stretched spacing).

---

## Non-Owning Solver API
`pde::Solver` never owns the solution field—it operates directly on caller-provided `LinearAlgebra` vectors/matrices/tensors or non-owning views (enabling zero-copy ping-pong stepping with `ImVis` and CUDA):

```cpp
#include <PdeSolver/PdeSolver.h>

const auto grid = pde::Grid2D<double>::Periodic(
    { .min = 0.0, .max = 1.0, .count = 64 },
    { .min = 0.0, .max = 1.0, .count = 64 });

const pde::ParabolicPde2D<double> problem {
    .grid = grid,
    .diffusion = 0.05,
    .bc = pde::BoundarySet2D<double>::Periodic()
};

auto u = pde::MakeField(grid, [](double x, double y) {
    return std::sin(2.0 * std::numbers::pi * x) * std::sin(2.0 * std::numbers::pi * y);
});

pde::Solver<decltype(problem), pde::Central2, pde::PeacemanRachfordAdi> solver(problem);
solver.Advance(u, pde::TimeGrid<double>::Uniform(0.0, 0.25, 40));
```

---

## Building & Running

```bash
git submodule update --init --recursive
cmake --preset clang-release   # or gcc-release
cmake --build --preset clang-release -j
ctest --test-dir cmake-build-clang-release --output-on-failure
```

### Applications
```bash
# Headless CLI benchmarks (heat1d, heat2d, heat3d, burgers1d, wave1d, advdiff1d, all)
./cmake-build-clang-release/apps/PdeCli all

# Interactive 1D / 2D / 3D ImVis viewer (per-PDE tabs, A vs B comparison, Convergence Order tab)
./cmake-build-clang-release/apps/PdeViewer

# Regenerate README screenshots offscreen (hidden OpenGL window, no GUI popup)
./cmake-build-clang-release/bin/PdeViewer --capture-docs docs/images

# Regenerate README animated GIFs offscreen (hidden OpenGL window, no GUI popup)
./cmake-build-clang-release/bin/PdeViewer --capture-gifs docs/images
```

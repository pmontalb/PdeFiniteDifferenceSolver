# PdeFiniteDifferenceSolver

A modern C++20 finite-difference PDE solver library for **1D, 2D, and 3D** time-dependent PDEs across both `float` and `double`, built on [`LinearAlgebra`](submodules/LinearAlgebra) and [`ImVis`](submodules/imvis) with symmetric SIMD host and CUDA device kernels.

## Supported PDEs
- **Parabolic (Heat / Diffusion)**: `ParabolicPde<Dim, Real, Provider>` ($u_t = D \Delta u$)
- **1st-Order Hyperbolic (Linear Advection & Inviscid Burgers)**: `AdvectionPde<Dim, Real, Provider, FluxType>` ($u_t + \nabla \cdot f(u) = 0$)
- **2nd-Order Hyperbolic (Wave)**: `WavePde<Dim, Real, Provider>` ($u_{tt} = c^2 \Delta u$, with initial $u_0$ and $v_0$)
- **Advection-Diffusion**: `AdvectionDiffusionPde<Dim, Real, Provider>` ($u_t + a \cdot \nabla u = D \Delta u$)

## Orthogonal Discretizations
- **Spatial schemes** (`PdeSolver/Space/`):
  - Diffusion / Wave: `Central2` (arbitrary uniform & non-uniform grids), `Central4`
  - Advection: `Upwind1`, `Central2`, `MusclTvd<Minmod|VanLeer|Superbee|Mc>`, `Weno3` / `Weno5` / `Weno9` (both **Jiang-Shu** and **Borges-Z** weighting)
  - Mixed IMEX: `SplitSpaceScheme<AdvectionScheme, DiffusionScheme>` (e.g. `Weno5Z` + `Central2`)
- **Time integrators** (`PdeSolver/Time/`):
  - Explicit RK: `ExplicitEuler`, `Rk2`, `Rk3`, `Rk4`, `SspRk2`, `SspRk3` (Shu-Osher)
  - Space-Time: `LaxFriedrichs`, `LaxWendroff`, `MacCormack`
  - Wave (2nd-order): `ExplicitEulerWave`, `VelocityVerlet` (symplectic), `NewmarkBeta` (implicit)
  - Implicit: `ImplicitEuler`, `TrapezoidalRule` (`CrankNicolson`), `ImplicitMidpoint`, variable-step `Bdf2`, `TrBdf2` / `ImBdf2`, `TrTrBdf3` / `ImImBdf3` (1 factorization per step across all stages)
  - ADI (2D/3D): `PeacemanRachfordAdi`, `DouglasRachfordAdi`, `HundsdorferVerwerAdi`
  - IMEX: `ImexArk2` (ARS(2,2,2)), variable-step `ImexSbdf2`
- **Boundary conditions**: `Periodic`, `Dirichlet`, `Neumann`, `Robin`, `Outflow` (arbitrary per-face combinations).

## Non-Owning Solver API
`pde::Solver` never owns the solution field — it operates directly on caller-provided `LinearAlgebra` vectors/matrices/tensors or non-owning views (enabling zero-copy ping-pong stepping with `ImVis`):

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

## Building & Running
```bash
git submodule update --init --recursive
cmake --preset gcc-release
cmake --build --preset gcc-release -j
ctest --test-dir cmake-build-gcc-release --output-on-failure

# Headless benchmarks
./cmake-build-gcc-release/apps/PdeCli all

# Interactive 1D / 2D / 3D ImVis viewer
./cmake-build-gcc-release/apps/PdeViewer
```

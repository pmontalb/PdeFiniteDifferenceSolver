#pragma once

#include "PdeSolver/Core/BoundaryCondition.h"
#include "PdeSolver/Core/Macros.h"

#include <LinearAlgebra.h>

#include <concepts>
#include <cstddef>

namespace pde::host::kernel
{
	// Packs u (length n, stride strideU) into uPadded[G .. G + n - 1] (where G = GhostCellsT) so stencil kernels run at stride 1,
	// then fills G low ghost cells [0 .. G - 1] and G high ghost cells [G + n .. G + n + G - 1] from interior.
	template<std::floating_point RealT, std::size_t GhostCellsT>
		requires (GhostCellsT >= 1)
	PDE_ALWAYS_INLINE void FillGhostCells1D(RealT* const __restrict uPadded, const RealT* const __restrict u, const std::size_t n, const std::size_t strideU,
										   const RealT hLow, const RealT hHigh, const BoundaryCondition<RealT>& lowBc, const BoundaryCondition<RealT>& highBc) noexcept
	{
		PDE_ASSUME(uPadded != nullptr && u != nullptr && n >= 2);

		// Copy interior line at stride 1 into the center of uPadded so all BC branches read unit-stride data.
		la::Copy(la::VectorView<RealT, la::host::defaultHostDomain>(uPadded + GhostCellsT, n),
				 la::VectorView<const RealT, la::host::defaultHostDomain, la::Dynamic, la::Dynamic>(u, n, strideU));

		const RealT* const __restrict interior = uPadded + GhostCellsT;

		// Low boundary ghost cells: k steps outward left of interior[0] into uPadded[GhostCellsT - k].
		switch (lowBc.type)
		{
			case BoundaryType::Periodic:
				for (std::size_t k = 1; k <= GhostCellsT; ++k)
				{
					// Reduce k % n first to avoid unsigned underflow, then % n in case k is a multiple of n.
					const auto src = (n - (k % n)) % n;
					uPadded[GhostCellsT - k] = interior[src];
				}
				break;
			case BoundaryType::Dirichlet:
				for (std::size_t k = 1; k <= GhostCellsT; ++k)
				{
					// Odd reflection around lowBc.value: (u_ghost + u_mirror) / 2 = lowBc.value (mirror clamped if k >= n).
					const auto mirror = (k < n) ? k : (n - 1);
					uPadded[GhostCellsT - k] = 2 * lowBc.value - interior[mirror];
				}
				break;
			case BoundaryType::Neumann:
				for (std::size_t k = 1; k <= GhostCellsT; ++k)
				{
					// Symmetric reflection with outward normal slope: (u_ghost - u_mirror) / (2 * k * hLow) = lowBc.value.
					const auto mirror = (k < n) ? k : (n - 1);
					uPadded[GhostCellsT - k] = interior[mirror] + 2 * static_cast<RealT>(k) * hLow * lowBc.value;
				}
				break;
			case BoundaryType::Robin:
				for (std::size_t k = 1; k <= GhostCellsT; ++k)
				{
					// Same as Neumann using normal derivative du/dn = (lowBc.value - alpha * u0) / beta at the boundary.
					const auto mirror = (k < n) ? k : (n - 1);
					const auto invBeta = 1 / lowBc.beta;
					uPadded[GhostCellsT - k] = interior[mirror] + 2 * static_cast<RealT>(k) * hLow * (lowBc.value - lowBc.alpha * interior[0]) * invBeta;
				}
				break;
			case BoundaryType::Outflow:
			default:
				for (std::size_t k = 1; k <= GhostCellsT; ++k)
					// Zero-order extrapolation clamping ghost cells to the boundary value interior[0].
					uPadded[GhostCellsT - k] = interior[0];
				break;
		}

		// High boundary ghost cells: k steps outward right of interior[n - 1] into uPadded[GhostCellsT + n - 1 + k].
		switch (highBc.type)
		{
			case BoundaryType::Periodic:
				for (std::size_t k = 1; k <= GhostCellsT; ++k)
				{
					// Wrap k - 1 into [0, n - 1] so ghost cells past n - 1 read from the start of the domain.
					const auto src = (k - 1) % n;
					uPadded[GhostCellsT + n - 1 + k] = interior[src];
				}
				break;
			case BoundaryType::Dirichlet:
				for (std::size_t k = 1; k <= GhostCellsT; ++k)
				{
					// Odd reflection around highBc.value: (u_ghost + u_mirror) / 2 = highBc.value (mirror clamped if k >= n).
					const auto mirror = (k < n) ? (n - 1 - k) : 0;
					uPadded[GhostCellsT + n - 1 + k] = 2 * highBc.value - interior[mirror];
				}
				break;
			case BoundaryType::Neumann:
				for (std::size_t k = 1; k <= GhostCellsT; ++k)
				{
					// Symmetric reflection with outward normal slope: (u_ghost - u_mirror) / (2 * k * hHigh) = highBc.value.
					const auto mirror = (k < n) ? (n - 1 - k) : 0;
					uPadded[GhostCellsT + n - 1 + k] = interior[mirror] + 2 * static_cast<RealT>(k) * hHigh * highBc.value;
				}
				break;
			case BoundaryType::Robin:
				for (std::size_t k = 1; k <= GhostCellsT; ++k)
				{
					// Same as Neumann using normal derivative du/dn = (highBc.value - alpha * u_{n-1}) / beta at the boundary.
					const auto mirror = (k < n) ? (n - 1 - k) : 0;
					const auto invBeta = 1 / highBc.beta;
					uPadded[GhostCellsT + n - 1 + k] = interior[mirror] + 2 * static_cast<RealT>(k) * hHigh * (highBc.value - highBc.alpha * interior[n - 1]) * invBeta;
				}
				break;
			case BoundaryType::Outflow:
			default:
				for (std::size_t k = 1; k <= GhostCellsT; ++k)
					// Zero-order extrapolation clamping ghost cells to the boundary value interior[n - 1].
					uPadded[GhostCellsT + n - 1 + k] = interior[n - 1];
				break;
		}
	}
}	 // namespace pde::host::kernel

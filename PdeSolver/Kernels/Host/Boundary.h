#pragma once

#include "PdeSolver/Core/BoundaryCondition.h"

#include <Utilities/Assert.h>

#include <concepts>
#include <cstddef>

namespace pde::host::kernel
{
	// Copies a 1D line u (length n, stride strideU) into uPadded[ghost .. ghost + n - 1]
	// and populates GhostCellsT ghost cells on each end according to lowBc and highBc.
	template<std::floating_point RealT, std::size_t GhostCellsT>
		requires (GhostCellsT >= 1)
	LA_ALWAYS_INLINE void FillGhostCells1D(RealT* const __restrict uPadded, const RealT* const __restrict u, const std::size_t n, const std::size_t strideU,
										   const RealT hLow, const RealT hHigh, const BoundaryCondition<RealT>& lowBc, const BoundaryCondition<RealT>& highBc) noexcept
	{
		LA_ASSUME(uPadded != nullptr && u != nullptr && n >= 2);

		if (strideU == 1)
		{
			for (std::size_t i = 0; i < n; ++i)
				uPadded[GhostCellsT + i] = u[i];
		}
		else
		{
			for (std::size_t i = 0; i < n; ++i)
				uPadded[GhostCellsT + i] = u[i * strideU];
		}

		const RealT* const __restrict interior = uPadded + GhostCellsT;

		// Low boundary ghost cells: uPadded[GhostCellsT - k] for k = 1 .. GhostCellsT
		switch (lowBc.type)
		{
			case BoundaryType::Periodic:
				for (std::size_t k = 1; k <= GhostCellsT; ++k)
				{
					const std::size_t src = (n - (k % n)) % n;
					uPadded[GhostCellsT - k] = interior[src];
				}
				break;
			case BoundaryType::Dirichlet:
				for (std::size_t k = 1; k <= GhostCellsT; ++k)
				{
					const std::size_t mirror = (k < n) ? k : (n - 1);
					uPadded[GhostCellsT - k] = RealT { 2 } * lowBc.value - interior[mirror];
				}
				break;
			case BoundaryType::Neumann:
				for (std::size_t k = 1; k <= GhostCellsT; ++k)
				{
					const std::size_t mirror = (k < n) ? k : (n - 1);
					uPadded[GhostCellsT - k] = interior[mirror] + RealT { 2 } * static_cast<RealT>(k) * hLow * lowBc.value;
				}
				break;
			case BoundaryType::Robin:
				for (std::size_t k = 1; k <= GhostCellsT; ++k)
				{
					const std::size_t mirror = (k < n) ? k : (n - 1);
					const RealT invBeta = RealT { 1 } / lowBc.beta;
					uPadded[GhostCellsT - k] = interior[mirror] + RealT { 2 } * static_cast<RealT>(k) * hLow * (lowBc.value - lowBc.alpha * interior[0]) * invBeta;
				}
				break;
			case BoundaryType::Outflow:
			default:
				for (std::size_t k = 1; k <= GhostCellsT; ++k)
					uPadded[GhostCellsT - k] = interior[0];
				break;
		}

		// High boundary ghost cells: uPadded[GhostCellsT + n - 1 + k] for k = 1 .. GhostCellsT
		switch (highBc.type)
		{
			case BoundaryType::Periodic:
				for (std::size_t k = 1; k <= GhostCellsT; ++k)
				{
					const std::size_t src = (k - 1) % n;
					uPadded[GhostCellsT + n - 1 + k] = interior[src];
				}
				break;
			case BoundaryType::Dirichlet:
				for (std::size_t k = 1; k <= GhostCellsT; ++k)
				{
					const std::size_t mirror = (k < n) ? (n - 1 - k) : 0;
					uPadded[GhostCellsT + n - 1 + k] = RealT { 2 } * highBc.value - interior[mirror];
				}
				break;
			case BoundaryType::Neumann:
				for (std::size_t k = 1; k <= GhostCellsT; ++k)
				{
					const std::size_t mirror = (k < n) ? (n - 1 - k) : 0;
					uPadded[GhostCellsT + n - 1 + k] = interior[mirror] + RealT { 2 } * static_cast<RealT>(k) * hHigh * highBc.value;
				}
				break;
			case BoundaryType::Robin:
				for (std::size_t k = 1; k <= GhostCellsT; ++k)
				{
					const std::size_t mirror = (k < n) ? (n - 1 - k) : 0;
					const RealT invBeta = RealT { 1 } / highBc.beta;
					uPadded[GhostCellsT + n - 1 + k] = interior[mirror] + RealT { 2 } * static_cast<RealT>(k) * hHigh * (highBc.value - highBc.alpha * interior[n - 1]) * invBeta;
				}
				break;
			case BoundaryType::Outflow:
			default:
				for (std::size_t k = 1; k <= GhostCellsT; ++k)
					uPadded[GhostCellsT + n - 1 + k] = interior[n - 1];
				break;
		}
	}
}	 // namespace pde::host::kernel

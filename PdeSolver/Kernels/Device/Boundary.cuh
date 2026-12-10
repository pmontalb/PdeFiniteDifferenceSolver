#pragma once

#include "PdeSolver/Core/BoundaryCondition.h"

#include <cstddef>

namespace pde::device::kernel
{
#ifdef __CUDACC__
	// Reads element at `i - dist` along a 1D line of length `n` with element stride `stride`,
	// synthesizing low-boundary ghost values on-the-fly when `i < dist` (matches host FillGhostCells1D).
	template<typename RealT>
	__device__ __forceinline__ RealT ReadStencilLeft1D(const RealT* const __restrict__ line, const std::size_t i, const std::size_t dist, const std::size_t n,
													   const std::size_t stride, const RealT hLow, const BoundaryCondition<RealT> lowBc) noexcept
	{
		if (i >= dist)
			return line[(i - dist) * stride];

		const auto g = dist - i;
		if (lowBc.type == BoundaryType::Periodic)
		{
			const auto wrapped = (n - (g % n)) % n;
			return line[wrapped * stride];
		}

		const auto mirrorIdx = (g < n) ? g : (n - 1);
		const auto uMirror = line[mirrorIdx * stride];
		const auto u0 = line[0];

		switch (lowBc.type)
		{
			case BoundaryType::Dirichlet: return 2 * lowBc.value - uMirror;
			case BoundaryType::Neumann: return uMirror + 2 * static_cast<RealT>(g) * hLow * lowBc.value;
			case BoundaryType::Outflow: return u0;
			case BoundaryType::Robin: return uMirror + (2 * static_cast<RealT>(g) * hLow / lowBc.beta) * (lowBc.value - lowBc.alpha * u0);
			case BoundaryType::Periodic:
			default: return u0;
		}
	}

	// Reads element at `i + dist` along a 1D line of length `n` with element stride `stride`,
	// synthesizing high-boundary ghost values on-the-fly when `i + dist >= n` (matches host FillGhostCells1D).
	template<typename RealT>
	__device__ __forceinline__ RealT ReadStencilRight1D(const RealT* const __restrict__ line, const std::size_t i, const std::size_t dist, const std::size_t n,
														const std::size_t stride, const RealT hHigh, const BoundaryCondition<RealT> highBc) noexcept
	{
		if (i + dist < n)
			return line[(i + dist) * stride];

		const auto g = (i + dist) - (n - 1);
		if (highBc.type == BoundaryType::Periodic)
		{
			const auto wrapped = (g - 1) % n;
			return line[wrapped * stride];
		}

		const auto mirrorIdx = (g < n) ? (n - 1 - g) : 0;
		const auto uMirror = line[mirrorIdx * stride];
		const auto uLast = line[(n - 1) * stride];

		switch (highBc.type)
		{
			case BoundaryType::Dirichlet: return 2 * highBc.value - uMirror;
			case BoundaryType::Neumann: return uMirror + 2 * static_cast<RealT>(g) * hHigh * highBc.value;
			case BoundaryType::Outflow: return uLast;
			case BoundaryType::Robin: return uMirror + (2 * static_cast<RealT>(g) * hHigh / highBc.beta) * (highBc.value - highBc.alpha * uLast);
			case BoundaryType::Periodic:
			default: return uLast;
		}
	}

	// Reads element at `i + (s - r)` for a symmetric stencil window of half-width `r`.
	template<typename RealT>
	__device__ __forceinline__ RealT ReadStencilWindow1D(const RealT* const __restrict__ line, const std::size_t i, const std::size_t s, const std::size_t r,
														 const std::size_t n, const std::size_t stride, const RealT hLow, const RealT hHigh,
														 const BoundaryCondition<RealT> lowBc, const BoundaryCondition<RealT> highBc) noexcept
	{
		if (s < r)
			return ReadStencilLeft1D(line, i, r - s, n, stride, hLow, lowBc);
		if (s > r)
			return ReadStencilRight1D(line, i, s - r, n, stride, hHigh, highBc);
		return line[i * stride];
	}
#endif
}	 // namespace pde::device::kernel

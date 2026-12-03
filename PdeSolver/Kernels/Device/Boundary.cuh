#pragma once

#include "PdeSolver/Core/BoundaryCondition.h"

#include <cstddef>

namespace pde::device::kernel
{
#ifdef __CUDACC__
	// Reads element at signed index `idx` along a 1D line of length `n` with element stride `stride`,
	// synthesizing ghost values on-the-fly for idx < 0 or idx >= n (matches host FillGhostCells1D).
	template<typename RealT>
	__device__ __forceinline__ RealT ReadStencil1D(const RealT* const __restrict__ line, const std::ptrdiff_t idx, const std::size_t n, const std::size_t stride,
												   const RealT hLow, const RealT hHigh, const BoundaryCondition<RealT> lowBc,
												   const BoundaryCondition<RealT> highBc) noexcept
	{
		const std::ptrdiff_t nSigned = static_cast<std::ptrdiff_t>(n);
		if (idx >= 0 && idx < nSigned)
			return line[static_cast<std::size_t>(idx) * stride];

		if (idx < 0)
		{
			if (lowBc.type == BoundaryType::Periodic)
			{
				const std::ptrdiff_t wrapped = ((idx % nSigned) + nSigned) % nSigned;
				return line[static_cast<std::size_t>(wrapped) * stride];
			}
			const std::size_t g = static_cast<std::size_t>(-idx);
			const std::size_t mirrorIdx = (g < n) ? g : (n - 1);
			const RealT uMirror = line[mirrorIdx * stride];
			const RealT u0 = line[0];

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

		if (highBc.type == BoundaryType::Periodic)
		{
			const std::ptrdiff_t wrapped = idx % nSigned;
			return line[static_cast<std::size_t>(wrapped) * stride];
		}
		const std::size_t g = static_cast<std::size_t>(idx - (nSigned - 1));
		const std::size_t mirrorIdx = (g < n) ? (n - 1 - g) : 0;
		const RealT uMirror = line[mirrorIdx * stride];
		const RealT uLast = line[(n - 1) * stride];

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
#endif
}	 // namespace pde::device::kernel

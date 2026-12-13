#pragma once

#include "PdeSolver/Core/BoundaryCondition.h"
#include "PdeSolver/Space/AdvectionSchemes.h"

#include <concepts>
#include <cstddef>

#ifdef PDE_USE_CUDA

namespace pde::device::kernel
{
	template<std::floating_point RealT, AdvectionFluxType FluxTypeT>
	void StepLaxFriedrichs1D(RealT* const __restrict uOut, const std::size_t strideOut,
							 const RealT* const __restrict uIn, const std::size_t strideIn,
							 const std::size_t n, const RealT hLow, const RealT hHigh,
							 const BoundaryCondition<RealT>& lowBc, const BoundaryCondition<RealT>& highBc,
							 const RealT velocity, const RealT dt) noexcept;

	template<std::floating_point RealT, AdvectionFluxType FluxTypeT>
	void StepLaxWendroff1D(RealT* const __restrict uOut, const std::size_t strideOut,
						   const RealT* const __restrict uIn, const std::size_t strideIn,
						   RealT* const __restrict uHalf,
						   const std::size_t n, const RealT hLow, const RealT hHigh,
						   const BoundaryCondition<RealT>& lowBc, const BoundaryCondition<RealT>& highBc,
						   const RealT velocity, const RealT dt) noexcept;

	template<std::floating_point RealT, AdvectionFluxType FluxTypeT>
	void StepMacCormack1D(RealT* const __restrict uOut, const std::size_t strideOut,
						  const RealT* const __restrict uIn, const std::size_t strideIn,
						  RealT* const __restrict uPred,
						  const std::size_t n, const RealT hLow, const RealT hHigh,
						  const BoundaryCondition<RealT>& lowBc, const BoundaryCondition<RealT>& highBc,
						  const RealT velocity, const RealT dt) noexcept;

#define PDE_EXTERN_ST(RealT, FluxT)                                                                                                           \
	extern template void StepLaxFriedrichs1D<RealT, FluxT>(RealT* const __restrict, const std::size_t, const RealT* const __restrict,         \
														   const std::size_t, const std::size_t, const RealT, const RealT,                    \
														   const BoundaryCondition<RealT>&, const BoundaryCondition<RealT>&,                  \
														   const RealT, const RealT) noexcept;                                                \
	extern template void StepLaxWendroff1D<RealT, FluxT>(RealT* const __restrict, const std::size_t, const RealT* const __restrict,           \
														 const std::size_t, RealT* const __restrict, const std::size_t, const RealT,          \
														 const RealT, const BoundaryCondition<RealT>&, const BoundaryCondition<RealT>&,       \
														 const RealT, const RealT) noexcept;                                                  \
	extern template void StepMacCormack1D<RealT, FluxT>(RealT* const __restrict, const std::size_t, const RealT* const __restrict,            \
														const std::size_t, RealT* const __restrict, const std::size_t, const RealT,           \
														const RealT, const BoundaryCondition<RealT>&, const BoundaryCondition<RealT>&,        \
														const RealT, const RealT) noexcept

	PDE_EXTERN_ST(float, AdvectionFluxType::Linear);
	PDE_EXTERN_ST(float, AdvectionFluxType::Burgers);
	PDE_EXTERN_ST(double, AdvectionFluxType::Linear);
	PDE_EXTERN_ST(double, AdvectionFluxType::Burgers);

#undef PDE_EXTERN_ST
}	 // namespace pde::device::kernel

#endif

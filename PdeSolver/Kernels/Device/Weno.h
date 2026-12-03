#pragma once

#include "PdeSolver/Core/BoundaryCondition.h"
#include "PdeSolver/Core/Grid.h"
#include "PdeSolver/Problems/AdvectionPde.h"
#include "PdeSolver/Space/AdvectionSchemes.h"

#include <Utilities/Assert.h>

#include <array>
#include <concepts>
#include <cstddef>

#ifdef PDE_USE_CUDA

namespace pde::device::kernel
{
	template<std::floating_point RealT, std::size_t OrderT, WenoWeighting WeightingT, AdvectionFluxType FluxTypeT = AdvectionFluxType::Linear, bool AccumulateT = false>
		requires (OrderT == 3 || OrderT == 5 || OrderT == 9)
	void ApplyWeno1D(RealT* const __restrict rhs, const RealT* const __restrict u, const Grid1D<RealT>& grid, const RealT velocity,
					 const BoundarySet1D<RealT>& bc) noexcept;

	template<std::floating_point RealT, std::size_t OrderT, WenoWeighting WeightingT, AdvectionFluxType FluxTypeT = AdvectionFluxType::Linear, bool AccumulateT = false>
		requires (OrderT == 3 || OrderT == 5 || OrderT == 9)
	void ApplyWeno2D(RealT* const __restrict rhs, const std::size_t ldRhs, const RealT* const __restrict u, const std::size_t ldU, const Grid2D<RealT>& grid,
					 const std::array<RealT, 2>& velocity, const BoundarySet2D<RealT>& bc) noexcept;

	template<std::floating_point RealT, std::size_t OrderT, WenoWeighting WeightingT, AdvectionFluxType FluxTypeT = AdvectionFluxType::Linear, bool AccumulateT = false>
		requires (OrderT == 3 || OrderT == 5 || OrderT == 9)
	void ApplyWeno3D(RealT* const __restrict rhs, const std::size_t strideColRhs, const std::size_t strideSliceRhs, const RealT* const __restrict u,
					 const std::size_t strideColU, const std::size_t strideSliceU, const Grid3D<RealT>& grid, const std::array<RealT, 3>& velocity,
					 const BoundarySet3D<RealT>& bc) noexcept;

#define PDE_EXTERN_WENO_123(RealT, OrderT, WeightT, FluxT, AccT)                                                                                                 \
	extern template void ApplyWeno1D<RealT, OrderT, WeightT, FluxT, AccT>(RealT* const __restrict, const RealT* const __restrict, const Grid1D<RealT>&,          \
																		  const RealT, const BoundarySet1D<RealT>&) noexcept;                                    \
	extern template void ApplyWeno2D<RealT, OrderT, WeightT, FluxT, AccT>(RealT* const __restrict, const std::size_t, const RealT* const __restrict,             \
																		  const std::size_t, const Grid2D<RealT>&, const std::array<RealT, 2>&,                  \
																		  const BoundarySet2D<RealT>&) noexcept;                                                 \
	extern template void ApplyWeno3D<RealT, OrderT, WeightT, FluxT, AccT>(RealT* const __restrict, const std::size_t, const std::size_t,                         \
																		  const RealT* const __restrict, const std::size_t, const std::size_t,                   \
																		  const Grid3D<RealT>&, const std::array<RealT, 3>&,                                     \
																		  const BoundarySet3D<RealT>&) noexcept

#define PDE_EXTERN_WENO_ORDER(RealT, OrderT)                                                                        \
	PDE_EXTERN_WENO_123(RealT, OrderT, WenoWeighting::JiangShu, AdvectionFluxType::Linear, false);                  \
	PDE_EXTERN_WENO_123(RealT, OrderT, WenoWeighting::JiangShu, AdvectionFluxType::Linear, true);                   \
	PDE_EXTERN_WENO_123(RealT, OrderT, WenoWeighting::Z, AdvectionFluxType::Linear, false);                         \
	PDE_EXTERN_WENO_123(RealT, OrderT, WenoWeighting::Z, AdvectionFluxType::Linear, true);                          \
	PDE_EXTERN_WENO_123(RealT, OrderT, WenoWeighting::JiangShu, AdvectionFluxType::Burgers, false);                 \
	PDE_EXTERN_WENO_123(RealT, OrderT, WenoWeighting::Z, AdvectionFluxType::Burgers, false)

	PDE_EXTERN_WENO_ORDER(float, 3);
	PDE_EXTERN_WENO_ORDER(float, 5);
	PDE_EXTERN_WENO_ORDER(float, 9);
	PDE_EXTERN_WENO_ORDER(double, 3);
	PDE_EXTERN_WENO_ORDER(double, 5);
	PDE_EXTERN_WENO_ORDER(double, 9);

#undef PDE_EXTERN_WENO_ORDER
#undef PDE_EXTERN_WENO_123
}	 // namespace pde::device::kernel

#else

namespace pde::device::kernel
{
	template<std::floating_point RealT, std::size_t OrderT, WenoWeighting WeightingT, AdvectionFluxType FluxTypeT = AdvectionFluxType::Linear, bool AccumulateT = false>
		requires (OrderT == 3 || OrderT == 5 || OrderT == 9)
	inline void ApplyWeno1D(RealT* const __restrict, const RealT* const __restrict, const Grid1D<RealT>&, const RealT, const BoundarySet1D<RealT>&) noexcept
	{
		assert(false && "CUDA is not enabled");
	}

	template<std::floating_point RealT, std::size_t OrderT, WenoWeighting WeightingT, AdvectionFluxType FluxTypeT = AdvectionFluxType::Linear, bool AccumulateT = false>
		requires (OrderT == 3 || OrderT == 5 || OrderT == 9)
	inline void ApplyWeno2D(RealT* const __restrict, const std::size_t, const RealT* const __restrict, const std::size_t, const Grid2D<RealT>&,
							const std::array<RealT, 2>&, const BoundarySet2D<RealT>&) noexcept
	{
		assert(false && "CUDA is not enabled");
	}

	template<std::floating_point RealT, std::size_t OrderT, WenoWeighting WeightingT, AdvectionFluxType FluxTypeT = AdvectionFluxType::Linear, bool AccumulateT = false>
		requires (OrderT == 3 || OrderT == 5 || OrderT == 9)
	inline void ApplyWeno3D(RealT* const __restrict, const std::size_t, const std::size_t, const RealT* const __restrict, const std::size_t, const std::size_t,
							const Grid3D<RealT>&, const std::array<RealT, 3>&, const BoundarySet3D<RealT>&) noexcept
	{
		assert(false && "CUDA is not enabled");
	}
}	 // namespace pde::device::kernel

#endif

namespace pde::device::kernel
{
	template<std::floating_point RealT, typename AdvSchemeT, AdvectionFluxType FluxTypeT = AdvectionFluxType::Linear, bool AccumulateT = false>
		requires isWenoScheme<AdvSchemeT>
	inline void ApplyAdvection1D(RealT* const __restrict rhs, const RealT* const __restrict u, const RealT* const __restrict, const Grid1D<RealT>& grid,
								 const RealT velocity, const BoundarySet1D<RealT>& bc) noexcept
	{
		ApplyWeno1D<RealT, AdvSchemeT::order, AdvSchemeT::weighting, FluxTypeT, AccumulateT>(rhs, u, grid, velocity, bc);
	}

	template<std::floating_point RealT, typename AdvSchemeT, AdvectionFluxType FluxTypeT = AdvectionFluxType::Linear, bool AccumulateT = false>
		requires isWenoScheme<AdvSchemeT>
	inline void ApplyAdvection2D(RealT* const __restrict rhs, const std::size_t ldRhs, const RealT* const __restrict u, const std::size_t ldU,
								 const RealT* const __restrict, const RealT* const __restrict, const Grid2D<RealT>& grid, const std::array<RealT, 2>& velocity,
								 const BoundarySet2D<RealT>& bc) noexcept
	{
		ApplyWeno2D<RealT, AdvSchemeT::order, AdvSchemeT::weighting, FluxTypeT, AccumulateT>(rhs, ldRhs, u, ldU, grid, velocity, bc);
	}

	template<std::floating_point RealT, typename AdvSchemeT, AdvectionFluxType FluxTypeT = AdvectionFluxType::Linear, bool AccumulateT = false>
		requires isWenoScheme<AdvSchemeT>
	inline void ApplyAdvection3D(RealT* const __restrict rhs, const std::size_t strideColRhs, const std::size_t strideSliceRhs, const RealT* const __restrict u,
								 const std::size_t strideColU, const std::size_t strideSliceU, const RealT* const __restrict, const RealT* const __restrict,
								 const RealT* const __restrict, const Grid3D<RealT>& grid, const std::array<RealT, 3>& velocity, const BoundarySet3D<RealT>& bc) noexcept
	{
		ApplyWeno3D<RealT, AdvSchemeT::order, AdvSchemeT::weighting, FluxTypeT, AccumulateT>(rhs, strideColRhs, strideSliceRhs, u, strideColU, strideSliceU, grid, velocity, bc);
	}
}	 // namespace pde::device::kernel

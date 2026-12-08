#pragma once

#include "PdeSolver/Core/BoundaryCondition.h"
#include "PdeSolver/Core/Grid.h"
#include "PdeSolver/Space/AdvectionSchemes.h"
#include "PdeSolver/Space/DiffusionSchemes.h"

#include <Utilities/Assert.h>

#include <array>
#include <concepts>
#include <cstddef>

#ifdef PDE_USE_CUDA

namespace pde::device::kernel
{
	namespace detail
	{
		template<typename RealT, typename AdvSchemeT, AdvectionFluxType FluxTypeT = AdvectionFluxType::Linear, bool AccumulateT = false>
		void ApplyAdvection1D(RealT* const __restrict rhs, const RealT* const __restrict u, const RealT* const __restrict dSpacingsX, const Grid1D<RealT>& grid,
							  const RealT velocity, const BoundarySet1D<RealT>& bc) noexcept;

		template<typename RealT, typename AdvSchemeT, AdvectionFluxType FluxTypeT = AdvectionFluxType::Linear, bool AccumulateT = false>
		void ApplyAdvection2D(RealT* const __restrict rhs, const std::size_t ldRhs, const RealT* const __restrict u, const std::size_t ldU,
							  const RealT* const __restrict dSpacingsX, const RealT* const __restrict dSpacingsY, const Grid2D<RealT>& grid,
							  const std::array<RealT, 2>& velocity, const BoundarySet2D<RealT>& bc) noexcept;

		template<typename RealT, typename AdvSchemeT, AdvectionFluxType FluxTypeT = AdvectionFluxType::Linear, bool AccumulateT = false>
		void ApplyAdvection3D(RealT* const __restrict rhs, const std::size_t strideColRhs, const std::size_t strideSliceRhs, const RealT* const __restrict u,
							  const std::size_t strideColU, const std::size_t strideSliceU, const RealT* const __restrict dSpacingsX,
							  const RealT* const __restrict dSpacingsY, const RealT* const __restrict dSpacingsZ, const Grid3D<RealT>& grid,
							  const std::array<RealT, 3>& velocity, const BoundarySet3D<RealT>& bc) noexcept;

#define PDE_EXTERN_ADV_SCHEME_123(RealT, SchemeT, FluxT, AccT)                                                                                                   \
	extern template void ApplyAdvection1D<RealT, SchemeT, FluxT, AccT>(RealT* const __restrict, const RealT* const __restrict, const RealT* const __restrict,    \
																	   const Grid1D<RealT>&, const RealT, const BoundarySet1D<RealT>&) noexcept;                 \
	extern template void ApplyAdvection2D<RealT, SchemeT, FluxT, AccT>(RealT* const __restrict, const std::size_t, const RealT* const __restrict,                \
																	   const std::size_t, const RealT* const __restrict, const RealT* const __restrict,          \
																	   const Grid2D<RealT>&, const std::array<RealT, 2>&,                                        \
																	   const BoundarySet2D<RealT>&) noexcept;                                                    \
	extern template void ApplyAdvection3D<RealT, SchemeT, FluxT, AccT>(RealT* const __restrict, const std::size_t, const std::size_t,                            \
																	   const RealT* const __restrict, const std::size_t, const std::size_t,                      \
																	   const RealT* const __restrict, const RealT* const __restrict,                             \
																	   const RealT* const __restrict, const Grid3D<RealT>&, const std::array<RealT, 3>&,         \
																	   const BoundarySet3D<RealT>&) noexcept

#define PDE_EXTERN_ADV_FOR_REAL(RealT)                                                                            \
	PDE_EXTERN_ADV_SCHEME_123(RealT, Upwind1, AdvectionFluxType::Linear, false);                                  \
	PDE_EXTERN_ADV_SCHEME_123(RealT, Upwind1, AdvectionFluxType::Linear, true);                                   \
	PDE_EXTERN_ADV_SCHEME_123(RealT, Upwind1, AdvectionFluxType::Burgers, false);                                 \
	PDE_EXTERN_ADV_SCHEME_123(RealT, Upwind1, AdvectionFluxType::Burgers, true);                                  \
	PDE_EXTERN_ADV_SCHEME_123(RealT, Central2, AdvectionFluxType::Linear, false);                                 \
	PDE_EXTERN_ADV_SCHEME_123(RealT, Central2, AdvectionFluxType::Linear, true);                                  \
	PDE_EXTERN_ADV_SCHEME_123(RealT, Central2, AdvectionFluxType::Burgers, false);                                \
	PDE_EXTERN_ADV_SCHEME_123(RealT, Central2, AdvectionFluxType::Burgers, true);                                 \
	PDE_EXTERN_ADV_SCHEME_123(RealT, MusclMinmod, AdvectionFluxType::Linear, false);                              \
	PDE_EXTERN_ADV_SCHEME_123(RealT, MusclMinmod, AdvectionFluxType::Linear, true);                               \
	PDE_EXTERN_ADV_SCHEME_123(RealT, MusclVanLeer, AdvectionFluxType::Linear, false);                             \
	PDE_EXTERN_ADV_SCHEME_123(RealT, MusclVanLeer, AdvectionFluxType::Linear, true);                              \
	PDE_EXTERN_ADV_SCHEME_123(RealT, MusclSuperbee, AdvectionFluxType::Linear, false);                            \
	PDE_EXTERN_ADV_SCHEME_123(RealT, MusclSuperbee, AdvectionFluxType::Linear, true);                             \
	PDE_EXTERN_ADV_SCHEME_123(RealT, MusclMc, AdvectionFluxType::Linear, false);                                  \
	PDE_EXTERN_ADV_SCHEME_123(RealT, MusclMc, AdvectionFluxType::Linear, true);                                   \
	PDE_EXTERN_ADV_SCHEME_123(RealT, MusclMinmod, AdvectionFluxType::Burgers, false);                             \
	PDE_EXTERN_ADV_SCHEME_123(RealT, MusclVanLeer, AdvectionFluxType::Burgers, false);                            \
	PDE_EXTERN_ADV_SCHEME_123(RealT, MusclSuperbee, AdvectionFluxType::Burgers, false);                           \
	PDE_EXTERN_ADV_SCHEME_123(RealT, MusclMc, AdvectionFluxType::Burgers, false)

	PDE_EXTERN_ADV_FOR_REAL(float);
	PDE_EXTERN_ADV_FOR_REAL(double);

#undef PDE_EXTERN_ADV_FOR_REAL
#undef PDE_EXTERN_ADV_SCHEME_123
	}	 // namespace detail

	template<std::floating_point RealT, typename AdvSchemeT, AdvectionFluxType FluxTypeT = AdvectionFluxType::Linear, bool AccumulateT = false>
		requires (!isWenoScheme<AdvSchemeT> && !isEnoScheme<AdvSchemeT>)
	inline void ApplyAdvection1D(RealT* const __restrict rhs, const RealT* const __restrict u, const RealT* const __restrict dSpacingsX, const Grid1D<RealT>& grid,
								 const RealT velocity, const BoundarySet1D<RealT>& bc) noexcept
	{
		detail::ApplyAdvection1D<RealT, AdvSchemeT, FluxTypeT, AccumulateT>(rhs, u, dSpacingsX, grid, velocity, bc);
	}

	template<std::floating_point RealT, typename AdvSchemeT, AdvectionFluxType FluxTypeT = AdvectionFluxType::Linear, bool AccumulateT = false>
		requires (!isWenoScheme<AdvSchemeT> && !isEnoScheme<AdvSchemeT>)
	inline void ApplyAdvection2D(RealT* const __restrict rhs, const std::size_t ldRhs, const RealT* const __restrict u, const std::size_t ldU,
								 const RealT* const __restrict dSpacingsX, const RealT* const __restrict dSpacingsY, const Grid2D<RealT>& grid,
								 const std::array<RealT, 2>& velocity, const BoundarySet2D<RealT>& bc) noexcept
	{
		detail::ApplyAdvection2D<RealT, AdvSchemeT, FluxTypeT, AccumulateT>(rhs, ldRhs, u, ldU, dSpacingsX, dSpacingsY, grid, velocity, bc);
	}

	template<std::floating_point RealT, typename AdvSchemeT, AdvectionFluxType FluxTypeT = AdvectionFluxType::Linear, bool AccumulateT = false>
		requires (!isWenoScheme<AdvSchemeT> && !isEnoScheme<AdvSchemeT>)
	inline void ApplyAdvection3D(RealT* const __restrict rhs, const std::size_t strideColRhs, const std::size_t strideSliceRhs, const RealT* const __restrict u,
								 const std::size_t strideColU, const std::size_t strideSliceU, const RealT* const __restrict dSpacingsX,
								 const RealT* const __restrict dSpacingsY, const RealT* const __restrict dSpacingsZ, const Grid3D<RealT>& grid,
								 const std::array<RealT, 3>& velocity, const BoundarySet3D<RealT>& bc) noexcept
	{
		detail::ApplyAdvection3D<RealT, AdvSchemeT, FluxTypeT, AccumulateT>(rhs, strideColRhs, strideSliceRhs, u, strideColU, strideSliceU, dSpacingsX, dSpacingsY,
																		dSpacingsZ, grid, velocity, bc);
	}
}	 // namespace pde::device::kernel

#else

namespace pde::device::kernel
{
	template<std::floating_point RealT, typename AdvSchemeT, AdvectionFluxType FluxTypeT = AdvectionFluxType::Linear, bool AccumulateT = false>
		requires (!isWenoScheme<AdvSchemeT> && !isEnoScheme<AdvSchemeT>)
	inline void ApplyAdvection1D(RealT* const __restrict, const RealT* const __restrict, const RealT* const __restrict, const Grid1D<RealT>&, const RealT,
								 const BoundarySet1D<RealT>&) noexcept
	{
		assert(false && "CUDA is not enabled");
	}

	template<std::floating_point RealT, typename AdvSchemeT, AdvectionFluxType FluxTypeT = AdvectionFluxType::Linear, bool AccumulateT = false>
		requires (!isWenoScheme<AdvSchemeT> && !isEnoScheme<AdvSchemeT>)
	inline void ApplyAdvection2D(RealT* const __restrict, const std::size_t, const RealT* const __restrict, const std::size_t, const RealT* const __restrict,
								 const RealT* const __restrict, const Grid2D<RealT>&, const std::array<RealT, 2>&, const BoundarySet2D<RealT>&) noexcept
	{
		assert(false && "CUDA is not enabled");
	}

	template<std::floating_point RealT, typename AdvSchemeT, AdvectionFluxType FluxTypeT = AdvectionFluxType::Linear, bool AccumulateT = false>
		requires (!isWenoScheme<AdvSchemeT> && !isEnoScheme<AdvSchemeT>)
	inline void ApplyAdvection3D(RealT* const __restrict, const std::size_t, const std::size_t, const RealT* const __restrict, const std::size_t,
								 const std::size_t, const RealT* const __restrict, const RealT* const __restrict, const RealT* const __restrict,
								 const Grid3D<RealT>&, const std::array<RealT, 3>&, const BoundarySet3D<RealT>&) noexcept
	{
		assert(false && "CUDA is not enabled");
	}
}	 // namespace pde::device::kernel

#endif

#pragma once

#include "PdeSolver/Core/BoundaryCondition.h"
#include "PdeSolver/Core/Grid.h"
#include "PdeSolver/Space/AdvectionSchemes.h"
#include "PdeSolver/Space/DiffusionSchemes.h"

#include <Utilities/Assert.h>

#include <array>
#include <concepts>
#include <cstddef>
#include <type_traits>

#ifdef PDE_USE_CUDA

namespace pde::device::kernel
{
	template<std::floating_point RealT, std::size_t OrderT = 2, bool AccumulateT = false>
		requires (OrderT == 2 || OrderT == 4)
	void ApplyDiffusion1D(RealT* const __restrict rhs, const RealT* const __restrict u, const RealT* const __restrict dSpacingsX, const Grid1D<RealT>& grid,
						  const RealT coeff, const BoundarySet1D<RealT>& bc) noexcept;

	template<std::floating_point RealT, std::size_t OrderT = 2, bool AccumulateT = false>
		requires (OrderT == 2 || OrderT == 4)
	void ApplyDiffusion2D(RealT* const __restrict rhs, const std::size_t ldRhs, const RealT* const __restrict u, const std::size_t ldU,
						  const RealT* const __restrict dSpacingsX, const RealT* const __restrict dSpacingsY, const Grid2D<RealT>& grid, const RealT coeff,
						  const BoundarySet2D<RealT>& bc) noexcept;

	template<std::floating_point RealT, std::size_t OrderT = 2, bool AccumulateT = false>
		requires (OrderT == 2 || OrderT == 4)
	void ApplyDiffusion3D(RealT* const __restrict rhs, const std::size_t strideColRhs, const std::size_t strideSliceRhs, const RealT* const __restrict u,
						  const std::size_t strideColU, const std::size_t strideSliceU, const RealT* const __restrict dSpacingsX,
						  const RealT* const __restrict dSpacingsY, const RealT* const __restrict dSpacingsZ, const Grid3D<RealT>& grid, const RealT coeff,
						  const BoundarySet3D<RealT>& bc) noexcept;

	template<std::floating_point RealT, typename AdvSchemeT = Central2>
		requires (std::is_same_v<AdvSchemeT, Central2> || std::is_same_v<AdvSchemeT, Upwind1>)
	void AddBoundaryRhs1D(RealT* const __restrict rhs, const Grid1D<RealT>& grid, const RealT velocity, const RealT diffusion, const BoundarySet1D<RealT>& bc,
						  const RealT scale) noexcept;

	template<std::floating_point RealT, typename AdvSchemeT = Central2>
		requires (std::is_same_v<AdvSchemeT, Central2> || std::is_same_v<AdvSchemeT, Upwind1>)
	void AddBoundaryRhs2D(RealT* const __restrict rhs, const std::size_t ldRhs, const Grid2D<RealT>& grid, const std::array<RealT, 2>& velocity, const RealT diffusion,
						  const BoundarySet2D<RealT>& bc, const RealT scale) noexcept;

	template<std::floating_point RealT, typename AdvSchemeT = Central2>
		requires (std::is_same_v<AdvSchemeT, Central2> || std::is_same_v<AdvSchemeT, Upwind1>)
	void AddBoundaryRhs3D(RealT* const __restrict rhs, const std::size_t strideColRhs, const std::size_t strideSliceRhs, const Grid3D<RealT>& grid,
						  const std::array<RealT, 3>& velocity, const RealT diffusion, const BoundarySet3D<RealT>& bc, const RealT scale) noexcept;

#define PDE_EXTERN_DIFF_123(RealT, OrderT, AccT)                                                                                                                 \
	extern template void ApplyDiffusion1D<RealT, OrderT, AccT>(RealT* const __restrict, const RealT* const __restrict, const RealT* const __restrict,            \
															   const Grid1D<RealT>&, const RealT, const BoundarySet1D<RealT>&) noexcept;                         \
	extern template void ApplyDiffusion2D<RealT, OrderT, AccT>(RealT* const __restrict, const std::size_t, const RealT* const __restrict, const std::size_t,     \
															   const RealT* const __restrict, const RealT* const __restrict, const Grid2D<RealT>&, const RealT,  \
															   const BoundarySet2D<RealT>&) noexcept;                                                            \
	extern template void ApplyDiffusion3D<RealT, OrderT, AccT>(RealT* const __restrict, const std::size_t, const std::size_t, const RealT* const __restrict,     \
															   const std::size_t, const std::size_t, const RealT* const __restrict,                              \
															   const RealT* const __restrict, const RealT* const __restrict, const Grid3D<RealT>&, const RealT,  \
															   const BoundarySet3D<RealT>&) noexcept

	PDE_EXTERN_DIFF_123(float, 2, false);
	PDE_EXTERN_DIFF_123(float, 2, true);
	PDE_EXTERN_DIFF_123(float, 4, false);
	PDE_EXTERN_DIFF_123(float, 4, true);
	PDE_EXTERN_DIFF_123(double, 2, false);
	PDE_EXTERN_DIFF_123(double, 2, true);
	PDE_EXTERN_DIFF_123(double, 4, false);
	PDE_EXTERN_DIFF_123(double, 4, true);

#undef PDE_EXTERN_DIFF_123

	extern template void AddBoundaryRhs1D<float, Central2>(float* const __restrict, const Grid1D<float>&, const float, const float, const BoundarySet1D<float>&,
														   const float) noexcept;
	extern template void AddBoundaryRhs1D<float, Upwind1>(float* const __restrict, const Grid1D<float>&, const float, const float, const BoundarySet1D<float>&,
														  const float) noexcept;
	extern template void AddBoundaryRhs1D<double, Central2>(double* const __restrict, const Grid1D<double>&, const double, const double, const BoundarySet1D<double>&,
															const double) noexcept;
	extern template void AddBoundaryRhs1D<double, Upwind1>(double* const __restrict, const Grid1D<double>&, const double, const double, const BoundarySet1D<double>&,
														   const double) noexcept;

	extern template void AddBoundaryRhs2D<float, Central2>(float* const __restrict, const std::size_t, const Grid2D<float>&, const std::array<float, 2>&, const float,
														   const BoundarySet2D<float>&, const float) noexcept;
	extern template void AddBoundaryRhs2D<float, Upwind1>(float* const __restrict, const std::size_t, const Grid2D<float>&, const std::array<float, 2>&, const float,
														  const BoundarySet2D<float>&, const float) noexcept;
	extern template void AddBoundaryRhs2D<double, Central2>(double* const __restrict, const std::size_t, const Grid2D<double>&, const std::array<double, 2>&, const double,
															const BoundarySet2D<double>&, const double) noexcept;
	extern template void AddBoundaryRhs2D<double, Upwind1>(double* const __restrict, const std::size_t, const Grid2D<double>&, const std::array<double, 2>&, const double,
														   const BoundarySet2D<double>&, const double) noexcept;

	extern template void AddBoundaryRhs3D<float, Central2>(float* const __restrict, const std::size_t, const std::size_t, const Grid3D<float>&, const std::array<float, 3>&,
														   const float, const BoundarySet3D<float>&, const float) noexcept;
	extern template void AddBoundaryRhs3D<float, Upwind1>(float* const __restrict, const std::size_t, const std::size_t, const Grid3D<float>&, const std::array<float, 3>&,
														  const float, const BoundarySet3D<float>&, const float) noexcept;
	extern template void AddBoundaryRhs3D<double, Central2>(double* const __restrict, const std::size_t, const std::size_t, const Grid3D<double>&,
															const std::array<double, 3>&, const double, const BoundarySet3D<double>&, const double) noexcept;
	extern template void AddBoundaryRhs3D<double, Upwind1>(double* const __restrict, const std::size_t, const std::size_t, const Grid3D<double>&,
														   const std::array<double, 3>&, const double, const BoundarySet3D<double>&, const double) noexcept;
}	 // namespace pde::device::kernel

#else

namespace pde::device::kernel
{
	template<std::floating_point RealT, std::size_t OrderT = 2, bool AccumulateT = false>
		requires (OrderT == 2 || OrderT == 4)
	inline void ApplyDiffusion1D(RealT* const __restrict, const RealT* const __restrict, const RealT* const __restrict, const Grid1D<RealT>&, const RealT,
								 const BoundarySet1D<RealT>&) noexcept
	{
		assert(false && "CUDA is not enabled");
	}

	template<std::floating_point RealT, std::size_t OrderT = 2, bool AccumulateT = false>
		requires (OrderT == 2 || OrderT == 4)
	inline void ApplyDiffusion2D(RealT* const __restrict, const std::size_t, const RealT* const __restrict, const std::size_t, const RealT* const __restrict,
								 const RealT* const __restrict, const Grid2D<RealT>&, const RealT, const BoundarySet2D<RealT>&) noexcept
	{
		assert(false && "CUDA is not enabled");
	}

	template<std::floating_point RealT, std::size_t OrderT = 2, bool AccumulateT = false>
		requires (OrderT == 2 || OrderT == 4)
	inline void ApplyDiffusion3D(RealT* const __restrict, const std::size_t, const std::size_t, const RealT* const __restrict, const std::size_t, const std::size_t,
								 const RealT* const __restrict, const RealT* const __restrict, const RealT* const __restrict, const Grid3D<RealT>&, const RealT,
								 const BoundarySet3D<RealT>&) noexcept
	{
		assert(false && "CUDA is not enabled");
	}

	template<std::floating_point RealT, typename AdvSchemeT = Central2>
		requires (std::is_same_v<AdvSchemeT, Central2> || std::is_same_v<AdvSchemeT, Upwind1>)
	inline void AddBoundaryRhs1D(RealT* const __restrict, const Grid1D<RealT>&, const RealT, const RealT, const BoundarySet1D<RealT>&, const RealT) noexcept
	{
		assert(false && "CUDA is not enabled");
	}

	template<std::floating_point RealT, typename AdvSchemeT = Central2>
		requires (std::is_same_v<AdvSchemeT, Central2> || std::is_same_v<AdvSchemeT, Upwind1>)
	inline void AddBoundaryRhs2D(RealT* const __restrict, const std::size_t, const Grid2D<RealT>&, const std::array<RealT, 2>&, const RealT,
								 const BoundarySet2D<RealT>&, const RealT) noexcept
	{
		assert(false && "CUDA is not enabled");
	}

	template<std::floating_point RealT, typename AdvSchemeT = Central2>
		requires (std::is_same_v<AdvSchemeT, Central2> || std::is_same_v<AdvSchemeT, Upwind1>)
	inline void AddBoundaryRhs3D(RealT* const __restrict, const std::size_t, const std::size_t, const Grid3D<RealT>&, const std::array<RealT, 3>&, const RealT,
								 const BoundarySet3D<RealT>&, const RealT) noexcept
	{
		assert(false && "CUDA is not enabled");
	}
}	 // namespace pde::device::kernel

#endif

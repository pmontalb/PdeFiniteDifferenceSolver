#pragma once

#include "PdeSolver/Core/BoundaryCondition.h"
#include "PdeSolver/Space/AdvectionSchemes.h"
#include "PdeSolver/Space/DiffusionSchemes.h"

#include <cassert>
#include <concepts>
#include <cstddef>

#ifdef PDE_USE_CUDA

namespace pde::device::kernel
{
	template<typename RealT, typename AdvSchemeT, std::size_t AxisT>
	void ApplyDirectionalOperator2D(RealT* const __restrict out, const std::size_t ldOut, const RealT* const __restrict u, const std::size_t ldU,
									  const RealT* const __restrict dSpacings, const std::size_t nx, const std::size_t ny, const RealT velocity,
									  const RealT diffusion, const BoundaryCondition<RealT> lowBc, const BoundaryCondition<RealT> highBc) noexcept;

	template<typename RealT, typename AdvSchemeT, std::size_t AxisT>
	void ApplyDirectionalOperator3D(RealT* const __restrict out, const std::size_t sColOut, const std::size_t sSliceOut, const RealT* const __restrict u,
									  const std::size_t sColU, const std::size_t sSliceU, const RealT* const __restrict dSpacings, const std::size_t nx,
									  const std::size_t ny, const std::size_t nz, const RealT velocity, const RealT diffusion,
									  const BoundaryCondition<RealT> lowBc, const BoundaryCondition<RealT> highBc) noexcept;

	template<typename RealT, typename AdvSchemeT, std::size_t AxisT>
	void AddAxisBoundaryRhs2D(RealT* const __restrict field, const std::size_t ld, const RealT hLow, const RealT hHigh, const std::size_t nx,
							  const std::size_t ny, const RealT velocity, const RealT diffusion, const BoundaryCondition<RealT> lowBc,
							  const BoundaryCondition<RealT> highBc, const RealT alpha) noexcept;

	template<typename RealT, typename AdvSchemeT, std::size_t AxisT>
	void AddAxisBoundaryRhs3D(RealT* const __restrict field, const std::size_t sCol, const std::size_t sSlice, const RealT hLow, const RealT hHigh,
							  const std::size_t nx, const std::size_t ny, const std::size_t nz, const RealT velocity, const RealT diffusion,
							  const BoundaryCondition<RealT> lowBc, const BoundaryCondition<RealT> highBc, const RealT alpha) noexcept;

	template<typename RealT, bool GatherT>
	void GatherScatter2DY(RealT* const __restrict gatherMat, const std::size_t ldGather, RealT* const __restrict field, const std::size_t ldField,
						  const std::size_t nx, const std::size_t ny) noexcept;

	template<typename RealT, bool GatherT>
	void GatherScatter3DY(RealT* const __restrict gatherMat, const std::size_t ldGather, RealT* const __restrict field, const std::size_t sCol,
						  const std::size_t sSlice, const std::size_t nx, const std::size_t ny, const std::size_t nz) noexcept;

	template<typename RealT, bool GatherT>
	void GatherScatter3DZ(RealT* const __restrict gatherMat, const std::size_t ldGather, RealT* const __restrict field, const std::size_t sCol,
						  const std::size_t sSlice, const std::size_t nx, const std::size_t ny, const std::size_t nz) noexcept;

#define PDE_EXTERN_ADI_2D_AXIS(RealT, AdvSchemeT, AxisT)                                                                                                        \
	extern template void ApplyDirectionalOperator2D<RealT, AdvSchemeT, AxisT>(RealT* const __restrict, const std::size_t, const RealT* const __restrict,        \
																			  const std::size_t, const RealT* const __restrict, const std::size_t,              \
																			  const std::size_t, const RealT, const RealT, const BoundaryCondition<RealT>,      \
																			  const BoundaryCondition<RealT>) noexcept;                                         \
	extern template void AddAxisBoundaryRhs2D<RealT, AdvSchemeT, AxisT>(RealT* const __restrict, const std::size_t, const RealT, const RealT, const std::size_t,\
																		const std::size_t, const RealT, const RealT, const BoundaryCondition<RealT>,            \
																		const BoundaryCondition<RealT>, const RealT) noexcept

#define PDE_EXTERN_ADI_3D_AXIS(RealT, AdvSchemeT, AxisT)                                                                                                        \
	extern template void ApplyDirectionalOperator3D<RealT, AdvSchemeT, AxisT>(RealT* const __restrict, const std::size_t, const std::size_t,                    \
																			  const RealT* const __restrict, const std::size_t, const std::size_t,              \
																			  const RealT* const __restrict, const std::size_t, const std::size_t,              \
																			  const std::size_t, const RealT, const RealT, const BoundaryCondition<RealT>,      \
																			  const BoundaryCondition<RealT>) noexcept;                                         \
	extern template void AddAxisBoundaryRhs3D<RealT, AdvSchemeT, AxisT>(RealT* const __restrict, const std::size_t, const std::size_t, const RealT,           \
																		const RealT, const std::size_t, const std::size_t, const std::size_t, const RealT,      \
																		const RealT, const BoundaryCondition<RealT>, const BoundaryCondition<RealT>,            \
																		const RealT) noexcept

#define PDE_EXTERN_ADI_FOR_REAL(RealT)                                                                                                                          \
	PDE_EXTERN_ADI_2D_AXIS(RealT, Central2, 0);                                                                                                                 \
	PDE_EXTERN_ADI_2D_AXIS(RealT, Central2, 1);                                                                                                                 \
	PDE_EXTERN_ADI_2D_AXIS(RealT, Upwind1, 0);                                                                                                                  \
	PDE_EXTERN_ADI_2D_AXIS(RealT, Upwind1, 1);                                                                                                                  \
	PDE_EXTERN_ADI_3D_AXIS(RealT, Central2, 0);                                                                                                                 \
	PDE_EXTERN_ADI_3D_AXIS(RealT, Central2, 1);                                                                                                                 \
	PDE_EXTERN_ADI_3D_AXIS(RealT, Central2, 2);                                                                                                                 \
	PDE_EXTERN_ADI_3D_AXIS(RealT, Upwind1, 0);                                                                                                                  \
	PDE_EXTERN_ADI_3D_AXIS(RealT, Upwind1, 1);                                                                                                                  \
	PDE_EXTERN_ADI_3D_AXIS(RealT, Upwind1, 2);                                                                                                                  \
	extern template void GatherScatter2DY<RealT, true>(RealT* const __restrict, const std::size_t, RealT* const __restrict, const std::size_t,                  \
													   const std::size_t, const std::size_t) noexcept;                                                          \
	extern template void GatherScatter2DY<RealT, false>(RealT* const __restrict, const std::size_t, RealT* const __restrict, const std::size_t,                 \
														const std::size_t, const std::size_t) noexcept;                                                         \
	extern template void GatherScatter3DY<RealT, true>(RealT* const __restrict, const std::size_t, RealT* const __restrict, const std::size_t,                  \
													   const std::size_t, const std::size_t, const std::size_t, const std::size_t) noexcept;                    \
	extern template void GatherScatter3DY<RealT, false>(RealT* const __restrict, const std::size_t, RealT* const __restrict, const std::size_t,                 \
														const std::size_t, const std::size_t, const std::size_t, const std::size_t) noexcept;                   \
	extern template void GatherScatter3DZ<RealT, true>(RealT* const __restrict, const std::size_t, RealT* const __restrict, const std::size_t,                  \
													   const std::size_t, const std::size_t, const std::size_t, const std::size_t) noexcept;                    \
	extern template void GatherScatter3DZ<RealT, false>(RealT* const __restrict, const std::size_t, RealT* const __restrict, const std::size_t,                 \
														const std::size_t, const std::size_t, const std::size_t, const std::size_t) noexcept

	PDE_EXTERN_ADI_FOR_REAL(float);
	PDE_EXTERN_ADI_FOR_REAL(double);

#undef PDE_EXTERN_ADI_FOR_REAL
#undef PDE_EXTERN_ADI_3D_AXIS
#undef PDE_EXTERN_ADI_2D_AXIS
}	 // namespace pde::device::kernel

#else

namespace pde::device::kernel
{
	template<typename RealT, typename AdvSchemeT, std::size_t AxisT>
	inline void ApplyDirectionalOperator2D(RealT* const __restrict, const std::size_t, const RealT* const __restrict, const std::size_t,
										     const RealT* const __restrict, const std::size_t, const std::size_t, const RealT, const RealT,
										     const BoundaryCondition<RealT>, const BoundaryCondition<RealT>) noexcept
	{
		assert(false && "CUDA is not enabled");
	}

	template<typename RealT, typename AdvSchemeT, std::size_t AxisT>
	inline void ApplyDirectionalOperator3D(RealT* const __restrict, const std::size_t, const std::size_t, const RealT* const __restrict, const std::size_t,
										     const std::size_t, const RealT* const __restrict, const std::size_t, const std::size_t, const std::size_t,
										     const RealT, const RealT, const BoundaryCondition<RealT>, const BoundaryCondition<RealT>) noexcept
	{
		assert(false && "CUDA is not enabled");
	}

	template<typename RealT, typename AdvSchemeT, std::size_t AxisT>
	inline void AddAxisBoundaryRhs2D(RealT* const __restrict, const std::size_t, const RealT, const RealT, const std::size_t, const std::size_t, const RealT,
									 const RealT, const BoundaryCondition<RealT>, const BoundaryCondition<RealT>, const RealT) noexcept
	{
		assert(false && "CUDA is not enabled");
	}

	template<typename RealT, typename AdvSchemeT, std::size_t AxisT>
	inline void AddAxisBoundaryRhs3D(RealT* const __restrict, const std::size_t, const std::size_t, const RealT, const RealT, const std::size_t,
									 const std::size_t, const std::size_t, const RealT, const RealT, const BoundaryCondition<RealT>,
									 const BoundaryCondition<RealT>, const RealT) noexcept
	{
		assert(false && "CUDA is not enabled");
	}

	template<typename RealT, bool GatherT>
	inline void GatherScatter2DY(RealT* const __restrict, const std::size_t, RealT* const __restrict, const std::size_t, const std::size_t,
								 const std::size_t) noexcept
	{
		assert(false && "CUDA is not enabled");
	}

	template<typename RealT, bool GatherT>
	inline void GatherScatter3DY(RealT* const __restrict, const std::size_t, RealT* const __restrict, const std::size_t, const std::size_t, const std::size_t,
								 const std::size_t, const std::size_t) noexcept
	{
		assert(false && "CUDA is not enabled");
	}

	template<typename RealT, bool GatherT>
	inline void GatherScatter3DZ(RealT* const __restrict, const std::size_t, RealT* const __restrict, const std::size_t, const std::size_t, const std::size_t,
								 const std::size_t, const std::size_t) noexcept
	{
		assert(false && "CUDA is not enabled");
	}
}	 // namespace pde::device::kernel

#endif

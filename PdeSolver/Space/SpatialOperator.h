#pragma once

#include "PdeSolver/Core/FieldTypes.h"
#include "PdeSolver/Core/Macros.h"
#include "PdeSolver/Kernels/Device/Advection.h"
#include "PdeSolver/Kernels/Device/Diffusion.h"
#include "PdeSolver/Kernels/Device/Eno.h"
#include "PdeSolver/Kernels/Device/Weno.h"
#include "PdeSolver/Kernels/Host/Advection.h"
#include "PdeSolver/Kernels/Host/Boundary.h"
#include "PdeSolver/Kernels/Host/Diffusion.h"
#include "PdeSolver/Kernels/Host/Eno.h"
#include "PdeSolver/Kernels/Host/Weno.h"
#include "PdeSolver/Problems/AdvectionDiffusionPde.h"
#include "PdeSolver/Problems/AdvectionPde.h"
#include "PdeSolver/Problems/ParabolicPde.h"
#include "PdeSolver/Problems/WavePde.h"
#include "PdeSolver/Space/AdvectionSchemes.h"
#include "PdeSolver/Space/DiffusionSchemes.h"

#include <LinearAlgebra.h>

#ifdef PDE_USE_CUDA
	#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <array>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <type_traits>
#include <vector>

namespace pde::host::kernel
{
	template<std::floating_point RealT, typename AdvSchemeT, AdvectionFluxType FluxTypeT, bool AccumulateT>
	PDE_ALWAYS_INLINE void ApplyAdvectionLine1D(RealT* const __restrict rhs, const std::size_t strideOut, const RealT* const __restrict uPadded,
											   const std::vector<RealT>& spacings, const std::size_t n, const RealT velocity) noexcept
	{
		if constexpr (std::is_same_v<AdvSchemeT, Upwind1>)
		{
			AdvectionUpwind1_1D<RealT, AccumulateT, FluxTypeT>(rhs, strideOut, uPadded, spacings.data(), n, velocity);
		}
		else if constexpr (std::is_same_v<AdvSchemeT, Central2>)
		{
			AdvectionCentral2_1D<RealT, AccumulateT, FluxTypeT>(rhs, strideOut, uPadded, spacings.data(), n, velocity);
		}
		else if constexpr (isMusclScheme<AdvSchemeT>)
		{
			AdvectionMusclTvd1D<RealT, AdvSchemeT::limiter, FluxTypeT, AccumulateT>(rhs, strideOut, uPadded, n, spacings.front(), velocity);
		}
		else if constexpr (isWenoScheme<AdvSchemeT>)
		{
			WenoFluxDerivative1D<RealT, AdvSchemeT::order, AdvSchemeT::weighting, FluxTypeT, AccumulateT>(rhs, strideOut, uPadded, n, spacings.front(), velocity);
		}
		else if constexpr (isEnoScheme<AdvSchemeT>)
		{
			EnoFluxDerivative1D<RealT, AdvSchemeT::order, FluxTypeT, AccumulateT>(rhs, strideOut, uPadded, n, spacings.front(), velocity);
		}
		else
		{
			static_assert(!std::is_same_v<AdvSchemeT, AdvSchemeT>, "Unsupported advection space scheme");
		}
	}

	template<std::floating_point RealT, typename AdvSchemeT, AdvectionFluxType FluxTypeT = AdvectionFluxType::Linear, bool AccumulateT = false>
	inline void ApplyAdvection1D(RealT* const __restrict rhs, const RealT* const __restrict u, const Grid1D<RealT>& grid, const RealT velocity,
								 const BoundarySet1D<RealT>& bc, std::vector<RealT>& lineBuf) noexcept
	{
		constexpr auto ghost = AdvSchemeT::ghostCells;
		const auto n = grid.Count(0);
		const auto& hx = grid.Spacings(0);

		if (lineBuf.size() < n + 2 * ghost)
			lineBuf.resize(n + 2 * ghost);

		FillGhostCells1D<RealT, ghost>(lineBuf.data(), u, n, 1, hx.front(), hx.back(), bc.Low(0), bc.High(0));
		ApplyAdvectionLine1D<RealT, AdvSchemeT, FluxTypeT, AccumulateT>(rhs, 1, lineBuf.data(), hx, n, velocity);
	}

	template<std::floating_point RealT, typename AdvSchemeT, AdvectionFluxType FluxTypeT = AdvectionFluxType::Linear, bool AccumulateT = false>
	inline void ApplyAdvection2D(RealT* const __restrict rhs, const std::size_t ldRhs, const RealT* const __restrict u, const std::size_t ldU, const Grid2D<RealT>& grid,
								 const std::array<RealT, 2>& velocity, const BoundarySet2D<RealT>& bc, std::vector<RealT>& lineBuf) noexcept
	{
		constexpr auto ghost = AdvSchemeT::ghostCells;
		const auto nx = grid.Count(0);
		const auto ny = grid.Count(1);
		const auto& hx = grid.Spacings(0);
		const auto& hy = grid.Spacings(1);

		const auto maxBuf = std::max(nx, ny) + 2 * ghost;
		if (lineBuf.size() < maxBuf)
			lineBuf.resize(maxBuf);

		for (std::size_t j = 0; j < ny; ++j)
		{
			FillGhostCells1D<RealT, ghost>(lineBuf.data(), u + j * ldU, nx, 1, hx.front(), hx.back(), bc.Low(0), bc.High(0));
			ApplyAdvectionLine1D<RealT, AdvSchemeT, FluxTypeT, AccumulateT>(rhs + j * ldRhs, 1, lineBuf.data(), hx, nx, velocity[0]);
		}

		for (std::size_t i = 0; i < nx; ++i)
		{
			FillGhostCells1D<RealT, ghost>(lineBuf.data(), u + i, ny, ldU, hy.front(), hy.back(), bc.Low(1), bc.High(1));
			ApplyAdvectionLine1D<RealT, AdvSchemeT, FluxTypeT, true>(rhs + i, ldRhs, lineBuf.data(), hy, ny, velocity[1]);
		}
	}

	template<std::floating_point RealT, typename AdvSchemeT, AdvectionFluxType FluxTypeT = AdvectionFluxType::Linear, bool AccumulateT = false>
	inline void ApplyAdvection3D(RealT* const __restrict rhs, const std::size_t strideColRhs, const std::size_t strideSliceRhs, const RealT* const __restrict u,
								 const std::size_t strideColU, const std::size_t strideSliceU, const Grid3D<RealT>& grid, const std::array<RealT, 3>& velocity,
								 const BoundarySet3D<RealT>& bc, std::vector<RealT>& lineBuf) noexcept
	{
		constexpr auto ghost = AdvSchemeT::ghostCells;
		const auto nx = grid.Count(0);
		const auto ny = grid.Count(1);
		const auto nz = grid.Count(2);
		const auto& hx = grid.Spacings(0);
		const auto& hy = grid.Spacings(1);
		const auto& hz = grid.Spacings(2);

		const auto maxBuf = std::max({ nx, ny, nz }) + 2 * ghost;
		if (lineBuf.size() < maxBuf)
			lineBuf.resize(maxBuf);

		for (std::size_t k = 0; k < nz; ++k)
		{
			for (std::size_t j = 0; j < ny; ++j)
			{
				const auto offU = j * strideColU + k * strideSliceU;
				const auto offR = j * strideColRhs + k * strideSliceRhs;
				FillGhostCells1D<RealT, ghost>(lineBuf.data(), u + offU, nx, 1, hx.front(), hx.back(), bc.Low(0), bc.High(0));
				ApplyAdvectionLine1D<RealT, AdvSchemeT, FluxTypeT, AccumulateT>(rhs + offR, 1, lineBuf.data(), hx, nx, velocity[0]);
			}
		}

		for (std::size_t k = 0; k < nz; ++k)
		{
			for (std::size_t i = 0; i < nx; ++i)
			{
				const auto offU = i + k * strideSliceU;
				const auto offR = i + k * strideSliceRhs;
				FillGhostCells1D<RealT, ghost>(lineBuf.data(), u + offU, ny, strideColU, hy.front(), hy.back(), bc.Low(1), bc.High(1));
				ApplyAdvectionLine1D<RealT, AdvSchemeT, FluxTypeT, true>(rhs + offR, strideColRhs, lineBuf.data(), hy, ny, velocity[1]);
			}
		}

		for (std::size_t j = 0; j < ny; ++j)
		{
			for (std::size_t i = 0; i < nx; ++i)
			{
				const auto offU = i + j * strideColU;
				const auto offR = i + j * strideColRhs;
				FillGhostCells1D<RealT, ghost>(lineBuf.data(), u + offU, nz, strideSliceU, hz.front(), hz.back(), bc.Low(2), bc.High(2));
				ApplyAdvectionLine1D<RealT, AdvSchemeT, FluxTypeT, true>(rhs + offR, strideSliceRhs, lineBuf.data(), hz, nz, velocity[2]);
			}
		}
	}
}	 // namespace pde::host::kernel

namespace pde
{
	// Reusable spatial scratch: host line buffer on CPU, once-uploaded device grid spacings on GPU (zero per-step H2D).
	template<std::size_t DimT, std::floating_point RealT, la::MemoryDomain ProviderT>
	struct SpatialScratch
	{
		// Reusable host buffer for padded 1D line stencils.
		std::vector<RealT> lineBuf {};
		// Cached device-side grid spacing arrays per axis.
		std::array<la::Vector<RealT, ProviderT>, DimT> deviceSpacings {};

		void EnsureGridSpacings(const Grid<DimT, RealT>&) noexcept
			requires (la::OnHost<ProviderT>())
		{
		}

#ifdef PDE_USE_CUDA
		void EnsureGridSpacings(const Grid<DimT, RealT>& grid) noexcept
			requires (!la::OnHost<ProviderT>())
		{
			if (deviceSpacings[0].Empty())
			{
				for (std::size_t d = 0; d < DimT; ++d)
				{
					const auto& s = grid.Spacings(d);
					deviceSpacings[d] = la::Vector<RealT, ProviderT>(s.size());
					(void)cudaMemcpy(deviceSpacings[d].Data(), s.data(), s.size() * sizeof(RealT), cudaMemcpyHostToDevice);
				}
			}
		}
#else
		void EnsureGridSpacings(const Grid<DimT, RealT>&) noexcept
			requires (!la::OnHost<ProviderT>())
		{
		}
#endif
	};

	template<typename DiffSchemeT, bool AccumulateT = false, std::size_t DimT, std::floating_point RealT, la::MemoryDomain ProviderT>
	inline void EvaluateDiffusionRhs(auto&& rhs, const auto& u, const Grid<DimT, RealT>& grid, const RealT coeff, const BoundarySet<DimT, RealT>& bc,
									 SpatialScratch<DimT, RealT, ProviderT>& scratch) noexcept
	{
		static_assert(std::is_same_v<DiffSchemeT, Central2> || std::is_same_v<DiffSchemeT, Central4>, "Diffusion requires Central2 or Central4");
		scratch.EnsureGridSpacings(grid);
		if constexpr (la::OnHost<ProviderT>())
		{
			if constexpr (DimT == 1)
				host::kernel::ApplyDiffusion1D<RealT, DiffSchemeT::order, AccumulateT>(rhs.Data(), u.Data(), grid, coeff, bc, scratch.lineBuf);
			else if constexpr (DimT == 2)
				host::kernel::ApplyDiffusion2D<RealT, DiffSchemeT::order, AccumulateT>(rhs.Data(), rhs.LeadingDimension(), u.Data(), u.LeadingDimension(), grid, coeff, bc,
																					   scratch.lineBuf);
			else
				host::kernel::ApplyDiffusion3D<RealT, DiffSchemeT::order, AccumulateT>(rhs.Data(), rhs.StrideCol(), rhs.StrideSlice(), u.Data(), u.StrideCol(), u.StrideSlice(),
																					   grid, coeff, bc, scratch.lineBuf);
		}
		else
		{
			if constexpr (DimT == 1)
				device::kernel::ApplyDiffusion1D<RealT, DiffSchemeT::order, AccumulateT>(rhs.Data(), u.Data(), scratch.deviceSpacings[0].Data(), grid, coeff, bc);
			else if constexpr (DimT == 2)
				device::kernel::ApplyDiffusion2D<RealT, DiffSchemeT::order, AccumulateT>(rhs.Data(), rhs.LeadingDimension(), u.Data(), u.LeadingDimension(),
																						 scratch.deviceSpacings[0].Data(), scratch.deviceSpacings[1].Data(), grid, coeff, bc);
			else
				device::kernel::ApplyDiffusion3D<RealT, DiffSchemeT::order, AccumulateT>(rhs.Data(), rhs.StrideCol(), rhs.StrideSlice(), u.Data(), u.StrideCol(),
																						 u.StrideSlice(), scratch.deviceSpacings[0].Data(), scratch.deviceSpacings[1].Data(),
																						 scratch.deviceSpacings[2].Data(), grid, coeff, bc);
		}
	}

	template<typename AdvSchemeT, AdvectionFluxType FluxTypeT = AdvectionFluxType::Linear, bool AccumulateT = false, std::size_t DimT, std::floating_point RealT,
			 la::MemoryDomain ProviderT>
	inline void EvaluateAdvectionRhs(auto&& rhs, const auto& u, const Grid<DimT, RealT>& grid, const std::array<RealT, DimT>& velocity, const BoundarySet<DimT, RealT>& bc,
									 SpatialScratch<DimT, RealT, ProviderT>& scratch) noexcept
	{
		scratch.EnsureGridSpacings(grid);
		if constexpr (la::OnHost<ProviderT>())
		{
			if constexpr (DimT == 1)
				host::kernel::ApplyAdvection1D<RealT, AdvSchemeT, FluxTypeT, AccumulateT>(rhs.Data(), u.Data(), grid, velocity[0], bc, scratch.lineBuf);
			else if constexpr (DimT == 2)
				host::kernel::ApplyAdvection2D<RealT, AdvSchemeT, FluxTypeT, AccumulateT>(rhs.Data(), rhs.LeadingDimension(), u.Data(), u.LeadingDimension(), grid, velocity, bc,
																						  scratch.lineBuf);
			else
				host::kernel::ApplyAdvection3D<RealT, AdvSchemeT, FluxTypeT, AccumulateT>(rhs.Data(), rhs.StrideCol(), rhs.StrideSlice(), u.Data(), u.StrideCol(), u.StrideSlice(),
																						  grid, velocity, bc, scratch.lineBuf);
		}
		else
		{
			if constexpr (DimT == 1)
				device::kernel::ApplyAdvection1D<RealT, AdvSchemeT, FluxTypeT, AccumulateT>(rhs.Data(), u.Data(), scratch.deviceSpacings[0].Data(), grid, velocity[0], bc);
			else if constexpr (DimT == 2)
				device::kernel::ApplyAdvection2D<RealT, AdvSchemeT, FluxTypeT, AccumulateT>(rhs.Data(), rhs.LeadingDimension(), u.Data(), u.LeadingDimension(),
																							scratch.deviceSpacings[0].Data(), scratch.deviceSpacings[1].Data(), grid, velocity,
																							bc);
			else
				device::kernel::ApplyAdvection3D<RealT, AdvSchemeT, FluxTypeT, AccumulateT>(rhs.Data(), rhs.StrideCol(), rhs.StrideSlice(), u.Data(), u.StrideCol(),
																							u.StrideSlice(), scratch.deviceSpacings[0].Data(), scratch.deviceSpacings[1].Data(),
																							scratch.deviceSpacings[2].Data(), grid, velocity, bc);
		}
	}

	template<typename SpaceSchemeT, std::size_t DimT, std::floating_point RealT, la::MemoryDomain ProviderT>
	inline void EvaluateRhs(auto&& rhs, const auto& u, const ParabolicPde<DimT, RealT, ProviderT>& problem, SpatialScratch<DimT, RealT, ProviderT>& scratch) noexcept
	{
		using DiffScheme = typename SpaceSchemeTraits<SpaceSchemeT>::DiffusionScheme;
		EvaluateDiffusionRhs<DiffScheme, false>(rhs, u, problem.grid, problem.diffusion, problem.bc, scratch);
	}

	template<typename SpaceSchemeT, std::size_t DimT, std::floating_point RealT, la::MemoryDomain ProviderT, AdvectionFluxType FluxTypeT>
	inline void EvaluateRhs(auto&& rhs, const auto& u, const AdvectionPde<DimT, RealT, ProviderT, FluxTypeT>& problem,
							SpatialScratch<DimT, RealT, ProviderT>& scratch) noexcept
	{
		using AdvScheme = typename SpaceSchemeTraits<SpaceSchemeT>::AdvectionScheme;
		EvaluateAdvectionRhs<AdvScheme, FluxTypeT, false>(rhs, u, problem.grid, problem.velocity, problem.bc, scratch);
	}

	template<typename SpaceSchemeT, std::size_t DimT, std::floating_point RealT, la::MemoryDomain ProviderT>
	inline void EvaluateRhs(auto&& rhs, const auto& u, const WavePde<DimT, RealT, ProviderT>& problem, SpatialScratch<DimT, RealT, ProviderT>& scratch) noexcept
	{
		using DiffScheme = typename SpaceSchemeTraits<SpaceSchemeT>::DiffusionScheme;
		const auto c2 = problem.waveSpeed * problem.waveSpeed;
		EvaluateDiffusionRhs<DiffScheme, false>(rhs, u, problem.grid, c2, problem.bc, scratch);
	}

	template<typename SpaceSchemeT, std::size_t DimT, std::floating_point RealT, la::MemoryDomain ProviderT>
	inline void EvaluateRhs(auto&& rhs, const auto& u, const AdvectionDiffusionPde<DimT, RealT, ProviderT>& problem,
							SpatialScratch<DimT, RealT, ProviderT>& scratch) noexcept
	{
		using AdvScheme = typename SpaceSchemeTraits<SpaceSchemeT>::AdvectionScheme;
		using DiffScheme = typename SpaceSchemeTraits<SpaceSchemeT>::DiffusionScheme;
		EvaluateAdvectionRhs<AdvScheme, AdvectionFluxType::Linear, false>(rhs, u, problem.grid, problem.velocity, problem.bc, scratch);
		EvaluateDiffusionRhs<DiffScheme, true>(rhs, u, problem.grid, problem.diffusion, problem.bc, scratch);
	}

	// Non-stiff (explicit) part of an Advection-Diffusion PDE for IMEX integrators: -a . grad(u).
	template<typename SpaceSchemeT, std::size_t DimT, std::floating_point RealT, la::MemoryDomain ProviderT>
	inline void EvaluateExplicitPart(auto&& rhs, const auto& u, const AdvectionDiffusionPde<DimT, RealT, ProviderT>& problem,
									 SpatialScratch<DimT, RealT, ProviderT>& scratch) noexcept
	{
		using AdvScheme = typename SpaceSchemeTraits<SpaceSchemeT>::AdvectionScheme;
		EvaluateAdvectionRhs<AdvScheme, AdvectionFluxType::Linear, false>(rhs, u, problem.grid, problem.velocity, problem.bc, scratch);
	}

	// Stiff (implicit) part of an Advection-Diffusion PDE for IMEX integrators: D * laplacian(u).
	template<typename SpaceSchemeT, std::size_t DimT, std::floating_point RealT, la::MemoryDomain ProviderT>
	inline void EvaluateImplicitPart(auto&& rhs, const auto& u, const AdvectionDiffusionPde<DimT, RealT, ProviderT>& problem,
									 SpatialScratch<DimT, RealT, ProviderT>& scratch) noexcept
	{
		using DiffScheme = typename SpaceSchemeTraits<SpaceSchemeT>::DiffusionScheme;
		EvaluateDiffusionRhs<DiffScheme, false>(rhs, u, problem.grid, problem.diffusion, problem.bc, scratch);
	}
}	 // namespace pde

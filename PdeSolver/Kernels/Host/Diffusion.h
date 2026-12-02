#pragma once

#include "Boundary.h"
#include "PdeSolver/Core/Grid.h"

#include <Simd.h>
#include <Utilities/Assert.h>

#include <concepts>
#include <cstddef>
#include <vector>

namespace pde::host::kernel
{
	// Computes rhs[i * strideOut] += coeff * d^2u/dx^2 on a 1D line with arbitrary (uniform or non-uniform) spacings.
	// uPadded has 1 ghost cell on each end (length n + 2).
	template<std::floating_point RealT, bool AccumulateT = false>
	LA_ALWAYS_INLINE void DiffusionCentral2_1D(RealT* const __restrict rhs, const std::size_t strideOut, const RealT* const __restrict uPadded,
											   const RealT* const __restrict spacings, const std::size_t n, const RealT coeff) noexcept
	{
		LA_ASSUME(rhs != nullptr && uPadded != nullptr && spacings != nullptr && n >= 2);
		const RealT* const __restrict u = uPadded + 1;

		for (std::size_t i = 0; i < n; ++i)
		{
			const RealT hMinus = (i == 0) ? spacings[0] : spacings[i - 1];
			const RealT hPlus = (i + 1 == n) ? spacings[n - 2] : spacings[i];
			const RealT denom = RealT { 0.5 } * (hMinus + hPlus);
			const RealT lap = ((u[i + 1] - u[i]) / hPlus - (u[i] - u[i - 1]) / hMinus) / denom;
			const RealT val = coeff * lap;
			if constexpr (AccumulateT)
				rhs[i * strideOut] += val;
			else
				rhs[i * strideOut] = val;
		}
	}

	// Computes 4th-order central 2nd derivative: coeff * (-u_{i-2} + 16 u_{i-1} - 30 u_i + 16 u_{i+1} - u_{i+2}) / (12 h^2).
	// uPadded has 2 ghost cells on each end (length n + 4). Vectorized with <Simd.h> when strideOut == 1.
	template<std::floating_point RealT, bool AccumulateT = false>
	LA_ALWAYS_INLINE void DiffusionCentral4_1D(RealT* const __restrict rhs, const std::size_t strideOut, const RealT* const __restrict uPadded, const std::size_t n,
											   const RealT h, const RealT coeff) noexcept
	{
		LA_ASSUME(rhs != nullptr && uPadded != nullptr && n >= 2 && h > RealT { 0 });
		const RealT* const __restrict u = uPadded + 2;
		const RealT scale = coeff / (RealT { 12 } * h * h);

		if (strideOut == 1)
		{
			constexpr std::size_t lanes = simd::LaneCount<RealT>();
			const auto vScale = simd::Pack<RealT>::Broadcast(scale);
			const auto v16 = simd::Pack<RealT>::Broadcast(RealT { 16 });
			const auto v30 = simd::Pack<RealT>::Broadcast(RealT { 30 });

			std::size_t i = 0;
			for (; i + lanes <= n; i += lanes)
			{
				const auto um2 = simd::LoadUnaligned<RealT>(u + i - 2);
				const auto um1 = simd::LoadUnaligned<RealT>(u + i - 1);
				const auto u0 = simd::LoadUnaligned<RealT>(u + i);
				const auto up1 = simd::LoadUnaligned<RealT>(u + i + 1);
				const auto up2 = simd::LoadUnaligned<RealT>(u + i + 2);

				const auto stencil = simd::Fnma(v30, u0, simd::Fma(v16, um1 + up1, -(um2 + up2)));
				const auto val = vScale * stencil;
				if constexpr (AccumulateT)
					simd::StoreUnaligned(rhs + i, simd::LoadUnaligned<RealT>(rhs + i) + val);
				else
					simd::StoreUnaligned(rhs + i, val);
			}
			for (; i < n; ++i)
			{
				const RealT val = scale * (-u[i - 2] + RealT { 16 } * u[i - 1] - RealT { 30 } * u[i] + RealT { 16 } * u[i + 1] - u[i + 2]);
				if constexpr (AccumulateT)
					rhs[i] += val;
				else
					rhs[i] = val;
			}
		}
		else
		{
			for (std::size_t i = 0; i < n; ++i)
			{
				const RealT val = scale * (-u[i - 2] + RealT { 16 } * u[i - 1] - RealT { 30 } * u[i] + RealT { 16 } * u[i + 1] - u[i + 2]);
				if constexpr (AccumulateT)
					rhs[i * strideOut] += val;
				else
					rhs[i * strideOut] = val;
			}
		}
	}

	// Applies 1D diffusion (coeff * d^2u/dx^2) on a 1D vector.
	template<std::floating_point RealT, std::size_t OrderT = 2, bool AccumulateT = false>
		requires (OrderT == 2 || OrderT == 4)
	inline void ApplyDiffusion1D(RealT* const __restrict rhs, const RealT* const __restrict u, const Grid1D<RealT>& grid, const RealT coeff,
								 const BoundarySet1D<RealT>& bc, std::vector<RealT>& lineBuf) noexcept
	{
		constexpr std::size_t ghost = (OrderT == 4) ? 2 : 1;
		const std::size_t n = grid.Count(0);
		const auto& hx = grid.Spacings(0);

		if (lineBuf.size() < n + 2 * ghost)
			lineBuf.resize(n + 2 * ghost);

		FillGhostCells1D<RealT, ghost>(lineBuf.data(), u, n, 1, hx.front(), hx.back(), bc.Low(0), bc.High(0));
		if constexpr (OrderT == 2)
			DiffusionCentral2_1D<RealT, AccumulateT>(rhs, 1, lineBuf.data(), hx.data(), n, coeff);
		else
			DiffusionCentral4_1D<RealT, AccumulateT>(rhs, 1, lineBuf.data(), n, hx.front(), coeff);
	}

	// Applies 2D diffusion (coeff * laplacian(u)) on column-major matrices (nx x ny).
	template<std::floating_point RealT, std::size_t OrderT = 2, bool AccumulateT = false>
		requires (OrderT == 2 || OrderT == 4)
	inline void ApplyDiffusion2D(RealT* const __restrict rhs, const std::size_t ldRhs, const RealT* const __restrict u, const std::size_t ldU, const Grid2D<RealT>& grid,
								 const RealT coeff, const BoundarySet2D<RealT>& bc, std::vector<RealT>& lineBuf) noexcept
	{
		constexpr std::size_t ghost = (OrderT == 4) ? 2 : 1;
		const std::size_t nx = grid.Count(0);
		const std::size_t ny = grid.Count(1);
		const auto& hx = grid.Spacings(0);
		const auto& hy = grid.Spacings(1);
		const std::size_t maxDim = (nx > ny) ? nx : ny;
		if (lineBuf.size() < maxDim + 2 * ghost)
			lineBuf.resize(maxDim + 2 * ghost);

		// X-sweeps (contiguous columns)
		for (std::size_t j = 0; j < ny; ++j)
		{
			FillGhostCells1D<RealT, ghost>(lineBuf.data(), u + j * ldU, nx, 1, hx.front(), hx.back(), bc.Low(0), bc.High(0));
			if constexpr (OrderT == 2)
				DiffusionCentral2_1D<RealT, AccumulateT>(rhs + j * ldRhs, 1, lineBuf.data(), hx.data(), nx, coeff);
			else
				DiffusionCentral4_1D<RealT, AccumulateT>(rhs + j * ldRhs, 1, lineBuf.data(), nx, hx.front(), coeff);
		}

		// Y-sweeps (strided rows, always accumulate onto X result)
		for (std::size_t i = 0; i < nx; ++i)
		{
			FillGhostCells1D<RealT, ghost>(lineBuf.data(), u + i, ny, ldU, hy.front(), hy.back(), bc.Low(1), bc.High(1));
			if constexpr (OrderT == 2)
				DiffusionCentral2_1D<RealT, true>(rhs + i, ldRhs, lineBuf.data(), hy.data(), ny, coeff);
			else
				DiffusionCentral4_1D<RealT, true>(rhs + i, ldRhs, lineBuf.data(), ny, hy.front(), coeff);
		}
	}

	// Applies 3D diffusion (coeff * laplacian(u)) on ColumnRowDepth tensors (nx x ny x nz).
	template<std::floating_point RealT, std::size_t OrderT = 2, bool AccumulateT = false>
		requires (OrderT == 2 || OrderT == 4)
	inline void ApplyDiffusion3D(RealT* const __restrict rhs, const std::size_t strideColRhs, const std::size_t strideSliceRhs, const RealT* const __restrict u,
								 const std::size_t strideColU, const std::size_t strideSliceU, const Grid3D<RealT>& grid, const RealT coeff, const BoundarySet3D<RealT>& bc,
								 std::vector<RealT>& lineBuf) noexcept
	{
		constexpr std::size_t ghost = (OrderT == 4) ? 2 : 1;
		const std::size_t nx = grid.Count(0);
		const std::size_t ny = grid.Count(1);
		const std::size_t nz = grid.Count(2);
		const auto& hx = grid.Spacings(0);
		const auto& hy = grid.Spacings(1);
		const auto& hz = grid.Spacings(2);
		const std::size_t maxDim = std::max(nx, std::max(ny, nz));
		if (lineBuf.size() < maxDim + 2 * ghost)
			lineBuf.resize(maxDim + 2 * ghost);

		// X-sweeps
		for (std::size_t k = 0; k < nz; ++k)
		{
			for (std::size_t j = 0; j < ny; ++j)
			{
				const std::size_t offU = j * strideColU + k * strideSliceU;
				const std::size_t offR = j * strideColRhs + k * strideSliceRhs;
				FillGhostCells1D<RealT, ghost>(lineBuf.data(), u + offU, nx, 1, hx.front(), hx.back(), bc.Low(0), bc.High(0));
				if constexpr (OrderT == 2)
					DiffusionCentral2_1D<RealT, AccumulateT>(rhs + offR, 1, lineBuf.data(), hx.data(), nx, coeff);
				else
					DiffusionCentral4_1D<RealT, AccumulateT>(rhs + offR, 1, lineBuf.data(), nx, hx.front(), coeff);
			}
		}

		// Y-sweeps
		for (std::size_t k = 0; k < nz; ++k)
		{
			for (std::size_t i = 0; i < nx; ++i)
			{
				const std::size_t offU = i + k * strideSliceU;
				const std::size_t offR = i + k * strideSliceRhs;
				FillGhostCells1D<RealT, ghost>(lineBuf.data(), u + offU, ny, strideColU, hy.front(), hy.back(), bc.Low(1), bc.High(1));
				if constexpr (OrderT == 2)
					DiffusionCentral2_1D<RealT, true>(rhs + offR, strideColRhs, lineBuf.data(), hy.data(), ny, coeff);
				else
					DiffusionCentral4_1D<RealT, true>(rhs + offR, strideColRhs, lineBuf.data(), ny, hy.front(), coeff);
			}
		}

		// Z-sweeps
		for (std::size_t j = 0; j < ny; ++j)
		{
			for (std::size_t i = 0; i < nx; ++i)
			{
				const std::size_t offU = i + j * strideColU;
				const std::size_t offR = i + j * strideColRhs;
				FillGhostCells1D<RealT, ghost>(lineBuf.data(), u + offU, nz, strideSliceU, hz.front(), hz.back(), bc.Low(2), bc.High(2));
				if constexpr (OrderT == 2)
					DiffusionCentral2_1D<RealT, true>(rhs + offR, strideSliceRhs, lineBuf.data(), hz.data(), nz, coeff);
				else
					DiffusionCentral4_1D<RealT, true>(rhs + offR, strideSliceRhs, lineBuf.data(), nz, hz.front(), coeff);
			}
		}
	}
}	 // namespace pde::host::kernel

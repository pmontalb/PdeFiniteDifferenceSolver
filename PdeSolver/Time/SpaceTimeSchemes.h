#pragma once

#include "PdeSolver/Core/FieldTypes.h"
#include "PdeSolver/Kernels/Host/Advection.h"
#include "PdeSolver/Kernels/Host/Boundary.h"
#include "PdeSolver/Problems/AdvectionPde.h"

#include <LinearAlgebra.h>

#include <cassert>
#include <concepts>
#include <cstddef>
#include <type_traits>
#include <vector>

namespace pde
{
	// Classic 1st-order Lax-Friedrichs space-time scheme for 1st-order hyperbolic PDEs.
	struct LaxFriedrichs
	{
		static constexpr std::size_t order = 1;
	};

	// Classic 2nd-order Richtmyer two-step Lax-Wendroff scheme for 1st-order hyperbolic PDEs.
	struct LaxWendroff
	{
		static constexpr std::size_t order = 2;
	};

	// Classic 2nd-order MacCormack predictor-corrector scheme for 1st-order hyperbolic PDEs.
	struct MacCormack
	{
		static constexpr std::size_t order = 2;
	};

	template<typename T>
	inline constexpr bool isSpaceTimeScheme = std::is_same_v<T, LaxFriedrichs> || std::is_same_v<T, LaxWendroff> || std::is_same_v<T, MacCormack>;

	template<std::size_t DimT, std::floating_point RealT, la::MemoryDomain ProviderT>
	struct SpaceTimeWorkspace
	{
		FieldStorageT<DimT, RealT, ProviderT> scratch {};
		std::vector<RealT> lineBuf {};
		std::vector<RealT> halfBuf {};

		void EnsureAllocated(const Grid<DimT, RealT>& grid) noexcept
		{
			if (scratch.Empty())
				scratch = MakeZeroField<ProviderT>(grid);
		}
	};

	namespace host::kernel
	{
		template<std::floating_point RealT, AdvectionFluxType FluxTypeT>
		inline void StepLaxFriedrichsLine1D(RealT* const __restrict uOut, const std::size_t strideOut, const RealT* const __restrict uPadded, const std::size_t n,
											const RealT h, const RealT velocity, const RealT dt) noexcept
		{
			const RealT* const __restrict u = uPadded + 1;
			const RealT lambda = dt / (RealT { 2 } * h);
			for (std::size_t i = 0; i < n; ++i)
			{
				const RealT fPlus = EvalFlux<RealT, FluxTypeT>(u[i + 1], velocity);
				const RealT fMinus = EvalFlux<RealT, FluxTypeT>(u[i - 1], velocity);
				uOut[i * strideOut] = RealT { 0.5 } * (u[i + 1] + u[i - 1]) - lambda * (fPlus - fMinus);
			}
		}

		// Two-step Richtmyer Lax-Wendroff on a 1D line (2nd-order in space & time, supports Linear and Burgers).
		template<std::floating_point RealT, AdvectionFluxType FluxTypeT>
		inline void StepLaxWendroffLine1D(RealT* const __restrict uOut, const std::size_t strideOut, const RealT* const __restrict uPadded, RealT* const __restrict uHalf,
										  const std::size_t n, const RealT h, const RealT velocity, const RealT dt) noexcept
		{
			const RealT* const __restrict u = uPadded + 1;
			const RealT halfLambda = RealT { 0.5 } * dt / h;
			const RealT lambda = dt / h;

			// Half-step at interfaces i - 1/2 for i = 0..n (n + 1 interfaces)
			for (std::size_t k = 0; k <= n; ++k)
			{
				const std::ptrdiff_t idx = static_cast<std::ptrdiff_t>(k) - 1;
				const RealT fL = EvalFlux<RealT, FluxTypeT>(u[idx], velocity);
				const RealT fR = EvalFlux<RealT, FluxTypeT>(u[idx + 1], velocity);
				uHalf[k] = RealT { 0.5 } * (u[idx] + u[idx + 1]) - halfLambda * (fR - fL);
			}

			for (std::size_t i = 0; i < n; ++i)
			{
				const RealT fL = EvalFlux<RealT, FluxTypeT>(uHalf[i], velocity);
				const RealT fR = EvalFlux<RealT, FluxTypeT>(uHalf[i + 1], velocity);
				uOut[i * strideOut] = u[i] - lambda * (fR - fL);
			}
		}

		// MacCormack predictor-corrector on a 1D line (2nd-order in space & time, supports Linear and Burgers).
		template<std::floating_point RealT, AdvectionFluxType FluxTypeT>
		inline void StepMacCormackLine1D(RealT* const __restrict uOut, const std::size_t strideOut, const RealT* const __restrict uPadded, RealT* const __restrict uPred,
										 const std::size_t n, const RealT h, const RealT velocity, const RealT dt) noexcept
		{
			const RealT* const __restrict u = uPadded + 1;
			const RealT lambda = dt / h;

			// Forward-difference predictor at indices -1..n-1 (stored at uPred[0..n])
			for (std::size_t k = 0; k <= n; ++k)
			{
				const std::ptrdiff_t idx = static_cast<std::ptrdiff_t>(k) - 1;
				const RealT f0 = EvalFlux<RealT, FluxTypeT>(u[idx], velocity);
				const RealT f1 = EvalFlux<RealT, FluxTypeT>(u[idx + 1], velocity);
				uPred[k] = u[idx] - lambda * (f1 - f0);
			}

			// Backward-difference corrector
			for (std::size_t i = 0; i < n; ++i)
			{
				const RealT fCurr = EvalFlux<RealT, FluxTypeT>(uPred[i + 1], velocity);
				const RealT fPrev = EvalFlux<RealT, FluxTypeT>(uPred[i], velocity);
				uOut[i * strideOut] = RealT { 0.5 } * (u[i] + uPred[i + 1] - lambda * (fCurr - fPrev));
			}
		}
	}	 // namespace host::kernel

	// Dimensionally split (Strang for 2nd order, Lie for 1st order) space-time step for 1D/2D/3D AdvectionPde.
	template<typename TimeSchemeT, std::size_t DimT, std::floating_point RealT, la::MemoryDomain ProviderT, AdvectionFluxType FluxTypeT>
		requires isSpaceTimeScheme<TimeSchemeT>
	inline void StepSpaceTime(auto&& uNext, const auto& uCurr, const RealT dt, const AdvectionPde<DimT, RealT, ProviderT, FluxTypeT>& problem,
							  SpaceTimeWorkspace<DimT, RealT, ProviderT>& ws) noexcept
	{
		static_assert(la::OnHost<ProviderT>(), "Space-time schemes currently require a host provider");

		const auto sweepLine = [&](RealT* const out, const std::size_t strideOut, const RealT* const in, const std::size_t strideIn, const std::size_t n,
								   const std::vector<RealT>& spacings, const BoundaryCondition<RealT>& lowBc, const BoundaryCondition<RealT>& highBc,
								   const RealT vel, const RealT subDt)
		{
			if (ws.lineBuf.size() < n + 2)
				ws.lineBuf.resize(n + 2);
			if (ws.halfBuf.size() < n + 1)
				ws.halfBuf.resize(n + 1);

			host::kernel::FillGhostCells1D<RealT, 1>(ws.lineBuf.data(), in, n, strideIn, spacings.front(), spacings.back(), lowBc, highBc);
			if constexpr (std::is_same_v<TimeSchemeT, LaxFriedrichs>)
				host::kernel::StepLaxFriedrichsLine1D<RealT, FluxTypeT>(out, strideOut, ws.lineBuf.data(), n, spacings.front(), vel, subDt);
			else if constexpr (std::is_same_v<TimeSchemeT, LaxWendroff>)
				host::kernel::StepLaxWendroffLine1D<RealT, FluxTypeT>(out, strideOut, ws.lineBuf.data(), ws.halfBuf.data(), n, spacings.front(), vel, subDt);
			else
				host::kernel::StepMacCormackLine1D<RealT, FluxTypeT>(out, strideOut, ws.lineBuf.data(), ws.halfBuf.data(), n, spacings.front(), vel, subDt);
		};

		if constexpr (DimT == 1)
		{
			sweepLine(uNext.Data(), 1, uCurr.Data(), 1, problem.grid.Count(0), problem.grid.Spacings(0), problem.bc.Low(0), problem.bc.High(0), problem.velocity[0], dt);
		}
		else if constexpr (DimT == 2)
		{
			ws.EnsureAllocated(problem.grid);
			const std::size_t nx = problem.grid.Count(0);
			const std::size_t ny = problem.grid.Count(1);

			const auto sweepX = [&](auto&& dst, const auto& src, const RealT subDt)
			{
				for (std::size_t j = 0; j < ny; ++j)
					sweepLine(dst.Data() + j * dst.LeadingDimension(), 1, src.Data() + j * src.LeadingDimension(), 1, nx, problem.grid.Spacings(0), problem.bc.Low(0),
							  problem.bc.High(0), problem.velocity[0], subDt);
			};
			const auto sweepY = [&](auto&& dst, const auto& src, const RealT subDt)
			{
				for (std::size_t i = 0; i < nx; ++i)
					sweepLine(dst.Data() + i, dst.LeadingDimension(), src.Data() + i, src.LeadingDimension(), ny, problem.grid.Spacings(1), problem.bc.Low(1),
							  problem.bc.High(1), problem.velocity[1], subDt);
			};

			if constexpr (TimeSchemeT::order == 1)
			{
				sweepX(ws.scratch, uCurr, dt);
				sweepY(uNext, ws.scratch, dt);
			}
			else
			{
				// Strang splitting: X(dt/2) -> Y(dt) -> X(dt/2) preserves 2nd order in 2D
				sweepX(ws.scratch, uCurr, RealT { 0.5 } * dt);
				sweepY(uNext, ws.scratch, dt);
				sweepX(ws.scratch, uNext, RealT { 0.5 } * dt);
				auto flatNext = AsFlatVectorView<2, RealT, ProviderT>(uNext);
				la::Copy(flatNext, AsConstFlatVectorView<2, RealT, ProviderT>(ws.scratch));
			}
		}
		else
		{
			ws.EnsureAllocated(problem.grid);
			const std::size_t nx = problem.grid.Count(0);
			const std::size_t ny = problem.grid.Count(1);
			const std::size_t nz = problem.grid.Count(2);

			const auto sweepX = [&](auto&& dst, const auto& src, const RealT subDt)
			{
				for (std::size_t k = 0; k < nz; ++k)
					for (std::size_t j = 0; j < ny; ++j)
						sweepLine(dst.Data() + j * dst.StrideCol() + k * dst.StrideSlice(), 1, src.Data() + j * src.StrideCol() + k * src.StrideSlice(), 1, nx,
								  problem.grid.Spacings(0), problem.bc.Low(0), problem.bc.High(0), problem.velocity[0], subDt);
			};
			const auto sweepY = [&](auto&& dst, const auto& src, const RealT subDt)
			{
				for (std::size_t k = 0; k < nz; ++k)
					for (std::size_t i = 0; i < nx; ++i)
						sweepLine(dst.Data() + i + k * dst.StrideSlice(), dst.StrideCol(), src.Data() + i + k * src.StrideSlice(), src.StrideCol(), ny,
								  problem.grid.Spacings(1), problem.bc.Low(1), problem.bc.High(1), problem.velocity[1], subDt);
			};
			const auto sweepZ = [&](auto&& dst, const auto& src, const RealT subDt)
			{
				for (std::size_t j = 0; j < ny; ++j)
					for (std::size_t i = 0; i < nx; ++i)
						sweepLine(dst.Data() + i + j * dst.StrideCol(), dst.StrideSlice(), src.Data() + i + j * src.StrideCol(), src.StrideSlice(), nz,
								  problem.grid.Spacings(2), problem.bc.Low(2), problem.bc.High(2), problem.velocity[2], subDt);
			};

			if constexpr (TimeSchemeT::order == 1)
			{
				sweepX(ws.scratch, uCurr, dt);
				sweepY(uNext, ws.scratch, dt);
				sweepZ(ws.scratch, uNext, dt);
				auto flatNext = AsFlatVectorView<3, RealT, ProviderT>(uNext);
				la::Copy(flatNext, AsConstFlatVectorView<3, RealT, ProviderT>(ws.scratch));
			}
			else
			{
				// Strang splitting: X(dt/2) -> Y(dt/2) -> Z(dt) -> Y(dt/2) -> X(dt/2)
				sweepX(ws.scratch, uCurr, RealT { 0.5 } * dt);
				sweepY(uNext, ws.scratch, RealT { 0.5 } * dt);
				sweepZ(ws.scratch, uNext, dt);
				sweepY(uNext, ws.scratch, RealT { 0.5 } * dt);
				sweepX(ws.scratch, uNext, RealT { 0.5 } * dt);
				auto flatNext = AsFlatVectorView<3, RealT, ProviderT>(uNext);
				la::Copy(flatNext, AsConstFlatVectorView<3, RealT, ProviderT>(ws.scratch));
			}
		}
	}
}	 // namespace pde

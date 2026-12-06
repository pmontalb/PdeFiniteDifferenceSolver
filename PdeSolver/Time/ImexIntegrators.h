#pragma once

#include "PdeSolver/Core/FieldTypes.h"
#include "PdeSolver/Problems/AdvectionDiffusionPde.h"
#include "PdeSolver/Space/SpatialOperator.h"
#include "PdeSolver/Time/LinearSolveHelper.h"

#include <LinearAlgebra.h>

#include <array>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <type_traits>
#include <vector>

namespace pde
{
	// 2nd-order IMEX Semi-Implicit BDF2 (Ascher-Ruuth-Wetton): explicit advection (e.g. WENO/TVD), implicit diffusion.
	struct ImexSbdf2
	{
		static constexpr std::size_t order = 2;
	};

	// 2nd-order L-stable stiffly accurate IMEX-ARK2 (ARS(2,2,2)): explicit advection, implicit diffusion, 1 matrix factor per step.
	struct ImexArk2
	{
		static constexpr std::size_t order = 2;
	};

	template<typename T>
	inline constexpr bool isImexTimeScheme = std::is_same_v<T, ImexSbdf2> || std::is_same_v<T, ImexArk2>;

	template<std::floating_point RealT>
	[[nodiscard]] consteval RealT ImexArk2Gamma() noexcept
	{
		double x = 1.4142135623730950488;
		for (int i = 0; i < 6; ++i)
			x = 0.5 * (x + 2.0 / x);
		return static_cast<RealT>(1.0 - 1.0 / x);
	}

	template<std::size_t DimT, std::floating_point RealT, la::MemoryDomain ProviderT>
	struct ImexWorkspace
	{
		FieldStorageT<DimT, RealT, ProviderT> rhs {};
		FieldStorageT<DimT, RealT, ProviderT> f0 {};
		FieldStorageT<DimT, RealT, ProviderT> f1 {};
		FieldStorageT<DimT, RealT, ProviderT> g1 {};
		FieldStorageT<DimT, RealT, ProviderT> u1 {};
		FieldStorageT<DimT, RealT, ProviderT> uPrev {};
		FieldStorageT<DimT, RealT, ProviderT> fPrev {};
		RealT dtPrev = RealT { 0 };
		bool hasPrev = false;
		SpatialScratch<DimT, RealT, ProviderT> spatialScratch {};

		void EnsureAllocated(const Grid<DimT, RealT>& grid, const bool needHistory) noexcept
		{
			if (rhs.Empty())
				rhs = MakeZeroField<ProviderT>(grid);
			if (f0.Empty())
				f0 = MakeZeroField<ProviderT>(grid);
			if (f1.Empty())
				f1 = MakeZeroField<ProviderT>(grid);
			if (g1.Empty())
				g1 = MakeZeroField<ProviderT>(grid);
			if (u1.Empty())
				u1 = MakeZeroField<ProviderT>(grid);
			if (needHistory)
			{
				if (uPrev.Empty())
					uPrev = MakeZeroField<ProviderT>(grid);
				if (fPrev.Empty())
					fPrev = MakeZeroField<ProviderT>(grid);
			}
		}

		void ResetHistory() noexcept
		{
			hasPrev = false;
			dtPrev = RealT { 0 };
		}
	};

	template<typename TimeSchemeT, typename SpaceSchemeT, std::size_t DimT, std::floating_point RealT, la::MemoryDomain ProviderT>
		requires isImexTimeScheme<TimeSchemeT>
	inline void StepImex(auto&& uNext, const auto& uCurr, const RealT dt, const AdvectionDiffusionPde<DimT, RealT, ProviderT>& problem,
						 ImexWorkspace<DimT, RealT, ProviderT>& ws) noexcept
	{
		using DiffScheme = typename SpaceSchemeTraits<SpaceSchemeT>::DiffusionScheme;
		static_assert(std::is_same_v<DiffScheme, Central2>, "IMEX integrators require Central2 for the implicit diffusion part");

		std::array<RealT, DimT> zeroVel {};
		zeroVel.fill(RealT { 0 });

		auto flatNext = AsFlatVectorView<DimT, RealT, ProviderT>(uNext);
		const auto flatCurr = AsConstFlatVectorView<DimT, RealT, ProviderT>(uCurr);

		if constexpr (std::is_same_v<TimeSchemeT, ImexArk2>)
		{
			ws.EnsureAllocated(problem.grid, false);

			constexpr RealT gamma = ImexArk2Gamma<RealT>();
			constexpr RealT delta = RealT { 1 } - RealT { 1 } / (RealT { 2 } * gamma);
			const RealT alpha = gamma * dt;

			auto flatRhs = AsFlatVectorView<DimT, RealT, ProviderT>(ws.rhs);
			const auto flatF0 = AsConstFlatVectorView<DimT, RealT, ProviderT>(ws.f0);
			const auto flatF1 = AsConstFlatVectorView<DimT, RealT, ProviderT>(ws.f1);
			const auto flatG1 = AsConstFlatVectorView<DimT, RealT, ProviderT>(ws.g1);
			auto flatU1 = AsFlatVectorView<DimT, RealT, ProviderT>(ws.u1);

			// Factor pure symmetric diffusion operator (I - gamma * dt * D * L) ONCE for both stages
			FactoredImplicitOperator<DimT, RealT, ProviderT, true> diffSys {};
			if (!diffSys.template Factor<Central2>(problem.grid, zeroVel, problem.diffusion, problem.bc, alpha))
			{
				assert(false);
				return;
			}

			// Stage 1: (I - gamma*dt*G) u1 = u^n + gamma*dt*F(u^n) + gamma*dt*b_bc
			EvaluateExplicitPart<SpaceSchemeT>(ws.f0, uCurr, problem, ws.spatialScratch);
			la::Copy(flatRhs, flatCurr);
			la::ScaledMultiplyAddEqual(flatRhs, flatF0, alpha);
			AddBoundaryRhs<Central2>(ws.rhs, problem.grid, zeroVel, problem.diffusion, problem.bc, alpha);

			la::Copy(flatU1, flatCurr);
			if (!diffSys.Solve(ws.u1, ws.rhs))
			{
				assert(false);
				return;
			}

			// Stage 2: (I - gamma*dt*G) u^{n+1} = u^n + dt*(delta*F(u^n) + (1-delta)*F(u1) + (1-gamma)*G(u1)) + gamma*dt*b_bc
			EvaluateExplicitPart<SpaceSchemeT>(ws.f1, ws.u1, problem, ws.spatialScratch);
			EvaluateImplicitPart<SpaceSchemeT>(ws.g1, ws.u1, problem, ws.spatialScratch);

			la::Copy(flatRhs, flatCurr);
			la::ScaledMultiplyAddEqual(flatRhs, flatF0, delta * dt);
			la::ScaledMultiplyAddEqual(flatRhs, flatF1, (RealT { 1 } - delta) * dt);
			la::ScaledMultiplyAddEqual(flatRhs, flatG1, (RealT { 1 } - gamma) * dt);
			AddBoundaryRhs<Central2>(ws.rhs, problem.grid, zeroVel, problem.diffusion, problem.bc, alpha);

			la::Copy(flatNext, AsConstFlatVectorView<DimT, RealT, ProviderT>(ws.u1));
			if (!diffSys.Solve(uNext, ws.rhs))
			{
				assert(false);
				return;
			}
		}
		else if constexpr (std::is_same_v<TimeSchemeT, ImexSbdf2>)
		{
			ws.EnsureAllocated(problem.grid, true);
			auto flatPrev = AsFlatVectorView<DimT, RealT, ProviderT>(ws.uPrev);
			auto flatFPrev = AsFlatVectorView<DimT, RealT, ProviderT>(ws.fPrev);

			if (!ws.hasPrev)
			{
				la::Copy(flatPrev, flatCurr);
				EvaluateExplicitPart<SpaceSchemeT>(ws.fPrev, uCurr, problem, ws.spatialScratch);
				StepImex<ImexArk2, SpaceSchemeT>(uNext, uCurr, dt, problem, ws);
				ws.dtPrev = dt;
				ws.hasPrev = true;
				return;
			}

			// Variable-step IMEX-SBDF2 with ratio r = dt / dtPrev
			const RealT r = dt / ws.dtPrev;
			const RealT alpha0 = (RealT { 1 } + RealT { 2 } * r) / (RealT { 1 } + r);
			const RealT cCurr = (RealT { 1 } + r) / alpha0;
			const RealT cPrev = -(r * r) / ((RealT { 1 } + r) * alpha0);
			const RealT effDt = dt / alpha0;

			EvaluateExplicitPart<SpaceSchemeT>(ws.f0, uCurr, problem, ws.spatialScratch);

			auto flatRhs = AsFlatVectorView<DimT, RealT, ProviderT>(ws.rhs);
			la::Copy(flatRhs, flatCurr);
			la::ScaledMultiplyAdd(flatRhs, AsConstFlatVectorView<DimT, RealT, ProviderT>(ws.uPrev), cPrev, cCurr);
			la::ScaledMultiplyAddEqual(flatRhs, AsConstFlatVectorView<DimT, RealT, ProviderT>(ws.f0), effDt * (RealT { 1 } + r));
			la::ScaledMultiplyAddEqual(flatRhs, AsConstFlatVectorView<DimT, RealT, ProviderT>(ws.fPrev), -effDt * r);
			AddBoundaryRhs<Central2>(ws.rhs, problem.grid, zeroVel, problem.diffusion, problem.bc, effDt);

			// Update history before solving (handles uNext aliasing uCurr)
			la::Copy(flatPrev, flatCurr);
			la::Copy(flatFPrev, AsConstFlatVectorView<DimT, RealT, ProviderT>(ws.f0));

			FactoredImplicitOperator<DimT, RealT, ProviderT, true> diffSys {};
			if (!diffSys.template Factor<Central2>(problem.grid, zeroVel, problem.diffusion, problem.bc, effDt))
			{
				assert(false);
				return;
			}

			la::Copy(flatNext, AsConstFlatVectorView<DimT, RealT, ProviderT>(ws.uPrev));
			if (!diffSys.Solve(uNext, ws.rhs))
			{
				assert(false);
				return;
			}

			ws.dtPrev = dt;
		}
	}
}	 // namespace pde

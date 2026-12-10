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
		// Scratch buffer for right-hand side evaluations.
		FieldStorageT<DimT, RealT, ProviderT> rhs {};
		// Explicit right-hand side at the start of the step.
		FieldStorageT<DimT, RealT, ProviderT> f0 {};
		// Explicit right-hand side at the intermediate stage.
		FieldStorageT<DimT, RealT, ProviderT> f1 {};
		// Implicit right-hand side at the intermediate stage.
		FieldStorageT<DimT, RealT, ProviderT> g1 {};
		// Intermediate stage solution field.
		FieldStorageT<DimT, RealT, ProviderT> u1 {};
		// Solution field from the previous step for multistep SBDF2.
		FieldStorageT<DimT, RealT, ProviderT> uPrev {};
		// Explicit right-hand side from the previous step for multistep SBDF2.
		FieldStorageT<DimT, RealT, ProviderT> fPrev {};
		// Time step size used in the previous step.
		RealT dtPrev = 0;
		// Whether valid previous-step history is available for SBDF2.
		bool hasPrev = false;
		// Reusable spatial scratch buffers for operator application.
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
			dtPrev = 0;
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
		zeroVel.fill(0);

		if constexpr (std::is_same_v<TimeSchemeT, ImexArk2>)
		{
			ws.EnsureAllocated(problem.grid, false);

			constexpr auto gamma = ImexArk2Gamma<RealT>();
			constexpr auto delta = 1 - 1 / (2 * gamma);
			const auto alpha = gamma * dt;

			// Factor pure symmetric diffusion operator (I - gamma * dt * D * L) ONCE for both stages
			FactoredImplicitOperator<DimT, RealT, ProviderT, true> diffSys {};
			if (!diffSys.template Factor<Central2>(problem.grid, zeroVel, problem.diffusion, problem.bc, alpha))
			{
				// LCOV_EXCL_START
				assert(false);
				return;
				// LCOV_EXCL_STOP
			}

			// Stage 1: (I - gamma*dt*G) u1 = u^n + gamma*dt*F(u^n) + gamma*dt*b_bc
			EvaluateExplicitPart<SpaceSchemeT>(ws.f0, uCurr, problem, ws.spatialScratch);
			ws.rhs.CopyFrom(uCurr);
			AddEqualField<DimT>(ws.rhs, ws.f0, alpha);
			AddBoundaryRhs<Central2>(ws.rhs, problem.grid, zeroVel, problem.diffusion, problem.bc, alpha);

			ws.u1.CopyFrom(uCurr);
			if (!diffSys.Solve(ws.u1, ws.rhs))
			{
				// LCOV_EXCL_START
				assert(false);
				return;
				// LCOV_EXCL_STOP
			}

			// Stage 2: (I - gamma*dt*G) u^{n+1} = u^n + dt*(delta*F(u^n) + (1-delta)*F(u1) + (1-gamma)*G(u1)) + gamma*dt*b_bc
			EvaluateExplicitPart<SpaceSchemeT>(ws.f1, ws.u1, problem, ws.spatialScratch);
			EvaluateImplicitPart<SpaceSchemeT>(ws.g1, ws.u1, problem, ws.spatialScratch);

			ws.rhs.CopyFrom(uCurr);
			AddEqualField<DimT>(ws.rhs, ws.f0, delta * dt);
			AddEqualField<DimT>(ws.rhs, ws.f1, (1 - delta) * dt);
			AddEqualField<DimT>(ws.rhs, ws.g1, (1 - gamma) * dt);
			AddBoundaryRhs<Central2>(ws.rhs, problem.grid, zeroVel, problem.diffusion, problem.bc, alpha);

			uNext.CopyFrom(ws.u1);
			if (!diffSys.Solve(uNext, ws.rhs))
			{
				// LCOV_EXCL_START
				assert(false);
				return;
				// LCOV_EXCL_STOP
			}
		}
		else if constexpr (std::is_same_v<TimeSchemeT, ImexSbdf2>)
		{
			ws.EnsureAllocated(problem.grid, true);

			if (!ws.hasPrev)
			{
				ws.uPrev.CopyFrom(uCurr);
				EvaluateExplicitPart<SpaceSchemeT>(ws.fPrev, uCurr, problem, ws.spatialScratch);
				StepImex<ImexArk2, SpaceSchemeT>(uNext, uCurr, dt, problem, ws);
				ws.dtPrev = dt;
				ws.hasPrev = true;
				return;
			}

			// Variable-step IMEX-SBDF2 with ratio r = dt / dtPrev
			const auto r = dt / ws.dtPrev;
			const auto alpha0 = (1 + 2 * r) / (1 + r);
			const auto cCurr = (1 + r) / alpha0;
			const auto cPrev = -(r * r) / ((1 + r) * alpha0);
			const auto effDt = dt / alpha0;

			EvaluateExplicitPart<SpaceSchemeT>(ws.f0, uCurr, problem, ws.spatialScratch);

			ws.rhs.CopyFrom(uCurr);
			AddEqualField<DimT>(ws.rhs, ws.uPrev, cPrev, cCurr);
			AddEqualField<DimT>(ws.rhs, ws.f0, effDt * (1 + r));
			AddEqualField<DimT>(ws.rhs, ws.fPrev, -effDt * r);
			AddBoundaryRhs<Central2>(ws.rhs, problem.grid, zeroVel, problem.diffusion, problem.bc, effDt);

			// Update history before solving (handles uNext aliasing uCurr)
			ws.uPrev.CopyFrom(uCurr);
			ws.fPrev.CopyFrom(ws.f0);

			FactoredImplicitOperator<DimT, RealT, ProviderT, true> diffSys {};
			if (!diffSys.template Factor<Central2>(problem.grid, zeroVel, problem.diffusion, problem.bc, effDt))
			{
				// LCOV_EXCL_START
				assert(false);
				return;
				// LCOV_EXCL_STOP
			}

			uNext.CopyFrom(ws.uPrev);
			if (!diffSys.Solve(uNext, ws.rhs))
			{
				// LCOV_EXCL_START
				assert(false);
				return;
				// LCOV_EXCL_STOP
			}

			ws.dtPrev = dt;
		}
	}
}	 // namespace pde

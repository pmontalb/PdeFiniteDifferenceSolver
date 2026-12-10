#pragma once

#include "PdeSolver/Core/FieldTypes.h"
#include "PdeSolver/Space/SpatialOperator.h"
#include "PdeSolver/Time/ExplicitRungeKutta.h"

#include <LinearAlgebra.h>

#include <array>
#include <concepts>
#include <cstddef>
#include <type_traits>

namespace pde
{
	// Explicit linear multistep Adams-Bashforth of order 2, 3, or 4 (1 RHS evaluation per step after RK4 startup).
	template<std::size_t OrderT>
		requires (OrderT >= 2 && OrderT <= 4)
	struct AdamsBashforth
	{
		static constexpr std::size_t order = OrderT;
	};

	using AdamsBashforth2 = AdamsBashforth<2>;
	using AdamsBashforth3 = AdamsBashforth<3>;
	using AdamsBashforth4 = AdamsBashforth<4>;

	using Ab2 = AdamsBashforth2;
	using Ab3 = AdamsBashforth3;
	using Ab4 = AdamsBashforth4;

	// Explicit 2nd-order time-reversible Leapfrog multistep scheme: u^{n+1} = u^{n-1} + 2 * dt * L(u^n).
	struct Leapfrog
	{
		static constexpr std::size_t order = 2;
	};

	template<typename T>
	inline constexpr bool isAdamsBashforthScheme = false;

	template<std::size_t OrderT>
	inline constexpr bool isAdamsBashforthScheme<AdamsBashforth<OrderT>> = true;

	template<typename T>
	inline constexpr bool isMultistepExplicitScheme = isAdamsBashforthScheme<T> || std::is_same_v<T, Leapfrog>;

	template<std::size_t DimT, std::floating_point RealT, la::MemoryDomain ProviderT>
	struct MultistepWorkspace
	{
		// Circular history of past RHS evaluations for Adams-Bashforth.
		std::array<FieldStorageT<DimT, RealT, ProviderT>, 4> rhsHistory {};
		// Explicit RK4 workspace used during multistep startup steps.
		ExplicitRkWorkspace<DimT, RealT, ProviderT> startupWs {};
		// Number of populated entries in the RHS history buffer.
		std::size_t historyCount = 0;

		void EnsureAllocated(const Grid<DimT, RealT>& grid, const std::size_t numSlots) noexcept
		{
			for (std::size_t i = 0; i < numSlots; ++i)
			{
				if (rhsHistory[i].Empty())
					rhsHistory[i] = MakeZeroField<ProviderT>(grid);
			}
		}

		void ResetHistory() noexcept { historyCount = 0; }
	};

	template<typename TimeSchemeT, typename SpaceSchemeT, typename ProblemT>
		requires isMultistepExplicitScheme<TimeSchemeT>
	inline void StepMultistepExplicit(auto&& uNext, const auto& uCurr, const typename ProblemT::RealType dt, const ProblemT& problem,
									  MultistepWorkspace<ProblemT::dimensions, typename ProblemT::RealType, ProblemT::provider>& ws) noexcept
	{
		constexpr auto dim = ProblemT::dimensions;
		using RealT = typename ProblemT::RealType;

		if constexpr (std::is_same_v<TimeSchemeT, Leapfrog>)
		{
			// Slot 0 stores u^{n-1}, slot 1 stores L(u^n)
			ws.EnsureAllocated(problem.grid, 2);

			if (ws.historyCount == 0)
			{
				ws.rhsHistory[0].CopyFrom(uCurr);
				StepExplicitRk<Rk4, SpaceSchemeT>(uNext, uCurr, dt, problem, ws.startupWs);
				ws.historyCount = 1;
				return;
			}

			EvaluateRhs<SpaceSchemeT>(ws.rhsHistory[1], uCurr, problem, ws.startupWs.spatialScratch);

			// Compute u^{n+1} = u^{n-1} + 2 * dt * L(u^n) while saving u^n -> u^{n-1} safely (even if uNext aliases uCurr)
			if (uNext.Data() == uCurr.Data())
			{
				// Use startupWs.stage as temp to hold u^n before overwriting uNext
				ws.startupWs.EnsureAllocated(problem.grid, 2);
				ws.startupWs.stage.CopyFrom(uCurr);
				uNext.CopyFrom(ws.rhsHistory[0]);
				AddEqualField<dim>(uNext, ws.rhsHistory[1], 2 * dt);
				ws.rhsHistory[0].CopyFrom(ws.startupWs.stage);
			}
			else
			{
				uNext.CopyFrom(ws.rhsHistory[0]);
				AddEqualField<dim>(uNext, ws.rhsHistory[1], 2 * dt);
				ws.rhsHistory[0].CopyFrom(uCurr);
			}
			return;
		}
		else
		{
			constexpr auto order = TimeSchemeT::order;
			ws.EnsureAllocated(problem.grid, order);

			// Evaluate f^n = L(u^n) into slot 0 after shifting older history slots right (slot k holds f^{n-k})
			for (std::size_t k = std::min(ws.historyCount, order - 1); k > 0; --k)
				ws.rhsHistory[k].CopyFrom(ws.rhsHistory[k - 1]);
			EvaluateRhs<SpaceSchemeT>(ws.rhsHistory[0], uCurr, problem, ws.startupWs.spatialScratch);

			// Bootstrap the first (order - 1) steps with RK4 so global order stays exact
			if (ws.historyCount + 1 < order)
			{
				StepExplicitRk<Rk4, SpaceSchemeT>(uNext, uCurr, dt, problem, ws.startupWs);
				++ws.historyCount;
				return;
			}

			if (uNext.Data() != uCurr.Data())
				uNext.CopyFrom(uCurr);

			if constexpr (order == 2)
			{
				AddEqualField<dim>(uNext, ws.rhsHistory[0], RealT { 1.5 } * dt);
				AddEqualField<dim>(uNext, ws.rhsHistory[1], RealT { -0.5 } * dt);
			}
			else if constexpr (order == 3)
			{
				AddEqualField<dim>(uNext, ws.rhsHistory[0], (static_cast<RealT>(23) / static_cast<RealT>(12)) * dt);
				AddEqualField<dim>(uNext, ws.rhsHistory[1], (static_cast<RealT>(-16) / static_cast<RealT>(12)) * dt);
				AddEqualField<dim>(uNext, ws.rhsHistory[2], (static_cast<RealT>(5) / static_cast<RealT>(12)) * dt);
			}
			else
			{
				AddEqualField<dim>(uNext, ws.rhsHistory[0], (static_cast<RealT>(55) / static_cast<RealT>(24)) * dt);
				AddEqualField<dim>(uNext, ws.rhsHistory[1], (static_cast<RealT>(-59) / static_cast<RealT>(24)) * dt);
				AddEqualField<dim>(uNext, ws.rhsHistory[2], (static_cast<RealT>(37) / static_cast<RealT>(24)) * dt);
				AddEqualField<dim>(uNext, ws.rhsHistory[3], (static_cast<RealT>(-9) / static_cast<RealT>(24)) * dt);
			}
		}
	}
}	 // namespace pde

#pragma once

#include "PdeSolver/Core/FieldTypes.h"
#include "PdeSolver/Space/SpatialOperator.h"

#include <LinearAlgebra.h>

#include <concepts>
#include <cstddef>
#include <type_traits>
#include <vector>

namespace pde
{
	struct ExplicitEuler
	{
		static constexpr std::size_t order = 1;
	};

	// Classical 2-stage 2nd-order Runge-Kutta (Heun / explicit trapezoidal).
	struct Rk2
	{
		static constexpr std::size_t order = 2;
	};

	// Classical Kutta 3-stage 3rd-order Runge-Kutta.
	struct Rk3
	{
		static constexpr std::size_t order = 3;
	};

	// Classical 4-stage 4th-order Runge-Kutta.
	struct Rk4
	{
		static constexpr std::size_t order = 4;
	};

	// Strong-Stability-Preserving 2-stage 2nd-order RK (Heun).
	struct SspRk2
	{
		static constexpr std::size_t order = 2;
	};

	// Strong-Stability-Preserving 3-stage 3rd-order RK (Shu-Osher, optimal CFL = 1).
	struct SspRk3
	{
		static constexpr std::size_t order = 3;
	};

	template<typename T>
	inline constexpr bool isExplicitRkScheme =
		std::is_same_v<T, ExplicitEuler> || std::is_same_v<T, Rk2> || std::is_same_v<T, Rk3> || std::is_same_v<T, Rk4> || std::is_same_v<T, SspRk2>
		|| std::is_same_v<T, SspRk3>;

	template<std::size_t DimT, std::floating_point RealT, la::Provider ProviderT>
	struct ExplicitRkWorkspace
	{
		FieldStorageT<DimT, RealT, ProviderT> stage {};
		FieldStorageT<DimT, RealT, ProviderT> k1 {};
		FieldStorageT<DimT, RealT, ProviderT> k2 {};
		FieldStorageT<DimT, RealT, ProviderT> k3 {};
		FieldStorageT<DimT, RealT, ProviderT> k4 {};
		std::vector<RealT> lineBuf {};

		void EnsureAllocated(const Grid<DimT, RealT>& grid, const std::size_t numBuffers) noexcept
		{
			const auto ensure = [&](FieldStorageT<DimT, RealT, ProviderT>& buf)
			{
				if (buf.Empty())
					buf = MakeZeroField<ProviderT>(grid);
			};

			if (numBuffers >= 1)
				ensure(k1);
			if (numBuffers >= 2)
				ensure(stage);
			if (numBuffers >= 3)
				ensure(k2);
			if (numBuffers >= 4)
				ensure(k3);
			if (numBuffers >= 5)
				ensure(k4);
		}
	};

	template<typename TimeSchemeT, typename SpaceSchemeT, typename ProblemT>
		requires isExplicitRkScheme<TimeSchemeT>
	inline void StepExplicitRk(auto&& uNext, const auto& uCurr, const typename ProblemT::RealType dt, const ProblemT& problem,
							   ExplicitRkWorkspace<ProblemT::dimensions, typename ProblemT::RealType, ProblemT::provider>& ws) noexcept
	{
		constexpr std::size_t dim = ProblemT::dimensions;
		using RealT = typename ProblemT::RealType;
		constexpr la::Provider provider = ProblemT::provider;

		auto flatNext = AsFlatVectorView<dim, RealT, provider>(uNext);
		const auto flatCurr = AsConstFlatVectorView<dim, RealT, provider>(uCurr);

		if constexpr (std::is_same_v<TimeSchemeT, ExplicitEuler>)
		{
			ws.EnsureAllocated(problem.grid, 1);
			EvaluateRhs<SpaceSchemeT>(ws.k1.View(), uCurr, problem, ws.lineBuf);
			if (uNext.Data() != uCurr.Data())
				la::Copy(flatNext, flatCurr);
			la::ScaledMultiplyAddEqual(flatNext, AsConstFlatVectorView<dim, RealT, provider>(ws.k1), dt);
		}
		else if constexpr (std::is_same_v<TimeSchemeT, Rk2> || std::is_same_v<TimeSchemeT, SspRk2>)
		{
			ws.EnsureAllocated(problem.grid, 3);
			auto flatStage = AsFlatVectorView<dim, RealT, provider>(ws.stage);
			const auto flatK1 = AsConstFlatVectorView<dim, RealT, provider>(ws.k1);
			const auto flatK2 = AsConstFlatVectorView<dim, RealT, provider>(ws.k2);

			// k1 = L(u^n), u1 = u^n + dt * k1
			EvaluateRhs<SpaceSchemeT>(ws.k1.View(), uCurr, problem, ws.lineBuf);
			la::Copy(flatStage, flatCurr);
			la::ScaledMultiplyAddEqual(flatStage, flatK1, dt);

			// k2 = L(u1), u^{n+1} = u^n + 0.5 * dt * (k1 + k2)
			EvaluateRhs<SpaceSchemeT>(ws.k2.View(), ws.stage, problem, ws.lineBuf);
			if (uNext.Data() != uCurr.Data())
				la::Copy(flatNext, flatCurr);
			la::ScaledMultiplyAddEqual(flatNext, flatK1, RealT { 0.5 } * dt);
			la::ScaledMultiplyAddEqual(flatNext, flatK2, RealT { 0.5 } * dt);
		}
		else if constexpr (std::is_same_v<TimeSchemeT, SspRk3>)
		{
			// Shu-Osher 3-stage SSP-RK3:
			//   u1 = u^n + dt * L(u^n)
			//   u2 = 3/4 u^n + 1/4 u1 + 1/4 dt * L(u1)
			//   u^{n+1} = 1/3 u^n + 2/3 u2 + 2/3 dt * L(u2)
			ws.EnsureAllocated(problem.grid, 3);
			auto flatStage = AsFlatVectorView<dim, RealT, provider>(ws.stage);
			const auto flatK1 = AsConstFlatVectorView<dim, RealT, provider>(ws.k1);
			auto flatU2 = AsFlatVectorView<dim, RealT, provider>(ws.k2);

			// Stage 1: stage = u^n + dt * L(u^n)
			EvaluateRhs<SpaceSchemeT>(ws.k1.View(), uCurr, problem, ws.lineBuf);
			la::Copy(flatStage, flatCurr);
			la::ScaledMultiplyAddEqual(flatStage, flatK1, dt);

			// Stage 2: u2 = 0.75 * u^n + 0.25 * (stage + dt * L(stage))
			EvaluateRhs<SpaceSchemeT>(ws.k1.View(), ws.stage, problem, ws.lineBuf);
			la::ScaledMultiplyAddEqual(flatStage, flatK1, dt);
			la::Copy(flatU2, flatCurr);
			la::ScaledMultiplyAdd(flatU2, AsConstFlatVectorView<dim, RealT, provider>(ws.stage), RealT { 0.25 }, RealT { 0.75 });

			// Stage 3: u^{n+1} = (1/3) * u^n + (2/3) * (u2 + dt * L(u2))
			EvaluateRhs<SpaceSchemeT>(ws.k1.View(), ws.k2, problem, ws.lineBuf);
			la::ScaledMultiplyAddEqual(flatU2, flatK1, dt);
			if (uNext.Data() != uCurr.Data())
				la::Copy(flatNext, flatCurr);
			la::ScaledMultiplyAdd(flatNext, AsConstFlatVectorView<dim, RealT, provider>(ws.k2), RealT { 2 } / RealT { 3 }, RealT { 1 } / RealT { 3 });
		}
		else if constexpr (std::is_same_v<TimeSchemeT, Rk3>)
		{
			// Classical Kutta 3rd-order RK:
			//   k1 = L(u^n)
			//   k2 = L(u^n + 0.5*dt*k1)
			//   k3 = L(u^n - dt*k1 + 2*dt*k2)
			//   u^{n+1} = u^n + dt/6 * (k1 + 4*k2 + k3)
			ws.EnsureAllocated(problem.grid, 4);
			auto flatStage = AsFlatVectorView<dim, RealT, provider>(ws.stage);
			const auto flatK1 = AsConstFlatVectorView<dim, RealT, provider>(ws.k1);
			const auto flatK2 = AsConstFlatVectorView<dim, RealT, provider>(ws.k2);
			const auto flatK3 = AsConstFlatVectorView<dim, RealT, provider>(ws.k3);

			EvaluateRhs<SpaceSchemeT>(ws.k1.View(), uCurr, problem, ws.lineBuf);

			la::Copy(flatStage, flatCurr);
			la::ScaledMultiplyAddEqual(flatStage, flatK1, RealT { 0.5 } * dt);
			EvaluateRhs<SpaceSchemeT>(ws.k2.View(), ws.stage, problem, ws.lineBuf);

			la::Copy(flatStage, flatCurr);
			la::ScaledMultiplyAddEqual(flatStage, flatK1, -dt);
			la::ScaledMultiplyAddEqual(flatStage, flatK2, RealT { 2 } * dt);
			EvaluateRhs<SpaceSchemeT>(ws.k3.View(), ws.stage, problem, ws.lineBuf);

			if (uNext.Data() != uCurr.Data())
				la::Copy(flatNext, flatCurr);
			la::ScaledMultiplyAddEqual(flatNext, flatK1, dt / RealT { 6 });
			la::ScaledMultiplyAddEqual(flatNext, flatK2, (RealT { 4 } / RealT { 6 }) * dt);
			la::ScaledMultiplyAddEqual(flatNext, flatK3, dt / RealT { 6 });
		}
		else if constexpr (std::is_same_v<TimeSchemeT, Rk4>)
		{
			ws.EnsureAllocated(problem.grid, 5);
			auto flatStage = AsFlatVectorView<dim, RealT, provider>(ws.stage);
			const auto flatK1 = AsConstFlatVectorView<dim, RealT, provider>(ws.k1);
			const auto flatK2 = AsConstFlatVectorView<dim, RealT, provider>(ws.k2);
			const auto flatK3 = AsConstFlatVectorView<dim, RealT, provider>(ws.k3);
			const auto flatK4 = AsConstFlatVectorView<dim, RealT, provider>(ws.k4);

			EvaluateRhs<SpaceSchemeT>(ws.k1.View(), uCurr, problem, ws.lineBuf);

			la::Copy(flatStage, flatCurr);
			la::ScaledMultiplyAddEqual(flatStage, flatK1, RealT { 0.5 } * dt);
			EvaluateRhs<SpaceSchemeT>(ws.k2.View(), ws.stage, problem, ws.lineBuf);

			la::Copy(flatStage, flatCurr);
			la::ScaledMultiplyAddEqual(flatStage, flatK2, RealT { 0.5 } * dt);
			EvaluateRhs<SpaceSchemeT>(ws.k3.View(), ws.stage, problem, ws.lineBuf);

			la::Copy(flatStage, flatCurr);
			la::ScaledMultiplyAddEqual(flatStage, flatK3, dt);
			EvaluateRhs<SpaceSchemeT>(ws.k4.View(), ws.stage, problem, ws.lineBuf);

			if (uNext.Data() != uCurr.Data())
				la::Copy(flatNext, flatCurr);
			const RealT sixthDt = dt / RealT { 6 };
			const RealT thirdDt = dt / RealT { 3 };
			la::ScaledMultiplyAddEqual(flatNext, flatK1, sixthDt);
			la::ScaledMultiplyAddEqual(flatNext, flatK2, thirdDt);
			la::ScaledMultiplyAddEqual(flatNext, flatK3, thirdDt);
			la::ScaledMultiplyAddEqual(flatNext, flatK4, sixthDt);
		}
	}
}	 // namespace pde

#pragma once

#include "PdeSolver/Core/FieldTypes.h"
#include "PdeSolver/Problems/WavePde.h"
#include "PdeSolver/Space/SpatialOperator.h"
#include "PdeSolver/Time/LinearSolveHelper.h"

#include <LinearAlgebra.h>

#include <cassert>
#include <concepts>
#include <cstddef>
#include <type_traits>
#include <vector>

namespace pde
{
	// 1st-order explicit Euler for 2nd-order wave equation (primarily for educational comparison).
	struct ExplicitEulerWave
	{
		static constexpr std::size_t order = 1;
	};

	// Symplectic 2nd-order Störmer-Verlet / Velocity-Verlet for WavePde (conserves discrete energy).
	struct VelocityVerlet
	{
		static constexpr std::size_t order = 2;
	};

	// Implicit 2nd-order Newmark-beta method (default: beta = 1/4, gamma = 1/2, average acceleration, unconditionally stable & energy-conserving).
	template<int BetaNumT = 1, int BetaDenT = 4, int GammaNumT = 1, int GammaDenT = 2>
	struct NewmarkBetaScheme
	{
		static constexpr std::size_t order = 2;

		template<std::floating_point RealT>
		[[nodiscard]] static consteval RealT Beta() noexcept
		{
			return static_cast<RealT>(BetaNumT) / static_cast<RealT>(BetaDenT);
		}

		template<std::floating_point RealT>
		[[nodiscard]] static consteval RealT Gamma() noexcept
		{
			return static_cast<RealT>(GammaNumT) / static_cast<RealT>(GammaDenT);
		}
	};

	using NewmarkBeta = NewmarkBetaScheme<1, 4, 1, 2>;

	template<typename T>
	inline constexpr bool isNewmarkBetaScheme = false;

	template<int BN, int BD, int GN, int GD>
	inline constexpr bool isNewmarkBetaScheme<NewmarkBetaScheme<BN, BD, GN, GD>> = true;

	template<typename T>
	inline constexpr bool isWaveTimeScheme = std::is_same_v<T, ExplicitEulerWave> || std::is_same_v<T, VelocityVerlet> || isNewmarkBetaScheme<T>;

	template<std::size_t DimT, std::floating_point RealT, la::MemoryDomain ProviderT>
	struct WaveWorkspace
	{
		FieldStorageT<DimT, RealT, ProviderT> accel {};
		FieldStorageT<DimT, RealT, ProviderT> uPred {};
		FieldStorageT<DimT, RealT, ProviderT> vPred {};
		SpatialScratch<DimT, RealT, ProviderT> spatialScratch {};

		void EnsureAllocated(const Grid<DimT, RealT>& grid, const bool needPredictors) noexcept
		{
			if (accel.Empty())
				accel = MakeZeroField<ProviderT>(grid);
			if (needPredictors)
			{
				if (uPred.Empty())
					uPred = MakeZeroField<ProviderT>(grid);
				if (vPred.Empty())
					vPred = MakeZeroField<ProviderT>(grid);
			}
		}
	};

	template<typename TimeSchemeT, typename SpaceSchemeT, std::size_t DimT, std::floating_point RealT, la::MemoryDomain ProviderT>
		requires isWaveTimeScheme<TimeSchemeT>
	inline void StepWave(auto&& uNext, auto&& vNext, const auto& uCurr, const auto& vCurr, const RealT dt, const WavePde<DimT, RealT, ProviderT>& problem,
						 WaveWorkspace<DimT, RealT, ProviderT>& ws) noexcept
	{
		auto flatUNext = AsFlatVectorView<DimT, RealT, ProviderT>(uNext);
		auto flatVNext = AsFlatVectorView<DimT, RealT, ProviderT>(vNext);
		const auto flatUCurr = AsConstFlatVectorView<DimT, RealT, ProviderT>(uCurr);
		const auto flatVCurr = AsConstFlatVectorView<DimT, RealT, ProviderT>(vCurr);

		if constexpr (std::is_same_v<TimeSchemeT, ExplicitEulerWave>)
		{
			ws.EnsureAllocated(problem.grid, false);
			EvaluateRhs<SpaceSchemeT>(ws.accel, uCurr, problem, ws.spatialScratch);

			if (uNext.Data() != uCurr.Data())
				la::Copy(flatUNext, flatUCurr);
			la::ScaledMultiplyAddEqual(flatUNext, flatVCurr, dt);

			if (vNext.Data() != vCurr.Data())
				la::Copy(flatVNext, flatVCurr);
			la::ScaledMultiplyAddEqual(flatVNext, AsConstFlatVectorView<DimT, RealT, ProviderT>(ws.accel), dt);
		}
		else if constexpr (std::is_same_v<TimeSchemeT, VelocityVerlet>)
		{
			ws.EnsureAllocated(problem.grid, false);
			const auto flatAccel = AsConstFlatVectorView<DimT, RealT, ProviderT>(ws.accel);

			// 1. a^n = c^2 * laplacian(u^n)
			EvaluateRhs<SpaceSchemeT>(ws.accel, uCurr, problem, ws.spatialScratch);

			// 2. v^{n+1/2} = v^n + 0.5 * dt * a^n
			if (vNext.Data() != vCurr.Data())
				la::Copy(flatVNext, flatVCurr);
			la::ScaledMultiplyAddEqual(flatVNext, flatAccel, RealT { 0.5 } * dt);

			// 3. u^{n+1} = u^n + dt * v^{n+1/2}
			if (uNext.Data() != uCurr.Data())
				la::Copy(flatUNext, flatUCurr);
			la::ScaledMultiplyAddEqual(flatUNext, AsConstFlatVectorView<DimT, RealT, ProviderT>(vNext), dt);

			// 4. a^{n+1} = c^2 * laplacian(u^{n+1})
			EvaluateRhs<SpaceSchemeT>(ws.accel, uNext, problem, ws.spatialScratch);

			// 5. v^{n+1} = v^{n+1/2} + 0.5 * dt * a^{n+1}
			la::ScaledMultiplyAddEqual(flatVNext, flatAccel, RealT { 0.5 } * dt);
		}
		else if constexpr (isNewmarkBetaScheme<TimeSchemeT>)
		{
			static_assert(std::is_same_v<SpaceSchemeT, Central2>, "Implicit NewmarkBeta requires Central2 spatial discretization");
			ws.EnsureAllocated(problem.grid, true);

			constexpr RealT beta = TimeSchemeT::template Beta<RealT>();
			constexpr RealT gamma = TimeSchemeT::template Gamma<RealT>();
			const RealT dt2 = dt * dt;
			const RealT alpha = beta * dt2;

			const auto flatAccel = AsConstFlatVectorView<DimT, RealT, ProviderT>(ws.accel);
			auto flatUPred = AsFlatVectorView<DimT, RealT, ProviderT>(ws.uPred);
			auto flatVPred = AsFlatVectorView<DimT, RealT, ProviderT>(ws.vPred);

			// a^n = c^2 * laplacian(u^n)
			EvaluateRhs<SpaceSchemeT>(ws.accel, uCurr, problem, ws.spatialScratch);

			// Predictor:
			//   uPred = u^n + dt * v^n + dt^2 * (0.5 - beta) * a^n
			//   vPred = v^n + dt * (1 - gamma) * a^n
			la::Copy(flatUPred, flatUCurr);
			la::ScaledMultiplyAddEqual(flatUPred, flatVCurr, dt);
			la::ScaledMultiplyAddEqual(flatUPred, flatAccel, dt2 * (RealT { 0.5 } - beta));

			la::Copy(flatVPred, flatVCurr);
			la::ScaledMultiplyAddEqual(flatVPred, flatAccel, dt * (RealT { 1 } - gamma));

			// Save uPred before adding boundary RHS into rhs = accel buffer
			auto flatRhs = AsFlatVectorView<DimT, RealT, ProviderT>(ws.accel);
			la::Copy(flatRhs, AsConstFlatVectorView<DimT, RealT, ProviderT>(ws.uPred));
			const auto vel = ProblemVelocity(problem);
			const RealT diff = ProblemDiffusion(problem);
			AddBoundaryRhs<Central2>(ws.accel, problem.grid, vel, diff, problem.bc, alpha);

			// Solve (I - beta * dt^2 * c^2 * L) u^{n+1} = uPred + alpha * b_bc
			FactoredImplicitOperator<DimT, RealT, ProviderT, true> linSys {};
			if (!linSys.Factor(problem.grid, vel, diff, problem.bc, alpha))
			{
				assert(false);
				return;
			}

			// Initial guess for iterative solvers: uPred
			la::Copy(flatUNext, AsConstFlatVectorView<DimT, RealT, ProviderT>(ws.uPred));
			if (!linSys.Solve(uNext, ws.accel))
			{
				assert(false);
				return;
			}

			// Corrector:
			//   a^{n+1} = (u^{n+1} - uPred) / (beta * dt^2)
			//   v^{n+1} = vPred + gamma * dt * a^{n+1}
			la::Copy(flatVNext, AsConstFlatVectorView<DimT, RealT, ProviderT>(ws.vPred));
			const RealT scaleV = gamma * dt / alpha;
			la::ScaledMultiplyAddEqual(flatVNext, AsConstFlatVectorView<DimT, RealT, ProviderT>(uNext), scaleV);
			la::ScaledMultiplyAddEqual(flatVNext, AsConstFlatVectorView<DimT, RealT, ProviderT>(ws.uPred), -scaleV);
		}
	}
}	 // namespace pde

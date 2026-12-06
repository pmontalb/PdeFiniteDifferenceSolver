#pragma once

#include "PdeSolver/Core/FieldTypes.h"
#include "PdeSolver/Space/SpatialOperator.h"

#include <LinearAlgebra.h>

#include <algorithm>
#include <cmath>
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

	// Ralston's 2-stage 2nd-order Runge-Kutta (minimum truncation error bound, c2 = 2/3).
	struct RungeKuttaRalston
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

	// Kutta's 3/8-rule 4-stage 4th-order Runge-Kutta.
	struct RungeKuttaThreeEight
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

	// Adaptive 6-stage embedded Runge-Kutta-Fehlberg 4(5) with automatic sub-stepping across dt.
	struct RungeKuttaFehlberg45
	{
		static constexpr std::size_t order = 5;
	};

	using Rkf45 = RungeKuttaFehlberg45;

	template<typename T>
	inline constexpr bool isExplicitRkScheme =
		std::is_same_v<T, ExplicitEuler> || std::is_same_v<T, Rk2> || std::is_same_v<T, RungeKuttaRalston> || std::is_same_v<T, Rk3> || std::is_same_v<T, Rk4>
		|| std::is_same_v<T, RungeKuttaThreeEight> || std::is_same_v<T, SspRk2> || std::is_same_v<T, SspRk3> || std::is_same_v<T, RungeKuttaFehlberg45>;

	template<std::size_t DimT, std::floating_point RealT, la::MemoryDomain ProviderT>
	struct ExplicitRkWorkspace
	{
		FieldStorageT<DimT, RealT, ProviderT> stage {};
		FieldStorageT<DimT, RealT, ProviderT> k1 {};
		FieldStorageT<DimT, RealT, ProviderT> k2 {};
		FieldStorageT<DimT, RealT, ProviderT> k3 {};
		FieldStorageT<DimT, RealT, ProviderT> k4 {};
		FieldStorageT<DimT, RealT, ProviderT> k5 {};
		FieldStorageT<DimT, RealT, ProviderT> k6 {};
		FieldStorageT<DimT, RealT, ProviderT> errBuf {};
		SpatialScratch<DimT, RealT, ProviderT> spatialScratch {};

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
			if (numBuffers >= 6)
				ensure(k5);
			if (numBuffers >= 7)
				ensure(k6);
			if (numBuffers >= 8)
				ensure(errBuf);
		}
	};

	template<typename TimeSchemeT, typename SpaceSchemeT, typename ProblemT>
		requires isExplicitRkScheme<TimeSchemeT>
	inline void StepExplicitRk(auto&& uNext, const auto& uCurr, const typename ProblemT::RealType dt, const ProblemT& problem,
							   ExplicitRkWorkspace<ProblemT::dimensions, typename ProblemT::RealType, ProblemT::provider>& ws) noexcept
	{
		constexpr std::size_t dim = ProblemT::dimensions;
		using RealT = typename ProblemT::RealType;
		constexpr la::MemoryDomain provider = ProblemT::provider;

		auto flatNext = AsFlatVectorView<dim, RealT, provider>(uNext);
		const auto flatCurr = AsConstFlatVectorView<dim, RealT, provider>(uCurr);

		if constexpr (std::is_same_v<TimeSchemeT, ExplicitEuler>)
		{
			ws.EnsureAllocated(problem.grid, 1);
			EvaluateRhs<SpaceSchemeT>(ws.k1.View(), uCurr, problem, ws.spatialScratch);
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
			EvaluateRhs<SpaceSchemeT>(ws.k1.View(), uCurr, problem, ws.spatialScratch);
			la::Copy(flatStage, flatCurr);
			la::ScaledMultiplyAddEqual(flatStage, flatK1, dt);

			// k2 = L(u1), u^{n+1} = u^n + 0.5 * dt * (k1 + k2)
			EvaluateRhs<SpaceSchemeT>(ws.k2.View(), ws.stage, problem, ws.spatialScratch);
			if (uNext.Data() != uCurr.Data())
				la::Copy(flatNext, flatCurr);
			la::ScaledMultiplyAddEqual(flatNext, flatK1, RealT { 0.5 } * dt);
			la::ScaledMultiplyAddEqual(flatNext, flatK2, RealT { 0.5 } * dt);
		}
		else if constexpr (std::is_same_v<TimeSchemeT, RungeKuttaRalston>)
		{
			ws.EnsureAllocated(problem.grid, 3);
			auto flatStage = AsFlatVectorView<dim, RealT, provider>(ws.stage);
			const auto flatK1 = AsConstFlatVectorView<dim, RealT, provider>(ws.k1);
			const auto flatK2 = AsConstFlatVectorView<dim, RealT, provider>(ws.k2);

			// k1 = L(u^n), u1 = u^n + (2/3) * dt * k1, k2 = L(u1), u^{n+1} = u^n + dt * (0.25*k1 + 0.75*k2)
			EvaluateRhs<SpaceSchemeT>(ws.k1.View(), uCurr, problem, ws.spatialScratch);
			la::Copy(flatStage, flatCurr);
			la::ScaledMultiplyAddEqual(flatStage, flatK1, (static_cast<RealT>(2) / static_cast<RealT>(3)) * dt);

			EvaluateRhs<SpaceSchemeT>(ws.k2.View(), ws.stage, problem, ws.spatialScratch);
			if (uNext.Data() != uCurr.Data())
				la::Copy(flatNext, flatCurr);
			la::ScaledMultiplyAddEqual(flatNext, flatK1, RealT { 0.25 } * dt);
			la::ScaledMultiplyAddEqual(flatNext, flatK2, RealT { 0.75 } * dt);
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
			EvaluateRhs<SpaceSchemeT>(ws.k1.View(), uCurr, problem, ws.spatialScratch);
			la::Copy(flatStage, flatCurr);
			la::ScaledMultiplyAddEqual(flatStage, flatK1, dt);

			// Stage 2: u2 = 0.75 * u^n + 0.25 * (stage + dt * L(stage))
			EvaluateRhs<SpaceSchemeT>(ws.k1.View(), ws.stage, problem, ws.spatialScratch);
			la::ScaledMultiplyAddEqual(flatStage, flatK1, dt);
			la::Copy(flatU2, flatCurr);
			la::ScaledMultiplyAdd(flatU2, AsConstFlatVectorView<dim, RealT, provider>(ws.stage), RealT { 0.25 }, RealT { 0.75 });

			// Stage 3: u^{n+1} = (1/3) * u^n + (2/3) * (u2 + dt * L(u2))
			EvaluateRhs<SpaceSchemeT>(ws.k1.View(), ws.k2, problem, ws.spatialScratch);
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

			EvaluateRhs<SpaceSchemeT>(ws.k1.View(), uCurr, problem, ws.spatialScratch);

			la::Copy(flatStage, flatCurr);
			la::ScaledMultiplyAddEqual(flatStage, flatK1, RealT { 0.5 } * dt);
			EvaluateRhs<SpaceSchemeT>(ws.k2.View(), ws.stage, problem, ws.spatialScratch);

			la::Copy(flatStage, flatCurr);
			la::ScaledMultiplyAddEqual(flatStage, flatK1, -dt);
			la::ScaledMultiplyAddEqual(flatStage, flatK2, RealT { 2 } * dt);
			EvaluateRhs<SpaceSchemeT>(ws.k3.View(), ws.stage, problem, ws.spatialScratch);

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

			EvaluateRhs<SpaceSchemeT>(ws.k1.View(), uCurr, problem, ws.spatialScratch);

			la::Copy(flatStage, flatCurr);
			la::ScaledMultiplyAddEqual(flatStage, flatK1, RealT { 0.5 } * dt);
			EvaluateRhs<SpaceSchemeT>(ws.k2.View(), ws.stage, problem, ws.spatialScratch);

			la::Copy(flatStage, flatCurr);
			la::ScaledMultiplyAddEqual(flatStage, flatK2, RealT { 0.5 } * dt);
			EvaluateRhs<SpaceSchemeT>(ws.k3.View(), ws.stage, problem, ws.spatialScratch);

			la::Copy(flatStage, flatCurr);
			la::ScaledMultiplyAddEqual(flatStage, flatK3, dt);
			EvaluateRhs<SpaceSchemeT>(ws.k4.View(), ws.stage, problem, ws.spatialScratch);

			if (uNext.Data() != uCurr.Data())
				la::Copy(flatNext, flatCurr);
			const RealT sixthDt = dt / RealT { 6 };
			const RealT thirdDt = dt / RealT { 3 };
			la::ScaledMultiplyAddEqual(flatNext, flatK1, sixthDt);
			la::ScaledMultiplyAddEqual(flatNext, flatK2, thirdDt);
			la::ScaledMultiplyAddEqual(flatNext, flatK3, thirdDt);
			la::ScaledMultiplyAddEqual(flatNext, flatK4, sixthDt);
		}
		else if constexpr (std::is_same_v<TimeSchemeT, RungeKuttaThreeEight>)
		{
			ws.EnsureAllocated(problem.grid, 5);
			auto flatStage = AsFlatVectorView<dim, RealT, provider>(ws.stage);
			const auto flatK1 = AsConstFlatVectorView<dim, RealT, provider>(ws.k1);
			const auto flatK2 = AsConstFlatVectorView<dim, RealT, provider>(ws.k2);
			const auto flatK3 = AsConstFlatVectorView<dim, RealT, provider>(ws.k3);
			const auto flatK4 = AsConstFlatVectorView<dim, RealT, provider>(ws.k4);

			const RealT thirdDt = dt / static_cast<RealT>(3);

			EvaluateRhs<SpaceSchemeT>(ws.k1.View(), uCurr, problem, ws.spatialScratch);

			la::Copy(flatStage, flatCurr);
			la::ScaledMultiplyAddEqual(flatStage, flatK1, thirdDt);
			EvaluateRhs<SpaceSchemeT>(ws.k2.View(), ws.stage, problem, ws.spatialScratch);

			la::Copy(flatStage, flatCurr);
			la::ScaledMultiplyAddEqual(flatStage, flatK1, -thirdDt);
			la::ScaledMultiplyAddEqual(flatStage, flatK2, dt);
			EvaluateRhs<SpaceSchemeT>(ws.k3.View(), ws.stage, problem, ws.spatialScratch);

			la::Copy(flatStage, flatCurr);
			la::ScaledMultiplyAddEqual(flatStage, flatK1, dt);
			la::ScaledMultiplyAddEqual(flatStage, flatK2, -dt);
			la::ScaledMultiplyAddEqual(flatStage, flatK3, dt);
			EvaluateRhs<SpaceSchemeT>(ws.k4.View(), ws.stage, problem, ws.spatialScratch);

			if (uNext.Data() != uCurr.Data())
				la::Copy(flatNext, flatCurr);
			const RealT eighthDt = RealT { 0.125 } * dt;
			const RealT threeEighthDt = RealT { 0.375 } * dt;
			la::ScaledMultiplyAddEqual(flatNext, flatK1, eighthDt);
			la::ScaledMultiplyAddEqual(flatNext, flatK2, threeEighthDt);
			la::ScaledMultiplyAddEqual(flatNext, flatK3, threeEighthDt);
			la::ScaledMultiplyAddEqual(flatNext, flatK4, eighthDt);
		}
		else if constexpr (std::is_same_v<TimeSchemeT, RungeKuttaFehlberg45>)
		{
			// Embedded Runge-Kutta-Fehlberg 4(5) with adaptive sub-stepping across [0, dt].
			ws.EnsureAllocated(problem.grid, 8);
			auto flatStage = AsFlatVectorView<dim, RealT, provider>(ws.stage);
			auto flatErr = AsFlatVectorView<dim, RealT, provider>(ws.errBuf);
			const auto flatK1 = AsConstFlatVectorView<dim, RealT, provider>(ws.k1);
			const auto flatK2 = AsConstFlatVectorView<dim, RealT, provider>(ws.k2);
			const auto flatK3 = AsConstFlatVectorView<dim, RealT, provider>(ws.k3);
			const auto flatK4 = AsConstFlatVectorView<dim, RealT, provider>(ws.k4);
			const auto flatK5 = AsConstFlatVectorView<dim, RealT, provider>(ws.k5);
			const auto flatK6 = AsConstFlatVectorView<dim, RealT, provider>(ws.k6);

			if (uNext.Data() != uCurr.Data())
				la::Copy(flatNext, flatCurr);

			constexpr RealT atol = std::is_same_v<RealT, float> ? static_cast<RealT>(1e-4f) : static_cast<RealT>(1e-7);
			constexpr RealT rtol = std::is_same_v<RealT, float> ? static_cast<RealT>(1e-4f) : static_cast<RealT>(1e-7);
			constexpr RealT safety = RealT { 0.9 };
			const RealT minH = dt * static_cast<RealT>(1e-6);

			RealT remaining = dt;
			RealT h = dt;
			for (int iter = 0; iter < 4096 && remaining > RealT { 0 }; ++iter)
			{
				if (h > remaining)
					h = remaining;

				const auto flatCur = AsConstFlatVectorView<dim, RealT, provider>(uNext);
				EvaluateRhs<SpaceSchemeT>(ws.k1.View(), uNext, problem, ws.spatialScratch);

				// Stage 2: u + (1/4)*h*k1
				la::Copy(flatStage, flatCur);
				la::ScaledMultiplyAddEqual(flatStage, flatK1, RealT { 0.25 } * h);
				EvaluateRhs<SpaceSchemeT>(ws.k2.View(), ws.stage, problem, ws.spatialScratch);

				// Stage 3: u + (3/32)*h*k1 + (9/32)*h*k2
				la::Copy(flatStage, flatCur);
				la::ScaledMultiplyAddEqual(flatStage, flatK1, (static_cast<RealT>(3) / static_cast<RealT>(32)) * h);
				la::ScaledMultiplyAddEqual(flatStage, flatK2, (static_cast<RealT>(9) / static_cast<RealT>(32)) * h);
				EvaluateRhs<SpaceSchemeT>(ws.k3.View(), ws.stage, problem, ws.spatialScratch);

				// Stage 4: u + (1932/2197)*h*k1 - (7200/2197)*h*k2 + (7296/2197)*h*k3
				la::Copy(flatStage, flatCur);
				la::ScaledMultiplyAddEqual(flatStage, flatK1, (static_cast<RealT>(1932) / static_cast<RealT>(2197)) * h);
				la::ScaledMultiplyAddEqual(flatStage, flatK2, (static_cast<RealT>(-7200) / static_cast<RealT>(2197)) * h);
				la::ScaledMultiplyAddEqual(flatStage, flatK3, (static_cast<RealT>(7296) / static_cast<RealT>(2197)) * h);
				EvaluateRhs<SpaceSchemeT>(ws.k4.View(), ws.stage, problem, ws.spatialScratch);

				// Stage 5: u + (439/216)*h*k1 - 8*h*k2 + (3680/513)*h*k3 - (845/4104)*h*k4
				la::Copy(flatStage, flatCur);
				la::ScaledMultiplyAddEqual(flatStage, flatK1, (static_cast<RealT>(439) / static_cast<RealT>(216)) * h);
				la::ScaledMultiplyAddEqual(flatStage, flatK2, static_cast<RealT>(-8) * h);
				la::ScaledMultiplyAddEqual(flatStage, flatK3, (static_cast<RealT>(3680) / static_cast<RealT>(513)) * h);
				la::ScaledMultiplyAddEqual(flatStage, flatK4, (static_cast<RealT>(-845) / static_cast<RealT>(4104)) * h);
				EvaluateRhs<SpaceSchemeT>(ws.k5.View(), ws.stage, problem, ws.spatialScratch);

				// Stage 6: u - (8/27)*h*k1 + 2*h*k2 - (3544/2565)*h*k3 + (1859/4104)*h*k4 - (11/40)*h*k5
				la::Copy(flatStage, flatCur);
				la::ScaledMultiplyAddEqual(flatStage, flatK1, (static_cast<RealT>(-8) / static_cast<RealT>(27)) * h);
				la::ScaledMultiplyAddEqual(flatStage, flatK2, static_cast<RealT>(2) * h);
				la::ScaledMultiplyAddEqual(flatStage, flatK3, (static_cast<RealT>(-3544) / static_cast<RealT>(2565)) * h);
				la::ScaledMultiplyAddEqual(flatStage, flatK4, (static_cast<RealT>(1859) / static_cast<RealT>(4104)) * h);
				la::ScaledMultiplyAddEqual(flatStage, flatK5, (static_cast<RealT>(-11) / static_cast<RealT>(40)) * h);
				EvaluateRhs<SpaceSchemeT>(ws.k6.View(), ws.stage, problem, ws.spatialScratch);

				// Embedded error estimate: err = h * (e1*k1 + e3*k3 + e4*k4 + e5*k5 + e6*k6)
				flatErr.Fill(RealT { 0 });
				la::ScaledMultiplyAddEqual(flatErr, flatK1, (static_cast<RealT>(1) / static_cast<RealT>(360)) * h);
				la::ScaledMultiplyAddEqual(flatErr, flatK3, (static_cast<RealT>(-128) / static_cast<RealT>(4275)) * h);
				la::ScaledMultiplyAddEqual(flatErr, flatK4, (static_cast<RealT>(-2197) / static_cast<RealT>(75240)) * h);
				la::ScaledMultiplyAddEqual(flatErr, flatK5, (static_cast<RealT>(1) / static_cast<RealT>(50)) * h);
				la::ScaledMultiplyAddEqual(flatErr, flatK6, (static_cast<RealT>(2) / static_cast<RealT>(55)) * h);

				const RealT errNorm = la::EuclideanNorm(AsConstFlatVectorView<dim, RealT, provider>(ws.errBuf))
									/ std::sqrt(static_cast<RealT>(flatErr.Size()));
				const RealT uNorm = la::EuclideanNorm(flatCur) / std::sqrt(static_cast<RealT>(flatCur.Size()));
				const RealT tol = atol + rtol * uNorm;

				if (errNorm <= tol || h <= minH)
				{
					// Accept 5th-order update
					la::ScaledMultiplyAddEqual(flatNext, flatK1, (static_cast<RealT>(16) / static_cast<RealT>(135)) * h);
					la::ScaledMultiplyAddEqual(flatNext, flatK3, (static_cast<RealT>(6656) / static_cast<RealT>(12825)) * h);
					la::ScaledMultiplyAddEqual(flatNext, flatK4, (static_cast<RealT>(28561) / static_cast<RealT>(56430)) * h);
					la::ScaledMultiplyAddEqual(flatNext, flatK5, (static_cast<RealT>(-9) / static_cast<RealT>(50)) * h);
					la::ScaledMultiplyAddEqual(flatNext, flatK6, (static_cast<RealT>(2) / static_cast<RealT>(55)) * h);
					remaining -= h;
				}

				const RealT ratio = (errNorm > RealT { 0 }) ? std::pow(tol / errNorm, RealT { 0.2 }) : RealT { 4 };
				const RealT factor = std::clamp(safety * ratio, RealT { 0.2 }, RealT { 4 });
				h = std::max(minH, h * factor);
			}
		}
	}
}	 // namespace pde

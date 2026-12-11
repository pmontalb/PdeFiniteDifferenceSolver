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

	template<std::size_t DimT, std::floating_point RealT, la::MemoryDomain DomainT>
	struct ExplicitRkWorkspace
	{
		// Intermediate stage field buffer.
		FieldStorageT<DimT, RealT, DomainT> stage {};
		// First Runge-Kutta stage slope buffer.
		FieldStorageT<DimT, RealT, DomainT> k1 {};
		// Second Runge-Kutta stage slope buffer.
		FieldStorageT<DimT, RealT, DomainT> k2 {};
		// Third Runge-Kutta stage slope buffer.
		FieldStorageT<DimT, RealT, DomainT> k3 {};
		// Fourth Runge-Kutta stage slope buffer.
		FieldStorageT<DimT, RealT, DomainT> k4 {};
		// Fifth Runge-Kutta stage slope buffer.
		FieldStorageT<DimT, RealT, DomainT> k5 {};
		// Sixth Runge-Kutta stage slope buffer.
		FieldStorageT<DimT, RealT, DomainT> k6 {};
		// Embedded error estimate buffer for adaptive RK45.
		FieldStorageT<DimT, RealT, DomainT> errBuf {};
		// Reusable spatial scratch buffers for operator application.
		SpatialScratch<DimT, RealT, DomainT> spatialScratch {};

		void EnsureAllocated(const Grid<DimT, RealT>& grid, const std::size_t numBuffers) noexcept
		{
			const auto ensure = [&](FieldStorageT<DimT, RealT, DomainT>& buf)
			{
				if (buf.Empty())
					buf = MakeZeroField<DomainT>(grid);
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
							   ExplicitRkWorkspace<ProblemT::dimensions, typename ProblemT::RealType, ProblemT::domain>& ws) noexcept
	{
		constexpr auto dim = ProblemT::dimensions;
		using RealT = typename ProblemT::RealType;

		if constexpr (std::is_same_v<TimeSchemeT, ExplicitEuler>)
		{
			ws.EnsureAllocated(problem.grid, 1);
			EvaluateRhs<SpaceSchemeT>(ws.k1.View(), uCurr, problem, ws.spatialScratch);
			if (uNext.Data() != uCurr.Data())
				uNext.CopyFrom(uCurr);
			AddEqualField<dim>(uNext, ws.k1, dt);
		}
		else if constexpr (std::is_same_v<TimeSchemeT, Rk2> || std::is_same_v<TimeSchemeT, SspRk2>)
		{
			ws.EnsureAllocated(problem.grid, 3);

			// k1 = L(u^n), u1 = u^n + dt * k1
			EvaluateRhs<SpaceSchemeT>(ws.k1.View(), uCurr, problem, ws.spatialScratch);
			ws.stage.CopyFrom(uCurr);
			AddEqualField<dim>(ws.stage, ws.k1, dt);

			// k2 = L(u1), u^{n+1} = u^n + 0.5 * dt * (k1 + k2)
			EvaluateRhs<SpaceSchemeT>(ws.k2.View(), ws.stage, problem, ws.spatialScratch);
			if (uNext.Data() != uCurr.Data())
				uNext.CopyFrom(uCurr);
			AddEqualField<dim>(uNext, ws.k1, RealT { 0.5 } * dt);
			AddEqualField<dim>(uNext, ws.k2, RealT { 0.5 } * dt);
		}
		else if constexpr (std::is_same_v<TimeSchemeT, RungeKuttaRalston>)
		{
			ws.EnsureAllocated(problem.grid, 3);

			// k1 = L(u^n), u1 = u^n + (2/3) * dt * k1, k2 = L(u1), u^{n+1} = u^n + dt * (0.25*k1 + 0.75*k2)
			EvaluateRhs<SpaceSchemeT>(ws.k1.View(), uCurr, problem, ws.spatialScratch);
			ws.stage.CopyFrom(uCurr);
			AddEqualField<dim>(ws.stage, ws.k1, (static_cast<RealT>(2) / static_cast<RealT>(3)) * dt);

			EvaluateRhs<SpaceSchemeT>(ws.k2.View(), ws.stage, problem, ws.spatialScratch);
			if (uNext.Data() != uCurr.Data())
				uNext.CopyFrom(uCurr);
			AddEqualField<dim>(uNext, ws.k1, RealT { 0.25 } * dt);
			AddEqualField<dim>(uNext, ws.k2, RealT { 0.75 } * dt);
		}
		else if constexpr (std::is_same_v<TimeSchemeT, SspRk3>)
		{
			// Shu-Osher 3-stage SSP-RK3:
			//   u1 = u^n + dt * L(u^n)
			//   u2 = 3/4 u^n + 1/4 u1 + 1/4 dt * L(u1)
			//   u^{n+1} = 1/3 u^n + 2/3 u2 + 2/3 dt * L(u2)
			ws.EnsureAllocated(problem.grid, 3);

			// Stage 1: stage = u^n + dt * L(u^n)
			EvaluateRhs<SpaceSchemeT>(ws.k1.View(), uCurr, problem, ws.spatialScratch);
			ws.stage.CopyFrom(uCurr);
			AddEqualField<dim>(ws.stage, ws.k1, dt);

			// Stage 2: u2 = 0.75 * u^n + 0.25 * (stage + dt * L(stage))
			EvaluateRhs<SpaceSchemeT>(ws.k1.View(), ws.stage, problem, ws.spatialScratch);
			AddEqualField<dim>(ws.stage, ws.k1, dt);
			ws.k2.CopyFrom(uCurr);
			AddEqualField<dim>(ws.k2, ws.stage, RealT { 0.25 }, RealT { 0.75 });

			// Stage 3: u^{n+1} = (1/3) * u^n + (2/3) * (u2 + dt * L(u2))
			EvaluateRhs<SpaceSchemeT>(ws.k1.View(), ws.k2, problem, ws.spatialScratch);
			AddEqualField<dim>(ws.k2, ws.k1, dt);
			if (uNext.Data() != uCurr.Data())
				uNext.CopyFrom(uCurr);
			AddEqualField<dim>(uNext, ws.k2, RealT { 2 } / RealT { 3 }, RealT { 1 } / RealT { 3 });
		}
		else if constexpr (std::is_same_v<TimeSchemeT, Rk3>)
		{
			// Classical Kutta 3rd-order RK:
			//   k1 = L(u^n)
			//   k2 = L(u^n + 0.5*dt*k1)
			//   k3 = L(u^n - dt*k1 + 2*dt*k2)
			//   u^{n+1} = u^n + dt/6 * (k1 + 4*k2 + k3)
			ws.EnsureAllocated(problem.grid, 4);

			EvaluateRhs<SpaceSchemeT>(ws.k1.View(), uCurr, problem, ws.spatialScratch);

			ws.stage.CopyFrom(uCurr);
			AddEqualField<dim>(ws.stage, ws.k1, RealT { 0.5 } * dt);
			EvaluateRhs<SpaceSchemeT>(ws.k2.View(), ws.stage, problem, ws.spatialScratch);

			ws.stage.CopyFrom(uCurr);
			AddEqualField<dim>(ws.stage, ws.k1, -dt);
			AddEqualField<dim>(ws.stage, ws.k2, 2 * dt);
			EvaluateRhs<SpaceSchemeT>(ws.k3.View(), ws.stage, problem, ws.spatialScratch);

			if (uNext.Data() != uCurr.Data())
				uNext.CopyFrom(uCurr);
			AddEqualField<dim>(uNext, ws.k1, dt / 6);
			AddEqualField<dim>(uNext, ws.k2, (RealT { 4 } / RealT { 6 }) * dt);
			AddEqualField<dim>(uNext, ws.k3, dt / 6);
		}
		else if constexpr (std::is_same_v<TimeSchemeT, Rk4>)
		{
			ws.EnsureAllocated(problem.grid, 5);

			EvaluateRhs<SpaceSchemeT>(ws.k1.View(), uCurr, problem, ws.spatialScratch);

			ws.stage.CopyFrom(uCurr);
			AddEqualField<dim>(ws.stage, ws.k1, RealT { 0.5 } * dt);
			EvaluateRhs<SpaceSchemeT>(ws.k2.View(), ws.stage, problem, ws.spatialScratch);

			ws.stage.CopyFrom(uCurr);
			AddEqualField<dim>(ws.stage, ws.k2, RealT { 0.5 } * dt);
			EvaluateRhs<SpaceSchemeT>(ws.k3.View(), ws.stage, problem, ws.spatialScratch);

			ws.stage.CopyFrom(uCurr);
			AddEqualField<dim>(ws.stage, ws.k3, dt);
			EvaluateRhs<SpaceSchemeT>(ws.k4.View(), ws.stage, problem, ws.spatialScratch);

			if (uNext.Data() != uCurr.Data())
				uNext.CopyFrom(uCurr);
			const auto sixthDt = dt / 6;
			const auto thirdDt = dt / 3;
			AddEqualField<dim>(uNext, ws.k1, sixthDt);
			AddEqualField<dim>(uNext, ws.k2, thirdDt);
			AddEqualField<dim>(uNext, ws.k3, thirdDt);
			AddEqualField<dim>(uNext, ws.k4, sixthDt);
		}
		else if constexpr (std::is_same_v<TimeSchemeT, RungeKuttaThreeEight>)
		{
			ws.EnsureAllocated(problem.grid, 5);

			const auto thirdDt = dt / static_cast<RealT>(3);

			EvaluateRhs<SpaceSchemeT>(ws.k1.View(), uCurr, problem, ws.spatialScratch);

			ws.stage.CopyFrom(uCurr);
			AddEqualField<dim>(ws.stage, ws.k1, thirdDt);
			EvaluateRhs<SpaceSchemeT>(ws.k2.View(), ws.stage, problem, ws.spatialScratch);

			ws.stage.CopyFrom(uCurr);
			AddEqualField<dim>(ws.stage, ws.k1, -thirdDt);
			AddEqualField<dim>(ws.stage, ws.k2, dt);
			EvaluateRhs<SpaceSchemeT>(ws.k3.View(), ws.stage, problem, ws.spatialScratch);

			ws.stage.CopyFrom(uCurr);
			AddEqualField<dim>(ws.stage, ws.k1, dt);
			AddEqualField<dim>(ws.stage, ws.k2, -dt);
			AddEqualField<dim>(ws.stage, ws.k3, dt);
			EvaluateRhs<SpaceSchemeT>(ws.k4.View(), ws.stage, problem, ws.spatialScratch);

			if (uNext.Data() != uCurr.Data())
				uNext.CopyFrom(uCurr);
			const auto eighthDt = RealT { 0.125 } * dt;
			const auto threeEighthDt = RealT { 0.375 } * dt;
			AddEqualField<dim>(uNext, ws.k1, eighthDt);
			AddEqualField<dim>(uNext, ws.k2, threeEighthDt);
			AddEqualField<dim>(uNext, ws.k3, threeEighthDt);
			AddEqualField<dim>(uNext, ws.k4, eighthDt);
		}
		else if constexpr (std::is_same_v<TimeSchemeT, RungeKuttaFehlberg45>)
		{
			// Embedded Runge-Kutta-Fehlberg 4(5) with adaptive sub-stepping across [0, dt].
			ws.EnsureAllocated(problem.grid, 8);

			if (uNext.Data() != uCurr.Data())
				uNext.CopyFrom(uCurr);

			// Adaptive step-size controller parameters.
			constexpr auto atol = std::is_same_v<RealT, float> ? static_cast<RealT>(1e-4f) : static_cast<RealT>(1e-7);
			constexpr auto rtol = std::is_same_v<RealT, float> ? static_cast<RealT>(1e-4f) : static_cast<RealT>(1e-7);
			constexpr auto safety = RealT { 0.9 };
			constexpr auto errorExponent = RealT { 0.2 };
			constexpr auto minScaleFactor = RealT { 0.2 };
			constexpr auto maxScaleFactor = RealT { 4 };
			constexpr std::size_t maxSubsteps = 4096;
			const auto minH = dt * static_cast<RealT>(1e-6);
			const auto sqrtCount = std::sqrt(static_cast<RealT>(FieldElementCount<dim>(uNext)));

			// Fehlberg 4(5) Butcher tableau: stage coupling coefficients a_{ij}.
			constexpr auto a21 = RealT { 0.25 };
			constexpr auto a31 = static_cast<RealT>(3) / 32;
			constexpr auto a32 = static_cast<RealT>(9) / 32;
			constexpr auto a41 = static_cast<RealT>(1932) / 2197;
			constexpr auto a42 = static_cast<RealT>(-7200) / 2197;
			constexpr auto a43 = static_cast<RealT>(7296) / 2197;
			constexpr auto a51 = static_cast<RealT>(439) / 216;
			constexpr auto a52 = RealT { -8 };
			constexpr auto a53 = static_cast<RealT>(3680) / 513;
			constexpr auto a54 = static_cast<RealT>(-845) / 4104;
			constexpr auto a61 = static_cast<RealT>(-8) / 27;
			constexpr auto a62 = RealT { 2 };
			constexpr auto a63 = static_cast<RealT>(-3544) / 2565;
			constexpr auto a64 = static_cast<RealT>(1859) / 4104;
			constexpr auto a65 = static_cast<RealT>(-11) / 40;

			// Embedded error weights e_i = b5_i - b4_i (e_2 = 0).
			constexpr auto e1 = static_cast<RealT>(1) / 360;
			constexpr auto e3 = static_cast<RealT>(-128) / 4275;
			constexpr auto e4 = static_cast<RealT>(-2197) / 75240;
			constexpr auto e5 = static_cast<RealT>(1) / 50;
			constexpr auto e6 = static_cast<RealT>(2) / 55;

			// 5th-order solution weights b5_i (b5_2 = 0).
			constexpr auto b1 = static_cast<RealT>(16) / 135;
			constexpr auto b3 = static_cast<RealT>(6656) / 12825;
			constexpr auto b4 = static_cast<RealT>(28561) / 56430;
			constexpr auto b5 = static_cast<RealT>(-9) / 50;
			constexpr auto b6 = static_cast<RealT>(2) / 55;

			RealT remaining = dt;
			RealT h = dt;
			for (std::size_t iter = 0; iter < maxSubsteps && remaining > 0; ++iter)
			{
				if (h > remaining)
					h = remaining;

				EvaluateRhs<SpaceSchemeT>(ws.k1.View(), uNext, problem, ws.spatialScratch);

				// Stage 2
				ws.stage.CopyFrom(uNext);
				AddEqualField<dim>(ws.stage, ws.k1, a21 * h);
				EvaluateRhs<SpaceSchemeT>(ws.k2.View(), ws.stage, problem, ws.spatialScratch);

				// Stage 3
				ws.stage.CopyFrom(uNext);
				AddEqualField<dim>(ws.stage, ws.k1, a31 * h);
				AddEqualField<dim>(ws.stage, ws.k2, a32 * h);
				EvaluateRhs<SpaceSchemeT>(ws.k3.View(), ws.stage, problem, ws.spatialScratch);

				// Stage 4
				ws.stage.CopyFrom(uNext);
				AddEqualField<dim>(ws.stage, ws.k1, a41 * h);
				AddEqualField<dim>(ws.stage, ws.k2, a42 * h);
				AddEqualField<dim>(ws.stage, ws.k3, a43 * h);
				EvaluateRhs<SpaceSchemeT>(ws.k4.View(), ws.stage, problem, ws.spatialScratch);

				// Stage 5
				ws.stage.CopyFrom(uNext);
				AddEqualField<dim>(ws.stage, ws.k1, a51 * h);
				AddEqualField<dim>(ws.stage, ws.k2, a52 * h);
				AddEqualField<dim>(ws.stage, ws.k3, a53 * h);
				AddEqualField<dim>(ws.stage, ws.k4, a54 * h);
				EvaluateRhs<SpaceSchemeT>(ws.k5.View(), ws.stage, problem, ws.spatialScratch);

				// Stage 6
				ws.stage.CopyFrom(uNext);
				AddEqualField<dim>(ws.stage, ws.k1, a61 * h);
				AddEqualField<dim>(ws.stage, ws.k2, a62 * h);
				AddEqualField<dim>(ws.stage, ws.k3, a63 * h);
				AddEqualField<dim>(ws.stage, ws.k4, a64 * h);
				AddEqualField<dim>(ws.stage, ws.k5, a65 * h);
				EvaluateRhs<SpaceSchemeT>(ws.k6.View(), ws.stage, problem, ws.spatialScratch);

				// Embedded error estimate: err = h * sum(e_i * k_i)
				ws.errBuf.Fill(0);
				AddEqualField<dim>(ws.errBuf, ws.k1, e1 * h);
				AddEqualField<dim>(ws.errBuf, ws.k3, e3 * h);
				AddEqualField<dim>(ws.errBuf, ws.k4, e4 * h);
				AddEqualField<dim>(ws.errBuf, ws.k5, e5 * h);
				AddEqualField<dim>(ws.errBuf, ws.k6, e6 * h);

				const auto errNorm = ws.errBuf.EuclideanNorm() / sqrtCount;
				const auto uNorm = uNext.EuclideanNorm() / sqrtCount;
				const auto tol = atol + rtol * uNorm;

				if (errNorm <= tol || h <= minH)
				{
					// Accept 5th-order update
					AddEqualField<dim>(uNext, ws.k1, b1 * h);
					AddEqualField<dim>(uNext, ws.k3, b3 * h);
					AddEqualField<dim>(uNext, ws.k4, b4 * h);
					AddEqualField<dim>(uNext, ws.k5, b5 * h);
					AddEqualField<dim>(uNext, ws.k6, b6 * h);
					remaining -= h;
				}

				const auto ratio = (errNorm > 0) ? std::pow(tol / errNorm, errorExponent) : maxScaleFactor;
				const auto factor = std::clamp<RealT>(safety * ratio, minScaleFactor, maxScaleFactor);
				h = std::max(minH, h * factor);
			}
		}
	}
}	 // namespace pde

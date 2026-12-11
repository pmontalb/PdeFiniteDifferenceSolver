#pragma once

#include "PdeSolver/Core/FieldTypes.h"
#include "PdeSolver/Space/SpatialOperator.h"
#include "PdeSolver/Time/LinearSolveHelper.h"

#include <LinearAlgebra.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <type_traits>
#include <vector>

namespace pde
{
	// 1st-order L-stable backward Euler.
	struct ImplicitEuler
	{
		static constexpr std::size_t order = 1;
	};

	// 2nd-order A-stable trapezoidal rule (Crank-Nicolson).
	struct TrapezoidalRule
	{
		static constexpr std::size_t order = 2;
	};

	using CrankNicolson = TrapezoidalRule;

	// 2nd-order A-stable symplectic implicit midpoint rule.
	struct ImplicitMidpoint
	{
		static constexpr std::size_t order = 2;
	};

	// 2nd-order L-stable BDF2 (variable-step capable; bootstraps step 0 with TrBdf2).
	struct Bdf2
	{
		static constexpr std::size_t order = 2;
	};

	// 2nd-order L-stable 2-stage composite BDF2 (TR-BDF2 / IM-BDF2) sharing one matrix factor per step.
	template<typename StageSolverT>
		requires (std::is_same_v<StageSolverT, TrapezoidalRule> || std::is_same_v<StageSolverT, ImplicitMidpoint>)
	struct CompositeBackwardDifferenceFormulaSecondOrder
	{
		using StageSolver = StageSolverT;
		static constexpr std::size_t order = 2;
	};

	using TrBdf2 = CompositeBackwardDifferenceFormulaSecondOrder<TrapezoidalRule>;
	using ImBdf2 = CompositeBackwardDifferenceFormulaSecondOrder<ImplicitMidpoint>;

	// 3rd-order L-stable 3-stage composite BDF3 (TR-TR-BDF3 / IM-IM-BDF3) sharing one matrix factor per step.
	template<typename StageSolverT>
		requires (std::is_same_v<StageSolverT, TrapezoidalRule> || std::is_same_v<StageSolverT, ImplicitMidpoint>)
	struct CompositeBackwardDifferenceFormulaThirdOrder
	{
		using StageSolver = StageSolverT;
		static constexpr std::size_t order = 3;
	};

	using TrTrBdf3 = CompositeBackwardDifferenceFormulaThirdOrder<TrapezoidalRule>;
	using ImImBdf3 = CompositeBackwardDifferenceFormulaThirdOrder<ImplicitMidpoint>;

	// 2-stage 4th-order A-stable symplectic implicit Gauss-Legendre Runge-Kutta (IRK4).
	struct RungeKuttaGaussLegendre4
	{
		static constexpr std::size_t order = 4;
	};

	// Implicit linear multistep Adams-Moulton of order 2, 3, or 4 (1 linear solve per step after startup).
	template<std::size_t OrderT>
		requires (OrderT >= 2 && OrderT <= 4)
	struct AdamsMoulton
	{
		static constexpr std::size_t order = OrderT;
	};

	using AdamsMoulton2 = AdamsMoulton<2>;
	using AdamsMoulton3 = AdamsMoulton<3>;
	using AdamsMoulton4 = AdamsMoulton<4>;

	using Am2 = AdamsMoulton2;
	using Am3 = AdamsMoulton3;
	using Am4 = AdamsMoulton4;

	// 2nd-order L-stable Richardson extrapolation over Implicit Euler (1 full step vs 2 half steps).
	struct RichardsonExtrapolation2
	{
		static constexpr std::size_t order = 2;
	};

	// 3rd-order L-stable Richardson extrapolation over Implicit Euler (1, 2, and 4 substeps).
	struct RichardsonExtrapolation3
	{
		static constexpr std::size_t order = 3;
	};

	// Adaptive L-stable 3rd-order SDIRK3(2) for stiff PDEs with embedded 2nd-order error control.
	struct Sdirk32Adaptive
	{
		static constexpr std::size_t order = 3;
	};

	using StiffAdaptive32 = Sdirk32Adaptive;

	template<typename T>
	inline constexpr bool isCompositeBdf2Scheme = false;

	template<typename S>
	inline constexpr bool isCompositeBdf2Scheme<CompositeBackwardDifferenceFormulaSecondOrder<S>> = true;

	template<typename T>
	inline constexpr bool isCompositeBdf3Scheme = false;

	template<typename S>
	inline constexpr bool isCompositeBdf3Scheme<CompositeBackwardDifferenceFormulaThirdOrder<S>> = true;

	template<typename T>
	inline constexpr bool isAdamsMoultonScheme = false;

	template<std::size_t OrderT>
	inline constexpr bool isAdamsMoultonScheme<AdamsMoulton<OrderT>> = true;

	template<typename T>
	inline constexpr bool isImplicitTimeScheme =
		std::is_same_v<T, ImplicitEuler> || std::is_same_v<T, TrapezoidalRule> || std::is_same_v<T, ImplicitMidpoint> || std::is_same_v<T, Bdf2>
		|| isCompositeBdf2Scheme<T> || isCompositeBdf3Scheme<T> || std::is_same_v<T, RungeKuttaGaussLegendre4> || isAdamsMoultonScheme<T>
		|| std::is_same_v<T, RichardsonExtrapolation2> || std::is_same_v<T, RichardsonExtrapolation3> || std::is_same_v<T, Sdirk32Adaptive>;

	// Compile-time sqrt(3) / 6 for 2-stage Gauss-Legendre IRK4.
	template<std::floating_point RealT>
	[[nodiscard]] consteval RealT GaussLegendreSqrt3Over6() noexcept
	{
		double x = 1.7320508075688772;
		for (std::size_t i = 0; i < 6; ++i)
			x = 0.5 * (x + 3.0 / x);
		return static_cast<RealT>(x / 6.0);
	}

	// Compile-time gamma for TR-BDF2: gamma = 2 - sqrt(2).
	template<std::floating_point RealT>
	[[nodiscard]] consteval RealT CompositeBdf2Gamma() noexcept
	{
		double x = 1.4142135623730950488;
		for (std::size_t i = 0; i < 6; ++i)
			x = 0.5 * (x + 2.0 / x);
		return static_cast<RealT>(2.0 - x);
	}

	// Compile-time stage diagonal alpha for L-stable 3rd-order composite TR-TR-BDF3 / IM-IM-BDF3:
	// root in (0, 1) of alpha^3 - 3*alpha^2 + (3/2)*alpha - 1/6 = 0 (~0.435866521508459).
	template<std::floating_point RealT>
	[[nodiscard]] consteval RealT CompositeBdf3Alpha() noexcept
	{
		double a = 0.4358665;
		for (std::size_t i = 0; i < 12; ++i)
		{
			const auto f = ((a - 3.0) * a + 1.5) * a - (1.0 / 6.0);
			const auto df = (3.0 * a - 6.0) * a + 1.5;
			a -= f / df;
		}
		return static_cast<RealT>(a);
	}

	template<std::size_t DimT, std::floating_point RealT, la::MemoryDomain DomainT>
	struct ImplicitWorkspace
	{
		// Scratch buffer for right-hand side evaluations.
		FieldStorageT<DimT, RealT, DomainT> rhs {};
		// First stage field buffer for multi-stage implicit schemes.
		FieldStorageT<DimT, RealT, DomainT> stage1 {};
		// Second stage field buffer for multi-stage implicit schemes.
		FieldStorageT<DimT, RealT, DomainT> stage2 {};
		// Third stage field buffer for multi-stage implicit schemes.
		FieldStorageT<DimT, RealT, DomainT> stage3 {};
		// Previous-step solution field for BDF2.
		FieldStorageT<DimT, RealT, DomainT> uPrev {};
		// Circular history of past RHS evaluations for Adams-Moulton.
		std::array<FieldStorageT<DimT, RealT, DomainT>, 3> rhsHistory {};
		// Time step size used in the previous step.
		RealT dtPrev = 0;
		// Whether valid previous-step history is available for BDF2.
		bool hasPrev = false;
		// Number of populated entries in the RHS history buffer.
		std::size_t historyCount = 0;
		// Reusable spatial scratch buffers for operator application.
		SpatialScratch<DimT, RealT, DomainT> spatialScratch {};

		void EnsureAllocated(const Grid<DimT, RealT>& grid, const std::size_t numStages, const bool needHistory = false, const std::size_t numRhsHist = 0) noexcept
		{
			if (rhs.Empty())
				rhs = MakeZeroField<DomainT>(grid);
			if (numStages >= 1 && stage1.Empty())
				stage1 = MakeZeroField<DomainT>(grid);
			if (numStages >= 2 && stage2.Empty())
				stage2 = MakeZeroField<DomainT>(grid);
			if (numStages >= 3 && stage3.Empty())
				stage3 = MakeZeroField<DomainT>(grid);
			if (needHistory && uPrev.Empty())
				uPrev = MakeZeroField<DomainT>(grid);
			for (std::size_t i = 0; i < numRhsHist; ++i)
			{
				if (rhsHistory[i].Empty())
					rhsHistory[i] = MakeZeroField<DomainT>(grid);
			}
		}

		void ResetHistory() noexcept
		{
			hasPrev = false;
			dtPrev = 0;
			historyCount = 0;
		}
	};

	template<typename TimeSchemeT, typename SpaceSchemeT, typename ProblemT>
		requires isImplicitTimeScheme<TimeSchemeT>
	inline void StepImplicit(auto&& uNext, const auto& uCurr, const typename ProblemT::RealType dt, const ProblemT& problem,
							 ImplicitWorkspace<ProblemT::dimensions, typename ProblemT::RealType, ProblemT::domain>& ws) noexcept
	{
		constexpr auto dim = ProblemT::dimensions;
		using RealT = typename ProblemT::RealType;
		constexpr la::MemoryDomain domain = ProblemT::domain;
		using AdvScheme = typename SpaceSchemeTraits<SpaceSchemeT>::AdvectionScheme;
		using DiffScheme = typename SpaceSchemeTraits<SpaceSchemeT>::DiffusionScheme;
		static_assert(std::is_same_v<DiffScheme, Central2>, "Implicit integrators require Central2 diffusion discretization");
		static_assert(std::is_same_v<AdvScheme, Central2> || std::is_same_v<AdvScheme, Upwind1>, "Implicit integrators require Central2 or Upwind1 advection");

		const auto vel = ProblemVelocity(problem);
		const auto diff = ProblemDiffusion(problem);
		constexpr auto isSym = isSymmetricLinearProblem<ProblemT>;

		if constexpr (std::is_same_v<TimeSchemeT, ImplicitEuler>)
		{
			ws.EnsureAllocated(problem.grid, 0);
			ws.rhs.CopyFrom(uCurr);
			AddBoundaryRhs<AdvScheme>(ws.rhs, problem.grid, vel, diff, problem.bc, dt);

			FactoredImplicitOperator<dim, RealT, domain, isSym> linSys {};
			if (!linSys.template Factor<AdvScheme>(problem.grid, vel, diff, problem.bc, dt))
			{
				// LCOV_EXCL_START
				assert(false);
				return;
				// LCOV_EXCL_STOP
			}

			if (uNext.Data() != uCurr.Data())
				uNext.CopyFrom(uCurr);
			if (!linSys.Solve(uNext, ws.rhs))
			{
				// LCOV_EXCL_START
				assert(false);
				return;
				// LCOV_EXCL_STOP
			}
		}
		else if constexpr (std::is_same_v<TimeSchemeT, TrapezoidalRule>)
		{
			ws.EnsureAllocated(problem.grid, 0);
			const auto halfDt = RealT { 0.5 } * dt;

			EvaluateRhs<SpaceSchemeT>(ws.rhs, uCurr, problem, ws.spatialScratch);
			AddEqualField<dim>(ws.rhs, uCurr, 1, halfDt);
			AddBoundaryRhs<AdvScheme>(ws.rhs, problem.grid, vel, diff, problem.bc, halfDt);

			FactoredImplicitOperator<dim, RealT, domain, isSym> linSys {};
			if (!linSys.template Factor<AdvScheme>(problem.grid, vel, diff, problem.bc, halfDt))
			{
				// LCOV_EXCL_START
				assert(false);
				return;
				// LCOV_EXCL_STOP
			}

			if (uNext.Data() != uCurr.Data())
				uNext.CopyFrom(uCurr);
			if (!linSys.Solve(uNext, ws.rhs))
			{
				// LCOV_EXCL_START
				assert(false);
				return;
				// LCOV_EXCL_STOP
			}
		}
		else if constexpr (std::is_same_v<TimeSchemeT, ImplicitMidpoint>)
		{
			ws.EnsureAllocated(problem.grid, 1);
			const auto halfDt = RealT { 0.5 } * dt;

			ws.rhs.CopyFrom(uCurr);
			AddBoundaryRhs<AdvScheme>(ws.rhs, problem.grid, vel, diff, problem.bc, halfDt);

			FactoredImplicitOperator<dim, RealT, domain, isSym> linSys {};
			if (!linSys.template Factor<AdvScheme>(problem.grid, vel, diff, problem.bc, halfDt))
			{
				// LCOV_EXCL_START
				assert(false);
				return;
				// LCOV_EXCL_STOP
			}

			ws.stage1.CopyFrom(uCurr);
			if (!linSys.Solve(ws.stage1, ws.rhs))
			{
				// LCOV_EXCL_START
				assert(false);
				return;
				// LCOV_EXCL_STOP
			}

			// u^{n+1} = 2 * u^{n+1/2} - u^n
			if (uNext.Data() != uCurr.Data())
				uNext.CopyFrom(uCurr);
			AddEqualField<dim>(uNext, ws.stage1, 2, -1);
		}
		else if constexpr (isCompositeBdf2Scheme<TimeSchemeT>)
		{
			using StageSolver = typename TimeSchemeT::StageSolver;
			ws.EnsureAllocated(problem.grid, 2);

			constexpr auto gamma = CompositeBdf2Gamma<RealT>();
			const auto alpha = RealT { 0.5 } * gamma * dt;

			// Factor (I - 0.5 * gamma * dt * L) ONCE for both stages
			FactoredImplicitOperator<dim, RealT, domain, isSym> linSys {};
			if (!linSys.template Factor<AdvScheme>(problem.grid, vel, diff, problem.bc, alpha))
			{
				// LCOV_EXCL_START
				assert(false);
				return;
				// LCOV_EXCL_STOP
			}

			// Stage 1: advance by gamma * dt using StageSolver (TrapezoidalRule or ImplicitMidpoint)
			if constexpr (std::is_same_v<StageSolver, TrapezoidalRule>)
			{
				EvaluateRhs<SpaceSchemeT>(ws.rhs, uCurr, problem, ws.spatialScratch);
				AddEqualField<dim>(ws.rhs, uCurr, 1, alpha);
				AddBoundaryRhs<AdvScheme>(ws.rhs, problem.grid, vel, diff, problem.bc, alpha);

				ws.stage1.CopyFrom(uCurr);
				if (!linSys.Solve(ws.stage1, ws.rhs))
				{
					// LCOV_EXCL_START
					assert(false);
					return;
					// LCOV_EXCL_STOP
				}
			}
			else
			{
				ws.rhs.CopyFrom(uCurr);
				AddBoundaryRhs<AdvScheme>(ws.rhs, problem.grid, vel, diff, problem.bc, alpha);

				ws.stage2.CopyFrom(uCurr);
				if (!linSys.Solve(ws.stage2, ws.rhs))
				{
					// LCOV_EXCL_START
					assert(false);
					return;
					// LCOV_EXCL_STOP
				}

				ws.stage1.CopyFrom(uCurr);
				AddEqualField<dim>(ws.stage1, ws.stage2, 2, -1);
			}

			// Stage 2 (BDF2): (I - alpha * L) u^{n+1} = c1 * u1 + c0 * u^n + alpha * b_bc
			constexpr auto denom = gamma * (2 - gamma);
			constexpr auto c1 = 1 / denom;
			constexpr auto c0 = -((1 - gamma) * (1 - gamma)) / denom;

			ws.rhs.CopyFrom(uCurr);
			AddEqualField<dim>(ws.rhs, ws.stage1, c1, c0);
			AddBoundaryRhs<AdvScheme>(ws.rhs, problem.grid, vel, diff, problem.bc, alpha);

			uNext.CopyFrom(ws.stage1);
			if (!linSys.Solve(uNext, ws.rhs))
			{
				// LCOV_EXCL_START
				assert(false);
				return;
				// LCOV_EXCL_STOP
			}
		}
		else if constexpr (isCompositeBdf3Scheme<TimeSchemeT>)
		{
			using StageSolver = typename TimeSchemeT::StageSolver;
			ws.EnsureAllocated(problem.grid, 2);

			constexpr auto alphaCoeff = CompositeBdf3Alpha<RealT>();
			const auto alpha = alphaCoeff * dt;

			// Factor (I - alphaCoeff * dt * L) ONCE for all 3 stages
			FactoredImplicitOperator<dim, RealT, domain, isSym> linSys {};
			if (!linSys.template Factor<AdvScheme>(problem.grid, vel, diff, problem.bc, alpha))
			{
				// LCOV_EXCL_START
				assert(false);
				return;
				// LCOV_EXCL_STOP
			}

			const auto advanceSubStage = [&](auto&& dst, const auto& src)
			{
				if constexpr (std::is_same_v<StageSolver, TrapezoidalRule>)
				{
					EvaluateRhs<SpaceSchemeT>(ws.rhs, src, problem, ws.spatialScratch);
					AddEqualField<dim>(ws.rhs, src, 1, alpha);
					AddBoundaryRhs<AdvScheme>(ws.rhs, problem.grid, vel, diff, problem.bc, alpha);

					dst.CopyFrom(src);
					if (!linSys.Solve(dst, ws.rhs))
					{
						// LCOV_EXCL_START
						assert(false);
						return;
						// LCOV_EXCL_STOP
					}
				}
				else
				{
					ws.rhs.CopyFrom(src);
					AddBoundaryRhs<AdvScheme>(ws.rhs, problem.grid, vel, diff, problem.bc, alpha);

					dst.CopyFrom(src);
					if (!linSys.Solve(dst, ws.rhs))
					{
						// LCOV_EXCL_START
						assert(false);
						return;
						// LCOV_EXCL_STOP
					}

					// dst = 2 * dst - src
					AddEqualField<dim>(dst, src, -1, 2);
				}
			};

			// Stage 1: u^n -> u1 (substep of length 2 * alphaCoeff * dt)
			advanceSubStage(ws.stage1, uCurr);
			// Stage 2: u1 -> u2 (substep of length 2 * alphaCoeff * dt)
			advanceSubStage(ws.stage2, ws.stage1);

			// Stage 3: L-stable 3rd-order BDF combination matching R(z) = (1 + b1*z + b2*z^2) / (1 - alpha*z)^3
			constexpr auto b1 = 1 - 3 * alphaCoeff;
			constexpr auto b2 = RealT { 0.5 } - 3 * alphaCoeff + 3 * alphaCoeff * alphaCoeff;
			constexpr auto b1OverA = b1 / alphaCoeff;
			constexpr auto b2OverA2 = b2 / (alphaCoeff * alphaCoeff);
			constexpr auto c0 = RealT { 0.25 } * (1 + b2OverA2 - b1OverA);
			constexpr auto c1 = RealT { 0.5 } * (1 - b2OverA2);
			constexpr auto c2 = RealT { 0.25 } * (1 + b2OverA2 + b1OverA);

			ws.rhs.CopyFrom(uCurr);
			ws.rhs.Scale(c0);
			AddEqualField<dim>(ws.rhs, ws.stage1, c1);
			AddEqualField<dim>(ws.rhs, ws.stage2, c2);
			AddBoundaryRhs<AdvScheme>(ws.rhs, problem.grid, vel, diff, problem.bc, alpha);

			uNext.CopyFrom(ws.stage2);
			if (!linSys.Solve(uNext, ws.rhs))
			{
				// LCOV_EXCL_START
				assert(false);
				return;
				// LCOV_EXCL_STOP
			}
		}
		else if constexpr (std::is_same_v<TimeSchemeT, Bdf2>)
		{
			ws.EnsureAllocated(problem.grid, 2, true);

			if (!ws.hasPrev)
			{
				// Save u^n into uPrev before computing u^1 via TrBdf2 (2nd-order L-stable bootstrap)
				ws.uPrev.CopyFrom(uCurr);
				StepImplicit<TrBdf2, SpaceSchemeT>(uNext, uCurr, dt, problem, ws);
				ws.dtPrev = dt;
				ws.hasPrev = true;
				return;
			}

			// Variable-step BDF2 with ratio r = dt / dtPrev
			const auto r = dt / ws.dtPrev;
			const auto alpha0 = (1 + 2 * r) / (1 + r);
			const auto cCurr = (1 + r) / alpha0;
			const auto cPrev = -(r * r) / ((1 + r) * alpha0);
			const auto effDt = dt / alpha0;

			ws.rhs.CopyFrom(uCurr);
			AddEqualField<dim>(ws.rhs, ws.uPrev, cPrev, cCurr);
			AddBoundaryRhs<AdvScheme>(ws.rhs, problem.grid, vel, diff, problem.bc, effDt);

			// Save u^n into uPrev before overwriting uNext (handles uNext aliasing uCurr!)
			ws.uPrev.CopyFrom(uCurr);

			FactoredImplicitOperator<dim, RealT, domain, isSym> linSys {};
			if (!linSys.template Factor<AdvScheme>(problem.grid, vel, diff, problem.bc, effDt))
			{
				// LCOV_EXCL_START
				assert(false);
				return;
				// LCOV_EXCL_STOP
			}

			uNext.CopyFrom(ws.uPrev);
			if (!linSys.Solve(uNext, ws.rhs))
			{
				// LCOV_EXCL_START
				assert(false);
				return;
				// LCOV_EXCL_STOP
			}

			ws.dtPrev = dt;
		}
		else if constexpr (std::is_same_v<TimeSchemeT, RungeKuttaGaussLegendre4>)
		{
			// 2-stage 4th-order symplectic implicit Gauss-Legendre IRK4:
			//   a11 = a22 = 1/4, a12 = 1/4 - sqrt(3)/6, a21 = 1/4 + sqrt(3)/6, b1 = b2 = 1/2
			// Solved via block-Gauss-Seidel preconditioned by (I - 0.25*dt*A) (spectral radius <= 1/3 for all Re(z) <= 0).
			ws.EnsureAllocated(problem.grid, 3);
			constexpr auto sqrt3Over6 = GaussLegendreSqrt3Over6<RealT>();
			constexpr auto a11 = RealT { 0.25 };
			constexpr auto a12 = a11 - sqrt3Over6;
			constexpr auto a21 = a11 + sqrt3Over6;
			const auto alpha = a11 * dt;

			FactoredImplicitOperator<dim, RealT, domain, isSym> linSys {};
			if (!linSys.template Factor<AdvScheme>(problem.grid, vel, diff, problem.bc, alpha))
			{
				// LCOV_EXCL_START
				assert(false);
				return;
				// LCOV_EXCL_STOP
			}

			// Initial guess: k1 = k2 = L(u^n)
			EvaluateRhs<SpaceSchemeT>(ws.stage1, uCurr, problem, ws.spatialScratch);
			ws.stage2.CopyFrom(ws.stage1);

			// 28 block-GS sweeps reduce residual by (1/3)^28 < 4e-14 even for infinitely stiff modes
			constexpr std::size_t maxSweeps = std::is_same_v<RealT, float> ? 14 : 28;
			for (std::size_t sweep = 0; sweep < maxSweeps; ++sweep)
			{
				// (I - 0.25*dt*A) k1 = L(u^n + a12*dt*k2)
				ws.stage3.CopyFrom(uCurr);
				AddEqualField<dim>(ws.stage3, ws.stage2, a12 * dt);
				EvaluateRhs<SpaceSchemeT>(ws.rhs, ws.stage3, problem, ws.spatialScratch);
				if (!linSys.Solve(ws.stage1, ws.rhs))
				{
					// LCOV_EXCL_START
					assert(false);
					return;
					// LCOV_EXCL_STOP
				}

				// (I - 0.25*dt*A) k2 = L(u^n + a21*dt*k1)
				ws.stage3.CopyFrom(uCurr);
				AddEqualField<dim>(ws.stage3, ws.stage1, a21 * dt);
				EvaluateRhs<SpaceSchemeT>(ws.rhs, ws.stage3, problem, ws.spatialScratch);
				if (!linSys.Solve(ws.stage2, ws.rhs))
				{
					// LCOV_EXCL_START
					assert(false);
					return;
					// LCOV_EXCL_STOP
				}
			}

			if (uNext.Data() != uCurr.Data())
				uNext.CopyFrom(uCurr);
			AddEqualField<dim>(uNext, ws.stage1, RealT { 0.5 } * dt);
			AddEqualField<dim>(uNext, ws.stage2, RealT { 0.5 } * dt);
		}
		else if constexpr (isAdamsMoultonScheme<TimeSchemeT>)
		{
			constexpr auto order = TimeSchemeT::order;
			if constexpr (order == 2)
			{
				StepImplicit<TrapezoidalRule, SpaceSchemeT>(uNext, uCurr, dt, problem, ws);
			}
			else
			{
				constexpr auto numHist = order - 1;
				ws.EnsureAllocated(problem.grid, 3, false, numHist);

				// Shift f history right and evaluate f^n = L(u^n) into rhsHistory[0]
				for (std::size_t k = std::min(ws.historyCount, numHist - 1); k > 0; --k)
					ws.rhsHistory[k].CopyFrom(ws.rhsHistory[k - 1]);
				EvaluateRhs<SpaceSchemeT>(ws.rhsHistory[0], uCurr, problem, ws.spatialScratch);

				if (ws.historyCount + 1 < numHist)
				{
					if constexpr (order == 3)
						StepImplicit<TrTrBdf3, SpaceSchemeT>(uNext, uCurr, dt, problem, ws);
					else
						StepImplicit<RungeKuttaGaussLegendre4, SpaceSchemeT>(uNext, uCurr, dt, problem, ws);
					++ws.historyCount;
					return;
				}

				ws.rhs.CopyFrom(uCurr);
				RealT bImplicit = 0;
				if constexpr (order == 3)
				{
					bImplicit = (static_cast<RealT>(5) / static_cast<RealT>(12)) * dt;
					AddEqualField<dim>(ws.rhs, ws.rhsHistory[0], (static_cast<RealT>(8) / static_cast<RealT>(12)) * dt);
					AddEqualField<dim>(ws.rhs, ws.rhsHistory[1], (static_cast<RealT>(-1) / static_cast<RealT>(12)) * dt);
				}
				else
				{
					bImplicit = (static_cast<RealT>(9) / static_cast<RealT>(24)) * dt;
					AddEqualField<dim>(ws.rhs, ws.rhsHistory[0], (static_cast<RealT>(19) / static_cast<RealT>(24)) * dt);
					AddEqualField<dim>(ws.rhs, ws.rhsHistory[1], (static_cast<RealT>(-5) / static_cast<RealT>(24)) * dt);
					AddEqualField<dim>(ws.rhs, ws.rhsHistory[2], (static_cast<RealT>(1) / static_cast<RealT>(24)) * dt);
				}
				AddBoundaryRhs<AdvScheme>(ws.rhs, problem.grid, vel, diff, problem.bc, bImplicit);

				FactoredImplicitOperator<dim, RealT, domain, isSym> linSys {};
				if (!linSys.template Factor<AdvScheme>(problem.grid, vel, diff, problem.bc, bImplicit))
				{
					// LCOV_EXCL_START
					assert(false);
					return;
					// LCOV_EXCL_STOP
				}

				if (uNext.Data() != uCurr.Data())
					uNext.CopyFrom(uCurr);
				if (!linSys.Solve(uNext, ws.rhs))
				{
					// LCOV_EXCL_START
					assert(false);
					return;
					// LCOV_EXCL_STOP
				}
			}
		}
		else if constexpr (std::is_same_v<TimeSchemeT, RichardsonExtrapolation2> || std::is_same_v<TimeSchemeT, RichardsonExtrapolation3>)
		{
			constexpr auto isOrder3 = std::is_same_v<TimeSchemeT, RichardsonExtrapolation3>;
			ws.EnsureAllocated(problem.grid, isOrder3 ? 3 : 2);

			const auto advanceSubsteps = [&](auto&& dst, const std::size_t nSub) -> bool
			{
				const auto subDt = dt / static_cast<RealT>(nSub);
				FactoredImplicitOperator<dim, RealT, domain, isSym> linSys {};
				if (!linSys.template Factor<AdvScheme>(problem.grid, vel, diff, problem.bc, subDt))
					return false;	 // LCOV_EXCL_LINE

				dst.CopyFrom(uCurr);
				for (std::size_t s = 0; s < nSub; ++s)
				{
					ws.rhs.CopyFrom(dst);
					AddBoundaryRhs<AdvScheme>(ws.rhs, problem.grid, vel, diff, problem.bc, subDt);
					if (!linSys.Solve(dst, ws.rhs))
						return false;	 // LCOV_EXCL_LINE
				}
				return true;
			};

			if (!advanceSubsteps(ws.stage1, 1) || !advanceSubsteps(ws.stage2, 2))
			{
				// LCOV_EXCL_START
				assert(false);
				return;
				// LCOV_EXCL_STOP
			}

			if constexpr (!isOrder3)
			{
				// u^{n+1} = 2 * u_2 - u_1 (2nd-order L-stable)
				uNext.CopyFrom(ws.stage2);
				AddEqualField<dim>(uNext, ws.stage1, -1, 2);
			}
			else
			{
				if (!advanceSubsteps(ws.stage3, 4))
				{
					// LCOV_EXCL_START
					assert(false);
					return;
					// LCOV_EXCL_STOP
				}
				// u^{n+1} = (8/3) * u_4 - 2 * u_2 + (1/3) * u_1 (3rd-order L-stable)
				uNext.CopyFrom(ws.stage3);
				uNext.Scale(static_cast<RealT>(8) / static_cast<RealT>(3));
				AddEqualField<dim>(uNext, ws.stage2, -2);
				AddEqualField<dim>(uNext, ws.stage1, static_cast<RealT>(1) / static_cast<RealT>(3));
			}
		}
		else if constexpr (std::is_same_v<TimeSchemeT, Sdirk32Adaptive>)
		{
			// Adaptive L-stable 3rd-order SDIRK3(2) using Alexander's alpha (~0.43586652):
			// Computes 3rd-order u3 and embedded 2nd-order uHat = e0*u0 + e1*u1 + e2*u2 with 1 factorization per substep.
			ws.EnsureAllocated(problem.grid, 3);
			if (uNext.Data() != uCurr.Data())
				uNext.CopyFrom(uCurr);

			constexpr auto alphaCoeff = CompositeBdf3Alpha<RealT>();
			constexpr auto b1 = 1 - 3 * alphaCoeff;
			constexpr auto b2 = RealT { 0.5 } - 3 * alphaCoeff + 3 * alphaCoeff * alphaCoeff;
			constexpr auto b1OverA = b1 / alphaCoeff;
			constexpr auto b2OverA2 = b2 / (alphaCoeff * alphaCoeff);
			constexpr auto c0 = RealT { 0.25 } * (1 + b2OverA2 - b1OverA);
			constexpr auto c1 = RealT { 0.5 } * (1 - b2OverA2);
			constexpr auto c2 = RealT { 0.25 } * (1 + b2OverA2 + b1OverA);

			// Embedded 2nd-order weights matching 1 + z + 0.5*z^2 from (u0, u1, u2)
			constexpr auto a2 = alphaCoeff * alphaCoeff;
			constexpr auto e2 = (1 - 2 * alphaCoeff) / (8 * a2);
			constexpr auto e1 = (4 * alphaCoeff - 1) / (4 * a2);
			constexpr auto e0 = 1 - e1 - e2;

			constexpr auto atol = std::is_same_v<RealT, float> ? static_cast<RealT>(1e-4f) : static_cast<RealT>(1e-6);
			constexpr auto rtol = std::is_same_v<RealT, float> ? static_cast<RealT>(1e-4f) : static_cast<RealT>(1e-6);
			constexpr auto safety = RealT { 0.9 };
			const auto minH = dt * static_cast<RealT>(1e-5);
			const auto sqrtCount = std::sqrt(static_cast<RealT>(FieldElementCount<dim>(uNext)));

			constexpr std::size_t maxSubsteps = 1024;
			RealT remaining = dt;
			RealT h = dt;
			for (std::size_t iter = 0; iter < maxSubsteps && remaining > 0; ++iter)
			{
				if (h > remaining)
					h = remaining;

				const auto alpha = alphaCoeff * h;
				FactoredImplicitOperator<dim, RealT, domain, isSym> linSys {};
				if (!linSys.template Factor<AdvScheme>(problem.grid, vel, diff, problem.bc, alpha))
				{
					// LCOV_EXCL_START
					assert(false);
					return;
					// LCOV_EXCL_STOP
				}

				const auto advanceTr = [&](auto&& dst, const auto& src) -> bool
				{
					EvaluateRhs<SpaceSchemeT>(ws.rhs, src, problem, ws.spatialScratch);
					AddEqualField<dim>(ws.rhs, src, 1, alpha);
					AddBoundaryRhs<AdvScheme>(ws.rhs, problem.grid, vel, diff, problem.bc, alpha);
					dst.CopyFrom(src);
					return linSys.Solve(dst, ws.rhs);
				};

				if (!advanceTr(ws.stage1, uNext) || !advanceTr(ws.stage2, ws.stage1))
				{
					// LCOV_EXCL_START
					assert(false);
					return;
					// LCOV_EXCL_STOP
				}

				ws.rhs.CopyFrom(uNext);
				ws.rhs.Scale(c0);
				AddEqualField<dim>(ws.rhs, ws.stage1, c1);
				AddEqualField<dim>(ws.rhs, ws.stage2, c2);
				AddBoundaryRhs<AdvScheme>(ws.rhs, problem.grid, vel, diff, problem.bc, alpha);

				ws.stage3.CopyFrom(ws.stage2);
				if (!linSys.Solve(ws.stage3, ws.rhs))
				{
					// LCOV_EXCL_START
					assert(false);
					return;
					// LCOV_EXCL_STOP
				}

				// Embedded error: rhs = u3 - (e0*u0 + e1*u1 + e2*u2)
				ws.rhs.CopyFrom(ws.stage3);
				AddEqualField<dim>(ws.rhs, uNext, -e0);
				AddEqualField<dim>(ws.rhs, ws.stage1, -e1);
				AddEqualField<dim>(ws.rhs, ws.stage2, -e2);

				const auto errNorm = ws.rhs.EuclideanNorm() / sqrtCount;
				const auto uNorm = uNext.EuclideanNorm() / sqrtCount;
				const auto tol = atol + rtol * uNorm;

				if (errNorm <= tol || h <= minH)
				{
					uNext.CopyFrom(ws.stage3);
					remaining -= h;
				}

				const auto ratio = (errNorm > 0) ? std::pow(tol / errNorm, static_cast<RealT>(1) / static_cast<RealT>(3)) : 4;
				const auto factor = std::clamp(safety * ratio, RealT { 0.25 }, static_cast<RealT>(4));
				h = std::max(minH, h * factor);
			}
		}
	}
}	 // namespace pde

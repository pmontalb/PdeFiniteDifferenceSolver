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
		for (int i = 0; i < 6; ++i)
			x = 0.5 * (x + 3.0 / x);
		return static_cast<RealT>(x / 6.0);
	}

	// Compile-time gamma for TR-BDF2: gamma = 2 - sqrt(2).
	template<std::floating_point RealT>
	[[nodiscard]] consteval RealT CompositeBdf2Gamma() noexcept
	{
		double x = 1.4142135623730950488;
		for (int i = 0; i < 6; ++i)
			x = 0.5 * (x + 2.0 / x);
		return static_cast<RealT>(2.0 - x);
	}

	// Compile-time stage diagonal alpha for L-stable 3rd-order composite TR-TR-BDF3 / IM-IM-BDF3:
	// root in (0, 1) of alpha^3 - 3*alpha^2 + (3/2)*alpha - 1/6 = 0 (~0.435866521508459).
	template<std::floating_point RealT>
	[[nodiscard]] consteval RealT CompositeBdf3Alpha() noexcept
	{
		double a = 0.4358665;
		for (int i = 0; i < 12; ++i)
		{
			const double f = ((a - 3.0) * a + 1.5) * a - (1.0 / 6.0);
			const double df = (3.0 * a - 6.0) * a + 1.5;
			a -= f / df;
		}
		return static_cast<RealT>(a);
	}

	template<std::size_t DimT, std::floating_point RealT, la::MemoryDomain ProviderT>
	struct ImplicitWorkspace
	{
		FieldStorageT<DimT, RealT, ProviderT> rhs {};
		FieldStorageT<DimT, RealT, ProviderT> stage1 {};
		FieldStorageT<DimT, RealT, ProviderT> stage2 {};
		FieldStorageT<DimT, RealT, ProviderT> stage3 {};
		FieldStorageT<DimT, RealT, ProviderT> uPrev {};
		std::array<FieldStorageT<DimT, RealT, ProviderT>, 3> rhsHistory {};
		RealT dtPrev = RealT { 0 };
		bool hasPrev = false;
		std::size_t historyCount = 0;
		SpatialScratch<DimT, RealT, ProviderT> spatialScratch {};

		void EnsureAllocated(const Grid<DimT, RealT>& grid, const std::size_t numStages, const bool needHistory = false, const std::size_t numRhsHist = 0) noexcept
		{
			if (rhs.Empty())
				rhs = MakeZeroField<ProviderT>(grid);
			if (numStages >= 1 && stage1.Empty())
				stage1 = MakeZeroField<ProviderT>(grid);
			if (numStages >= 2 && stage2.Empty())
				stage2 = MakeZeroField<ProviderT>(grid);
			if (numStages >= 3 && stage3.Empty())
				stage3 = MakeZeroField<ProviderT>(grid);
			if (needHistory && uPrev.Empty())
				uPrev = MakeZeroField<ProviderT>(grid);
			for (std::size_t i = 0; i < numRhsHist; ++i)
			{
				if (rhsHistory[i].Empty())
					rhsHistory[i] = MakeZeroField<ProviderT>(grid);
			}
		}

		void ResetHistory() noexcept
		{
			hasPrev = false;
			dtPrev = RealT { 0 };
			historyCount = 0;
		}
	};

	template<typename TimeSchemeT, typename SpaceSchemeT, typename ProblemT>
		requires isImplicitTimeScheme<TimeSchemeT>
	inline void StepImplicit(auto&& uNext, const auto& uCurr, const typename ProblemT::RealType dt, const ProblemT& problem,
							 ImplicitWorkspace<ProblemT::dimensions, typename ProblemT::RealType, ProblemT::provider>& ws) noexcept
	{
		constexpr std::size_t dim = ProblemT::dimensions;
		using RealT = typename ProblemT::RealType;
		constexpr la::MemoryDomain provider = ProblemT::provider;
		using AdvScheme = typename SpaceSchemeTraits<SpaceSchemeT>::AdvectionScheme;
		using DiffScheme = typename SpaceSchemeTraits<SpaceSchemeT>::DiffusionScheme;
		static_assert(std::is_same_v<DiffScheme, Central2>, "Implicit integrators require Central2 diffusion discretization");
		static_assert(std::is_same_v<AdvScheme, Central2> || std::is_same_v<AdvScheme, Upwind1>, "Implicit integrators require Central2 or Upwind1 advection");

		const auto vel = ProblemVelocity(problem);
		const RealT diff = ProblemDiffusion(problem);
		constexpr bool isSym = isSymmetricLinearProblem<ProblemT>;

		auto flatNext = AsFlatVectorView<dim, RealT, provider>(uNext);
		const auto flatCurr = AsConstFlatVectorView<dim, RealT, provider>(uCurr);

		if constexpr (std::is_same_v<TimeSchemeT, ImplicitEuler>)
		{
			ws.EnsureAllocated(problem.grid, 0);
			auto flatRhs = AsFlatVectorView<dim, RealT, provider>(ws.rhs);
			la::Copy(flatRhs, flatCurr);
			AddBoundaryRhs<AdvScheme>(ws.rhs, problem.grid, vel, diff, problem.bc, dt);

			FactoredImplicitOperator<dim, RealT, provider, isSym> linSys {};
			if (!linSys.template Factor<AdvScheme>(problem.grid, vel, diff, problem.bc, dt))
			{
				assert(false);
				return;
			}

			la::Copy(flatNext, flatCurr);
			if (!linSys.Solve(uNext, ws.rhs))
			{
				assert(false);
				return;
			}
		}
		else if constexpr (std::is_same_v<TimeSchemeT, TrapezoidalRule>)
		{
			ws.EnsureAllocated(problem.grid, 0);
			const RealT halfDt = RealT { 0.5 } * dt;
			auto flatRhs = AsFlatVectorView<dim, RealT, provider>(ws.rhs);

			EvaluateRhs<SpaceSchemeT>(ws.rhs, uCurr, problem, ws.spatialScratch);
			la::ScaledMultiplyAdd(flatRhs, flatCurr, RealT { 1 }, halfDt);
			AddBoundaryRhs<AdvScheme>(ws.rhs, problem.grid, vel, diff, problem.bc, halfDt);

			FactoredImplicitOperator<dim, RealT, provider, isSym> linSys {};
			if (!linSys.template Factor<AdvScheme>(problem.grid, vel, diff, problem.bc, halfDt))
			{
				assert(false);
				return;
			}

			la::Copy(flatNext, flatCurr);
			if (!linSys.Solve(uNext, ws.rhs))
			{
				assert(false);
				return;
			}
		}
		else if constexpr (std::is_same_v<TimeSchemeT, ImplicitMidpoint>)
		{
			ws.EnsureAllocated(problem.grid, 1);
			const RealT halfDt = RealT { 0.5 } * dt;
			auto flatRhs = AsFlatVectorView<dim, RealT, provider>(ws.rhs);
			auto flatMid = AsFlatVectorView<dim, RealT, provider>(ws.stage1);

			la::Copy(flatRhs, flatCurr);
			AddBoundaryRhs<AdvScheme>(ws.rhs, problem.grid, vel, diff, problem.bc, halfDt);

			FactoredImplicitOperator<dim, RealT, provider, isSym> linSys {};
			if (!linSys.template Factor<AdvScheme>(problem.grid, vel, diff, problem.bc, halfDt))
			{
				assert(false);
				return;
			}

			la::Copy(flatMid, flatCurr);
			if (!linSys.Solve(ws.stage1, ws.rhs))
			{
				assert(false);
				return;
			}

			// u^{n+1} = 2 * u^{n+1/2} - u^n
			if (uNext.Data() != uCurr.Data())
				la::Copy(flatNext, flatCurr);
			la::ScaledMultiplyAdd(flatNext, AsConstFlatVectorView<dim, RealT, provider>(ws.stage1), RealT { 2 }, RealT { -1 });
		}
		else if constexpr (isCompositeBdf2Scheme<TimeSchemeT>)
		{
			using StageSolver = typename TimeSchemeT::StageSolver;
			ws.EnsureAllocated(problem.grid, 2);

			constexpr RealT gamma = CompositeBdf2Gamma<RealT>();
			const RealT alpha = RealT { 0.5 } * gamma * dt;
			auto flatRhs = AsFlatVectorView<dim, RealT, provider>(ws.rhs);
			auto flatU1 = AsFlatVectorView<dim, RealT, provider>(ws.stage1);

			// Factor (I - 0.5 * gamma * dt * L) ONCE for both stages
			FactoredImplicitOperator<dim, RealT, provider, isSym> linSys {};
			if (!linSys.template Factor<AdvScheme>(problem.grid, vel, diff, problem.bc, alpha))
			{
				assert(false);
				return;
			}

			// Stage 1: advance by gamma * dt using StageSolver (TrapezoidalRule or ImplicitMidpoint)
			if constexpr (std::is_same_v<StageSolver, TrapezoidalRule>)
			{
				EvaluateRhs<SpaceSchemeT>(ws.rhs, uCurr, problem, ws.spatialScratch);
				la::ScaledMultiplyAdd(flatRhs, flatCurr, RealT { 1 }, alpha);
				AddBoundaryRhs<AdvScheme>(ws.rhs, problem.grid, vel, diff, problem.bc, alpha);

				la::Copy(flatU1, flatCurr);
				if (!linSys.Solve(ws.stage1, ws.rhs))
				{
					assert(false);
					return;
				}
			}
			else
			{
				auto flatMid = AsFlatVectorView<dim, RealT, provider>(ws.stage2);
				la::Copy(flatRhs, flatCurr);
				AddBoundaryRhs<AdvScheme>(ws.rhs, problem.grid, vel, diff, problem.bc, alpha);

				la::Copy(flatMid, flatCurr);
				if (!linSys.Solve(ws.stage2, ws.rhs))
				{
					assert(false);
					return;
				}

				la::Copy(flatU1, flatCurr);
				la::ScaledMultiplyAdd(flatU1, AsConstFlatVectorView<dim, RealT, provider>(ws.stage2), RealT { 2 }, RealT { -1 });
			}

			// Stage 2 (BDF2): (I - alpha * L) u^{n+1} = c1 * u1 + c0 * u^n + alpha * b_bc
			constexpr RealT denom = gamma * (RealT { 2 } - gamma);
			constexpr RealT c1 = RealT { 1 } / denom;
			constexpr RealT c0 = -((RealT { 1 } - gamma) * (RealT { 1 } - gamma)) / denom;

			la::Copy(flatRhs, flatCurr);
			la::ScaledMultiplyAdd(flatRhs, AsConstFlatVectorView<dim, RealT, provider>(ws.stage1), c1, c0);
			AddBoundaryRhs<AdvScheme>(ws.rhs, problem.grid, vel, diff, problem.bc, alpha);

			la::Copy(flatNext, AsConstFlatVectorView<dim, RealT, provider>(ws.stage1));
			if (!linSys.Solve(uNext, ws.rhs))
			{
				assert(false);
				return;
			}
		}
		else if constexpr (isCompositeBdf3Scheme<TimeSchemeT>)
		{
			using StageSolver = typename TimeSchemeT::StageSolver;
			ws.EnsureAllocated(problem.grid, 2);

			constexpr RealT alphaCoeff = CompositeBdf3Alpha<RealT>();
			const RealT alpha = alphaCoeff * dt;
			auto flatRhs = AsFlatVectorView<dim, RealT, provider>(ws.rhs);

			// Factor (I - alphaCoeff * dt * L) ONCE for all 3 stages
			FactoredImplicitOperator<dim, RealT, provider, isSym> linSys {};
			if (!linSys.template Factor<AdvScheme>(problem.grid, vel, diff, problem.bc, alpha))
			{
				assert(false);
				return;
			}

			const auto advanceSubStage = [&](auto&& dst, const auto& src)
			{
				auto fDst = AsFlatVectorView<dim, RealT, provider>(dst);
				const auto fSrc = AsConstFlatVectorView<dim, RealT, provider>(src);
				if constexpr (std::is_same_v<StageSolver, TrapezoidalRule>)
				{
					EvaluateRhs<SpaceSchemeT>(ws.rhs, src, problem, ws.spatialScratch);
					la::ScaledMultiplyAdd(flatRhs, fSrc, RealT { 1 }, alpha);
					AddBoundaryRhs<AdvScheme>(ws.rhs, problem.grid, vel, diff, problem.bc, alpha);

					la::Copy(fDst, fSrc);
					if (!linSys.Solve(dst, ws.rhs))
					{
						assert(false);
						return;
					}
				}
				else
				{
					la::Copy(flatRhs, fSrc);
					AddBoundaryRhs<AdvScheme>(ws.rhs, problem.grid, vel, diff, problem.bc, alpha);

					la::Copy(fDst, fSrc);
					if (!linSys.Solve(dst, ws.rhs))
					{
						assert(false);
						return;
					}

					// dst = 2 * dst - src
					la::ScaledMultiplyAdd(fDst, fSrc, RealT { -1 }, RealT { 2 });
				}
			};

			// Stage 1: u^n -> u1 (substep of length 2 * alphaCoeff * dt)
			advanceSubStage(ws.stage1, uCurr);
			// Stage 2: u1 -> u2 (substep of length 2 * alphaCoeff * dt)
			advanceSubStage(ws.stage2, ws.stage1);

			// Stage 3: L-stable 3rd-order BDF combination matching R(z) = (1 + b1*z + b2*z^2) / (1 - alpha*z)^3
			constexpr RealT b1 = RealT { 1 } - RealT { 3 } * alphaCoeff;
			constexpr RealT b2 = RealT { 0.5 } - RealT { 3 } * alphaCoeff + RealT { 3 } * alphaCoeff * alphaCoeff;
			constexpr RealT b1OverA = b1 / alphaCoeff;
			constexpr RealT b2OverA2 = b2 / (alphaCoeff * alphaCoeff);
			constexpr RealT c0 = RealT { 0.25 } * (RealT { 1 } + b2OverA2 - b1OverA);
			constexpr RealT c1 = RealT { 0.5 } * (RealT { 1 } - b2OverA2);
			constexpr RealT c2 = RealT { 0.25 } * (RealT { 1 } + b2OverA2 + b1OverA);

			la::Copy(flatRhs, flatCurr);
			la::Scale(flatRhs, c0);
			la::ScaledMultiplyAddEqual(flatRhs, AsConstFlatVectorView<dim, RealT, provider>(ws.stage1), c1);
			la::ScaledMultiplyAddEqual(flatRhs, AsConstFlatVectorView<dim, RealT, provider>(ws.stage2), c2);
			AddBoundaryRhs<AdvScheme>(ws.rhs, problem.grid, vel, diff, problem.bc, alpha);

			la::Copy(flatNext, AsConstFlatVectorView<dim, RealT, provider>(ws.stage2));
			if (!linSys.Solve(uNext, ws.rhs))
			{
				assert(false);
				return;
			}
		}
		else if constexpr (std::is_same_v<TimeSchemeT, Bdf2>)
		{
			ws.EnsureAllocated(problem.grid, 2, true);
			auto flatPrev = AsFlatVectorView<dim, RealT, provider>(ws.uPrev);

			if (!ws.hasPrev)
			{
				// Save u^n into uPrev before computing u^1 via TrBdf2 (2nd-order L-stable bootstrap)
				la::Copy(flatPrev, flatCurr);
				StepImplicit<TrBdf2, SpaceSchemeT>(uNext, uCurr, dt, problem, ws);
				ws.dtPrev = dt;
				ws.hasPrev = true;
				return;
			}

			// Variable-step BDF2 with ratio r = dt / dtPrev
			const RealT r = dt / ws.dtPrev;
			const RealT alpha0 = (RealT { 1 } + RealT { 2 } * r) / (RealT { 1 } + r);
			const RealT cCurr = (RealT { 1 } + r) / alpha0;
			const RealT cPrev = -(r * r) / ((RealT { 1 } + r) * alpha0);
			const RealT effDt = dt / alpha0;

			auto flatRhs = AsFlatVectorView<dim, RealT, provider>(ws.rhs);
			la::Copy(flatRhs, flatCurr);
			la::ScaledMultiplyAdd(flatRhs, AsConstFlatVectorView<dim, RealT, provider>(ws.uPrev), cPrev, cCurr);
			AddBoundaryRhs<AdvScheme>(ws.rhs, problem.grid, vel, diff, problem.bc, effDt);

			// Save u^n into uPrev before overwriting uNext (handles uNext aliasing uCurr!)
			la::Copy(flatPrev, flatCurr);

			FactoredImplicitOperator<dim, RealT, provider, isSym> linSys {};
			if (!linSys.template Factor<AdvScheme>(problem.grid, vel, diff, problem.bc, effDt))
			{
				assert(false);
				return;
			}

			la::Copy(flatNext, AsConstFlatVectorView<dim, RealT, provider>(ws.uPrev));
			if (!linSys.Solve(uNext, ws.rhs))
			{
				assert(false);
				return;
			}

			ws.dtPrev = dt;
		}
		else if constexpr (std::is_same_v<TimeSchemeT, RungeKuttaGaussLegendre4>)
		{
			// 2-stage 4th-order symplectic implicit Gauss-Legendre IRK4:
			//   a11 = a22 = 1/4, a12 = 1/4 - sqrt(3)/6, a21 = 1/4 + sqrt(3)/6, b1 = b2 = 1/2
			// Solved via block-Gauss-Seidel preconditioned by (I - 0.25*dt*A) (spectral radius <= 1/3 for all Re(z) <= 0).
			ws.EnsureAllocated(problem.grid, 3);
			constexpr RealT sqrt3Over6 = GaussLegendreSqrt3Over6<RealT>();
			constexpr RealT a11 = RealT { 0.25 };
			constexpr RealT a12 = a11 - sqrt3Over6;
			constexpr RealT a21 = a11 + sqrt3Over6;
			const RealT alpha = a11 * dt;

			FactoredImplicitOperator<dim, RealT, provider, isSym> linSys {};
			if (!linSys.template Factor<AdvScheme>(problem.grid, vel, diff, problem.bc, alpha))
			{
				assert(false);
				return;
			}

			// Initial guess: k1 = k2 = L(u^n)
			EvaluateRhs<SpaceSchemeT>(ws.stage1, uCurr, problem, ws.spatialScratch);
			auto flatK2 = AsFlatVectorView<dim, RealT, provider>(ws.stage2);
			auto flatTmp = AsFlatVectorView<dim, RealT, provider>(ws.stage3);
			la::Copy(flatK2, AsConstFlatVectorView<dim, RealT, provider>(ws.stage1));

			// 28 block-GS sweeps reduce residual by (1/3)^28 < 4e-14 even for infinitely stiff modes
			constexpr int maxSweeps = std::is_same_v<RealT, float> ? 14 : 28;
			for (int sweep = 0; sweep < maxSweeps; ++sweep)
			{
				// (I - 0.25*dt*A) k1 = L(u^n + a12*dt*k2)
				la::Copy(flatTmp, flatCurr);
				la::ScaledMultiplyAddEqual(flatTmp, AsConstFlatVectorView<dim, RealT, provider>(ws.stage2), a12 * dt);
				EvaluateRhs<SpaceSchemeT>(ws.rhs, ws.stage3, problem, ws.spatialScratch);
				if (!linSys.Solve(ws.stage1, ws.rhs))
				{
					assert(false);
					return;
				}

				// (I - 0.25*dt*A) k2 = L(u^n + a21*dt*k1)
				la::Copy(flatTmp, flatCurr);
				la::ScaledMultiplyAddEqual(flatTmp, AsConstFlatVectorView<dim, RealT, provider>(ws.stage1), a21 * dt);
				EvaluateRhs<SpaceSchemeT>(ws.rhs, ws.stage3, problem, ws.spatialScratch);
				if (!linSys.Solve(ws.stage2, ws.rhs))
				{
					assert(false);
					return;
				}
			}

			if (uNext.Data() != uCurr.Data())
				la::Copy(flatNext, flatCurr);
			la::ScaledMultiplyAddEqual(flatNext, AsConstFlatVectorView<dim, RealT, provider>(ws.stage1), RealT { 0.5 } * dt);
			la::ScaledMultiplyAddEqual(flatNext, AsConstFlatVectorView<dim, RealT, provider>(ws.stage2), RealT { 0.5 } * dt);
		}
		else if constexpr (isAdamsMoultonScheme<TimeSchemeT>)
		{
			constexpr std::size_t order = TimeSchemeT::order;
			if constexpr (order == 2)
			{
				StepImplicit<TrapezoidalRule, SpaceSchemeT>(uNext, uCurr, dt, problem, ws);
			}
			else
			{
				constexpr std::size_t numHist = order - 1;
				ws.EnsureAllocated(problem.grid, 3, false, numHist);

				// Shift f history right and evaluate f^n = L(u^n) into rhsHistory[0]
				for (std::size_t k = std::min(ws.historyCount, numHist - 1); k > 0; --k)
				{
					auto dst = AsFlatVectorView<dim, RealT, provider>(ws.rhsHistory[k]);
					la::Copy(dst, AsConstFlatVectorView<dim, RealT, provider>(ws.rhsHistory[k - 1]));
				}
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

				auto flatRhs = AsFlatVectorView<dim, RealT, provider>(ws.rhs);
				la::Copy(flatRhs, flatCurr);
				RealT bImplicit = 0;
				if constexpr (order == 3)
				{
					bImplicit = (static_cast<RealT>(5) / static_cast<RealT>(12)) * dt;
					la::ScaledMultiplyAddEqual(flatRhs, AsConstFlatVectorView<dim, RealT, provider>(ws.rhsHistory[0]),
											   (static_cast<RealT>(8) / static_cast<RealT>(12)) * dt);
					la::ScaledMultiplyAddEqual(flatRhs, AsConstFlatVectorView<dim, RealT, provider>(ws.rhsHistory[1]),
											   (static_cast<RealT>(-1) / static_cast<RealT>(12)) * dt);
				}
				else
				{
					bImplicit = (static_cast<RealT>(9) / static_cast<RealT>(24)) * dt;
					la::ScaledMultiplyAddEqual(flatRhs, AsConstFlatVectorView<dim, RealT, provider>(ws.rhsHistory[0]),
											   (static_cast<RealT>(19) / static_cast<RealT>(24)) * dt);
					la::ScaledMultiplyAddEqual(flatRhs, AsConstFlatVectorView<dim, RealT, provider>(ws.rhsHistory[1]),
											   (static_cast<RealT>(-5) / static_cast<RealT>(24)) * dt);
					la::ScaledMultiplyAddEqual(flatRhs, AsConstFlatVectorView<dim, RealT, provider>(ws.rhsHistory[2]),
											   (static_cast<RealT>(1) / static_cast<RealT>(24)) * dt);
				}
				AddBoundaryRhs<AdvScheme>(ws.rhs, problem.grid, vel, diff, problem.bc, bImplicit);

				FactoredImplicitOperator<dim, RealT, provider, isSym> linSys {};
				if (!linSys.template Factor<AdvScheme>(problem.grid, vel, diff, problem.bc, bImplicit))
				{
					assert(false);
					return;
				}

				la::Copy(flatNext, flatCurr);
				if (!linSys.Solve(uNext, ws.rhs))
				{
					assert(false);
					return;
				}
			}
		}
		else if constexpr (std::is_same_v<TimeSchemeT, RichardsonExtrapolation2> || std::is_same_v<TimeSchemeT, RichardsonExtrapolation3>)
		{
			constexpr bool isOrder3 = std::is_same_v<TimeSchemeT, RichardsonExtrapolation3>;
			ws.EnsureAllocated(problem.grid, isOrder3 ? 3 : 2);

			const auto advanceSubsteps = [&](auto&& dst, const std::size_t nSub) -> bool
			{
				const RealT subDt = dt / static_cast<RealT>(nSub);
				FactoredImplicitOperator<dim, RealT, provider, isSym> linSys {};
				if (!linSys.template Factor<AdvScheme>(problem.grid, vel, diff, problem.bc, subDt))
					return false;

				auto flatDst = AsFlatVectorView<dim, RealT, provider>(dst);
				auto flatRhs = AsFlatVectorView<dim, RealT, provider>(ws.rhs);
				la::Copy(flatDst, flatCurr);
				for (std::size_t s = 0; s < nSub; ++s)
				{
					la::Copy(flatRhs, AsConstFlatVectorView<dim, RealT, provider>(dst));
					AddBoundaryRhs<AdvScheme>(ws.rhs, problem.grid, vel, diff, problem.bc, subDt);
					if (!linSys.Solve(dst, ws.rhs))
						return false;
				}
				return true;
			};

			if (!advanceSubsteps(ws.stage1, 1) || !advanceSubsteps(ws.stage2, 2))
			{
				assert(false);
				return;
			}

			if constexpr (!isOrder3)
			{
				// u^{n+1} = 2 * u_2 - u_1 (2nd-order L-stable)
				la::Copy(flatNext, AsConstFlatVectorView<dim, RealT, provider>(ws.stage2));
				la::ScaledMultiplyAdd(flatNext, AsConstFlatVectorView<dim, RealT, provider>(ws.stage1), -1, 2);
			}
			else
			{
				if (!advanceSubsteps(ws.stage3, 4))
				{
					assert(false);
					return;
				}
				// u^{n+1} = (8/3) * u_4 - 2 * u_2 + (1/3) * u_1 (3rd-order L-stable)
				la::Copy(flatNext, AsConstFlatVectorView<dim, RealT, provider>(ws.stage3));
				la::Scale(flatNext, static_cast<RealT>(8) / static_cast<RealT>(3));
				la::ScaledMultiplyAddEqual(flatNext, AsConstFlatVectorView<dim, RealT, provider>(ws.stage2), -2);
				la::ScaledMultiplyAddEqual(flatNext, AsConstFlatVectorView<dim, RealT, provider>(ws.stage1), static_cast<RealT>(1) / static_cast<RealT>(3));
			}
		}
		else if constexpr (std::is_same_v<TimeSchemeT, Sdirk32Adaptive>)
		{
			// Adaptive L-stable 3rd-order SDIRK3(2) using Alexander's alpha (~0.43586652):
			// Computes 3rd-order u3 and embedded 2nd-order uHat = e0*u0 + e1*u1 + e2*u2 with 1 factorization per substep.
			ws.EnsureAllocated(problem.grid, 3);
			if (uNext.Data() != uCurr.Data())
				la::Copy(flatNext, flatCurr);

			constexpr RealT alphaCoeff = CompositeBdf3Alpha<RealT>();
			constexpr RealT b1 = 1 - 3 * alphaCoeff;
			constexpr RealT b2 = RealT { 0.5 } - 3 * alphaCoeff + 3 * alphaCoeff * alphaCoeff;
			constexpr RealT b1OverA = b1 / alphaCoeff;
			constexpr RealT b2OverA2 = b2 / (alphaCoeff * alphaCoeff);
			constexpr RealT c0 = RealT { 0.25 } * (1 + b2OverA2 - b1OverA);
			constexpr RealT c1 = RealT { 0.5 } * (1 - b2OverA2);
			constexpr RealT c2 = RealT { 0.25 } * (1 + b2OverA2 + b1OverA);

			// Embedded 2nd-order weights matching 1 + z + 0.5*z^2 from (u0, u1, u2)
			constexpr RealT a2 = alphaCoeff * alphaCoeff;
			constexpr RealT e2 = (1 - 2 * alphaCoeff) / (8 * a2);
			constexpr RealT e1 = (4 * alphaCoeff - 1) / (4 * a2);
			constexpr RealT e0 = 1 - e1 - e2;

			constexpr RealT atol = std::is_same_v<RealT, float> ? static_cast<RealT>(1e-4f) : static_cast<RealT>(1e-6);
			constexpr RealT rtol = std::is_same_v<RealT, float> ? static_cast<RealT>(1e-4f) : static_cast<RealT>(1e-6);
			constexpr RealT safety = RealT { 0.9 };
			const RealT minH = dt * static_cast<RealT>(1e-5);

			auto flatRhs = AsFlatVectorView<dim, RealT, provider>(ws.rhs);
			auto flatU3 = AsFlatVectorView<dim, RealT, provider>(ws.stage3);

			RealT remaining = dt;
			RealT h = dt;
			for (int iter = 0; iter < 1024 && remaining > 0; ++iter)
			{
				if (h > remaining)
					h = remaining;

				const RealT alpha = alphaCoeff * h;
				FactoredImplicitOperator<dim, RealT, provider, isSym> linSys {};
				if (!linSys.template Factor<AdvScheme>(problem.grid, vel, diff, problem.bc, alpha))
				{
					assert(false);
					return;
				}

				const auto flatCur = AsConstFlatVectorView<dim, RealT, provider>(uNext);
				const auto advanceTr = [&](auto&& dst, const auto& src) -> bool
				{
					auto fDst = AsFlatVectorView<dim, RealT, provider>(dst);
					const auto fSrc = AsConstFlatVectorView<dim, RealT, provider>(src);
					EvaluateRhs<SpaceSchemeT>(ws.rhs, src, problem, ws.spatialScratch);
					la::ScaledMultiplyAdd(flatRhs, fSrc, 1, alpha);
					AddBoundaryRhs<AdvScheme>(ws.rhs, problem.grid, vel, diff, problem.bc, alpha);
					la::Copy(fDst, fSrc);
					return linSys.Solve(dst, ws.rhs);
				};

				if (!advanceTr(ws.stage1, uNext) || !advanceTr(ws.stage2, ws.stage1))
				{
					assert(false);
					return;
				}

				la::Copy(flatRhs, flatCur);
				la::Scale(flatRhs, c0);
				la::ScaledMultiplyAddEqual(flatRhs, AsConstFlatVectorView<dim, RealT, provider>(ws.stage1), c1);
				la::ScaledMultiplyAddEqual(flatRhs, AsConstFlatVectorView<dim, RealT, provider>(ws.stage2), c2);
				AddBoundaryRhs<AdvScheme>(ws.rhs, problem.grid, vel, diff, problem.bc, alpha);

				la::Copy(flatU3, AsConstFlatVectorView<dim, RealT, provider>(ws.stage2));
				if (!linSys.Solve(ws.stage3, ws.rhs))
				{
					assert(false);
					return;
				}

				// Embedded error: rhs = u3 - (e0*u0 + e1*u1 + e2*u2)
				la::Copy(flatRhs, AsConstFlatVectorView<dim, RealT, provider>(ws.stage3));
				la::ScaledMultiplyAddEqual(flatRhs, flatCur, -e0);
				la::ScaledMultiplyAddEqual(flatRhs, AsConstFlatVectorView<dim, RealT, provider>(ws.stage1), -e1);
				la::ScaledMultiplyAddEqual(flatRhs, AsConstFlatVectorView<dim, RealT, provider>(ws.stage2), -e2);

				const RealT errNorm = la::EuclideanNorm(AsConstFlatVectorView<dim, RealT, provider>(ws.rhs))
									/ std::sqrt(static_cast<RealT>(flatRhs.Size()));
				const RealT uNorm = la::EuclideanNorm(flatCur) / std::sqrt(static_cast<RealT>(flatCur.Size()));
				const RealT tol = atol + rtol * uNorm;

				if (errNorm <= tol || h <= minH)
				{
					la::Copy(flatNext, AsConstFlatVectorView<dim, RealT, provider>(ws.stage3));
					remaining -= h;
				}

				const RealT ratio = (errNorm > 0) ? std::pow(tol / errNorm, static_cast<RealT>(1) / static_cast<RealT>(3)) : 4;
				const RealT factor = std::clamp(safety * ratio, RealT { 0.25 }, static_cast<RealT>(4));
				h = std::max(minH, h * factor);
			}
		}
	}
}	 // namespace pde

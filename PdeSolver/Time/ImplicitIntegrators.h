#pragma once

#include "PdeSolver/Core/FieldTypes.h"
#include "PdeSolver/Space/SpatialOperator.h"
#include "PdeSolver/Time/LinearSolveHelper.h"

#include <LinearAlgebra.h>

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

	template<typename T>
	inline constexpr bool isCompositeBdf2Scheme = false;

	template<typename S>
	inline constexpr bool isCompositeBdf2Scheme<CompositeBackwardDifferenceFormulaSecondOrder<S>> = true;

	template<typename T>
	inline constexpr bool isCompositeBdf3Scheme = false;

	template<typename S>
	inline constexpr bool isCompositeBdf3Scheme<CompositeBackwardDifferenceFormulaThirdOrder<S>> = true;

	template<typename T>
	inline constexpr bool isImplicitTimeScheme =
		std::is_same_v<T, ImplicitEuler> || std::is_same_v<T, TrapezoidalRule> || std::is_same_v<T, ImplicitMidpoint> || std::is_same_v<T, Bdf2>
		|| isCompositeBdf2Scheme<T> || isCompositeBdf3Scheme<T>;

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

	template<std::size_t DimT, std::floating_point RealT, la::Provider ProviderT>
	struct ImplicitWorkspace
	{
		FieldStorageT<DimT, RealT, ProviderT> rhs {};
		FieldStorageT<DimT, RealT, ProviderT> stage1 {};
		FieldStorageT<DimT, RealT, ProviderT> stage2 {};
		FieldStorageT<DimT, RealT, ProviderT> uPrev {};
		RealT dtPrev = RealT { 0 };
		bool hasPrev = false;
		std::vector<RealT> lineBuf {};

		void EnsureAllocated(const Grid<DimT, RealT>& grid, const std::size_t numStages, const bool needHistory = false) noexcept
		{
			if (rhs.Empty())
				rhs = MakeZeroField<ProviderT>(grid);
			if (numStages >= 1 && stage1.Empty())
				stage1 = MakeZeroField<ProviderT>(grid);
			if (numStages >= 2 && stage2.Empty())
				stage2 = MakeZeroField<ProviderT>(grid);
			if (needHistory && uPrev.Empty())
				uPrev = MakeZeroField<ProviderT>(grid);
		}

		void ResetHistory() noexcept
		{
			hasPrev = false;
			dtPrev = RealT { 0 };
		}
	};

	template<typename TimeSchemeT, typename SpaceSchemeT, typename ProblemT>
		requires isImplicitTimeScheme<TimeSchemeT>
	inline void StepImplicit(auto&& uNext, const auto& uCurr, const typename ProblemT::RealType dt, const ProblemT& problem,
							 ImplicitWorkspace<ProblemT::dimensions, typename ProblemT::RealType, ProblemT::provider>& ws) noexcept
	{
		constexpr std::size_t dim = ProblemT::dimensions;
		using RealT = typename ProblemT::RealType;
		constexpr la::Provider provider = ProblemT::provider;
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
			const bool okF = linSys.template Factor<AdvScheme>(problem.grid, vel, diff, problem.bc, dt);
			assert(okF);
			(void) okF;

			la::Copy(flatNext, flatCurr);
			const bool okS = linSys.Solve(uNext, ws.rhs);
			assert(okS);
			(void) okS;
		}
		else if constexpr (std::is_same_v<TimeSchemeT, TrapezoidalRule>)
		{
			ws.EnsureAllocated(problem.grid, 0);
			const RealT halfDt = RealT { 0.5 } * dt;
			auto flatRhs = AsFlatVectorView<dim, RealT, provider>(ws.rhs);

			EvaluateRhs<SpaceSchemeT>(ws.rhs, uCurr, problem, ws.lineBuf);
			la::ScaledMultiplyAdd(flatRhs, flatCurr, RealT { 1 }, halfDt);
			AddBoundaryRhs<AdvScheme>(ws.rhs, problem.grid, vel, diff, problem.bc, halfDt);

			FactoredImplicitOperator<dim, RealT, provider, isSym> linSys {};
			const bool okF = linSys.template Factor<AdvScheme>(problem.grid, vel, diff, problem.bc, halfDt);
			assert(okF);
			(void) okF;

			la::Copy(flatNext, flatCurr);
			const bool okS = linSys.Solve(uNext, ws.rhs);
			assert(okS);
			(void) okS;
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
			const bool okF = linSys.template Factor<AdvScheme>(problem.grid, vel, diff, problem.bc, halfDt);
			assert(okF);
			(void) okF;

			la::Copy(flatMid, flatCurr);
			const bool okS = linSys.Solve(ws.stage1, ws.rhs);
			assert(okS);
			(void) okS;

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
			const bool okF = linSys.template Factor<AdvScheme>(problem.grid, vel, diff, problem.bc, alpha);
			assert(okF);
			(void) okF;

			// Stage 1: advance by gamma * dt using StageSolver (TrapezoidalRule or ImplicitMidpoint)
			if constexpr (std::is_same_v<StageSolver, TrapezoidalRule>)
			{
				EvaluateRhs<SpaceSchemeT>(ws.rhs, uCurr, problem, ws.lineBuf);
				la::ScaledMultiplyAdd(flatRhs, flatCurr, RealT { 1 }, alpha);
				AddBoundaryRhs<AdvScheme>(ws.rhs, problem.grid, vel, diff, problem.bc, alpha);

				la::Copy(flatU1, flatCurr);
				const bool okS1 = linSys.Solve(ws.stage1, ws.rhs);
				assert(okS1);
				(void) okS1;
			}
			else
			{
				auto flatMid = AsFlatVectorView<dim, RealT, provider>(ws.stage2);
				la::Copy(flatRhs, flatCurr);
				AddBoundaryRhs<AdvScheme>(ws.rhs, problem.grid, vel, diff, problem.bc, alpha);

				la::Copy(flatMid, flatCurr);
				const bool okS1 = linSys.Solve(ws.stage2, ws.rhs);
				assert(okS1);
				(void) okS1;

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
			const bool okS2 = linSys.Solve(uNext, ws.rhs);
			assert(okS2);
			(void) okS2;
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
			const bool okF = linSys.template Factor<AdvScheme>(problem.grid, vel, diff, problem.bc, alpha);
			assert(okF);
			(void) okF;

			const auto advanceSubStage = [&](auto&& dst, const auto& src)
			{
				auto fDst = AsFlatVectorView<dim, RealT, provider>(dst);
				const auto fSrc = AsConstFlatVectorView<dim, RealT, provider>(src);
				if constexpr (std::is_same_v<StageSolver, TrapezoidalRule>)
				{
					EvaluateRhs<SpaceSchemeT>(ws.rhs, src, problem, ws.lineBuf);
					la::ScaledMultiplyAdd(flatRhs, fSrc, RealT { 1 }, alpha);
					AddBoundaryRhs<AdvScheme>(ws.rhs, problem.grid, vel, diff, problem.bc, alpha);

					la::Copy(fDst, fSrc);
					const bool ok = linSys.Solve(dst, ws.rhs);
					assert(ok);
					(void) ok;
				}
				else
				{
					la::Copy(flatRhs, fSrc);
					AddBoundaryRhs<AdvScheme>(ws.rhs, problem.grid, vel, diff, problem.bc, alpha);

					la::Copy(fDst, fSrc);
					const bool ok = linSys.Solve(dst, ws.rhs);
					assert(ok);
					(void) ok;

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
			const bool okS3 = linSys.Solve(uNext, ws.rhs);
			assert(okS3);
			(void) okS3;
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
			const bool okF = linSys.template Factor<AdvScheme>(problem.grid, vel, diff, problem.bc, effDt);
			assert(okF);
			(void) okF;

			la::Copy(flatNext, AsConstFlatVectorView<dim, RealT, provider>(ws.uPrev));
			const bool okS = linSys.Solve(uNext, ws.rhs);
			assert(okS);
			(void) okS;

			ws.dtPrev = dt;
		}
	}
}	 // namespace pde

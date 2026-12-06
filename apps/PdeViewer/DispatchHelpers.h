#pragma once

#include "ViewerTypes.h"

#include <PdeSolver/PdeSolver.h>

#include <memory>
#include <type_traits>
#include <vector>

namespace viewer
{
	template<typename ProblemT, typename SpaceT, typename TimeT, typename FieldU, typename FieldV>
		requires (std::remove_cvref_t<ProblemT>::timeOrder == 1)
	[[nodiscard]] inline std::function<void(double)> MakeStepper(const ProblemT& prob, FieldU& u, FieldV&)
	{
		auto solver = std::make_shared<pde::Solver<ProblemT, SpaceT, TimeT>>(prob);
		return [solver, &u](const double dt) noexcept { solver->Step(u, dt); };
	}

	template<typename ProblemT, typename SpaceT, typename TimeT, typename FieldU, typename FieldV>
		requires (std::remove_cvref_t<ProblemT>::timeOrder == 2)
	[[nodiscard]] inline std::function<void(double)> MakeStepper(const ProblemT& prob, FieldU& u, FieldV& v)
	{
		auto solver = std::make_shared<pde::Solver<ProblemT, SpaceT, TimeT>>(prob);
		return [solver, &u, &v](const double dt) noexcept { solver->Step(u, v, dt); };
	}

	// Type-erased spatial RHS adapter used ONLY by PdeViewer's runtime dropdown dispatch
	// so explicit time integrators instantiate once per dimension instead of O(Space * Time).
	struct ErasedSpaceTag
	{
	};

	template<std::size_t DimT>
	struct ErasedRhsPde
	{
		using RealType = double;
		static constexpr std::size_t dimensions = DimT;
		static constexpr la::MemoryDomain provider = hostProvider;
		static constexpr std::size_t timeOrder = 1;

		pde::Grid<DimT, double> grid {};
		std::function<void(double*, const double*, pde::SpatialScratch<DimT, double, hostProvider>&)> evalRhs {};
	};

	template<typename SpaceSchemeT, std::size_t DimT>
	inline void EvaluateRhs(auto&& rhs, const auto& u, const ErasedRhsPde<DimT>& problem, pde::SpatialScratch<DimT, double, hostProvider>& scratch) noexcept
	{
		problem.evalRhs(rhs.Data(), u.Data(), scratch);
	}

	template<typename ProblemT, typename SpaceT>
	[[nodiscard]] inline ErasedRhsPde<ProblemT::dimensions> MakeErasedPde(const ProblemT& prob)
	{
		constexpr std::size_t dim = ProblemT::dimensions;
		return ErasedRhsPde<dim> {
			.grid = prob.grid,
			.evalRhs = [prob](double* const rhsPtr, const double* const uPtr, pde::SpatialScratch<dim, double, hostProvider>& scratch) noexcept
			{
				if constexpr (dim == 1)
				{
					const std::size_t n = prob.grid.Count(0);
					la::VectorView<double, hostProvider> rhsView(rhsPtr, n);
					const la::VectorView<const double, hostProvider> uView(uPtr, n);
					pde::EvaluateRhs<SpaceT>(rhsView, uView, prob, scratch);
				}
				else
				{
					const std::size_t nx = prob.grid.Count(0);
					const std::size_t ny = prob.grid.Count(1);
					la::DenseMatrixView<double, hostProvider, la::MatrixLayout::ColumnMajor> rhsView(rhsPtr, nx, ny);
					const la::DenseMatrixView<const double, hostProvider, la::MatrixLayout::ColumnMajor> uView(uPtr, nx, ny);
					pde::EvaluateRhs<SpaceT>(rhsView, uView, prob, scratch);
				}
			}
		};
	}

	template<std::size_t DimT, typename FieldU, typename FieldV>
	[[nodiscard]] inline std::function<void(double)> DispatchErasedExplicitTime(const TimeKind timeKind, const ErasedRhsPde<DimT>& erased, FieldU& u, FieldV& v)
	{
		switch (timeKind)
		{
			case TimeKind::ExplicitEuler: return MakeStepper<ErasedRhsPde<DimT>, ErasedSpaceTag, pde::ExplicitEuler>(erased, u, v);
			case TimeKind::Rk2: return MakeStepper<ErasedRhsPde<DimT>, ErasedSpaceTag, pde::Rk2>(erased, u, v);
			case TimeKind::RungeKuttaRalston: return MakeStepper<ErasedRhsPde<DimT>, ErasedSpaceTag, pde::RungeKuttaRalston>(erased, u, v);
			case TimeKind::Rk3: return MakeStepper<ErasedRhsPde<DimT>, ErasedSpaceTag, pde::Rk3>(erased, u, v);
			case TimeKind::Rk4: return MakeStepper<ErasedRhsPde<DimT>, ErasedSpaceTag, pde::Rk4>(erased, u, v);
			case TimeKind::RungeKuttaThreeEight: return MakeStepper<ErasedRhsPde<DimT>, ErasedSpaceTag, pde::RungeKuttaThreeEight>(erased, u, v);
			case TimeKind::SspRk2: return MakeStepper<ErasedRhsPde<DimT>, ErasedSpaceTag, pde::SspRk2>(erased, u, v);
			case TimeKind::Rkf45: return MakeStepper<ErasedRhsPde<DimT>, ErasedSpaceTag, pde::Rkf45>(erased, u, v);
			case TimeKind::AdamsBashforth2: return MakeStepper<ErasedRhsPde<DimT>, ErasedSpaceTag, pde::AdamsBashforth2>(erased, u, v);
			case TimeKind::AdamsBashforth3: return MakeStepper<ErasedRhsPde<DimT>, ErasedSpaceTag, pde::AdamsBashforth3>(erased, u, v);
			case TimeKind::AdamsBashforth4: return MakeStepper<ErasedRhsPde<DimT>, ErasedSpaceTag, pde::AdamsBashforth4>(erased, u, v);
			case TimeKind::Leapfrog: return MakeStepper<ErasedRhsPde<DimT>, ErasedSpaceTag, pde::Leapfrog>(erased, u, v);
			case TimeKind::SspRk3:
			default: return MakeStepper<ErasedRhsPde<DimT>, ErasedSpaceTag, pde::SspRk3>(erased, u, v);
		}
	}

	template<typename ProblemT, typename SpaceT, typename FieldU, typename FieldV>
	[[nodiscard]] inline std::function<void(double)> DispatchExplicitTime(const TimeKind timeKind, const ProblemT& prob, FieldU& u, FieldV& v)
	{
		return DispatchErasedExplicitTime<ProblemT::dimensions>(timeKind, MakeErasedPde<ProblemT, SpaceT>(prob), u, v);
	}

	template<typename ProblemT, typename SpaceT, typename FieldU, typename FieldV>
	[[nodiscard]] inline std::function<void(double)> DispatchImplicitOrAdiTime(const TimeKind timeKind, const ProblemT& prob, FieldU& u, FieldV& v)
	{
		switch (timeKind)
		{
			case TimeKind::ImplicitEuler: return MakeStepper<ProblemT, SpaceT, pde::ImplicitEuler>(prob, u, v);
			case TimeKind::CrankNicolson: return MakeStepper<ProblemT, SpaceT, pde::TrapezoidalRule>(prob, u, v);
			case TimeKind::ImplicitMidpoint: return MakeStepper<ProblemT, SpaceT, pde::ImplicitMidpoint>(prob, u, v);
			case TimeKind::Bdf2: return MakeStepper<ProblemT, SpaceT, pde::Bdf2>(prob, u, v);
			case TimeKind::TrBdf2: return MakeStepper<ProblemT, SpaceT, pde::TrBdf2>(prob, u, v);
			case TimeKind::ImBdf2: return MakeStepper<ProblemT, SpaceT, pde::ImBdf2>(prob, u, v);
			case TimeKind::TrTrBdf3: return MakeStepper<ProblemT, SpaceT, pde::TrTrBdf3>(prob, u, v);
			case TimeKind::ImImBdf3: return MakeStepper<ProblemT, SpaceT, pde::ImImBdf3>(prob, u, v);
			case TimeKind::Sdirk32Adaptive: return MakeStepper<ProblemT, SpaceT, pde::Sdirk32Adaptive>(prob, u, v);
			case TimeKind::RungeKuttaGaussLegendre4: return MakeStepper<ProblemT, SpaceT, pde::RungeKuttaGaussLegendre4>(prob, u, v);
			case TimeKind::AdamsMoulton2: return MakeStepper<ProblemT, SpaceT, pde::AdamsMoulton2>(prob, u, v);
			case TimeKind::AdamsMoulton3: return MakeStepper<ProblemT, SpaceT, pde::AdamsMoulton3>(prob, u, v);
			case TimeKind::AdamsMoulton4: return MakeStepper<ProblemT, SpaceT, pde::AdamsMoulton4>(prob, u, v);
			case TimeKind::RichardsonExtrapolation2: return MakeStepper<ProblemT, SpaceT, pde::RichardsonExtrapolation2>(prob, u, v);
			case TimeKind::RichardsonExtrapolation3: return MakeStepper<ProblemT, SpaceT, pde::RichardsonExtrapolation3>(prob, u, v);
			case TimeKind::PeacemanRachfordAdi:
				if constexpr (ProblemT::dimensions == 2)
					return MakeStepper<ProblemT, SpaceT, pde::PeacemanRachfordAdi>(prob, u, v);
				else
					return MakeStepper<ProblemT, SpaceT, pde::TrBdf2>(prob, u, v);
			case TimeKind::DouglasRachfordAdi:
				if constexpr (ProblemT::dimensions >= 2)
					return MakeStepper<ProblemT, SpaceT, pde::DouglasRachfordAdi>(prob, u, v);
				else
					return MakeStepper<ProblemT, SpaceT, pde::TrBdf2>(prob, u, v);
			case TimeKind::HundsdorferVerwerAdi:
				if constexpr (ProblemT::dimensions >= 2)
					return MakeStepper<ProblemT, SpaceT, pde::HundsdorferVerwerAdi>(prob, u, v);
				else
					return MakeStepper<ProblemT, SpaceT, pde::TrBdf2>(prob, u, v);
			default: return DispatchExplicitTime<ProblemT, SpaceT>(timeKind, prob, u, v);
		}
	}

	template<typename ProblemT, typename FieldU, typename FieldV>
	[[nodiscard]] inline std::function<void(double)> DispatchAdvectionSpace(const SpaceKind spaceKind, const TimeKind timeKind, const ProblemT& prob, FieldU& u,
																			FieldV& v)
	{
		if (timeKind == TimeKind::LaxFriedrichs)
			return MakeStepper<ProblemT, pde::Central2, pde::LaxFriedrichs>(prob, u, v);
		if (timeKind == TimeKind::LaxWendroff)
			return MakeStepper<ProblemT, pde::Central2, pde::LaxWendroff>(prob, u, v);
		if (timeKind == TimeKind::MacCormack)
			return MakeStepper<ProblemT, pde::Central2, pde::MacCormack>(prob, u, v);

		constexpr std::size_t dim = ProblemT::dimensions;
		ErasedRhsPde<dim> erased {};
		switch (spaceKind)
		{
			case SpaceKind::Upwind1: erased = MakeErasedPde<ProblemT, pde::Upwind1>(prob); break;
			case SpaceKind::Central2: erased = MakeErasedPde<ProblemT, pde::Central2>(prob); break;
			case SpaceKind::MusclMinmod: erased = MakeErasedPde<ProblemT, pde::MusclMinmod>(prob); break;
			case SpaceKind::MusclVanLeer: erased = MakeErasedPde<ProblemT, pde::MusclVanLeer>(prob); break;
			case SpaceKind::MusclSuperbee: erased = MakeErasedPde<ProblemT, pde::MusclSuperbee>(prob); break;
			case SpaceKind::MusclMc: erased = MakeErasedPde<ProblemT, pde::MusclMc>(prob); break;
			case SpaceKind::Weno3Js: erased = MakeErasedPde<ProblemT, pde::Weno3Js>(prob); break;
			case SpaceKind::Weno3Z: erased = MakeErasedPde<ProblemT, pde::Weno3Z>(prob); break;
			case SpaceKind::Weno5Js: erased = MakeErasedPde<ProblemT, pde::Weno5Js>(prob); break;
			case SpaceKind::Weno9Js: erased = MakeErasedPde<ProblemT, pde::Weno9Js>(prob); break;
			case SpaceKind::Weno9Z: erased = MakeErasedPde<ProblemT, pde::Weno9Z>(prob); break;
			case SpaceKind::Eno2: erased = MakeErasedPde<ProblemT, pde::Eno2>(prob); break;
			case SpaceKind::Eno3: erased = MakeErasedPde<ProblemT, pde::Eno3>(prob); break;
			case SpaceKind::Eno5: erased = MakeErasedPde<ProblemT, pde::Eno5>(prob); break;
			case SpaceKind::Weno5Z:
			default: erased = MakeErasedPde<ProblemT, pde::Weno5Z>(prob); break;
		}
		return DispatchErasedExplicitTime<dim>(timeKind, erased, u, v);
	}

	template<typename ProblemT, typename FieldU, typename FieldV>
	[[nodiscard]] inline std::function<void(double)> DispatchWave(const SpaceKind spaceKind, const TimeKind timeKind, const ProblemT& prob, FieldU& u, FieldV& v)
	{
		if (spaceKind == SpaceKind::Central4)
		{
			if (timeKind == TimeKind::ExplicitEulerWave)
				return MakeStepper<ProblemT, pde::Central4, pde::ExplicitEulerWave>(prob, u, v);
			return MakeStepper<ProblemT, pde::Central4, pde::VelocityVerlet>(prob, u, v);
		}
		if (timeKind == TimeKind::ExplicitEulerWave)
			return MakeStepper<ProblemT, pde::Central2, pde::ExplicitEulerWave>(prob, u, v);
		if (timeKind == TimeKind::NewmarkBeta)
			return MakeStepper<ProblemT, pde::Central2, pde::NewmarkBeta>(prob, u, v);
		return MakeStepper<ProblemT, pde::Central2, pde::VelocityVerlet>(prob, u, v);
	}

	template<typename ProblemT, typename FieldU, typename FieldV>
	[[nodiscard]] inline std::function<void(double)> DispatchAdvDiff(const SpaceKind spaceKind, const TimeKind timeKind, const ProblemT& prob, FieldU& u, FieldV& v)
	{
		if (spaceKind == SpaceKind::SplitWeno5Central2)
		{
			using Space = pde::SplitSpaceScheme<pde::Weno5Z, pde::Central2>;
			if (timeKind == TimeKind::ImexArk2)
				return MakeStepper<ProblemT, Space, pde::ImexArk2>(prob, u, v);
			if (timeKind == TimeKind::ImexSbdf2)
				return MakeStepper<ProblemT, Space, pde::ImexSbdf2>(prob, u, v);
			return DispatchExplicitTime<ProblemT, Space>(timeKind, prob, u, v);
		}
		if (spaceKind == SpaceKind::SplitMusclCentral2)
		{
			using Space = pde::SplitSpaceScheme<pde::MusclVanLeer, pde::Central2>;
			if (timeKind == TimeKind::ImexArk2)
				return MakeStepper<ProblemT, Space, pde::ImexArk2>(prob, u, v);
			if (timeKind == TimeKind::ImexSbdf2)
				return MakeStepper<ProblemT, Space, pde::ImexSbdf2>(prob, u, v);
			return DispatchExplicitTime<ProblemT, Space>(timeKind, prob, u, v);
		}
		if (spaceKind == SpaceKind::Upwind1)
		{
			if (timeKind == TimeKind::ImexArk2)
				return MakeStepper<ProblemT, pde::SplitSpaceScheme<pde::Upwind1, pde::Central2>, pde::ImexArk2>(prob, u, v);
			if (timeKind == TimeKind::ImexSbdf2)
				return MakeStepper<ProblemT, pde::SplitSpaceScheme<pde::Upwind1, pde::Central2>, pde::ImexSbdf2>(prob, u, v);
			return DispatchImplicitOrAdiTime<ProblemT, pde::SplitSpaceScheme<pde::Upwind1, pde::Central2>>(timeKind, prob, u, v);
		}
		if (timeKind == TimeKind::ImexArk2)
			return MakeStepper<ProblemT, pde::Central2, pde::ImexArk2>(prob, u, v);
		if (timeKind == TimeKind::ImexSbdf2)
			return MakeStepper<ProblemT, pde::Central2, pde::ImexSbdf2>(prob, u, v);
		return DispatchImplicitOrAdiTime<ProblemT, pde::Central2>(timeKind, prob, u, v);
	}
}	 // namespace viewer

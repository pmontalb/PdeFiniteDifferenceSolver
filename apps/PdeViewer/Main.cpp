#include <ImVis/ImVis.h>
#include <PdeSolver/PdeSolver.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <format>
#include <functional>
#include <memory>
#include <numbers>
#include <string>
#include <string_view>
#include <vector>

namespace
{
	constexpr double twoPi = 2.0 * std::numbers::pi_v<double>;
	constexpr auto hostProvider = la::host::defaultHostProvider;

	enum class PdeKind : std::size_t
	{
		Heat = 0,
		LinearAdvection = 1,
		Burgers = 2,
		Wave = 3,
		AdvectionDiffusion = 4
	};

	enum class InitKind : std::size_t
	{
		Gaussian = 0,
		Sine = 1,
		Step = 2,
		DoublePeak = 3
	};

	enum class SpaceKind : std::size_t
	{
		Central2 = 0,
		Central4 = 1,
		Upwind1 = 2,
		MusclMinmod = 3,
		MusclVanLeer = 4,
		MusclSuperbee = 5,
		MusclMc = 6,
		Weno3Js = 7,
		Weno3Z = 8,
		Weno5Js = 9,
		Weno5Z = 10,
		Weno9Js = 11,
		Weno9Z = 12,
		SplitWeno5Central2 = 13,
		SplitMusclCentral2 = 14
	};

	enum class TimeKind : std::size_t
	{
		ExplicitEuler = 0,
		Rk2 = 1,
		Rk3 = 2,
		Rk4 = 3,
		SspRk2 = 4,
		SspRk3 = 5,
		LaxFriedrichs = 6,
		LaxWendroff = 7,
		MacCormack = 8,
		ImplicitEuler = 9,
		CrankNicolson = 10,
		ImplicitMidpoint = 11,
		Bdf2 = 12,
		TrBdf2 = 13,
		ImBdf2 = 14,
		TrTrBdf3 = 15,
		ImImBdf3 = 16,
		PeacemanRachfordAdi = 17,
		DouglasRachfordAdi = 18,
		HundsdorferVerwerAdi = 19,
		ImexArk2 = 20,
		ImexSbdf2 = 21,
		ExplicitEulerWave = 22,
		VelocityVerlet = 23,
		NewmarkBeta = 24,
		AdamsBashforth2 = 25,
		AdamsBashforth3 = 26,
		AdamsBashforth4 = 27,
		Leapfrog = 28,
		RungeKuttaRalston = 29,
		RungeKuttaThreeEight = 30,
		RungeKuttaGaussLegendre4 = 31,
		AdamsMoulton2 = 32,
		AdamsMoulton3 = 33,
		AdamsMoulton4 = 34,
		RichardsonExtrapolation2 = 35,
		RichardsonExtrapolation3 = 36,
		Rkf45 = 37,
		Sdirk32Adaptive = 38
	};

	constexpr std::array<std::string_view, 2> fluxNames { "Linear Advection", "Inviscid Burgers" };
	constexpr std::array<std::string_view, 4> initNames { "Gaussian Pulse", "Sine Wave", "Step / Top-Hat", "Double Peak" };
	constexpr std::array<std::string_view, 5> bcNames { "Periodic", "Dirichlet", "Neumann", "Outflow", "Robin" };

	struct BcSpec
	{
		std::size_t typeIdx = 0; // 0:Periodic, 1:Dirichlet, 2:Neumann, 3:Outflow, 4:Robin
		double value = 0.0;
		double robinAlpha = 1.0;
		double robinBeta = 1.0;

		[[nodiscard]] pde::BoundaryCondition<double> ToBc() const noexcept
		{
			switch (typeIdx)
			{
				case 0: return pde::BoundaryCondition<double>::Periodic();
				case 1: return pde::BoundaryCondition<double>::Dirichlet(value);
				case 2: return pde::BoundaryCondition<double>::Neumann(value);
				case 3: return pde::BoundaryCondition<double>::Outflow();
				default: return pde::BoundaryCondition<double>::Robin(robinAlpha, robinBeta, value);
			}
		}
	};

	struct Config1D
	{
		PdeKind pdeKind = PdeKind::Burgers;
		std::size_t initIdx = static_cast<std::size_t>(InitKind::Sine);
		std::size_t spaceChoice = 0;
		std::size_t timeChoice = 0;
		BcSpec bcLow {};
		BcSpec bcHigh {};
		double dt = 0.0025;
		double diffusion = 0.01;
		double velocity = 1.0;
		double waveSpeed = 1.0;
	};

	struct Config2D
	{
		PdeKind pdeKind = PdeKind::Wave;
		std::size_t initIdx = static_cast<std::size_t>(InitKind::DoublePeak);
		std::size_t spaceChoice = 0;
		std::size_t timeChoice = 0;
		BcSpec bcLowX {};
		BcSpec bcHighX {};
		BcSpec bcLowY {};
		BcSpec bcHighY {};
		double dt = 0.004;
		double diffusion = 0.008;
		double velX = 0.8;
		double velY = 0.5;
		double waveSpeed = 1.0;
	};

	struct OptionItem
	{
		std::string_view label;
		std::size_t kind;
	};

	[[nodiscard]] std::vector<OptionItem> ValidSpaceOptions(const PdeKind pdeKind)
	{
		switch (pdeKind)
		{
			case PdeKind::Heat:
			case PdeKind::Wave:
				return {
					{ "Central2", static_cast<std::size_t>(SpaceKind::Central2) },
					{ "Central4", static_cast<std::size_t>(SpaceKind::Central4) }
				};
			case PdeKind::LinearAdvection:
				return {
					{ "WENO5-Z", static_cast<std::size_t>(SpaceKind::Weno5Z) },
					{ "WENO5-JS", static_cast<std::size_t>(SpaceKind::Weno5Js) },
					{ "WENO3-Z", static_cast<std::size_t>(SpaceKind::Weno3Z) },
					{ "WENO9-Z", static_cast<std::size_t>(SpaceKind::Weno9Z) },
					{ "MUSCL VanLeer", static_cast<std::size_t>(SpaceKind::MusclVanLeer) },
					{ "MUSCL Minmod", static_cast<std::size_t>(SpaceKind::MusclMinmod) },
					{ "MUSCL Superbee", static_cast<std::size_t>(SpaceKind::MusclSuperbee) },
					{ "MUSCL MC", static_cast<std::size_t>(SpaceKind::MusclMc) },
					{ "Upwind1", static_cast<std::size_t>(SpaceKind::Upwind1) },
					{ "Central2", static_cast<std::size_t>(SpaceKind::Central2) }
				};
			case PdeKind::Burgers:
				return {
					{ "WENO5-Z", static_cast<std::size_t>(SpaceKind::Weno5Z) },
					{ "WENO5-JS", static_cast<std::size_t>(SpaceKind::Weno5Js) },
					{ "WENO3-Z", static_cast<std::size_t>(SpaceKind::Weno3Z) },
					{ "WENO9-Z", static_cast<std::size_t>(SpaceKind::Weno9Z) },
					{ "MUSCL VanLeer", static_cast<std::size_t>(SpaceKind::MusclVanLeer) },
					{ "MUSCL Minmod", static_cast<std::size_t>(SpaceKind::MusclMinmod) },
					{ "MUSCL Superbee", static_cast<std::size_t>(SpaceKind::MusclSuperbee) },
					{ "MUSCL MC", static_cast<std::size_t>(SpaceKind::MusclMc) }
				};
			case PdeKind::AdvectionDiffusion:
				return {
					{ "Split(WENO5-Z, Central2)", static_cast<std::size_t>(SpaceKind::SplitWeno5Central2) },
					{ "Split(MUSCL-VL, Central2)", static_cast<std::size_t>(SpaceKind::SplitMusclCentral2) },
					{ "Central2", static_cast<std::size_t>(SpaceKind::Central2) },
					{ "Upwind1", static_cast<std::size_t>(SpaceKind::Upwind1) }
				};
			default: return {};
		}
	}

	[[nodiscard]] std::vector<OptionItem> ValidTimeOptions(const PdeKind pdeKind, const SpaceKind spaceKind, const std::size_t dim)
	{
		if (pdeKind == PdeKind::Wave)
		{
			std::vector<OptionItem> opts {
				{ "Velocity-Verlet (Symplectic)", static_cast<std::size_t>(TimeKind::VelocityVerlet) },
				{ "Explicit Euler Wave", static_cast<std::size_t>(TimeKind::ExplicitEulerWave) }
			};
			if (spaceKind == SpaceKind::Central2)
				opts.push_back({ "Newmark-Beta (Implicit)", static_cast<std::size_t>(TimeKind::NewmarkBeta) });
			return opts;
		}

		if (pdeKind == PdeKind::LinearAdvection || pdeKind == PdeKind::Burgers)
		{
			return {
				{ "SSP-RK3 (Shu-Osher)", static_cast<std::size_t>(TimeKind::SspRk3) },
				{ "RKF45 (Adaptive 4/5)", static_cast<std::size_t>(TimeKind::Rkf45) },
				{ "RK4", static_cast<std::size_t>(TimeKind::Rk4) },
				{ "RK4 (3/8 Rule)", static_cast<std::size_t>(TimeKind::RungeKuttaThreeEight) },
				{ "RK3", static_cast<std::size_t>(TimeKind::Rk3) },
				{ "RK2 (Ralston)", static_cast<std::size_t>(TimeKind::RungeKuttaRalston) },
				{ "SSP-RK2", static_cast<std::size_t>(TimeKind::SspRk2) },
				{ "Adams-Bashforth 2", static_cast<std::size_t>(TimeKind::AdamsBashforth2) },
				{ "Adams-Bashforth 3", static_cast<std::size_t>(TimeKind::AdamsBashforth3) },
				{ "Adams-Bashforth 4", static_cast<std::size_t>(TimeKind::AdamsBashforth4) },
				{ "Leapfrog", static_cast<std::size_t>(TimeKind::Leapfrog) },
				{ "Explicit Euler", static_cast<std::size_t>(TimeKind::ExplicitEuler) },
				{ "Lax-Wendroff (Space-Time)", static_cast<std::size_t>(TimeKind::LaxWendroff) },
				{ "MacCormack (Space-Time)", static_cast<std::size_t>(TimeKind::MacCormack) },
				{ "Lax-Friedrichs (Space-Time)", static_cast<std::size_t>(TimeKind::LaxFriedrichs) }
			};
		}

		if (pdeKind == PdeKind::AdvectionDiffusion && (spaceKind == SpaceKind::SplitWeno5Central2 || spaceKind == SpaceKind::SplitMusclCentral2))
		{
			return {
				{ "IMEX-ARK2 (ARS 2,2,2)", static_cast<std::size_t>(TimeKind::ImexArk2) },
				{ "IMEX-SBDF2", static_cast<std::size_t>(TimeKind::ImexSbdf2) },
				{ "SSP-RK3 (Explicit)", static_cast<std::size_t>(TimeKind::SspRk3) },
				{ "RK4 (Explicit)", static_cast<std::size_t>(TimeKind::Rk4) },
				{ "Adams-Bashforth 3", static_cast<std::size_t>(TimeKind::AdamsBashforth3) }
			};
		}

		std::vector<OptionItem> opts {};
		if (spaceKind == SpaceKind::Central2 || spaceKind == SpaceKind::Upwind1)
		{
			if (dim == 2)
			{
				opts.push_back({ "Peaceman-Rachford ADI", static_cast<std::size_t>(TimeKind::PeacemanRachfordAdi) });
				opts.push_back({ "Douglas-Rachford ADI", static_cast<std::size_t>(TimeKind::DouglasRachfordAdi) });
				opts.push_back({ "Hundsdorfer-Verwer ADI", static_cast<std::size_t>(TimeKind::HundsdorferVerwerAdi) });
			}
			opts.push_back({ "TR-BDF2", static_cast<std::size_t>(TimeKind::TrBdf2) });
			opts.push_back({ "IM-BDF2", static_cast<std::size_t>(TimeKind::ImBdf2) });
			opts.push_back({ "TR-TR-BDF3 (3rd order)", static_cast<std::size_t>(TimeKind::TrTrBdf3) });
			opts.push_back({ "IM-IM-BDF3 (3rd order)", static_cast<std::size_t>(TimeKind::ImImBdf3) });
			opts.push_back({ "SDIRK3(2) (Stiff Adaptive)", static_cast<std::size_t>(TimeKind::Sdirk32Adaptive) });
			opts.push_back({ "Gauss-Legendre 4 (Implicit)", static_cast<std::size_t>(TimeKind::RungeKuttaGaussLegendre4) });
			opts.push_back({ "Adams-Moulton 2 (CN)", static_cast<std::size_t>(TimeKind::AdamsMoulton2) });
			opts.push_back({ "Adams-Moulton 3", static_cast<std::size_t>(TimeKind::AdamsMoulton3) });
			opts.push_back({ "Adams-Moulton 4", static_cast<std::size_t>(TimeKind::AdamsMoulton4) });
			opts.push_back({ "Richardson Extrap. 2", static_cast<std::size_t>(TimeKind::RichardsonExtrapolation2) });
			opts.push_back({ "Richardson Extrap. 3", static_cast<std::size_t>(TimeKind::RichardsonExtrapolation3) });
			opts.push_back({ "Crank-Nicolson (TR)", static_cast<std::size_t>(TimeKind::CrankNicolson) });
			opts.push_back({ "Implicit Midpoint", static_cast<std::size_t>(TimeKind::ImplicitMidpoint) });
			opts.push_back({ "BDF2", static_cast<std::size_t>(TimeKind::Bdf2) });
			opts.push_back({ "Implicit Euler", static_cast<std::size_t>(TimeKind::ImplicitEuler) });
			if (pdeKind == PdeKind::AdvectionDiffusion)
			{
				opts.push_back({ "IMEX-ARK2", static_cast<std::size_t>(TimeKind::ImexArk2) });
				opts.push_back({ "IMEX-SBDF2", static_cast<std::size_t>(TimeKind::ImexSbdf2) });
			}
		}
		opts.push_back({ "RKF45 (Adaptive 4/5)", static_cast<std::size_t>(TimeKind::Rkf45) });
		opts.push_back({ "RK4 (Explicit)", static_cast<std::size_t>(TimeKind::Rk4) });
		opts.push_back({ "RK4 (3/8 Rule)", static_cast<std::size_t>(TimeKind::RungeKuttaThreeEight) });
		opts.push_back({ "SSP-RK3 (Explicit)", static_cast<std::size_t>(TimeKind::SspRk3) });
		opts.push_back({ "RK2 (Explicit)", static_cast<std::size_t>(TimeKind::Rk2) });
		opts.push_back({ "RK2 (Ralston)", static_cast<std::size_t>(TimeKind::RungeKuttaRalston) });
		opts.push_back({ "Adams-Bashforth 2", static_cast<std::size_t>(TimeKind::AdamsBashforth2) });
		opts.push_back({ "Adams-Bashforth 3", static_cast<std::size_t>(TimeKind::AdamsBashforth3) });
		opts.push_back({ "Adams-Bashforth 4", static_cast<std::size_t>(TimeKind::AdamsBashforth4) });
		opts.push_back({ "Explicit Euler", static_cast<std::size_t>(TimeKind::ExplicitEuler) });
		return opts;
	}

	template<typename ProblemT, typename SpaceT, typename TimeT, typename FieldU, typename FieldV>
		requires (std::remove_cvref_t<ProblemT>::timeOrder == 1)
	[[nodiscard]] std::function<void(double)> MakeStepper(const ProblemT& prob, FieldU& u, FieldV&)
	{
		auto solver = std::make_shared<pde::Solver<ProblemT, SpaceT, TimeT>>(prob);
		return [solver, &u](const double dt) { solver->Step(u, dt); };
	}

	template<typename ProblemT, typename SpaceT, typename TimeT, typename FieldU, typename FieldV>
		requires (std::remove_cvref_t<ProblemT>::timeOrder == 2)
	[[nodiscard]] std::function<void(double)> MakeStepper(const ProblemT& prob, FieldU& u, FieldV& v)
	{
		auto solver = std::make_shared<pde::Solver<ProblemT, SpaceT, TimeT>>(prob);
		return [solver, &u, &v](const double dt) { solver->Step(u, v, dt); };
	}

	// Type-erased spatial RHS adapter used ONLY by PdeViewer's runtime dropdown dispatch
	// so explicit time integrators instantiate O(Space + Time) instead of O(Space * Time).
	struct ErasedSpaceTag
	{
	};

	template<std::size_t DimT>
	struct ErasedRhsPde
	{
		using RealType = double;
		static constexpr std::size_t dimensions = DimT;
		static constexpr la::Provider provider = hostProvider;
		static constexpr std::size_t timeOrder = 1;

		pde::Grid<DimT, double> grid {};
		std::function<void(double*, const double*, std::vector<double>&)> evalRhs {};
	};

	template<typename SpaceSchemeT, std::size_t DimT>
	inline void EvaluateRhs(auto&& rhs, const auto& u, const ErasedRhsPde<DimT>& problem, pde::SpatialScratch<DimT, double, hostProvider>& scratch) noexcept
	{
		problem.evalRhs(rhs.Data(), u.Data(), scratch.lineBuf);
	}

	template<typename ProblemT, typename SpaceT>
	[[nodiscard]] ErasedRhsPde<ProblemT::dimensions> MakeErasedAdvectionPde(const ProblemT& prob)
	{
		constexpr std::size_t dim = ProblemT::dimensions;
		constexpr pde::AdvectionFluxType flux = ProblemT::fluxType;
		return ErasedRhsPde<dim> {
			.grid = prob.grid,
			.evalRhs = [prob](double* const rhs, const double* const u, std::vector<double>& lineBuf)
			{
				if constexpr (dim == 1)
					pde::host::kernel::ApplyAdvection1D<double, SpaceT, flux, false>(rhs, u, prob.grid, prob.velocity[0], prob.bc, lineBuf);
				else
					pde::host::kernel::ApplyAdvection2D<double, SpaceT, flux, false>(rhs, prob.grid.Count(0), u, prob.grid.Count(0), prob.grid, prob.velocity, prob.bc, lineBuf);
			}
		};
	}

	template<typename ProblemT, typename SpaceT, typename FieldU, typename FieldV>
	[[nodiscard]] std::function<void(double)> DispatchExplicitTime(const TimeKind timeKind, const ProblemT& prob, FieldU& u, FieldV& v)
	{
		switch (timeKind)
		{
			case TimeKind::ExplicitEuler: return MakeStepper<ProblemT, SpaceT, pde::ExplicitEuler>(prob, u, v);
			case TimeKind::Rk2: return MakeStepper<ProblemT, SpaceT, pde::Rk2>(prob, u, v);
			case TimeKind::RungeKuttaRalston: return MakeStepper<ProblemT, SpaceT, pde::RungeKuttaRalston>(prob, u, v);
			case TimeKind::Rk3: return MakeStepper<ProblemT, SpaceT, pde::Rk3>(prob, u, v);
			case TimeKind::Rk4: return MakeStepper<ProblemT, SpaceT, pde::Rk4>(prob, u, v);
			case TimeKind::RungeKuttaThreeEight: return MakeStepper<ProblemT, SpaceT, pde::RungeKuttaThreeEight>(prob, u, v);
			case TimeKind::SspRk2: return MakeStepper<ProblemT, SpaceT, pde::SspRk2>(prob, u, v);
			case TimeKind::Rkf45: return MakeStepper<ProblemT, SpaceT, pde::Rkf45>(prob, u, v);
			case TimeKind::AdamsBashforth2: return MakeStepper<ProblemT, SpaceT, pde::AdamsBashforth2>(prob, u, v);
			case TimeKind::AdamsBashforth3: return MakeStepper<ProblemT, SpaceT, pde::AdamsBashforth3>(prob, u, v);
			case TimeKind::AdamsBashforth4: return MakeStepper<ProblemT, SpaceT, pde::AdamsBashforth4>(prob, u, v);
			case TimeKind::Leapfrog: return MakeStepper<ProblemT, SpaceT, pde::Leapfrog>(prob, u, v);
			case TimeKind::SspRk3:
			default: return MakeStepper<ProblemT, SpaceT, pde::SspRk3>(prob, u, v);
		}
	}

	template<typename ProblemT, typename SpaceT, typename FieldU, typename FieldV>
	[[nodiscard]] std::function<void(double)> DispatchImplicitOrAdiTime(const TimeKind timeKind, const ProblemT& prob, FieldU& u, FieldV& v)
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
	[[nodiscard]] std::function<void(double)> DispatchAdvectionSpace(const SpaceKind spaceKind, const TimeKind timeKind, const ProblemT& prob, FieldU& u, FieldV& v)
	{
		// Space-time schemes are independent of SpaceKind; dispatch once without multiplying by 12 space types
		if (timeKind == TimeKind::LaxFriedrichs)
			return MakeStepper<ProblemT, pde::Central2, pde::LaxFriedrichs>(prob, u, v);
		if (timeKind == TimeKind::LaxWendroff)
			return MakeStepper<ProblemT, pde::Central2, pde::LaxWendroff>(prob, u, v);
		if (timeKind == TimeKind::MacCormack)
			return MakeStepper<ProblemT, pde::Central2, pde::MacCormack>(prob, u, v);

		// Build a single type-erased RHS problem for O(Space + Time) template instantiations
		constexpr std::size_t dim = ProblemT::dimensions;
		ErasedRhsPde<dim> erased {};
		switch (spaceKind)
		{
			case SpaceKind::Upwind1:
				if constexpr (ProblemT::fluxType == pde::AdvectionFluxType::Linear)
					erased = MakeErasedAdvectionPde<ProblemT, pde::Upwind1>(prob);
				else
					erased = MakeErasedAdvectionPde<ProblemT, pde::Weno5Z>(prob);
				break;
			case SpaceKind::Central2:
				if constexpr (ProblemT::fluxType == pde::AdvectionFluxType::Linear)
					erased = MakeErasedAdvectionPde<ProblemT, pde::Central2>(prob);
				else
					erased = MakeErasedAdvectionPde<ProblemT, pde::Weno5Z>(prob);
				break;
			case SpaceKind::MusclMinmod: erased = MakeErasedAdvectionPde<ProblemT, pde::MusclMinmod>(prob); break;
			case SpaceKind::MusclVanLeer: erased = MakeErasedAdvectionPde<ProblemT, pde::MusclVanLeer>(prob); break;
			case SpaceKind::MusclSuperbee: erased = MakeErasedAdvectionPde<ProblemT, pde::MusclSuperbee>(prob); break;
			case SpaceKind::MusclMc: erased = MakeErasedAdvectionPde<ProblemT, pde::MusclMc>(prob); break;
			case SpaceKind::Weno3Js: erased = MakeErasedAdvectionPde<ProblemT, pde::Weno3Js>(prob); break;
			case SpaceKind::Weno3Z: erased = MakeErasedAdvectionPde<ProblemT, pde::Weno3Z>(prob); break;
			case SpaceKind::Weno5Js: erased = MakeErasedAdvectionPde<ProblemT, pde::Weno5Js>(prob); break;
			case SpaceKind::Weno9Js: erased = MakeErasedAdvectionPde<ProblemT, pde::Weno9Js>(prob); break;
			case SpaceKind::Weno9Z: erased = MakeErasedAdvectionPde<ProblemT, pde::Weno9Z>(prob); break;
			case SpaceKind::Weno5Z:
			default: erased = MakeErasedAdvectionPde<ProblemT, pde::Weno5Z>(prob); break;
		}
		return DispatchExplicitTime<ErasedRhsPde<dim>, ErasedSpaceTag>(timeKind, erased, u, v);
	}

	template<typename ProblemT, typename FieldU, typename FieldV>
	[[nodiscard]] std::function<void(double)> DispatchWave(const SpaceKind spaceKind, const TimeKind timeKind, const ProblemT& prob, FieldU& u, FieldV& v)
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
	[[nodiscard]] std::function<void(double)> DispatchAdvDiff(const SpaceKind spaceKind, const TimeKind timeKind, const ProblemT& prob, FieldU& u, FieldV& v)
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

	[[nodiscard]] double EvalInit1D(const InitKind kind, const double x) noexcept
	{
		switch (kind)
		{
			case InitKind::Gaussian: return std::exp(-80.0 * (x - 0.5) * (x - 0.5));
			case InitKind::Sine: return std::sin(twoPi * x);
			case InitKind::Step: return (x >= 0.25 && x <= 0.55) ? 1.0 : 0.0;
			case InitKind::DoublePeak:
			default: return std::exp(-120.0 * (x - 0.35) * (x - 0.35)) - 0.7 * std::exp(-120.0 * (x - 0.65) * (x - 0.65));
		}
	}

	[[nodiscard]] double EvalInit2D(const InitKind kind, const double x, const double y) noexcept
	{
		switch (kind)
		{
			case InitKind::Gaussian: return std::exp(-60.0 * ((x - 0.5) * (x - 0.5) + (y - 0.5) * (y - 0.5)));
			case InitKind::Sine: return std::sin(twoPi * x) * std::sin(twoPi * y);
			case InitKind::Step: return (x >= 0.3 && x <= 0.7 && y >= 0.3 && y <= 0.7) ? 1.0 : 0.0;
			case InitKind::DoublePeak:
			default:
				return std::exp(-90.0 * ((x - 0.35) * (x - 0.35) + (y - 0.5) * (y - 0.5)))
					 - 0.6 * std::exp(-90.0 * ((x - 0.65) * (x - 0.65) + (y - 0.5) * (y - 0.5)));
		}
	}

	bool RenderBcControls(std::string_view label, BcSpec& bc, BcSpec& pairedBc)
	{
		bool changed = false;
		if (ImVis::Combo(std::format("{} BC", label), bc.typeIdx, bcNames))
		{
			if (bc.typeIdx == 0)
				pairedBc.typeIdx = 0;
			else if (pairedBc.typeIdx == 0)
				pairedBc.typeIdx = bc.typeIdx;
			changed = true;
		}
		if (bc.typeIdx == 1 || bc.typeIdx == 2 || bc.typeIdx == 4)
		{
			if (ImVis::Slider(std::format("{} Value", label), bc.value, -2.0, 2.0))
				changed = true;
		}
		if (bc.typeIdx == 4)
		{
			if (ImVis::Slider(std::format("{} alpha", label), bc.robinAlpha, 0.0, 5.0))
				changed = true;
			if (ImVis::Slider(std::format("{} beta", label), bc.robinBeta, 0.1, 5.0))
				changed = true;
		}
		return changed;
	}

	bool RenderOptionCombo(std::string_view label, std::size_t& choiceIdx, const std::vector<OptionItem>& opts)
	{
		if (choiceIdx >= opts.size())
			choiceIdx = 0;
		std::vector<std::string_view> labels;
		labels.reserve(opts.size());
		for (const auto& o : opts)
			labels.push_back(o.label);
		return ImVis::Combo(label, choiceIdx, labels);
	}

	struct Runner1D
	{
		Config1D cfg {};
		std::size_t n = 128;
		double time = 0.0;
		std::size_t steps = 0;
		pde::Grid1D<double> grid {};
		la::Vector<double, hostProvider> u {};
		la::Vector<double, hostProvider> v {};
		la::Vector<double, hostProvider> u0 {};
		std::function<void(double)> stepFn {};

		void Reset()
		{
			time = 0.0;
			steps = 0;
			const bool isPer = (cfg.bcLow.typeIdx == 0 && cfg.bcHigh.typeIdx == 0);
			grid = isPer ? pde::Grid1D<double>::Periodic({ .min = 0.0, .max = 1.0, .count = n })
						 : pde::Grid1D<double>::Uniform({ .min = 0.0, .max = 1.0, .count = n });

			const auto initKind = static_cast<InitKind>(cfg.initIdx);
			u = pde::MakeField<hostProvider>(grid, [&](const double x) { return EvalInit1D(initKind, x); });
			v = pde::MakeZeroField<hostProvider>(grid);
			u0 = u;

			pde::BoundarySet1D<double> bc {};
			bc.SetLow(0, cfg.bcLow.ToBc());
			bc.SetHigh(0, cfg.bcHigh.ToBc());

			const auto spaceOpts = ValidSpaceOptions(cfg.pdeKind);
			if (cfg.spaceChoice >= spaceOpts.size())
				cfg.spaceChoice = 0;
			const auto spaceKind = static_cast<SpaceKind>(spaceOpts[cfg.spaceChoice].kind);

			const auto timeOpts = ValidTimeOptions(cfg.pdeKind, spaceKind, 1);
			if (cfg.timeChoice >= timeOpts.size())
				cfg.timeChoice = 0;
			const auto timeKind = static_cast<TimeKind>(timeOpts[cfg.timeChoice].kind);

			if (cfg.pdeKind == PdeKind::Heat)
			{
				const pde::ParabolicPde1D<double, hostProvider> prob { .grid = grid, .diffusion = cfg.diffusion, .bc = bc };
				if (spaceKind == SpaceKind::Central4)
					stepFn = DispatchExplicitTime<decltype(prob), pde::Central4>(timeKind, prob, u, v);
				else
					stepFn = DispatchImplicitOrAdiTime<decltype(prob), pde::Central2>(timeKind, prob, u, v);
			}
			else if (cfg.pdeKind == PdeKind::LinearAdvection)
			{
				const pde::AdvectionPde1D<double, hostProvider, pde::AdvectionFluxType::Linear> prob { .grid = grid, .velocity = { cfg.velocity }, .bc = bc };
				stepFn = DispatchAdvectionSpace(spaceKind, timeKind, prob, u, v);
			}
			else if (cfg.pdeKind == PdeKind::Burgers)
			{
				const pde::AdvectionPde1D<double, hostProvider, pde::AdvectionFluxType::Burgers> prob { .grid = grid, .velocity = { cfg.velocity }, .bc = bc };
				stepFn = DispatchAdvectionSpace(spaceKind, timeKind, prob, u, v);
			}
			else if (cfg.pdeKind == PdeKind::Wave)
			{
				const pde::WavePde1D<double, hostProvider> prob { .grid = grid, .waveSpeed = cfg.waveSpeed, .bc = bc };
				stepFn = DispatchWave(spaceKind, timeKind, prob, u, v);
			}
			else
			{
				const pde::AdvectionDiffusionPde1D<double, hostProvider> prob { .grid = grid, .velocity = { cfg.velocity }, .diffusion = cfg.diffusion, .bc = bc };
				stepFn = DispatchAdvDiff(spaceKind, timeKind, prob, u, v);
			}
		}

		void StepOnce()
		{
			if (stepFn)
			{
				stepFn(cfg.dt);
				time += cfg.dt;
				++steps;
			}
		}
	};

	struct Runner2D
	{
		Config2D cfg {};
		std::size_t n = 48;
		double time = 0.0;
		std::size_t steps = 0;
		pde::Grid2D<double> grid {};
		la::Matrix<double, hostProvider> u {};
		la::Matrix<double, hostProvider> v {};
		la::RowWiseMatrix<double, hostProvider> displayMat {};
		std::function<void(double)> stepFn {};

		void SyncDisplay() noexcept
		{
			if (displayMat.Rows() != n || displayMat.Cols() != n)
				displayMat = la::RowWiseMatrix<double, hostProvider>(n, n);
			for (std::size_t j = 0; j < n; ++j)
				for (std::size_t i = 0; i < n; ++i)
					displayMat(j, i) = u(i, j);
		}

		[[nodiscard]] pde::BoundarySet2D<double> BuildBc() const noexcept
		{
			pde::BoundarySet2D<double> bc {};
			bc.SetLow(0, cfg.bcLowX.ToBc());
			bc.SetHigh(0, cfg.bcHighX.ToBc());
			bc.SetLow(1, cfg.bcLowY.ToBc());
			bc.SetHigh(1, cfg.bcHighY.ToBc());
			return bc;
		}

		void Reset()
		{
			time = 0.0;
			steps = 0;
			const bool perX = (cfg.bcLowX.typeIdx == 0 && cfg.bcHighX.typeIdx == 0);
			const bool perY = (cfg.bcLowY.typeIdx == 0 && cfg.bcHighY.typeIdx == 0);
			grid = (perX && perY) ? pde::Grid2D<double>::Periodic({ .min = 0.0, .max = 1.0, .count = n }, { .min = 0.0, .max = 1.0, .count = n })
								  : pde::Grid2D<double>::Uniform({ .min = 0.0, .max = 1.0, .count = n }, { .min = 0.0, .max = 1.0, .count = n });

			const auto initKind = static_cast<InitKind>(cfg.initIdx);
			u = pde::MakeField<hostProvider>(grid, [&](const double x, const double y) { return EvalInit2D(initKind, x, y); });
			v = pde::MakeZeroField<hostProvider>(grid);
			SyncDisplay();

			const auto bc = BuildBc();
			const auto spaceOpts = ValidSpaceOptions(cfg.pdeKind);
			if (cfg.spaceChoice >= spaceOpts.size())
				cfg.spaceChoice = 0;
			const auto spaceKind = static_cast<SpaceKind>(spaceOpts[cfg.spaceChoice].kind);

			const auto timeOpts = ValidTimeOptions(cfg.pdeKind, spaceKind, 2);
			if (cfg.timeChoice >= timeOpts.size())
				cfg.timeChoice = 0;
			const auto timeKind = static_cast<TimeKind>(timeOpts[cfg.timeChoice].kind);

			if (cfg.pdeKind == PdeKind::Heat)
			{
				const pde::ParabolicPde2D<double, hostProvider> prob { .grid = grid, .diffusion = cfg.diffusion, .bc = bc };
				if (spaceKind == SpaceKind::Central4)
					stepFn = DispatchExplicitTime<decltype(prob), pde::Central4>(timeKind, prob, u, v);
				else
					stepFn = DispatchImplicitOrAdiTime<decltype(prob), pde::Central2>(timeKind, prob, u, v);
			}
			else if (cfg.pdeKind == PdeKind::LinearAdvection)
			{
				const pde::AdvectionPde2D<double, hostProvider, pde::AdvectionFluxType::Linear> prob { .grid = grid, .velocity = { cfg.velX, cfg.velY }, .bc = bc };
				stepFn = DispatchAdvectionSpace(spaceKind, timeKind, prob, u, v);
			}
			else if (cfg.pdeKind == PdeKind::Burgers)
			{
				const pde::AdvectionPde2D<double, hostProvider, pde::AdvectionFluxType::Burgers> prob { .grid = grid, .velocity = { cfg.velX, cfg.velY }, .bc = bc };
				stepFn = DispatchAdvectionSpace(spaceKind, timeKind, prob, u, v);
			}
			else if (cfg.pdeKind == PdeKind::Wave)
			{
				const pde::WavePde2D<double, hostProvider> prob { .grid = grid, .waveSpeed = cfg.waveSpeed, .bc = bc };
				stepFn = DispatchWave(spaceKind, timeKind, prob, u, v);
			}
			else
			{
				const pde::AdvectionDiffusionPde2D<double, hostProvider> prob { .grid = grid, .velocity = { cfg.velX, cfg.velY }, .diffusion = cfg.diffusion, .bc = bc };
				stepFn = DispatchAdvDiff(spaceKind, timeKind, prob, u, v);
			}
		}

		void StepOnce()
		{
			if (stepFn)
			{
				stepFn(cfg.dt);
				time += cfg.dt;
				++steps;
				SyncDisplay();
			}
		}
	};

	struct Runner3D
	{
		std::size_t n = 22;
		std::size_t timeIdx = 0; // 0: Douglas-Rachford ADI, 1: Hundsdorfer-Verwer ADI, 2: RK4
		std::size_t bcTypeIdx = 0; // 0: Periodic, 1: Dirichlet(0), 2: Neumann(0)
		double dt = 0.004;
		double diffusion = 0.02;
		double time = 0.0;
		std::size_t steps = 0;
		pde::Grid3D<double> grid {};
		la::Tensor<double, hostProvider, la::TensorLayout::RowColSlice> u {};
		la::Tensor<double, hostProvider, la::TensorLayout::RowColSlice> dummyV {};
		std::vector<double> volData {};
		std::function<void(double)> stepFn {};

		void SyncVolume() noexcept
		{
			volData.resize(n * n * n);
			for (std::size_t k = 0; k < n; ++k)
				for (std::size_t j = 0; j < n; ++j)
					for (std::size_t i = 0; i < n; ++i)
						volData[(k * n + j) * n + i] = u(i, j, k);
		}

		void Reset()
		{
			time = 0.0;
			steps = 0;
			grid = (bcTypeIdx == 0)
					 ? pde::Grid3D<double>::Periodic({ .min = 0.0, .max = 1.0, .count = n }, { .min = 0.0, .max = 1.0, .count = n },
													 { .min = 0.0, .max = 1.0, .count = n })
					 : pde::Grid3D<double>::Uniform({ .min = 0.0, .max = 1.0, .count = n }, { .min = 0.0, .max = 1.0, .count = n },
													{ .min = 0.0, .max = 1.0, .count = n });

			const auto bc = (bcTypeIdx == 0)
							  ? pde::BoundarySet3D<double>::Periodic()
							  : pde::BoundarySet3D<double>::All(bcTypeIdx == 1 ? pde::BoundaryCondition<double>::Dirichlet(0.0)
																			   : pde::BoundaryCondition<double>::Neumann(0.0));

			u = pde::MakeField<hostProvider>(grid, [](const double x, const double y, const double z)
			{
				const double r1 = (x - 0.35) * (x - 0.35) + (y - 0.5) * (y - 0.5) + (z - 0.5) * (z - 0.5);
				const double r2 = (x - 0.65) * (x - 0.65) + (y - 0.5) * (y - 0.5) + (z - 0.5) * (z - 0.5);
				return std::exp(-45.0 * r1) + 0.8 * std::exp(-45.0 * r2);
			});
			SyncVolume();

			const pde::ParabolicPde3D<double, hostProvider> prob { .grid = grid, .diffusion = diffusion, .bc = bc };
			if (timeIdx == 0)
				stepFn = MakeStepper<decltype(prob), pde::Central2, pde::DouglasRachfordAdi>(prob, u, dummyV);
			else if (timeIdx == 1)
				stepFn = MakeStepper<decltype(prob), pde::Central2, pde::HundsdorferVerwerAdi>(prob, u, dummyV);
			else
				stepFn = MakeStepper<decltype(prob), pde::Central2, pde::Rk4>(prob, u, dummyV);
		}

		void StepOnce()
		{
			if (stepFn)
			{
				stepFn(dt);
				time += dt;
				++steps;
				SyncVolume();
			}
		}
	};

	struct ConvergenceResult
	{
		std::vector<std::size_t> ns {};
		std::vector<double> log2H {};
		std::vector<double> log2Err {};
		std::vector<double> fitY {};
		double slope = 0.0;
		double r2 = 0.0;
		bool valid = false;
	};

	struct ConvergenceStudyState
	{
		std::size_t modeIdx = 0; // 0: Temporal (vs dt), 1: Spatial (vs h)
		std::size_t pdeIdx = 0;	 // 0: Heat 1D, 1: Linear Advection 1D, 2: Wave 1D, 3: Advection-Diffusion 1D
		std::size_t spaceChoiceA = 0;
		std::size_t timeChoiceA = 0;
		bool compare = false;
		std::size_t spaceChoiceB = 0;
		std::size_t timeChoiceB = 1;
		double tEnd = 0.25;
		double diffusion = 0.05;
		double velocity = 1.0;
		double waveSpeed = 1.0;

		ConvergenceResult resA {};
		ConvergenceResult resB {};
		bool dirty = true;

		[[nodiscard]] PdeKind ActivePdeKind() const noexcept
		{
			switch (pdeIdx)
			{
				case 0: return PdeKind::Heat;
				case 1: return PdeKind::LinearAdvection;
				case 2: return PdeKind::Wave;
				default: return PdeKind::AdvectionDiffusion;
			}
		}

		[[nodiscard]] ConvergenceResult RunSingle(const std::size_t spaceChoice, const std::size_t timeChoice) const
		{
			ConvergenceResult res {};
			const PdeKind pdeKind = ActivePdeKind();
			const auto spaceOpts = ValidSpaceOptions(pdeKind);
			const auto spaceKind = static_cast<SpaceKind>(spaceOpts[std::min(spaceChoice, spaceOpts.size() - 1)].kind);
			const auto timeOpts = ValidTimeOptions(pdeKind, spaceKind, 1);
			const auto timeKind = static_cast<TimeKind>(timeOpts[std::min(timeChoice, timeOpts.size() - 1)].kind);

			constexpr std::array<std::size_t, 5> sizes { 16, 32, 64, 128, 256 };

			for (const std::size_t nVal : sizes)
			{
				const std::size_t nx = (modeIdx == 0) ? 32 : nVal;
				const std::size_t nt = (modeIdx == 0) ? nVal : 400;
				const double dt = tEnd / static_cast<double>(nt);
				const double h = 1.0 / static_cast<double>(nx);
				const auto grid = pde::Grid1D<double>::Periodic({ .min = 0.0, .max = 1.0, .count = nx });
				const auto bc = pde::BoundarySet1D<double>::Periodic();

				auto u = pde::MakeField<hostProvider>(grid, [](const double x) { return std::sin(twoPi * x); });
				auto v = pde::MakeZeroField<hostProvider>(grid);
				std::function<void(double)> stepFn {};
				la::Vector<double, hostProvider> exact {};

				if (pdeKind == PdeKind::Heat)
				{
					const pde::ParabolicPde1D<double, hostProvider> prob { .grid = grid, .diffusion = diffusion, .bc = bc };
					if (spaceKind == SpaceKind::Central4)
						stepFn = DispatchExplicitTime<decltype(prob), pde::Central4>(timeKind, prob, u, v);
					else
						stepFn = DispatchImplicitOrAdiTime<decltype(prob), pde::Central2>(timeKind, prob, u, v);

					double lambda = -diffusion * twoPi * twoPi;
					if (modeIdx == 0)
					{
						if (spaceKind == SpaceKind::Central4)
							lambda = diffusion * (-2.0 * std::cos(2.0 * twoPi * h) + 32.0 * std::cos(twoPi * h) - 30.0) / (12.0 * h * h);
						else
							lambda = diffusion * 2.0 * (std::cos(twoPi * h) - 1.0) / (h * h);
					}
					exact = pde::MakeField<hostProvider>(grid, [&](const double x) { return std::exp(lambda * tEnd) * std::sin(twoPi * x); });
				}
				else if (pdeKind == PdeKind::LinearAdvection)
				{
					const pde::AdvectionPde1D<double, hostProvider, pde::AdvectionFluxType::Linear> prob { .grid = grid, .velocity = { velocity }, .bc = bc };
					stepFn = DispatchAdvectionSpace(spaceKind, timeKind, prob, u, v);
					exact = pde::MakeField<hostProvider>(grid, [&](const double x) { return std::sin(twoPi * (x - velocity * tEnd)); });
				}
				else if (pdeKind == PdeKind::Wave)
				{
					const pde::WavePde1D<double, hostProvider> prob { .grid = grid, .waveSpeed = waveSpeed, .bc = bc };
					stepFn = DispatchWave(spaceKind, timeKind, prob, u, v);
					double omega = twoPi * waveSpeed;
					if (modeIdx == 0)
					{
						const double c2 = waveSpeed * waveSpeed;
						const double lam = (spaceKind == SpaceKind::Central4)
											 ? (c2 * (-2.0 * std::cos(2.0 * twoPi * h) + 32.0 * std::cos(twoPi * h) - 30.0) / (12.0 * h * h))
											 : (c2 * 2.0 * (std::cos(twoPi * h) - 1.0) / (h * h));
						omega = std::sqrt(-lam);
					}
					exact = pde::MakeField<hostProvider>(grid, [&](const double x) { return std::sin(twoPi * x) * std::cos(omega * tEnd); });
				}
				else
				{
					const pde::AdvectionDiffusionPde1D<double, hostProvider> prob { .grid = grid, .velocity = { velocity }, .diffusion = diffusion, .bc = bc };
					stepFn = DispatchAdvDiff(spaceKind, timeKind, prob, u, v);
					exact = pde::MakeField<hostProvider>(grid, [&](const double x)
														 { return std::exp(-diffusion * twoPi * twoPi * tEnd) * std::sin(twoPi * (x - velocity * tEnd)); });
				}

				for (std::size_t s = 0; s < nt; ++s)
					stepFn(dt);

				const double err = pde::LInfError(u.View(), exact.View());
				if (std::isfinite(err) && err > 0.0 && err < 1e6)
				{
					res.ns.push_back(nVal);
					res.log2H.push_back(std::log2(modeIdx == 0 ? dt : h));
					res.log2Err.push_back(std::log2(err));
				}
			}

			// Linear regression on points above roundoff floor (err > 1e-13 => log2Err > -43.2)
			double sumX = 0.0;
			double sumY = 0.0;
			double sumXX = 0.0;
			double sumXY = 0.0;
			std::size_t fitCount = 0;
			for (std::size_t i = 0; i < res.log2H.size(); ++i)
			{
				if (res.log2Err[i] > -43.0)
				{
					sumX += res.log2H[i];
					sumY += res.log2Err[i];
					sumXX += res.log2H[i] * res.log2H[i];
					sumXY += res.log2H[i] * res.log2Err[i];
					++fitCount;
				}
			}

			if (fitCount >= 2)
			{
				const double denom = static_cast<double>(fitCount) * sumXX - sumX * sumX;
				if (std::abs(denom) > 1e-15)
				{
					const double slope = (static_cast<double>(fitCount) * sumXY - sumX * sumY) / denom;
					const double intercept = (sumY - slope * sumX) / static_cast<double>(fitCount);
					res.slope = slope;
					res.fitY.resize(res.log2H.size());
					for (std::size_t i = 0; i < res.log2H.size(); ++i)
						res.fitY[i] = slope * res.log2H[i] + intercept;

					const double meanY = sumY / static_cast<double>(fitCount);
					double ssTot = 0.0;
					double ssRes = 0.0;
					for (std::size_t i = 0; i < res.log2H.size(); ++i)
					{
						if (res.log2Err[i] > -43.0)
						{
							ssTot += (res.log2Err[i] - meanY) * (res.log2Err[i] - meanY);
							ssRes += (res.log2Err[i] - res.fitY[i]) * (res.log2Err[i] - res.fitY[i]);
						}
					}
					res.r2 = (ssTot > 1e-15) ? (1.0 - ssRes / ssTot) : 1.0;
					res.valid = true;
				}
			}
			return res;
		}

		void Run()
		{
			resA = RunSingle(spaceChoiceA, timeChoiceA);
			if (compare)
				resB = RunSingle(spaceChoiceB, timeChoiceB);
			dirty = false;
		}
	};

	struct Pair1D
	{
		Runner1D a {};
		Runner1D b {};
		bool compare = false;

		void Reset()
		{
			a.Reset();
			b.Reset();
		}

		void StepOnce()
		{
			a.StepOnce();
			if (compare)
				b.StepOnce();
		}
	};

	struct Pair2D
	{
		Runner2D a {};
		Runner2D b {};
		bool compare = false;
		ImVis::Camera3D cam = ImVis::Camera3D::View(-36.0f, 30.0f, 3.2f);
		la::RowWiseMatrix<double, hostProvider> diffMat {};

		void Reset()
		{
			a.Reset();
			b.Reset();
			diffMat = la::RowWiseMatrix<double, hostProvider>(a.n, a.n);
		}

		void StepOnce()
		{
			a.StepOnce();
			if (compare)
				b.StepOnce();
		}
	};

	bool RenderConfig1DUI(std::string_view tag, Config1D& cfg, const bool allowFluxToggle)
	{
		bool changed = false;
		if (allowFluxToggle)
		{
			std::size_t fluxIdx = (cfg.pdeKind == PdeKind::Burgers) ? 1 : 0;
			if (ImVis::Combo(std::format("Flux##{}", tag), fluxIdx, fluxNames))
			{
				cfg.pdeKind = (fluxIdx == 1) ? PdeKind::Burgers : PdeKind::LinearAdvection;
				cfg.spaceChoice = 0;
				cfg.timeChoice = 0;
				changed = true;
			}
		}
		if (ImVis::Combo(std::format("Init##{}", tag), cfg.initIdx, initNames))
			changed = true;

		const auto spaceOpts = ValidSpaceOptions(cfg.pdeKind);
		if (RenderOptionCombo(std::format("Space##{}", tag), cfg.spaceChoice, spaceOpts))
		{
			cfg.timeChoice = 0;
			changed = true;
		}
		const auto spaceKind = static_cast<SpaceKind>(spaceOpts[std::min(cfg.spaceChoice, spaceOpts.size() - 1)].kind);
		const auto timeOpts = ValidTimeOptions(cfg.pdeKind, spaceKind, 1);
		if (RenderOptionCombo(std::format("Time##{}", tag), cfg.timeChoice, timeOpts))
			changed = true;

		ImVis::Slider(std::format("dt##{}", tag), cfg.dt, 0.0002, 0.02);
		if (cfg.pdeKind == PdeKind::Heat || cfg.pdeKind == PdeKind::AdvectionDiffusion)
		{
			if (ImVis::Slider(std::format("Diffusion D##{}", tag), cfg.diffusion, 0.001, 0.1))
				changed = true;
		}
		if (cfg.pdeKind == PdeKind::LinearAdvection || cfg.pdeKind == PdeKind::Burgers || cfg.pdeKind == PdeKind::AdvectionDiffusion)
		{
			if (ImVis::Slider(std::format("Velocity##{}", tag), cfg.velocity, -2.0, 2.0))
				changed = true;
		}
		if (cfg.pdeKind == PdeKind::Wave)
		{
			if (ImVis::Slider(std::format("Wave Speed c##{}", tag), cfg.waveSpeed, 0.2, 3.0))
				changed = true;
		}

		if (RenderBcControls(std::format("Left##{}", tag), cfg.bcLow, cfg.bcHigh))
			changed = true;
		if (RenderBcControls(std::format("Right##{}", tag), cfg.bcHigh, cfg.bcLow))
			changed = true;
		return changed;
	}

	bool RenderConfig2DUI(std::string_view tag, Config2D& cfg, const bool allowFluxToggle)
	{
		bool changed = false;
		if (allowFluxToggle)
		{
			std::size_t fluxIdx = (cfg.pdeKind == PdeKind::Burgers) ? 1 : 0;
			if (ImVis::Combo(std::format("Flux##2D_{}", tag), fluxIdx, fluxNames))
			{
				cfg.pdeKind = (fluxIdx == 1) ? PdeKind::Burgers : PdeKind::LinearAdvection;
				cfg.spaceChoice = 0;
				cfg.timeChoice = 0;
				changed = true;
			}
		}
		if (ImVis::Combo(std::format("Init##2D_{}", tag), cfg.initIdx, initNames))
			changed = true;

		const auto spaceOpts = ValidSpaceOptions(cfg.pdeKind);
		if (RenderOptionCombo(std::format("Space##2D_{}", tag), cfg.spaceChoice, spaceOpts))
		{
			cfg.timeChoice = 0;
			changed = true;
		}
		const auto spaceKind = static_cast<SpaceKind>(spaceOpts[std::min(cfg.spaceChoice, spaceOpts.size() - 1)].kind);
		const auto timeOpts = ValidTimeOptions(cfg.pdeKind, spaceKind, 2);
		if (RenderOptionCombo(std::format("Time##2D_{}", tag), cfg.timeChoice, timeOpts))
			changed = true;

		ImVis::Slider(std::format("dt##2D_{}", tag), cfg.dt, 0.0005, 0.02);
		if (cfg.pdeKind == PdeKind::Heat || cfg.pdeKind == PdeKind::AdvectionDiffusion)
		{
			if (ImVis::Slider(std::format("Diffusion D##2D_{}", tag), cfg.diffusion, 0.001, 0.05))
				changed = true;
		}
		if (cfg.pdeKind == PdeKind::LinearAdvection || cfg.pdeKind == PdeKind::Burgers || cfg.pdeKind == PdeKind::AdvectionDiffusion)
		{
			if (ImVis::Slider(std::format("Vel X##2D_{}", tag), cfg.velX, -2.0, 2.0))
				changed = true;
			if (ImVis::Slider(std::format("Vel Y##2D_{}", tag), cfg.velY, -2.0, 2.0))
				changed = true;
		}
		if (cfg.pdeKind == PdeKind::Wave)
		{
			if (ImVis::Slider(std::format("Wave Speed c##2D_{}", tag), cfg.waveSpeed, 0.2, 3.0))
				changed = true;
		}

		if (RenderBcControls(std::format("X Low##2D_{}", tag), cfg.bcLowX, cfg.bcHighX))
			changed = true;
		if (RenderBcControls(std::format("X High##2D_{}", tag), cfg.bcHighX, cfg.bcLowX))
			changed = true;
		if (RenderBcControls(std::format("Y Low##2D_{}", tag), cfg.bcLowY, cfg.bcHighY))
			changed = true;
		if (RenderBcControls(std::format("Y High##2D_{}", tag), cfg.bcHighY, cfg.bcLowY))
			changed = true;
		return changed;
	}

	void RenderSidebar1D(std::string_view tag, Pair1D& pair, const bool allowFluxToggle)
	{
		ImVis::SeparatorText("Comparison");
		if (ImVis::Checkbox(std::format("Compare A vs B##{}", tag), pair.compare) && pair.compare)
			pair.Reset();
		if (pair.compare)
		{
			ImVis::SameLine();
			if (ImVis::SmallButton(std::format("Copy A -> B##{}", tag)))
			{
				pair.b.cfg = pair.a.cfg;
				pair.b.Reset();
			}
		}

		ImVis::SeparatorText("Setup A");
		if (RenderConfig1DUI(std::format("{}_A", tag), pair.a.cfg, allowFluxToggle))
			pair.a.Reset();
		ImVis::Text(std::format("A: t = {:.4f}  (step {})", pair.a.time, pair.a.steps));

		if (pair.compare)
		{
			ImVis::SeparatorText("Setup B");
			if (RenderConfig1DUI(std::format("{}_B", tag), pair.b.cfg, allowFluxToggle))
				pair.b.Reset();
			ImVis::Text(std::format("B: t = {:.4f}  (step {})", pair.b.time, pair.b.steps));
		}
	}

	void RenderSidebar2D(std::string_view tag, Pair2D& pair, const bool allowFluxToggle)
	{
		ImVis::SeparatorText("Comparison");
		if (ImVis::Checkbox(std::format("Compare A vs B##{}", tag), pair.compare) && pair.compare)
			pair.Reset();
		if (pair.compare)
		{
			ImVis::SameLine();
			if (ImVis::SmallButton(std::format("Copy A -> B##{}", tag)))
			{
				pair.b.cfg = pair.a.cfg;
				pair.b.Reset();
			}
		}

		ImVis::SeparatorText("Setup A");
		if (RenderConfig2DUI(std::format("{}_A", tag), pair.a.cfg, allowFluxToggle))
			pair.a.Reset();
		ImVis::Text(std::format("A: t = {:.4f}  (step {})", pair.a.time, pair.a.steps));

		if (pair.compare)
		{
			ImVis::SeparatorText("Setup B");
			if (RenderConfig2DUI(std::format("{}_B", tag), pair.b.cfg, allowFluxToggle))
				pair.b.Reset();
			ImVis::Text(std::format("B: t = {:.4f}  (step {})", pair.b.time, pair.b.steps));
		}
	}

	void RenderView1D(std::string_view tag, const Pair1D& pair)
	{
		const auto& xsA = pair.a.grid.Coordinates(0);
		const auto& xsB = pair.b.grid.Coordinates(0);
		std::vector<double> uA(pair.a.u.Size());
		std::vector<double> u0A(pair.a.u0.Size());
		std::vector<double> uB(pair.b.u.Size());
		std::vector<double> diffAB(pair.a.u.Size());
		for (std::size_t i = 0; i < uA.size(); ++i)
		{
			uA[i] = pair.a.u[i];
			u0A[i] = pair.a.u0[i];
			uB[i] = pair.b.u[i];
			diffAB[i] = uA[i] - uB[i];
		}

		const ImVis::Vec2 avail = ImVis::GetContentRegionAvail();
		if (!pair.compare)
		{
			ImVis::Plot2D(std::format("1D Solution##{}", tag), { .size = avail }, [&](ImVis::Axes2D& ax)
			{
				ax.XLabel("x").YLabel("u(x, t)").Legend(ImVis::LegendLocation::NorthEast);
				ax.Plot(xsA, u0A, "--C7", { .label = "u(x, 0)" });
				ax.Plot(xsA, uA, "-C0", { .label = "Setup A", .lineWidth = 2.2f });
			});
		}
		else
		{
			const double lInf = pde::LInfError(pair.a.u.View(), pair.b.u.View());
			const double l2 = pde::L2Error(pair.a.u.View(), pair.b.u.View(), pair.a.grid);
			ImVis::Text(std::format("Setup A vs B Difference:   L_inf = {:.3e}    L_2 = {:.3e}", lInf, l2));
			const float topH = std::max(200.0f, (avail.y - 34.0f) * 0.65f);
			const float botH = std::max(140.0f, avail.y - topH - 34.0f);

			ImVis::Plot2D(std::format("Setup A vs Setup B##Overlay_{}", tag), { .size = { avail.x, topH } }, [&](ImVis::Axes2D& ax)
			{
				ax.XLabel("x").YLabel("u(x, t)").Legend(ImVis::LegendLocation::NorthEast);
				ax.Plot(xsA, u0A, "--C7", { .label = "u(x, 0)" });
				ax.Plot(xsA, uA, "-C0", { .label = "Setup A", .lineWidth = 2.4f });
				ax.Plot(xsB, uB, "-C1", { .label = "Setup B", .lineWidth = 2.0f });
			});

			ImVis::Plot2D(std::format("Difference (u_A - u_B)##Diff_{}", tag), { .size = { avail.x, botH } }, [&](ImVis::Axes2D& ax)
			{
				ax.XLabel("x").YLabel("u_A - u_B");
				ax.Plot(xsA, diffAB, "-C3", { .label = "u_A - u_B", .lineWidth = 1.8f });
			});
		}
	}

	void RenderView2D(std::string_view tag, Pair2D& pair, const ImVis::Colormap cmap, const bool showContours)
	{
		const ImVis::Vec2 avail = ImVis::GetContentRegionAvail();
		if (!pair.compare)
		{
			const float halfW = std::max(260.0f, (avail.x - 16.0f) * 0.5f);
			ImVis::Table(std::format("TblSingle_{}", tag), 2, { .rowBg = false, .borders = false }, [&](const ImVis::TableScope& t)
			{
				t.NextRow();
				t.NextColumn();
				ImVis::Plot2D(std::format("Setup A Heatmap##ImgA_{}", tag), { .size = { halfW - 76.0f, avail.y }, .equalAspect = true, .colormap = cmap },
							  [&](ImVis::Axes2D& ax)
							  {
								  ax.XLabel("x").YLabel("y");
								  ax.Imagesc(pair.a.displayMat, std::format("TexA_{}", tag), { 0.0, 1.0 }, { 0.0, 1.0 }, -1.0, 1.0, cmap, showContours,
											 ImVis::RenderBackend::GpuShader);
							  });
				ImVis::SameLine();
				ImVis::Colorbar("u", -1.0, 1.0, cmap, { 64.0f, avail.y });

				t.NextColumn();
				ImVis::Plot3D(std::format("Setup A Surface##SurfA_{}", tag), pair.cam, { .size = { halfW, avail.y }, .colormap = cmap, .showColorbar = false },
							  [&](ImVis::Axes3D& ax)
							  {
								  ax.Title("Setup A: u(x, y, t)");
								  ax.Labels("x", "y", "u");
								  ax.ZLim(-1.1, 1.1);
								  ax.Surf(pair.a.displayMat, { .domainX = { 0.0, 1.0 }, .domainY = { 0.0, 1.0 }, .wireframe = false, .showEdges = false,
															   .floorContours = showContours });
							  });
			});
		}
		else
		{
			double maxDiff = 0.0;
			double sumSqDiff = 0.0;
			for (std::size_t j = 0; j < pair.a.n; ++j)
			{
				for (std::size_t i = 0; i < pair.a.n; ++i)
				{
					const double d = std::abs(pair.a.displayMat(j, i) - pair.b.displayMat(j, i));
					pair.diffMat(j, i) = d;
					maxDiff = std::max(maxDiff, d);
					sumSqDiff += d * d;
				}
			}
			const double l2Diff = std::sqrt(sumSqDiff / static_cast<double>(pair.a.n * pair.a.n));
			ImVis::Text(std::format("Setup A vs B Difference:   L_inf = {:.3e}    L_2 = {:.3e}", maxDiff, l2Diff));

			const float colW = std::max(220.0f, (avail.x - 24.0f) / 3.0f);
			const float plotH = std::max(220.0f, avail.y - 28.0f);
			ImVis::Table(std::format("TblCmp_{}", tag), 3, { .rowBg = false, .borders = false }, [&](const ImVis::TableScope& t)
			{
				t.NextRow();
				t.NextColumn();
				ImVis::Plot2D(std::format("Setup A##CmpA_{}", tag), { .size = { colW, plotH }, .equalAspect = true, .colormap = cmap }, [&](ImVis::Axes2D& ax)
				{
					ax.XLabel("x").YLabel("y");
					ax.Imagesc(pair.a.displayMat, std::format("TexCmpA_{}", tag), { 0.0, 1.0 }, { 0.0, 1.0 }, -1.0, 1.0, cmap, showContours,
							   ImVis::RenderBackend::GpuShader);
				});
				t.NextColumn();
				ImVis::Plot2D(std::format("Setup B##CmpB_{}", tag), { .size = { colW, plotH }, .equalAspect = true, .colormap = cmap }, [&](ImVis::Axes2D& ax)
				{
					ax.XLabel("x").YLabel("y");
					ax.Imagesc(pair.b.displayMat, std::format("TexCmpB_{}", tag), { 0.0, 1.0 }, { 0.0, 1.0 }, -1.0, 1.0, cmap, showContours,
							   ImVis::RenderBackend::GpuShader);
				});
				t.NextColumn();
				const double diffScale = std::max(maxDiff, 1e-6);
				ImVis::Plot2D(std::format("|u_A - u_B|##CmpD_{}", tag), { .size = { colW, plotH }, .equalAspect = true, .colormap = ImVis::Colormap::Hot },
							  [&](ImVis::Axes2D& ax)
							  {
								  ax.XLabel("x").YLabel("y");
								  ax.Imagesc(pair.diffMat, std::format("TexCmpD_{}", tag), { 0.0, 1.0 }, { 0.0, 1.0 }, 0.0, diffScale, ImVis::Colormap::Hot, false,
											 ImVis::RenderBackend::GpuShader);
							  });
			});
		}
	}
}	 // namespace

int main()
{
	ImVis::App app({ .title = "PdeViewer — Interactive 1D / 2D / 3D PDE Lab", .width = 1680, .height = 980, .vsync = true });
	if (!app.IsValid())
		return 1;

	// ---- Dedicated persistent A/B pairs per PDE tab ----
	Pair1D hyp1D {};
	hyp1D.a.cfg.pdeKind = PdeKind::Burgers;
	hyp1D.a.cfg.initIdx = static_cast<std::size_t>(InitKind::Sine);
	hyp1D.a.cfg.spaceChoice = 0; // WENO5-Z
	hyp1D.b.cfg = hyp1D.a.cfg;
	hyp1D.b.cfg.spaceChoice = 4; // MUSCL VanLeer
	hyp1D.Reset();

	Pair2D hyp2D {};
	hyp2D.a.cfg.pdeKind = PdeKind::LinearAdvection;
	hyp2D.a.cfg.initIdx = static_cast<std::size_t>(InitKind::Gaussian);
	hyp2D.a.cfg.spaceChoice = 0; // WENO5-Z
	hyp2D.b.cfg = hyp2D.a.cfg;
	hyp2D.b.cfg.spaceChoice = 4; // MUSCL VanLeer
	hyp2D.Reset();

	Pair1D wave1D {};
	wave1D.a.cfg.pdeKind = PdeKind::Wave;
	wave1D.a.cfg.initIdx = static_cast<std::size_t>(InitKind::Gaussian);
	wave1D.a.cfg.timeChoice = 0; // Velocity-Verlet
	wave1D.b.cfg = wave1D.a.cfg;
	wave1D.b.cfg.timeChoice = 2; // Newmark-Beta
	wave1D.Reset();

	Pair2D wave2D {};
	wave2D.a.cfg.pdeKind = PdeKind::Wave;
	wave2D.a.cfg.initIdx = static_cast<std::size_t>(InitKind::DoublePeak);
	wave2D.a.cfg.timeChoice = 0; // Velocity-Verlet
	wave2D.b.cfg = wave2D.a.cfg;
	wave2D.b.cfg.spaceChoice = 1; // Central4
	wave2D.Reset();

	Pair1D heat1D {};
	heat1D.a.cfg.pdeKind = PdeKind::Heat;
	heat1D.a.cfg.initIdx = static_cast<std::size_t>(InitKind::Step);
	heat1D.a.cfg.timeChoice = 0; // TR-BDF2
	heat1D.b.cfg = heat1D.a.cfg;
	heat1D.b.cfg.timeChoice = 4; // Crank-Nicolson
	heat1D.Reset();

	Pair2D heat2D {};
	heat2D.a.cfg.pdeKind = PdeKind::Heat;
	heat2D.a.cfg.initIdx = static_cast<std::size_t>(InitKind::DoublePeak);
	heat2D.a.cfg.timeChoice = 0; // Peaceman-Rachford ADI
	heat2D.b.cfg = heat2D.a.cfg;
	heat2D.b.cfg.timeChoice = 2; // Hundsdorfer-Verwer ADI
	heat2D.Reset();

	Pair1D advDiff1D {};
	advDiff1D.a.cfg.pdeKind = PdeKind::AdvectionDiffusion;
	advDiff1D.a.cfg.initIdx = static_cast<std::size_t>(InitKind::Gaussian);
	advDiff1D.a.cfg.spaceChoice = 0; // Split(WENO5-Z, Central2)
	advDiff1D.a.cfg.timeChoice = 0; // IMEX-ARK2
	advDiff1D.b.cfg = advDiff1D.a.cfg;
	advDiff1D.b.cfg.spaceChoice = 2; // Central2
	advDiff1D.b.cfg.timeChoice = 0; // TR-BDF2
	advDiff1D.Reset();

	Pair2D advDiff2D {};
	advDiff2D.a.cfg.pdeKind = PdeKind::AdvectionDiffusion;
	advDiff2D.a.cfg.initIdx = static_cast<std::size_t>(InitKind::Gaussian);
	advDiff2D.a.cfg.spaceChoice = 2; // Central2
	advDiff2D.a.cfg.timeChoice = 2; // Hundsdorfer-Verwer ADI
	advDiff2D.b.cfg = advDiff2D.a.cfg;
	advDiff2D.b.cfg.timeChoice = 1; // Douglas-Rachford ADI
	advDiff2D.Reset();

	Runner3D heat3D {};
	heat3D.Reset();

	ConvergenceStudyState convStudy {};
	convStudy.timeChoiceA = 0; // TR-BDF2
	convStudy.timeChoiceB = 2; // TR-TR-BDF3

	ImVis::Camera3D camSlice = ImVis::Camera3D::View(-35.0f, 28.0f, 3.2f);
	ImVis::Camera3D camVol = ImVis::Camera3D::View(-40.0f, 25.0f, 3.2f);

	// 0:Hyp1D, 1:Hyp2D, 2:Wave1D, 3:Wave2D, 4:Heat1D, 5:Heat2D, 6:AdvDiff1D, 7:AdvDiff2D, 8:Heat3D, 9:Convergence
	int activeTab = 0;
	bool playing = true;
	int stepsPerFrame = 2;
	bool showContours = true;
	ImVis::Colormap cmap = ImVis::Colormap::Parula;
	double sliceX = 0.5;
	double sliceY = 0.5;
	double sliceZ = 0.5;
	float volOpacity = 2.0f;
	std::string exportStatus {};

	const std::array<std::string_view, 3> time3DNames { "Douglas-Rachford ADI", "Hundsdorfer-Verwer ADI", "RK4 (Explicit)" };
	const std::array<std::string_view, 3> bc3DNames { "Periodic", "Dirichlet (0)", "Neumann (0)" };
	const std::array<std::string_view, 2> convModeNames { "Temporal Order (vs dt)", "Spatial Order (vs h)" };
	const std::array<std::string_view, 4> convPdeNames { "Parabolic 1D (Heat)", "Hyperbolic 1D (Linear Adv)", "Wave 1D", "Advection-Diffusion 1D" };

	const auto stepActiveTab = [&]()
	{
		switch (activeTab)
		{
			case 0: hyp1D.StepOnce(); break;
			case 1: hyp2D.StepOnce(); break;
			case 2: wave1D.StepOnce(); break;
			case 3: wave2D.StepOnce(); break;
			case 4: heat1D.StepOnce(); break;
			case 5: heat2D.StepOnce(); break;
			case 6: advDiff1D.StepOnce(); break;
			case 7: advDiff2D.StepOnce(); break;
			case 8: heat3D.StepOnce(); break;
			default: break;
		}
	};

	const auto resetActiveTab = [&]()
	{
		switch (activeTab)
		{
			case 0: hyp1D.Reset(); break;
			case 1: hyp2D.Reset(); break;
			case 2: wave1D.Reset(); break;
			case 3: wave2D.Reset(); break;
			case 4: heat1D.Reset(); break;
			case 5: heat2D.Reset(); break;
			case 6: advDiff1D.Reset(); break;
			case 7: advDiff2D.Reset(); break;
			case 8: heat3D.Reset(); break;
			default: break;
		}
	};

	app.Run([&](const ImVis::FrameContext& frame)
	{
		ImVis::MainMenuBar([&]()
		{
			ImVis::Menu("File", [&]()
			{
				if (ImVis::MenuItem("Export PNG (pde_viewer.png)", "Ctrl+S"))
				{
					const bool ok = ImVis::SaveFig("pde_viewer.png", frame.framebufferWidth, frame.framebufferHeight);
					exportStatus = ok ? "Saved pde_viewer.png" : "PNG export failed";
				}
				ImVis::Separator();
				if (ImVis::MenuItem("Quit", "Alt+F4"))
					app.RequestClose();
			});
		});

		ImVis::DockSpaceLeftCenter("Controls", "Simulation", 0.25f);

		ImVis::Window("Controls", [&]()
		{
			ImVis::SeparatorText("Playback");
			if (ImVis::Button(playing ? "Pause" : "Play", { 95.0f, 0.0f }))
				playing = !playing;
			ImVis::SameLine();
			if (ImVis::Button("Step", { 75.0f, 0.0f }))
				stepActiveTab();
			ImVis::SameLine();
			if (ImVis::Button("Reset", { 75.0f, 0.0f }))
				resetActiveTab();
			ImVis::Slider("Steps / Frame", stepsPerFrame, 1, 10);

			switch (activeTab)
			{
				case 0: RenderSidebar1D("Hyp1D", hyp1D, true); break;
				case 1: RenderSidebar2D("Hyp2D", hyp2D, true); break;
				case 2: RenderSidebar1D("Wave1D", wave1D, false); break;
				case 3: RenderSidebar2D("Wave2D", wave2D, false); break;
				case 4: RenderSidebar1D("Heat1D", heat1D, false); break;
				case 5: RenderSidebar2D("Heat2D", heat2D, false); break;
				case 6: RenderSidebar1D("AdvDiff1D", advDiff1D, false); break;
				case 7: RenderSidebar2D("AdvDiff2D", advDiff2D, false); break;
				case 8:
					ImVis::SeparatorText("Parabolic 3D");
					if (ImVis::Combo("Time##3D", heat3D.timeIdx, time3DNames))
						heat3D.Reset();
					if (ImVis::Combo("BC##3D", heat3D.bcTypeIdx, bc3DNames))
						heat3D.Reset();
					ImVis::Slider("dt##3D", heat3D.dt, 0.0005, 0.02);
					if (ImVis::Slider("Diffusion D##3D", heat3D.diffusion, 0.002, 0.1))
						heat3D.Reset();
					ImVis::Slider("Slice X", sliceX, 0.0, 1.0);
					ImVis::Slider("Slice Y", sliceY, 0.0, 1.0);
					ImVis::Slider("Slice Z", sliceZ, 0.0, 1.0);
					ImVis::Slider("Opacity", volOpacity, 0.2f, 5.0f);
					ImVis::Text(std::format("3D: t = {:.4f}  (step {})", heat3D.time, heat3D.steps));
					break;
				default:
				{
					ImVis::SeparatorText("Convergence Study");
					if (ImVis::Combo("Mode##Conv", convStudy.modeIdx, convModeNames))
						convStudy.dirty = true;
					if (ImVis::Combo("PDE##Conv", convStudy.pdeIdx, convPdeNames))
					{
						convStudy.spaceChoiceA = 0;
						convStudy.timeChoiceA = 0;
						convStudy.spaceChoiceB = 0;
						convStudy.timeChoiceB = 1;
						convStudy.dirty = true;
					}
					if (ImVis::Slider("T_end##Conv", convStudy.tEnd, 0.05, 1.0))
						convStudy.dirty = true;

					const PdeKind pk = convStudy.ActivePdeKind();
					const auto spOpts = ValidSpaceOptions(pk);

					ImVis::SeparatorText("Solver A");
					if (RenderOptionCombo("Space A##Conv", convStudy.spaceChoiceA, spOpts))
					{
						convStudy.timeChoiceA = 0;
						convStudy.dirty = true;
					}
					const auto spA = static_cast<SpaceKind>(spOpts[std::min(convStudy.spaceChoiceA, spOpts.size() - 1)].kind);
					if (RenderOptionCombo("Time A##Conv", convStudy.timeChoiceA, ValidTimeOptions(pk, spA, 1)))
						convStudy.dirty = true;

					if (ImVis::Checkbox("Compare Solver B##Conv", convStudy.compare))
						convStudy.dirty = true;
					if (convStudy.compare)
					{
						ImVis::SeparatorText("Solver B");
						if (RenderOptionCombo("Space B##Conv", convStudy.spaceChoiceB, spOpts))
						{
							convStudy.timeChoiceB = 0;
							convStudy.dirty = true;
						}
						const auto spB = static_cast<SpaceKind>(spOpts[std::min(convStudy.spaceChoiceB, spOpts.size() - 1)].kind);
						if (RenderOptionCombo("Time B##Conv", convStudy.timeChoiceB, ValidTimeOptions(pk, spB, 1)))
							convStudy.dirty = true;
					}

					if (ImVis::Button("Recompute Study", { 160.0f, 0.0f }))
						convStudy.dirty = true;

					if (convStudy.resA.valid)
					{
						ImVis::SeparatorText("Regression Slope (Order)");
						ImVis::Text(std::format("A: p = {:.3f}  (R^2 = {:.5f})", convStudy.resA.slope, convStudy.resA.r2));
						for (std::size_t i = 0; i < convStudy.resA.ns.size(); ++i)
							ImVis::Text(std::format("  N={:<4}  Linf={:.2e}", convStudy.resA.ns[i], std::exp2(convStudy.resA.log2Err[i])));
					}
					if (convStudy.compare && convStudy.resB.valid)
					{
						ImVis::Separator();
						ImVis::Text(std::format("B: p = {:.3f}  (R^2 = {:.5f})", convStudy.resB.slope, convStudy.resB.r2));
					}
					break;
				}
			}

			ImVis::SeparatorText("Appearance");
			ImVis::ColormapPicker("Colormap", cmap);
			ImVis::Checkbox("Overlay Contours", showContours);

			if (!exportStatus.empty())
			{
				ImVis::Separator();
				ImVis::TextWrapped(exportStatus);
			}
		});

		if (playing)
		{
			for (int s = 0; s < stepsPerFrame; ++s)
				stepActiveTab();
		}

		ImVis::Window("Simulation", [&]()
		{
			ImVis::TabBar("PdeTabs", [&]()
			{
				ImVis::TabItem("Hyperbolic 1D", [&]()
				{
					activeTab = 0;
					RenderView1D("Hyp1D", hyp1D);
				});

				ImVis::TabItem("Hyperbolic 2D", [&]()
				{
					activeTab = 1;
					RenderView2D("Hyp2D", hyp2D, cmap, showContours);
				});

				ImVis::TabItem("Wave 1D", [&]()
				{
					activeTab = 2;
					RenderView1D("Wave1D", wave1D);
				});

				ImVis::TabItem("Wave 2D", [&]()
				{
					activeTab = 3;
					RenderView2D("Wave2D", wave2D, cmap, showContours);
				});

				ImVis::TabItem("Parabolic 1D", [&]()
				{
					activeTab = 4;
					RenderView1D("Heat1D", heat1D);
				});

				ImVis::TabItem("Parabolic 2D", [&]()
				{
					activeTab = 5;
					RenderView2D("Heat2D", heat2D, cmap, showContours);
				});

				ImVis::TabItem("Advection-Diffusion 1D", [&]()
				{
					activeTab = 6;
					RenderView1D("AdvDiff1D", advDiff1D);
				});

				ImVis::TabItem("Advection-Diffusion 2D", [&]()
				{
					activeTab = 7;
					RenderView2D("AdvDiff2D", advDiff2D, cmap, showContours);
				});

				ImVis::TabItem("Parabolic 3D", [&]()
				{
					activeTab = 8;
					const ImVis::Data::Volume3DView<double> volView {
						.data = heat3D.volData.data(),
						.rows = heat3D.n,
						.cols = heat3D.n,
						.slices = heat3D.n,
						.strideRow = heat3D.n,
						.strideCol = 1,
						.strideSlice = heat3D.n * heat3D.n,
						.location = ImVis::Data::MemoryLocation::Host,
						.glBufferId = 0
					};
					const ImVis::Vec2 avail = ImVis::GetContentRegionAvail();
					const float halfW = std::max(260.0f, (avail.x - 16.0f) * 0.5f);
					ImVis::Table("Grid3D", 2, { .rowBg = false, .borders = false }, [&](const ImVis::TableScope& t)
					{
						t.NextRow();
						t.NextColumn();
						ImVis::Plot3D("3D Orthogonal Slices##Slice3D", camSlice, { .size = { halfW, avail.y }, .colormap = cmap, .showColorbar = false },
									  [&](ImVis::Axes3D& ax)
									  {
										  ax.Title("Slice3D — Parabolic 3D");
										  ax.Labels("x", "y", "z");
										  ax.Slice3D(volView, { .domainX = { 0.0, 1.0 }, .domainY = { 0.0, 1.0 }, .domainZ = { 0.0, 1.0 }, .sliceX = sliceX,
																.sliceY = sliceY, .sliceZ = sliceZ });
									  });

						t.NextColumn();
						ImVis::Plot3D("3D Ray-Marched Volume##VolShow3D", camVol, { .size = { halfW - 76.0f, avail.y }, .colormap = cmap, .showColorbar = true },
									  [&](ImVis::Axes3D& ax)
									  {
										  ax.Title("VolShow — GPU Volume Render");
										  ax.Labels("x", "y", "z");
										  ax.VolShow(volView, { .domainX = { 0.0, 1.0 }, .domainY = { 0.0, 1.0 }, .domainZ = { 0.0, 1.0 }, .opacityScale = volOpacity,
																.numSteps = 96 });
									  });
					});
				});

				ImVis::TabItem("Convergence Order", [&]()
				{
					activeTab = 9;
					if (convStudy.dirty)
						convStudy.Run();

					const ImVis::Vec2 avail = ImVis::GetContentRegionAvail();
					const std::string_view xLbl = (convStudy.modeIdx == 0) ? "log2(dt)" : "log2(h)";
					ImVis::Plot2D("Log2-Log2 Convergence Order & Linear Regression##ConvPlot", { .size = avail }, [&](ImVis::Axes2D& ax)
					{
						ax.XLabel(xLbl).YLabel("log2(L_inf Error)").Legend(ImVis::LegendLocation::NorthWest);
						if (!convStudy.resA.log2H.empty())
						{
							ax.Plot(convStudy.resA.log2H, convStudy.resA.log2Err, "-oC0", { .label = "Solver A (measured)", .lineWidth = 2.2f });
							if (convStudy.resA.valid)
								ax.Plot(convStudy.resA.log2H, convStudy.resA.fitY, "--C0",
										{ .label = std::format("A fit: slope = {:.3f} (R^2 = {:.4f})", convStudy.resA.slope, convStudy.resA.r2), .lineWidth = 1.6f });
						}
						if (convStudy.compare && !convStudy.resB.log2H.empty())
						{
							ax.Plot(convStudy.resB.log2H, convStudy.resB.log2Err, "-sC1", { .label = "Solver B (measured)", .lineWidth = 2.2f });
							if (convStudy.resB.valid)
								ax.Plot(convStudy.resB.log2H, convStudy.resB.fitY, "--C1",
										{ .label = std::format("B fit: slope = {:.3f} (R^2 = {:.4f})", convStudy.resB.slope, convStudy.resB.r2), .lineWidth = 1.6f });
						}
					});
				});
			});
		});
	});

	return 0;
}

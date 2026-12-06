#include "DispatchHelpers.h"

namespace viewer
{
	std::vector<OptionItem> ValidSpaceOptions(const PdeKind pdeKind)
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
			case PdeKind::Burgers:
				return {
					{ "WENO5-Z", static_cast<std::size_t>(SpaceKind::Weno5Z) },
					{ "WENO5-JS", static_cast<std::size_t>(SpaceKind::Weno5Js) },
					{ "WENO3-Z", static_cast<std::size_t>(SpaceKind::Weno3Z) },
					{ "WENO9-Z", static_cast<std::size_t>(SpaceKind::Weno9Z) },
					{ "ENO5", static_cast<std::size_t>(SpaceKind::Eno5) },
					{ "ENO3", static_cast<std::size_t>(SpaceKind::Eno3) },
					{ "ENO2", static_cast<std::size_t>(SpaceKind::Eno2) },
					{ "MUSCL VanLeer", static_cast<std::size_t>(SpaceKind::MusclVanLeer) },
					{ "MUSCL Minmod", static_cast<std::size_t>(SpaceKind::MusclMinmod) },
					{ "MUSCL Superbee", static_cast<std::size_t>(SpaceKind::MusclSuperbee) },
					{ "MUSCL MC", static_cast<std::size_t>(SpaceKind::MusclMc) },
					{ "Upwind1", static_cast<std::size_t>(SpaceKind::Upwind1) },
					{ "Central2", static_cast<std::size_t>(SpaceKind::Central2) }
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

	std::vector<OptionItem> ValidTimeOptions(const PdeKind pdeKind, const SpaceKind spaceKind, const std::size_t dim)
	{
		std::vector<OptionItem> opts {};
		if (pdeKind == PdeKind::Wave)
		{
			opts = {
				{ "Velocity-Verlet (Symplectic)", static_cast<std::size_t>(TimeKind::VelocityVerlet) },
				{ "Explicit Euler Wave", static_cast<std::size_t>(TimeKind::ExplicitEulerWave) }
			};
			if (spaceKind == SpaceKind::Central2)
				opts.push_back({ "Newmark-Beta (Implicit)", static_cast<std::size_t>(TimeKind::NewmarkBeta) });
		}
		else if (pdeKind == PdeKind::LinearAdvection || pdeKind == PdeKind::Burgers)
		{
			opts = {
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
		else if (pdeKind == PdeKind::AdvectionDiffusion && (spaceKind == SpaceKind::SplitWeno5Central2 || spaceKind == SpaceKind::SplitMusclCentral2))
		{
			opts = {
				{ "IMEX-ARK2 (ARS 2,2,2)", static_cast<std::size_t>(TimeKind::ImexArk2) },
				{ "IMEX-SBDF2", static_cast<std::size_t>(TimeKind::ImexSbdf2) },
				{ "SSP-RK3 (Explicit)", static_cast<std::size_t>(TimeKind::SspRk3) },
				{ "RK4 (Explicit)", static_cast<std::size_t>(TimeKind::Rk4) },
				{ "Adams-Bashforth 3", static_cast<std::size_t>(TimeKind::AdamsBashforth3) }
			};
		}
		else
		{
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
		}
		return opts;
	}

	std::function<void(double)> BuildStepper1D(const StepperParams1D& params, la::Vector<double, hostProvider>& u, la::Vector<double, hostProvider>& v)
	{
		if (params.pdeKind == PdeKind::Heat)
		{
			if (params.spaceKind == SpaceKind::Central4)
			{
				const pde::ParabolicPde1D<double, hostProvider> prob { .grid = params.grid, .diffusion = params.diffusion, .bc = params.bc };
				return DispatchExplicitTime<decltype(prob), pde::Central4>(params.timeKind, prob, u, v);
			}
			const pde::AdvectionDiffusionPde1D<double, hostProvider> prob {
				.grid = params.grid,
				.velocity = { 0.0 },
				.diffusion = params.diffusion,
				.bc = params.bc
			};
			return DispatchImplicitOrAdiTime<decltype(prob), pde::Central2>(params.timeKind, prob, u, v);
		}
		if (params.pdeKind == PdeKind::LinearAdvection)
		{
			const pde::AdvectionPde1D<double, hostProvider, pde::AdvectionFluxType::Linear> prob {
				.grid = params.grid,
				.velocity = { params.velocity },
				.bc = params.bc
			};
			return DispatchAdvectionSpace(params.spaceKind, params.timeKind, prob, u, v);
		}
		if (params.pdeKind == PdeKind::Burgers)
		{
			const pde::AdvectionPde1D<double, hostProvider, pde::AdvectionFluxType::Burgers> prob {
				.grid = params.grid,
				.velocity = { params.velocity },
				.bc = params.bc
			};
			return DispatchAdvectionSpace(params.spaceKind, params.timeKind, prob, u, v);
		}
		if (params.pdeKind == PdeKind::Wave)
		{
			const pde::WavePde1D<double, hostProvider> prob { .grid = params.grid, .waveSpeed = params.waveSpeed, .bc = params.bc };
			return DispatchWave(params.spaceKind, params.timeKind, prob, u, v);
		}
		const pde::AdvectionDiffusionPde1D<double, hostProvider> prob {
			.grid = params.grid,
			.velocity = { params.velocity },
			.diffusion = params.diffusion,
			.bc = params.bc
		};
		return DispatchAdvDiff(params.spaceKind, params.timeKind, prob, u, v);
	}
}	 // namespace viewer

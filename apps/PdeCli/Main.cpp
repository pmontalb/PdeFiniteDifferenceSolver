#include <PdeSolver/PdeSolver.h>

#include <chrono>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <numbers>
#include <string_view>

namespace
{
	constexpr double twoPi = 2.0 * std::numbers::pi_v<double>;
	constexpr auto hostProvider = la::host::defaultHostProvider;

	void PrintUsage()
	{
		std::cout << "Usage: PdeCli <benchmark>\n"
				  << "Benchmarks:\n"
				  << "  heat1d     1D Heat Equation (Central2 + TR-TR-BDF3)\n"
				  << "  heat2d     2D Heat Equation (Central2 + Peaceman-Rachford ADI)\n"
				  << "  heat3d     3D Heat Equation (Central2 + Douglas-Rachford ADI)\n"
				  << "  burgers1d  1D Inviscid Burgers (WENO5-Z + SSP-RK3)\n"
				  << "  wave1d     1D Wave Equation (Central2 + Velocity-Verlet)\n"
				  << "  advdiff1d  1D Advection-Diffusion (WENO5-Z/Central2 + IMEX-ARK2)\n"
				  << "  all        Run all benchmarks\n";
	}

	void RunHeat1D()
	{
		constexpr std::size_t n = 128;
		constexpr double diff = 0.05;
		constexpr double tEnd = 0.5;
		const auto grid = pde::Grid1D<double>::Periodic({ .min = 0.0, .max = 1.0, .count = n });
		const pde::ParabolicPde1D<double, hostProvider> prob { .grid = grid, .diffusion = diff, .bc = pde::BoundarySet1D<double>::Periodic() };
		auto u = pde::MakeField<hostProvider>(grid, [](const double x) { return std::sin(twoPi * x); });
		const auto exact = pde::MakeField<hostProvider>(grid, [&](const double x) { return std::exp(-diff * twoPi * twoPi * tEnd) * std::sin(twoPi * x); });

		const auto t0 = std::chrono::steady_clock::now();
		pde::Solver<decltype(prob), pde::Central2, pde::TrTrBdf3> solver(prob);
		solver.Advance(u, pde::TimeGrid<double>::Uniform(0.0, tEnd, 50));
		const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
		std::cout << "[heat1d]    n=" << n << "  Linf=" << pde::LInfError(u.View(), exact.View()) << "  time=" << ms << " ms\n";
	}

	void RunHeat2D()
	{
		constexpr std::size_t n = 64;
		constexpr double diff = 0.05;
		constexpr double tEnd = 0.25;
		const auto grid = pde::Grid2D<double>::Periodic({ .min = 0.0, .max = 1.0, .count = n }, { .min = 0.0, .max = 1.0, .count = n });
		const pde::ParabolicPde2D<double, hostProvider> prob { .grid = grid, .diffusion = diff, .bc = pde::BoundarySet2D<double>::Periodic() };
		auto u = pde::MakeField<hostProvider>(grid, [](const double x, const double y) { return std::sin(twoPi * x) * std::sin(twoPi * y); });
		const auto exact = pde::MakeField<hostProvider>(grid, [&](const double x, const double y)
														{ return std::exp(-2.0 * diff * twoPi * twoPi * tEnd) * std::sin(twoPi * x) * std::sin(twoPi * y); });

		const auto t0 = std::chrono::steady_clock::now();
		pde::Solver<decltype(prob), pde::Central2, pde::PeacemanRachfordAdi> solver(prob);
		solver.Advance(u, pde::TimeGrid<double>::Uniform(0.0, tEnd, 40));
		const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
		const double err = pde::LInfError(pde::AsConstFlatVectorView<2, double, hostProvider>(u), pde::AsConstFlatVectorView<2, double, hostProvider>(exact));
		std::cout << "[heat2d]    n=" << n << "x" << n << "  Linf=" << err << "  time=" << ms << " ms\n";
	}

	void RunHeat3D()
	{
		constexpr std::size_t n = 24;
		constexpr double diff = 0.03;
		constexpr double tEnd = 0.2;
		const auto grid = pde::Grid3D<double>::Periodic({ .min = 0.0, .max = 1.0, .count = n }, { .min = 0.0, .max = 1.0, .count = n },
														{ .min = 0.0, .max = 1.0, .count = n });
		const pde::ParabolicPde3D<double, hostProvider> prob { .grid = grid, .diffusion = diff, .bc = pde::BoundarySet3D<double>::Periodic() };
		auto u = pde::MakeField<hostProvider>(grid, [](const double x, const double y, const double z)
											  { return std::sin(twoPi * x) * std::sin(twoPi * y) * std::sin(twoPi * z); });
		const auto exact = pde::MakeField<hostProvider>(grid, [&](const double x, const double y, const double z)
														{ return std::exp(-3.0 * diff * twoPi * twoPi * tEnd) * std::sin(twoPi * x) * std::sin(twoPi * y) * std::sin(twoPi * z); });

		const auto t0 = std::chrono::steady_clock::now();
		pde::Solver<decltype(prob), pde::Central2, pde::DouglasRachfordAdi> solver(prob);
		solver.Advance(u, pde::TimeGrid<double>::Uniform(0.0, tEnd, 30));
		const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
		const double err = pde::LInfError(pde::AsConstFlatVectorView<3, double, hostProvider>(u), pde::AsConstFlatVectorView<3, double, hostProvider>(exact));
		std::cout << "[heat3d]    n=" << n << "^3  Linf=" << err << "  time=" << ms << " ms\n";
	}

	void RunBurgers1D()
	{
		constexpr std::size_t n = 256;
		const auto grid = pde::Grid1D<double>::Periodic({ .min = 0.0, .max = 1.0, .count = n });
		const pde::AdvectionPde1D<double, hostProvider, pde::AdvectionFluxType::Burgers> prob {
			.grid = grid, .velocity = { 1.0 }, .bc = pde::BoundarySet1D<double>::Periodic()
		};
		auto u = pde::MakeField<hostProvider>(grid, [](const double x) { return std::sin(twoPi * x); });

		const auto t0 = std::chrono::steady_clock::now();
		pde::Solver<decltype(prob), pde::Weno5Z, pde::SspRk3> solver(prob);
		solver.Advance(u, pde::TimeGrid<double>::Uniform(0.0, 0.35, 300));
		const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
		double maxAbs = 0.0;
		for (std::size_t i = 0; i < n; ++i)
			maxAbs = std::max(maxAbs, std::abs(u[i]));
		std::cout << "[burgers1d] n=" << n << "  max|u|=" << maxAbs << "  time=" << ms << " ms\n";
	}

	void RunWave1D()
	{
		constexpr std::size_t n = 128;
		constexpr double c = 1.5;
		constexpr double tEnd = 1.0;
		const auto grid = pde::Grid1D<double>::Periodic({ .min = 0.0, .max = 1.0, .count = n });
		const pde::WavePde1D<double, hostProvider> prob { .grid = grid, .waveSpeed = c, .bc = pde::BoundarySet1D<double>::Periodic() };
		auto u = pde::MakeField<hostProvider>(grid, [](const double x) { return std::sin(twoPi * x); });
		auto v = pde::MakeZeroField<hostProvider>(grid);
		const auto exact = pde::MakeField<hostProvider>(grid, [&](const double x) { return std::sin(twoPi * x) * std::cos(twoPi * c * tEnd); });

		const auto t0 = std::chrono::steady_clock::now();
		pde::Solver<decltype(prob), pde::Central2, pde::VelocityVerlet> solver(prob);
		solver.Advance(u, v, pde::TimeGrid<double>::Uniform(0.0, tEnd, 400));
		const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
		std::cout << "[wave1d]    n=" << n << "  Linf=" << pde::LInfError(u.View(), exact.View()) << "  time=" << ms << " ms\n";
	}

	void RunAdvDiff1D()
	{
		constexpr std::size_t n = 128;
		constexpr double vel = 1.0;
		constexpr double diff = 0.02;
		constexpr double tEnd = 0.5;
		const auto grid = pde::Grid1D<double>::Periodic({ .min = 0.0, .max = 1.0, .count = n });
		const pde::AdvectionDiffusionPde1D<double, hostProvider> prob {
			.grid = grid, .velocity = { vel }, .diffusion = diff, .bc = pde::BoundarySet1D<double>::Periodic()
		};
		auto u = pde::MakeField<hostProvider>(grid, [](const double x) { return std::sin(twoPi * x); });
		const auto exact = pde::MakeField<hostProvider>(grid, [&](const double x)
														{ return std::exp(-diff * twoPi * twoPi * tEnd) * std::sin(twoPi * (x - vel * tEnd)); });

		const auto t0 = std::chrono::steady_clock::now();
		pde::Solver<decltype(prob), pde::SplitSpaceScheme<pde::Weno5Z, pde::Central2>, pde::ImexArk2> solver(prob);
		solver.Advance(u, pde::TimeGrid<double>::Uniform(0.0, tEnd, 200));
		const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
		std::cout << "[advdiff1d] n=" << n << "  Linf=" << pde::LInfError(u.View(), exact.View()) << "  time=" << ms << " ms\n";
	}
}	 // namespace

int main(const int argc, const char* const* const argv)
{
	const std::string_view cmd = (argc >= 2) ? std::string_view(argv[1]) : std::string_view("all");
	if (cmd == "--help" || cmd == "-h")
	{
		PrintUsage();
		return 0;
	}
	if (cmd == "heat1d" || cmd == "all")
		RunHeat1D();
	if (cmd == "heat2d" || cmd == "all")
		RunHeat2D();
	if (cmd == "heat3d" || cmd == "all")
		RunHeat3D();
	if (cmd == "burgers1d" || cmd == "all")
		RunBurgers1D();
	if (cmd == "wave1d" || cmd == "all")
		RunWave1D();
	if (cmd == "advdiff1d" || cmd == "all")
		RunAdvDiff1D();
	return 0;
}

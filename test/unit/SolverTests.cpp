#include <PdeSolver/PdeSolver.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <utility>
#include <vector>

namespace
{
	constexpr double twoPi = 2.0 * std::numbers::pi_v<double>;
	constexpr auto hostProvider = la::host::defaultHostDomain;

	double MeasureRate(const double errCoarse, const double errFine)
	{
		return std::log2(errCoarse / errFine);
	}

	// Exact discrete eigenvalue of Central2 1D periodic diffusion D * (u_{i-1} - 2 u_i + u_{i+1}) / h^2 for mode sin(2*pi*x).
	double DiscreteDiffusionEigenvalue1D(const double diffusion, const std::size_t n)
	{
		const double h = 1.0 / static_cast<double>(n);
		return diffusion * 2.0 * (std::cos(twoPi * h) - 1.0) / (h * h);
	}

	TEST(SolverTests, ExplicitRkOrders1DHeat)
	{
		constexpr std::size_t n = 32;
		constexpr double diff = 0.02;
		constexpr double tEnd = 0.5;
		const auto grid = pde::Grid1D<double>::Periodic({ .min = 0.0, .max = 1.0, .count = n });
		const pde::ParabolicPde1D<double, hostProvider> problem {
			.grid = grid,
			.diffusion = diff,
			.bc = pde::BoundarySet1D<double>::Periodic()
		};

		const double lambda = DiscreteDiffusionEigenvalue1D(diff, n);
		const auto exact = pde::MakeField<hostProvider>(grid, [&](const double x) { return std::exp(lambda * tEnd) * std::sin(twoPi * x); });

		const auto runScheme = [&]<typename TimeSchemeT>(const std::size_t nSteps) -> double
		{
			auto u = pde::MakeField<hostProvider>(grid, [](const double x) { return std::sin(twoPi * x); });
			pde::Solver<decltype(problem), pde::Central2, TimeSchemeT> solver(problem);
			solver.Advance(u, pde::TimeGrid<double>::Uniform(0.0, tEnd, nSteps));
			return pde::LInfError(u.View(), exact.View());
		};

		EXPECT_GT(MeasureRate(runScheme.template operator()<pde::ExplicitEuler>(64), runScheme.template operator()<pde::ExplicitEuler>(128)), 0.95);
		EXPECT_GT(MeasureRate(runScheme.template operator()<pde::Rk2>(32), runScheme.template operator()<pde::Rk2>(64)), 1.95);
		EXPECT_GT(MeasureRate(runScheme.template operator()<pde::RungeKuttaRalston>(32), runScheme.template operator()<pde::RungeKuttaRalston>(64)), 1.95);
		EXPECT_GT(MeasureRate(runScheme.template operator()<pde::SspRk2>(32), runScheme.template operator()<pde::SspRk2>(64)), 1.95);
		EXPECT_GT(MeasureRate(runScheme.template operator()<pde::Rk3>(32), runScheme.template operator()<pde::Rk3>(64)), 2.95);
		EXPECT_GT(MeasureRate(runScheme.template operator()<pde::SspRk3>(32), runScheme.template operator()<pde::SspRk3>(64)), 2.95);
		EXPECT_GT(MeasureRate(runScheme.template operator()<pde::Rk4>(16), runScheme.template operator()<pde::Rk4>(32)), 3.95);
		EXPECT_GT(MeasureRate(runScheme.template operator()<pde::RungeKuttaThreeEight>(16), runScheme.template operator()<pde::RungeKuttaThreeEight>(32)), 3.95);
		EXPECT_GT(MeasureRate(runScheme.template operator()<pde::AdamsBashforth2>(64), runScheme.template operator()<pde::AdamsBashforth2>(128)), 1.95);
		EXPECT_GT(MeasureRate(runScheme.template operator()<pde::AdamsBashforth3>(64), runScheme.template operator()<pde::AdamsBashforth3>(128)), 2.95);
		EXPECT_GT(MeasureRate(runScheme.template operator()<pde::AdamsBashforth4>(64), runScheme.template operator()<pde::AdamsBashforth4>(128)), 3.9);
		// Adaptive RKF45: single macro-step across tEnd = 0.5 auto-substeps to target tolerance
		EXPECT_LT(runScheme.template operator()<pde::Rkf45>(1), 1e-6);
	}

	TEST(SolverTests, ImplicitOrders1DHeat)
	{
		constexpr std::size_t n = 32;
		constexpr double diff = 0.1;
		constexpr double tEnd = 0.4;
		const auto grid = pde::Grid1D<double>::Periodic({ .min = 0.0, .max = 1.0, .count = n });
		const pde::ParabolicPde1D<double, hostProvider> problem {
			.grid = grid,
			.diffusion = diff,
			.bc = pde::BoundarySet1D<double>::Periodic()
		};

		const double lambda = DiscreteDiffusionEigenvalue1D(diff, n);
		const auto exact = pde::MakeField<hostProvider>(grid, [&](const double x) { return std::exp(lambda * tEnd) * std::sin(twoPi * x); });

		const auto runScheme = [&]<typename TimeSchemeT>(const std::size_t nSteps) -> double
		{
			auto u = pde::MakeField<hostProvider>(grid, [](const double x) { return std::sin(twoPi * x); });
			pde::Solver<decltype(problem), pde::Central2, TimeSchemeT> solver(problem);
			solver.Advance(u, pde::TimeGrid<double>::Uniform(0.0, tEnd, nSteps));
			return pde::LInfError(u.View(), exact.View());
		};

		EXPECT_GT(MeasureRate(runScheme.template operator()<pde::ImplicitEuler>(32), runScheme.template operator()<pde::ImplicitEuler>(64)), 0.95);
		EXPECT_GT(MeasureRate(runScheme.template operator()<pde::TrapezoidalRule>(16), runScheme.template operator()<pde::TrapezoidalRule>(32)), 1.95);
		EXPECT_GT(MeasureRate(runScheme.template operator()<pde::ImplicitMidpoint>(16), runScheme.template operator()<pde::ImplicitMidpoint>(32)), 1.95);
		EXPECT_GT(MeasureRate(runScheme.template operator()<pde::Bdf2>(16), runScheme.template operator()<pde::Bdf2>(32)), 1.95);
		EXPECT_GT(MeasureRate(runScheme.template operator()<pde::TrBdf2>(16), runScheme.template operator()<pde::TrBdf2>(32)), 1.95);
		EXPECT_GT(MeasureRate(runScheme.template operator()<pde::ImBdf2>(16), runScheme.template operator()<pde::ImBdf2>(32)), 1.95);
		EXPECT_GT(MeasureRate(runScheme.template operator()<pde::TrTrBdf3>(16), runScheme.template operator()<pde::TrTrBdf3>(32)), 2.95);
		EXPECT_GT(MeasureRate(runScheme.template operator()<pde::ImImBdf3>(16), runScheme.template operator()<pde::ImImBdf3>(32)), 2.95);
		EXPECT_GT(MeasureRate(runScheme.template operator()<pde::RungeKuttaGaussLegendre4>(8), runScheme.template operator()<pde::RungeKuttaGaussLegendre4>(16)), 3.95);
		EXPECT_GT(MeasureRate(runScheme.template operator()<pde::AdamsMoulton2>(16), runScheme.template operator()<pde::AdamsMoulton2>(32)), 1.95);
		EXPECT_GT(MeasureRate(runScheme.template operator()<pde::AdamsMoulton3>(32), runScheme.template operator()<pde::AdamsMoulton3>(64)), 2.95);
		EXPECT_GT(MeasureRate(runScheme.template operator()<pde::AdamsMoulton4>(32), runScheme.template operator()<pde::AdamsMoulton4>(64)), 3.9);
		EXPECT_GT(MeasureRate(runScheme.template operator()<pde::RichardsonExtrapolation2>(64), runScheme.template operator()<pde::RichardsonExtrapolation2>(128)), 1.95);
		EXPECT_GT(MeasureRate(runScheme.template operator()<pde::RichardsonExtrapolation3>(64), runScheme.template operator()<pde::RichardsonExtrapolation3>(128)), 2.95);
		// Adaptive stiff SDIRK3(2): single macro-step across tEnd = 0.4 auto-substeps to target tolerance
		EXPECT_LT(runScheme.template operator()<pde::Sdirk32Adaptive>(1), 1e-5);

		// Variable-step BDF2 check
		std::vector<double> varTimes;
		double t = 0.0;
		varTimes.push_back(t);
		for (int i = 0; i < 40; ++i)
		{
			t += (i % 2 == 0) ? 0.008 : 0.012;
			varTimes.push_back(t);
		}
		auto uVar = pde::MakeField<hostProvider>(grid, [](const double x) { return std::sin(twoPi * x); });
		pde::Solver<decltype(problem), pde::Central2, pde::Bdf2> bdf2Var(problem);
		bdf2Var.Advance(uVar, pde::TimeGrid<double>::FromTimes(varTimes));
		EXPECT_LT(pde::LInfError(uVar.View(), exact.View()), 1e-3);
	}

	TEST(SolverTests, ImplicitInhomogeneousDirichletSteadyState)
	{
		const auto grid = pde::Grid1D<double>::Uniform({ .min = 0.0, .max = 1.0, .count = 33 });
		pde::BoundarySet1D<double> bc {};
		bc.SetLow(0, pde::BoundaryCondition<double>::Dirichlet(1.0));
		bc.SetHigh(0, pde::BoundaryCondition<double>::Dirichlet(3.0));

		const pde::ParabolicPde1D<double, hostProvider> problem {
			.grid = grid,
			.diffusion = 1.0,
			.bc = bc
		};

		auto u = pde::MakeZeroField<hostProvider>(grid);
		pde::Solver<decltype(problem), pde::Central2, pde::TrBdf2> solver(problem);
		solver.Advance(u, pde::TimeGrid<double>::Uniform(0.0, 2.0, 40));

		const auto exactSteady = pde::MakeField<hostProvider>(grid, [](const double x) { return 1.0 + 2.0 * x; });
		EXPECT_LT(pde::LInfError(u.View(), exactSteady.View()), 1e-4);
	}

	TEST(SolverTests, AdvectionSpaceTimeAndWenoBurgers)
	{
		constexpr std::size_t n = 64;
		constexpr double vel = 1.0;
		constexpr double tEnd = 0.5;
		const auto grid = pde::Grid1D<double>::Periodic({ .min = 0.0, .max = 1.0, .count = n });
		const pde::AdvectionPde1D<double, hostProvider> linearProb {
			.grid = grid,
			.velocity = { vel },
			.bc = pde::BoundarySet1D<double>::Periodic()
		};
		const auto exact = pde::MakeField<hostProvider>(grid, [&](const double x) { return std::sin(twoPi * (x - vel * tEnd)); });

		// Lax-Wendroff & MacCormack 2nd order on linear advection
		auto uLw = pde::MakeField<hostProvider>(grid, [](const double x) { return std::sin(twoPi * x); });
		pde::Solver<decltype(linearProb), pde::Central2, pde::LaxWendroff> lwSolver(linearProb);
		lwSolver.Advance(uLw, pde::TimeGrid<double>::Uniform(0.0, tEnd, 64));
		EXPECT_LT(pde::LInfError(uLw.View(), exact.View()), 1e-2);

		auto uMc = pde::MakeField<hostProvider>(grid, [](const double x) { return std::sin(twoPi * x); });
		pde::Solver<decltype(linearProb), pde::Central2, pde::MacCormack> mcSolver(linearProb);
		mcSolver.Advance(uMc, pde::TimeGrid<double>::Uniform(0.0, tEnd, 64));
		EXPECT_LT(pde::LInfError(uMc.View(), exact.View()), 1e-2);

		// Leapfrog 2nd order on linear advection (non-dissipative)
		auto uLf = pde::MakeField<hostProvider>(grid, [](const double x) { return std::sin(twoPi * x); });
		pde::Solver<decltype(linearProb), pde::Central2, pde::Leapfrog> lfSolver(linearProb);
		lfSolver.Advance(uLf, pde::TimeGrid<double>::Uniform(0.0, tEnd, 64));
		EXPECT_LT(pde::LInfError(uLf.View(), exact.View()), 1e-2);

		// WENO5-Z + SSP-RK3 high-order accuracy on linear advection
		auto uWeno = pde::MakeField<hostProvider>(grid, [](const double x) { return std::sin(twoPi * x); });
		pde::Solver<decltype(linearProb), pde::Weno5Z, pde::SspRk3> wenoSolver(linearProb);
		wenoSolver.Advance(uWeno, pde::TimeGrid<double>::Uniform(0.0, tEnd, 128));
		EXPECT_LT(pde::LInfError(uWeno.View(), exact.View()), 1e-5);

		// Inviscid Burgers shock formation: WENO5-Z + SSP-RK3 remains non-oscillatory and bounded
		const pde::AdvectionPde1D<double, hostProvider, pde::AdvectionFluxType::Burgers> burgersProb {
			.grid = grid,
			.velocity = { 1.0 },
			.bc = pde::BoundarySet1D<double>::Periodic()
		};
		auto uBurgers = pde::MakeField<hostProvider>(grid, [](const double x) { return std::sin(twoPi * x); });
		pde::Solver<decltype(burgersProb), pde::Weno5Z, pde::SspRk3> burgersSolver(burgersProb);
		burgersSolver.Advance(uBurgers, pde::TimeGrid<double>::Uniform(0.0, 0.35, 160));
		double maxAbs = 0.0;
		for (std::size_t i = 0; i < n; ++i)
			maxAbs = std::max(maxAbs, std::abs(uBurgers[i]));
		EXPECT_LE(maxAbs, 1.005);
	}

	TEST(SolverTests, WaveVelocityVerletAndNewmarkBeta)
	{
		constexpr std::size_t n = 64;
		constexpr double c = 1.5;
		constexpr double tEnd = 0.8;
		const auto grid = pde::Grid1D<double>::Periodic({ .min = 0.0, .max = 1.0, .count = n });
		const pde::WavePde1D<double, hostProvider> problem {
			.grid = grid,
			.waveSpeed = c,
			.bc = pde::BoundarySet1D<double>::Periodic()
		};

		const double omega = std::sqrt(-DiscreteDiffusionEigenvalue1D(c * c, n));
		const auto exactU = pde::MakeField<hostProvider>(grid, [&](const double x)
														 { return std::sin(twoPi * x) * (std::cos(omega * tEnd) + std::sin(omega * tEnd)); });

		const auto runWave = [&]<typename TimeSchemeT>(const std::size_t nSteps) -> double
		{
			auto u = pde::MakeField<hostProvider>(grid, [](const double x) { return std::sin(twoPi * x); });
			auto v = pde::MakeField<hostProvider>(grid, [&](const double x) { return omega * std::sin(twoPi * x); });
			pde::Solver<decltype(problem), pde::Central2, TimeSchemeT> solver(problem);
			solver.Advance(u, v, pde::TimeGrid<double>::Uniform(0.0, tEnd, nSteps));
			return pde::LInfError(u.View(), exactU.View());
		};

		// Velocity-Verlet: 2nd-order convergence
		EXPECT_GT(MeasureRate(runWave.template operator()<pde::VelocityVerlet>(160), runWave.template operator()<pde::VelocityVerlet>(320)), 1.95);

		// Newmark-beta: 2nd-order convergence AND unconditionally stable at CFL > 3 (nSteps = 20 => dt = 0.04, c*dt/h = 3.84)
		EXPECT_GT(MeasureRate(runWave.template operator()<pde::NewmarkBeta>(80), runWave.template operator()<pde::NewmarkBeta>(160)), 1.95);
		EXPECT_LT(runWave.template operator()<pde::NewmarkBeta>(20), 0.35);
	}

	TEST(SolverTests, Adi2DAnd3DHeatAndFullImplicitParity)
	{
		// 2D Periodic Heat
		{
			constexpr std::size_t n = 24;
			constexpr double diff = 0.05;
			constexpr double tEnd = 0.25;
			const auto grid = pde::Grid2D<double>::Periodic(
				{ .min = 0.0, .max = 1.0, .count = n },
				{ .min = 0.0, .max = 1.0, .count = n });
			const pde::ParabolicPde2D<double, hostProvider> problem {
				.grid = grid,
				.diffusion = diff,
				.bc = pde::BoundarySet2D<double>::Periodic()
			};
			const double lambda = 2.0 * DiscreteDiffusionEigenvalue1D(diff, n);
			const auto exact = pde::MakeField<hostProvider>(grid, [&](const double x, const double y)
															{ return std::exp(lambda * tEnd) * std::sin(twoPi * x) * std::sin(twoPi * y); });

			const auto run2D = [&]<typename TimeSchemeT>(const std::size_t nSteps) -> double
			{
				auto u = pde::MakeField<hostProvider>(grid, [](const double x, const double y) { return std::sin(twoPi * x) * std::sin(twoPi * y); });
				pde::Solver<decltype(problem), pde::Central2, TimeSchemeT> solver(problem);
				solver.Advance(u, pde::TimeGrid<double>::Uniform(0.0, tEnd, nSteps));
				return pde::LInfError(u.View(), exact.View());
			};

			EXPECT_GT(MeasureRate(run2D.template operator()<pde::PeacemanRachfordAdi>(16), run2D.template operator()<pde::PeacemanRachfordAdi>(32)), 1.95);
			EXPECT_GT(MeasureRate(run2D.template operator()<pde::DouglasRachfordAdi>(16), run2D.template operator()<pde::DouglasRachfordAdi>(32)), 1.95);
			EXPECT_GT(MeasureRate(run2D.template operator()<pde::HundsdorferVerwerAdi>(16), run2D.template operator()<pde::HundsdorferVerwerAdi>(32)), 1.95);
			EXPECT_GT(MeasureRate(run2D.template operator()<pde::TrBdf2>(16), run2D.template operator()<pde::TrBdf2>(32)), 1.95);
		}

		// 3D Periodic Heat with Douglas-Rachford & Hundsdorfer-Verwer ADI
		{
			constexpr std::size_t n = 12;
			constexpr double diff = 0.04;
			constexpr double tEnd = 0.2;
			const auto grid = pde::Grid3D<double>::Periodic(
				{ .min = 0.0, .max = 1.0, .count = n },
				{ .min = 0.0, .max = 1.0, .count = n },
				{ .min = 0.0, .max = 1.0, .count = n });
			const pde::ParabolicPde3D<double, hostProvider> problem {
				.grid = grid,
				.diffusion = diff,
				.bc = pde::BoundarySet3D<double>::Periodic()
			};
			const double lambda = 3.0 * DiscreteDiffusionEigenvalue1D(diff, n);
			const auto exact = pde::MakeField<hostProvider>(grid, [&](const double x, const double y, const double z)
															{ return std::exp(lambda * tEnd) * std::sin(twoPi * x) * std::sin(twoPi * y) * std::sin(twoPi * z); });

			const auto run3D = [&]<typename TimeSchemeT>(const std::size_t nSteps) -> double
			{
				auto u = pde::MakeField<hostProvider>(grid, [](const double x, const double y, const double z)
													  { return std::sin(twoPi * x) * std::sin(twoPi * y) * std::sin(twoPi * z); });
				pde::Solver<decltype(problem), pde::Central2, TimeSchemeT> solver(problem);
				solver.Advance(u, pde::TimeGrid<double>::Uniform(0.0, tEnd, nSteps));
				return pde::LInfError(u.View(), exact.View());
			};

			EXPECT_GT(MeasureRate(run3D.template operator()<pde::DouglasRachfordAdi>(10), run3D.template operator()<pde::DouglasRachfordAdi>(20)), 1.9);
			EXPECT_GT(MeasureRate(run3D.template operator()<pde::HundsdorferVerwerAdi>(10), run3D.template operator()<pde::HundsdorferVerwerAdi>(20)), 1.9);
		}
	}

	TEST(SolverTests, ImexAdvectionDiffusion1DAnd2D)
	{
		constexpr std::size_t n = 64;
		constexpr double vel = 1.0;
		constexpr double diff = 0.02;
		constexpr double tEnd = 0.3;
		const auto grid = pde::Grid1D<double>::Periodic({ .min = 0.0, .max = 1.0, .count = n });
		const pde::AdvectionDiffusionPde1D<double, hostProvider> problem {
			.grid = grid,
			.velocity = { vel },
			.diffusion = diff,
			.bc = pde::BoundarySet1D<double>::Periodic()
		};
		const auto exact = pde::MakeField<hostProvider>(grid, [&](const double x)
														{ return std::exp(-diff * twoPi * twoPi * tEnd) * std::sin(twoPi * (x - vel * tEnd)); });

		using Space = pde::SplitSpaceScheme<pde::Weno5Z, pde::Central2>;

		auto uArk = pde::MakeField<hostProvider>(grid, [](const double x) { return std::sin(twoPi * x); });
		pde::Solver<decltype(problem), Space, pde::ImexArk2> arkSolver(problem);
		arkSolver.Advance(uArk, pde::TimeGrid<double>::Uniform(0.0, tEnd, 120));
		EXPECT_LT(pde::LInfError(uArk.View(), exact.View()), 1e-3);

		auto uSbdf = pde::MakeField<hostProvider>(grid, [](const double x) { return std::sin(twoPi * x); });
		pde::Solver<decltype(problem), Space, pde::ImexSbdf2> sbdfSolver(problem);
		sbdfSolver.Advance(uSbdf, pde::TimeGrid<double>::Uniform(0.0, tEnd, 120));
		EXPECT_LT(pde::LInfError(uSbdf.View(), exact.View()), 1e-3);
	}

	TEST(SolverTests, NonOwningPingPongViewAndFloatSupport)
	{
		constexpr std::size_t n = 16;
		const auto grid = pde::Grid2D<float>::Periodic(
			{ .min = 0.0f, .max = 1.0f, .count = n },
			{ .min = 0.0f, .max = 1.0f, .count = n });
		const pde::ParabolicPde2D<float, hostProvider> problem {
			.grid = grid,
			.diffusion = 0.05f,
			.bc = pde::BoundarySet2D<float>::Periodic()
		};

		auto bufA = pde::MakeField<hostProvider>(grid, [](const float x, const float y)
												 { return std::sin(2.0f * std::numbers::pi_v<float> * x) * std::sin(2.0f * std::numbers::pi_v<float> * y); });
		auto bufB = pde::MakeZeroField<hostProvider>(grid);

		pde::Solver<decltype(problem), pde::Central2, pde::PeacemanRachfordAdi> solver(problem);
		for (int step = 0; step < 10; ++step)
		{
			auto nextView = bufB.View();
			auto currView = bufA.View();
			solver.Step(nextView, currView, 0.01f);
			std::swap(bufA, bufB);
		}

		// Also verify Advance with observer callback
		std::size_t observedCount = 0;
		solver.Advance(bufA, pde::TimeGrid<float>::Uniform(0.0f, 0.05f, 5),
					   [&](const std::size_t /*step*/, const float /*t*/, const auto& /*view*/) { ++observedCount; });
		EXPECT_EQ(observedCount, 6U);
	}

	TEST(SolverTests, PaddedNonMultipleGrid2DAnd3D)
	{
		// n = 11 is not a multiple of 2, 4, or 8, forcing SIMD row padding on SSE2, AVX2, and AVX-512.
		constexpr std::size_t n = 11;
		constexpr double diff = 0.02;
		constexpr double tEnd = 0.05;

		// 2D periodic heat (SspRk3 + ImplicitEuler)
		{
			const auto grid = pde::Grid2D<double>::Periodic({ .min = 0.0, .max = 1.0, .count = n }, { .min = 0.0, .max = 1.0, .count = n });
			const pde::ParabolicPde2D<double, hostProvider> problem {
				.grid = grid,
				.diffusion = diff,
				.bc = pde::BoundarySet2D<double>::Periodic()
			};
			const double lambda = 2.0 * DiscreteDiffusionEigenvalue1D(diff, n);
			const auto exact = pde::MakeField<hostProvider>(grid, [&](const double x, const double y)
															{ return std::exp(lambda * tEnd) * std::sin(twoPi * x) * std::sin(twoPi * y); });

			auto uRk = pde::MakeField<hostProvider>(grid, [](const double x, const double y) { return std::sin(twoPi * x) * std::sin(twoPi * y); });
			pde::Solver<decltype(problem), pde::Central2, pde::SspRk3> rkSolver(problem);
			rkSolver.Advance(uRk, pde::TimeGrid<double>::Uniform(0.0, tEnd, 20));
			EXPECT_LT(pde::LInfError(uRk, exact), 1e-6);

			auto uImp = pde::MakeField<hostProvider>(grid, [](const double x, const double y) { return std::sin(twoPi * x) * std::sin(twoPi * y); });
			pde::Solver<decltype(problem), pde::Central2, pde::ImplicitEuler> impSolver(problem);
			impSolver.Advance(uImp, pde::TimeGrid<double>::Uniform(0.0, tEnd, 20));
			EXPECT_LT(pde::LInfError(uImp, exact), 5e-3);
		}

		// 3D periodic heat (SspRk3 + DouglasRachfordAdi)
		{
			const auto grid = pde::Grid3D<double>::Periodic({ .min = 0.0, .max = 1.0, .count = n }, { .min = 0.0, .max = 1.0, .count = n },
															{ .min = 0.0, .max = 1.0, .count = n });
			const pde::ParabolicPde3D<double, hostProvider> problem {
				.grid = grid,
				.diffusion = diff,
				.bc = pde::BoundarySet3D<double>::Periodic()
			};
			const double lambda = 3.0 * DiscreteDiffusionEigenvalue1D(diff, n);
			const auto exact = pde::MakeField<hostProvider>(grid, [&](const double x, const double y, const double z)
															{ return std::exp(lambda * tEnd) * std::sin(twoPi * x) * std::sin(twoPi * y) * std::sin(twoPi * z); });

			auto uRk = pde::MakeField<hostProvider>(grid, [](const double x, const double y, const double z)
													{ return std::sin(twoPi * x) * std::sin(twoPi * y) * std::sin(twoPi * z); });
			pde::Solver<decltype(problem), pde::Central2, pde::SspRk3> rkSolver(problem);
			rkSolver.Advance(uRk, pde::TimeGrid<double>::Uniform(0.0, tEnd, 20));
			EXPECT_LT(pde::LInfError(uRk, exact), 1e-6);

			auto uAdi = pde::MakeField<hostProvider>(grid, [](const double x, const double y, const double z)
													 { return std::sin(twoPi * x) * std::sin(twoPi * y) * std::sin(twoPi * z); });
			pde::Solver<decltype(problem), pde::Central2, pde::DouglasRachfordAdi> adiSolver(problem);
			adiSolver.Advance(uAdi, pde::TimeGrid<double>::Uniform(0.0, tEnd, 20));
			EXPECT_LT(pde::LInfError(uAdi, exact), 5e-4);
		}
	}

	TEST(SolverTests, SpaceTime2D3DOutOfPlaceWaveAndBiCgStab)
	{
		// 1. Space-time 2D & 3D (LaxFriedrichs, LaxWendroff, MacCormack)
		{
			const auto g2 = pde::Grid2D<double>::Periodic({ .min = 0.0, .max = 1.0, .count = 16 }, { .min = 0.0, .max = 1.0, .count = 16 });
			const pde::AdvectionPde2D<double, hostProvider> p2 { .grid = g2, .velocity = { 1.0, 0.5 }, .bc = pde::BoundarySet2D<double>::Periodic() };
			auto u2a = pde::MakeField<hostProvider>(g2, [](const double x, const double y) { return std::sin(twoPi * x) * std::sin(twoPi * y); });
			auto u2b = u2a;
			auto u2c = u2a;
			pde::Solver<decltype(p2), pde::Central2, pde::LaxFriedrichs>(p2).Advance(u2a, pde::TimeGrid<double>::Uniform(0.0, 0.05, 5));
			pde::Solver<decltype(p2), pde::Central2, pde::LaxWendroff>(p2).Advance(u2b, pde::TimeGrid<double>::Uniform(0.0, 0.05, 5));
			pde::Solver<decltype(p2), pde::Central2, pde::MacCormack>(p2).Advance(u2c, pde::TimeGrid<double>::Uniform(0.0, 0.05, 5));
			EXPECT_LT(pde::LInfError(u2b, u2c), 1e-12);
			EXPECT_TRUE(std::isfinite(u2a.AbsoluteMaximum()));

			const auto g3 = pde::Grid3D<double>::Periodic({ .min = 0.0, .max = 1.0, .count = 8 }, { .min = 0.0, .max = 1.0, .count = 8 },
															{ .min = 0.0, .max = 1.0, .count = 8 });
			const pde::AdvectionPde3D<double, hostProvider> p3 { .grid = g3, .velocity = { 1.0, -0.5, 0.25 }, .bc = pde::BoundarySet3D<double>::Periodic() };
			auto u3a = pde::MakeField<hostProvider>(g3, [](const double x, const double y, const double z)
													 { return std::sin(twoPi * x) * std::sin(twoPi * y) * std::sin(twoPi * z); });
			auto u3b = u3a;
			pde::Solver<decltype(p3), pde::Central2, pde::LaxFriedrichs>(p3).Advance(u3a, pde::TimeGrid<double>::Uniform(0.0, 0.02, 2));
			pde::Solver<decltype(p3), pde::Central2, pde::LaxWendroff>(p3).Advance(u3b, pde::TimeGrid<double>::Uniform(0.0, 0.02, 2));
			EXPECT_TRUE(std::isfinite(u3a.AbsoluteMaximum()));
			EXPECT_TRUE(std::isfinite(u3b.AbsoluteMaximum()));
		}

		// 2. ExplicitEulerWave + out-of-place Wave & Implicit Step(uNext, uCurr, dt)
		{
			const auto g1 = pde::Grid1D<double>::Periodic({ .min = 0.0, .max = 1.0, .count = 32 });
			const pde::WavePde1D<double, hostProvider> wp { .grid = g1, .waveSpeed = 1.0, .bc = pde::BoundarySet1D<double>::Periodic() };
			auto u0 = pde::MakeField<hostProvider>(g1, [](const double x) { return std::sin(twoPi * x); });
			auto v0 = pde::MakeZeroField<hostProvider>(g1);
			auto u1 = pde::MakeZeroField<hostProvider>(g1);
			auto v1 = pde::MakeZeroField<hostProvider>(g1);

			pde::Solver<decltype(wp), pde::Central2, pde::ExplicitEulerWave> eeWave(wp);
			eeWave.Step(u1, v1, u0, v0, 0.005);
			eeWave.Step(u1, v1, 0.005);

			pde::Solver<decltype(wp), pde::Central2, pde::VelocityVerlet> vvWave(wp);
			vvWave.Step(u1, v1, u0, v0, 0.005);
			EXPECT_TRUE(std::isfinite(u1.AbsoluteMaximum()));

			const pde::ParabolicPde1D<double, hostProvider> pp { .grid = g1, .diffusion = 0.05, .bc = pde::BoundarySet1D<double>::Periodic() };
			auto out = pde::MakeZeroField<hostProvider>(g1);
			pde::Solver<decltype(pp), pde::Central2, pde::ImplicitEuler>(pp).Step(out, u0, 0.01);
			pde::Solver<decltype(pp), pde::Central2, pde::TrapezoidalRule>(pp).Step(out, u0, 0.01);
			pde::Solver<decltype(pp), pde::Central2, pde::ImplicitMidpoint>(pp).Step(out, u0, 0.01);
			pde::Solver<decltype(pp), pde::Central2, pde::AdamsMoulton4> am4Out(pp);
			for (int s = 0; s < 4; ++s)
				am4Out.Step(out, u0, 0.01);
			pde::Solver<decltype(pp), pde::Central2, pde::Sdirk32Adaptive>(pp).Step(out, u0, 0.01);
			pde::Solver<decltype(pp), pde::Central2, pde::ExplicitEuler>(pp).Step(out, u0, 0.01);
			pde::Solver<decltype(pp), pde::Central2, pde::Rk2>(pp).Step(out, u0, 0.01);
			pde::Solver<decltype(pp), pde::Central2, pde::RungeKuttaRalston>(pp).Step(out, u0, 0.01);
			pde::Solver<decltype(pp), pde::Central2, pde::SspRk3>(pp).Step(out, u0, 0.01);
			pde::Solver<decltype(pp), pde::Central2, pde::Rk3>(pp).Step(out, u0, 0.01);
			pde::Solver<decltype(pp), pde::Central2, pde::Rk4>(pp).Step(out, u0, 0.01);
			pde::Solver<decltype(pp), pde::Central2, pde::RungeKuttaThreeEight>(pp).Step(out, u0, 0.01);
			pde::Solver<decltype(pp), pde::Central2, pde::RungeKuttaFehlberg45>(pp).Step(out, u0, 0.01);

			pde::Solver<decltype(pp), pde::Central2, pde::Leapfrog> lfOut(pp);
			lfOut.Step(out, u0, 0.01);
			lfOut.Step(out, u0, 0.01);
			pde::Solver<decltype(pp), pde::Central2, pde::AdamsBashforth2> abOut(pp);
			abOut.Step(out, u0, 0.01);
			abOut.Step(out, u0, 0.01);
			EXPECT_TRUE(std::isfinite(out.AbsoluteMaximum()));
		}

		// 3. Non-symmetric 2D AdvectionDiffusion with ImplicitEuler (BiCGSTAB) and ADI (Central2 + Upwind1)
		{
			const auto g2 = pde::Grid2D<double>::Periodic({ .min = 0.0, .max = 1.0, .count = 10 }, { .min = 0.0, .max = 1.0, .count = 10 });
			const pde::AdvectionDiffusionPde2D<double, hostProvider> ad2 {
				.grid = g2, .velocity = { 0.5, -0.3 }, .diffusion = 0.05, .bc = pde::BoundarySet2D<double>::Periodic()
			};
			auto u = pde::MakeField<hostProvider>(g2, [](const double x, const double y) { return std::sin(twoPi * x) * std::cos(twoPi * y); });
			pde::Solver<decltype(ad2), pde::SplitSpaceScheme<pde::Upwind1, pde::Central2>, pde::ImplicitEuler>(ad2).Step(u, 0.01);
			pde::Solver<decltype(ad2), pde::Central2, pde::PeacemanRachfordAdi>(ad2).Step(u, 0.01);
			pde::Solver<decltype(ad2), pde::SplitSpaceScheme<pde::Upwind1, pde::Central2>, pde::PeacemanRachfordAdi>(ad2).Step(u, 0.01);
			EXPECT_TRUE(std::isfinite(u.AbsoluteMaximum()));

			// 2D non-periodic (Dirichlet) Peaceman-Rachford ADI + 3D non-cubic Douglas-Rachford ADI
			const auto g2d = pde::Grid2D<double>::Uniform({ .min = 0.0, .max = 1.0, .count = 8 }, { .min = 0.0, .max = 1.0, .count = 8 });
			const pde::ParabolicPde2D<double, hostProvider> p2d {
				.grid = g2d, .diffusion = 0.05, .bc = pde::BoundarySet2D<double>::All(pde::BoundaryCondition<double>::Dirichlet(0.0))
			};
			auto u2d = pde::MakeField<hostProvider>(g2d, [](const double x, const double y) { return std::sin(std::numbers::pi * x) * std::sin(std::numbers::pi * y); });
			pde::Solver<decltype(p2d), pde::Central2, pde::PeacemanRachfordAdi>(p2d).Step(u2d, 0.01);
			EXPECT_TRUE(std::isfinite(u2d.AbsoluteMaximum()));

			const auto g3nc = pde::Grid3D<double>::Periodic({ .min = 0.0, .max = 1.0, .count = 6 }, { .min = 0.0, .max = 1.0, .count = 5 },
															  { .min = 0.0, .max = 1.0, .count = 7 });
			const pde::ParabolicPde3D<double, hostProvider> p3nc { .grid = g3nc, .diffusion = 0.05, .bc = pde::BoundarySet3D<double>::Periodic() };
			auto u3nc = pde::MakeField<hostProvider>(g3nc, [](const double x, const double y, const double z)
													   { return std::sin(twoPi * x) * std::sin(twoPi * y) * std::sin(twoPi * z); });
			pde::Solver<decltype(p3nc), pde::Central2, pde::DouglasRachfordAdi>(p3nc).Step(u3nc, 0.01);
			EXPECT_TRUE(std::isfinite(u3nc.AbsoluteMaximum()));
		}
	}
}	 // namespace

#include <PdeSolver/PdeSolver.h>

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <numbers>
#include <vector>

namespace
{
	constexpr double twoPi = 2.0 * std::numbers::pi;

	[[nodiscard]] double MeasureRate(const double errCoarse, const double errFine) noexcept { return std::log2(errCoarse / errFine); }

	TEST(SpaceKernelTests, DiffusionCentral2And4Order1D)
	{
		constexpr auto provider = la::host::defaultHostProvider;
		constexpr double coeff = 1.5;
		const auto bc = pde::BoundarySet1D<double>::Periodic();

		const auto runOrder = [&]<std::size_t OrderT>(const std::size_t n) -> double
		{
			const auto grid = pde::Grid1D<double>::Periodic({ .min = 0.0, .max = 1.0, .count = n });
			const auto u = pde::MakeField<provider>(grid, [](const double x) { return std::sin(twoPi * x); });
			const auto exact = pde::MakeField<provider>(grid, [](const double x) { return -coeff * twoPi * twoPi * std::sin(twoPi * x); });
			auto rhs = pde::MakeZeroField<provider>(grid);

			constexpr std::size_t ghost = (OrderT == 4) ? 2 : 1;
			std::vector<double> padded(n + 2 * ghost);
			const auto& hx = grid.Spacings(0);
			pde::host::kernel::FillGhostCells1D<double, ghost>(padded.data(), u.Data(), n, 1, hx.front(), hx.back(), bc.Low(0), bc.High(0));
			if constexpr (OrderT == 2)
				pde::host::kernel::DiffusionCentral2_1D<double>(rhs.Data(), 1, padded.data(), hx.data(), n, coeff);
			else
				pde::host::kernel::DiffusionCentral4_1D<double>(rhs.Data(), 1, padded.data(), n, hx.front(), coeff);

			return pde::LInfError(rhs.View(), exact.View());
		};

		const double e2Coarse = runOrder.template operator()<2>(64);
		const double e2Fine = runOrder.template operator()<2>(128);
		EXPECT_GT(MeasureRate(e2Coarse, e2Fine), 1.95);

		const double e4Coarse = runOrder.template operator()<4>(32);
		const double e4Fine = runOrder.template operator()<4>(64);
		EXPECT_GT(MeasureRate(e4Coarse, e4Fine), 3.95);
	}

	TEST(SpaceKernelTests, Diffusion2DAnd3DOrder)
	{
		constexpr auto provider = la::host::defaultHostProvider;
		constexpr double coeff = 0.7;

		// 2D 4th-order periodic Laplacian
		const auto bc2 = pde::BoundarySet2D<double>::Periodic();
		const auto run2D = [&](const std::size_t n) -> double
		{
			const auto grid = pde::Grid2D<double>::Periodic({ .min = 0.0, .max = 1.0, .count = n }, { .min = 0.0, .max = 1.0, .count = n });
			const auto u = pde::MakeField<provider>(grid, [](const double x, const double y) { return std::sin(twoPi * x) * std::cos(twoPi * y); });
			const auto exact =
				pde::MakeField<provider>(grid, [](const double x, const double y) { return -2.0 * coeff * twoPi * twoPi * std::sin(twoPi * x) * std::cos(twoPi * y); });
			auto rhs = pde::MakeZeroField<provider>(grid);
			std::vector<double> buf;
			pde::host::kernel::ApplyDiffusion2D<double, 4>(rhs.Data(), rhs.LeadingDimension(), u.Data(), u.LeadingDimension(), grid, coeff, bc2, buf);

			double maxErr = 0.0;
			for (std::size_t j = 0; j < n; ++j)
				for (std::size_t i = 0; i < n; ++i)
					maxErr = std::max(maxErr, std::abs(rhs(i, j) - exact(i, j)));
			return maxErr;
		};
		EXPECT_GT(MeasureRate(run2D(16), run2D(32)), 3.9);

		// 3D 2nd-order periodic Laplacian
		const auto bc3 = pde::BoundarySet3D<double>::Periodic();
		const auto run3D = [&](const std::size_t n) -> double
		{
			const auto grid =
				pde::Grid3D<double>::Periodic({ .min = 0.0, .max = 1.0, .count = n }, { .min = 0.0, .max = 1.0, .count = n }, { .min = 0.0, .max = 1.0, .count = n });
			const auto u = pde::MakeField<provider>(grid, [](const double x, const double y, const double z)
													{ return std::sin(twoPi * x) * std::sin(twoPi * y) * std::sin(twoPi * z); });
			const auto exact = pde::MakeField<provider>(grid, [](const double x, const double y, const double z)
														{ return -3.0 * coeff * twoPi * twoPi * std::sin(twoPi * x) * std::sin(twoPi * y) * std::sin(twoPi * z); });
			auto rhs = pde::MakeZeroField<provider>(grid);
			std::vector<double> buf;
			pde::host::kernel::ApplyDiffusion3D<double, 2>(rhs.Data(), rhs.StrideCol(), rhs.StrideSlice(), u.Data(), u.StrideCol(), u.StrideSlice(), grid, coeff, bc3, buf);

			double maxErr = 0.0;
			for (std::size_t k = 0; k < n; ++k)
				for (std::size_t j = 0; j < n; ++j)
					for (std::size_t i = 0; i < n; ++i)
						maxErr = std::max(maxErr, std::abs(rhs(i, j, k) - exact(i, j, k)));
			return maxErr;
		};
		EXPECT_GT(MeasureRate(run3D(12), run3D(24)), 1.9);
	}

	TEST(SpaceKernelTests, AdvectionUpwindCentralAndMusclOrder1D)
	{
		constexpr auto provider = la::host::defaultHostProvider;
		constexpr double vel = 1.3;
		const auto bc = pde::BoundarySet1D<double>::Periodic();

		const auto runScheme = [&](const std::size_t n, const int mode) -> double
		{
			const auto grid = pde::Grid1D<double>::Periodic({ .min = 0.0, .max = 1.0, .count = n });
			const auto u = pde::MakeField<provider>(grid, [](const double x) { return std::sin(twoPi * x); });
			const auto exact = pde::MakeField<provider>(grid, [](const double x) { return -vel * twoPi * std::cos(twoPi * x); });
			auto rhs = pde::MakeZeroField<provider>(grid);
			const auto& hx = grid.Spacings(0);

			if (mode == 0)
			{
				std::vector<double> pad(n + 2);
				pde::host::kernel::FillGhostCells1D<double, 1>(pad.data(), u.Data(), n, 1, hx.front(), hx.back(), bc.Low(0), bc.High(0));
				pde::host::kernel::AdvectionUpwind1_1D<double>(rhs.Data(), 1, pad.data(), hx.data(), n, vel);
			}
			else if (mode == 1)
			{
				std::vector<double> pad(n + 2);
				pde::host::kernel::FillGhostCells1D<double, 1>(pad.data(), u.Data(), n, 1, hx.front(), hx.back(), bc.Low(0), bc.High(0));
				pde::host::kernel::AdvectionCentral2_1D<double>(rhs.Data(), 1, pad.data(), hx.data(), n, vel);
			}
			else
			{
				std::vector<double> pad(n + 4);
				pde::host::kernel::FillGhostCells1D<double, 2>(pad.data(), u.Data(), n, 1, hx.front(), hx.back(), bc.Low(0), bc.High(0));
				pde::host::kernel::AdvectionMusclTvd1D<double, pde::FluxLimiter::VanLeer>(rhs.Data(), 1, pad.data(), n, hx.front(), vel);
			}
			return pde::L1Error(rhs.View(), exact.View(), grid);
		};

		EXPECT_GT(MeasureRate(runScheme(64, 0), runScheme(128, 0)), 0.95);
		EXPECT_GT(MeasureRate(runScheme(64, 1), runScheme(128, 1)), 1.95);
		EXPECT_GT(MeasureRate(runScheme(64, 2), runScheme(128, 2)), 1.85);
	}

	TEST(SpaceKernelTests, Weno3Weno5Weno9ConvergenceOrderJsAndZ)
	{
		constexpr auto provider = la::host::defaultHostProvider;
		constexpr double vel = 1.25;
		const auto bc = pde::BoundarySet1D<double>::Periodic();

		const auto runWeno = [&]<std::size_t OrderT, pde::WenoWeighting WeightingT>(const std::size_t n) -> double
		{
			constexpr std::size_t ghost = (OrderT + 1) / 2;
			const auto grid = pde::Grid1D<double>::Periodic({ .min = 0.0, .max = 1.0, .count = n });
			const auto u = pde::MakeField<provider>(grid, [](const double x) { return std::sin(twoPi * x); });
			const auto exact = pde::MakeField<provider>(grid, [](const double x) { return -vel * twoPi * std::cos(twoPi * x); });
			auto rhs = pde::MakeZeroField<provider>(grid);

			const auto& hx = grid.Spacings(0);
			std::vector<double> pad(n + 2 * ghost);
			pde::host::kernel::FillGhostCells1D<double, ghost>(pad.data(), u.Data(), n, 1, hx.front(), hx.back(), bc.Low(0), bc.High(0));
			pde::host::kernel::WenoFluxDerivative1D<double, OrderT, WeightingT>(rhs.Data(), 1, pad.data(), n, hx.front(), vel);
			return pde::LInfError(rhs.View(), exact.View());
		};

		// WENO3: exact 3rd order in L_inf on smooth non-critical profile u(x) = exp(x) (interior nodes)
		const auto runWeno3Smooth = [&]<pde::WenoWeighting WeightingT>(const std::size_t n) -> double
		{
			const auto grid = pde::Grid1D<double>::Uniform({ .min = 0.0, .max = 1.0, .count = n });
			const auto& xs = grid.Coordinates(0);
			const double h = grid.Spacings(0).front();
			std::vector<double> pad(n + 4);
			for (std::size_t i = 0; i < n + 4; ++i)
			{
				const double x = xs.front() + (static_cast<double>(i) - 2.0) * h;
				pad[i] = std::exp(x);
			}
			auto rhs = pde::MakeZeroField<provider>(grid);
			pde::host::kernel::WenoFluxDerivative1D<double, 3, WeightingT>(rhs.Data(), 1, pad.data(), n, h, vel);

			double maxErr = 0.0;
			for (std::size_t i = 0; i < n; ++i)
				maxErr = std::max(maxErr, std::abs(rhs[i] - (-vel * std::exp(xs[i]))));
			return maxErr;
		};
		EXPECT_GT(MeasureRate(runWeno3Smooth.template operator()<pde::WenoWeighting::JiangShu>(64), runWeno3Smooth.template operator()<pde::WenoWeighting::JiangShu>(128)), 2.9);
		EXPECT_GT(MeasureRate(runWeno3Smooth.template operator()<pde::WenoWeighting::Z>(64), runWeno3Smooth.template operator()<pde::WenoWeighting::Z>(128)), 2.95);

		// WENO5: 5th order (and WENO5-Z beats WENO5-JS at smooth extrema of sin(2*pi*x))
		const double w5JsCoarse = runWeno.template operator()<5, pde::WenoWeighting::JiangShu>(32);
		const double w5JsFine = runWeno.template operator()<5, pde::WenoWeighting::JiangShu>(64);
		const double w5ZCoarse = runWeno.template operator()<5, pde::WenoWeighting::Z>(32);
		const double w5ZFine = runWeno.template operator()<5, pde::WenoWeighting::Z>(64);
		EXPECT_GT(MeasureRate(w5JsCoarse, w5JsFine), 4.5);
		EXPECT_GT(MeasureRate(w5ZCoarse, w5ZFine), 4.9);
		EXPECT_LT(w5ZFine, w5JsFine);

		// WENO9: ~9th order
		const double w9JsCoarse = runWeno.template operator()<9, pde::WenoWeighting::JiangShu>(32);
		const double w9JsFine = runWeno.template operator()<9, pde::WenoWeighting::JiangShu>(64);
		const double w9ZCoarse = runWeno.template operator()<9, pde::WenoWeighting::Z>(32);
		const double w9ZFine = runWeno.template operator()<9, pde::WenoWeighting::Z>(64);
		EXPECT_GT(MeasureRate(w9JsCoarse, w9JsFine), 8.0);
		EXPECT_GT(MeasureRate(w9ZCoarse, w9ZFine), 8.5);
	}

	TEST(SpaceKernelTests, Weno5BurgersFluxDerivativeOrder)
	{
		constexpr auto provider = la::host::defaultHostProvider;
		const auto bc = pde::BoundarySet1D<double>::Periodic();

		const auto runBurgers = [&](const std::size_t n) -> double
		{
			const auto grid = pde::Grid1D<double>::Periodic({ .min = 0.0, .max = 1.0, .count = n });
			const auto u = pde::MakeField<provider>(grid, [](const double x) { return 1.5 + 0.5 * std::sin(twoPi * x); });
			const auto exact = pde::MakeField<provider>(grid, [](const double x)
														{
															const double val = 1.5 + 0.5 * std::sin(twoPi * x);
															const double duDx = 0.5 * twoPi * std::cos(twoPi * x);
															return -val * duDx;
														});
			auto rhs = pde::MakeZeroField<provider>(grid);
			const auto& hx = grid.Spacings(0);
			std::vector<double> pad(n + 6);
			pde::host::kernel::FillGhostCells1D<double, 3>(pad.data(), u.Data(), n, 1, hx.front(), hx.back(), bc.Low(0), bc.High(0));
			pde::host::kernel::WenoFluxDerivative1D<double, 5, pde::WenoWeighting::Z, pde::AdvectionFluxType::Burgers>(rhs.Data(), 1, pad.data(), n, hx.front(), 1.0);
			return pde::LInfError(rhs.View(), exact.View());
		};

		EXPECT_GT(MeasureRate(runBurgers(32), runBurgers(64)), 4.8);
	}

	TEST(SpaceKernelTests, Eno2Eno3Eno5ConvergenceOrderAndBurgers)
	{
		constexpr auto provider = la::host::defaultHostProvider;
		constexpr double vel = 1.25;
		const auto bc = pde::BoundarySet1D<double>::Periodic();

		const auto runEnoSmooth = [&]<std::size_t OrderT>(const std::size_t n, const double v) -> double
		{
			const auto grid = pde::Grid1D<double>::Uniform({ .min = 0.0, .max = 1.0, .count = n });
			const auto& xs = grid.Coordinates(0);
			const double h = grid.Spacings(0).front();
			constexpr std::size_t ghost = OrderT;
			std::vector<double> pad(n + 2 * ghost);
			for (std::size_t i = 0; i < n + 2 * ghost; ++i)
			{
				const double x = xs.front() + (static_cast<double>(i) - static_cast<double>(ghost)) * h;
				pad[i] = std::exp(x);
			}
			auto rhs = pde::MakeZeroField<provider>(grid);
			pde::host::kernel::EnoFluxDerivative1D<double, OrderT>(rhs.Data(), 1, pad.data(), n, h, v);

			double maxErr = 0.0;
			for (std::size_t i = 0; i < n; ++i)
				maxErr = std::max(maxErr, std::abs(rhs[i] - (-v * std::exp(xs[i]))));
			return maxErr;
		};

		EXPECT_GT(MeasureRate(runEnoSmooth.template operator()<2>(64, vel), runEnoSmooth.template operator()<2>(128, vel)), 1.9);
		EXPECT_GT(MeasureRate(runEnoSmooth.template operator()<3>(64, vel), runEnoSmooth.template operator()<3>(128, vel)), 2.9);
		EXPECT_GT(MeasureRate(runEnoSmooth.template operator()<5>(32, vel), runEnoSmooth.template operator()<5>(64, vel)), 4.8);
		EXPECT_GT(MeasureRate(runEnoSmooth.template operator()<3>(64, -vel), runEnoSmooth.template operator()<3>(128, -vel)), 2.9);

		const auto runEnoBurgers = [&](const std::size_t n) -> double
		{
			const auto grid = pde::Grid1D<double>::Periodic({ .min = 0.0, .max = 1.0, .count = n });
			const auto u = pde::MakeField<provider>(grid, [](const double x) { return 1.5 + 0.5 * std::sin(twoPi * x); });
			const auto exact = pde::MakeField<provider>(grid, [](const double x)
														{
															const double val = 1.5 + 0.5 * std::sin(twoPi * x);
															const double duDx = 0.5 * twoPi * std::cos(twoPi * x);
															return -val * duDx;
														});
			auto rhs = pde::MakeZeroField<provider>(grid);
			const auto& hx = grid.Spacings(0);
			std::vector<double> pad(n + 10);
			pde::host::kernel::FillGhostCells1D<double, 5>(pad.data(), u.Data(), n, 1, hx.front(), hx.back(), bc.Low(0), bc.High(0));
			pde::host::kernel::EnoFluxDerivative1D<double, 5, pde::AdvectionFluxType::Burgers>(rhs.Data(), 1, pad.data(), n, hx.front(), 1.0);
			return pde::LInfError(rhs.View(), exact.View());
		};

		EXPECT_GT(MeasureRate(runEnoBurgers(32), runEnoBurgers(64)), 4.7);
	}

	TEST(SpaceKernelTests, SparseAssemblyMatchesMatrixFree1D2D3D)
	{
		constexpr auto provider = la::host::defaultHostProvider;

		// 1D Periodic Advection-Diffusion: Tridiagonal + corners vs matrix-free
		{
			const std::size_t n = 16;
			const auto grid = pde::Grid1D<double>::Periodic({ .min = 0.0, .max = 1.0, .count = n });
			const auto bc = pde::BoundarySet1D<double>::Periodic();
			const double vel = 0.8;
			const double diff = 0.3;

			const auto u = pde::MakeField<provider>(grid, [](const double x) { return std::sin(twoPi * x) + 0.3 * std::cos(4.0 * std::numbers::pi * x); });
			auto rhsMf = pde::MakeZeroField<provider>(grid);
			const auto& hx = grid.Spacings(0);
			std::vector<double> pad(n + 2);
			pde::host::kernel::FillGhostCells1D<double, 1>(pad.data(), u.Data(), n, 1, hx.front(), hx.back(), bc.Low(0), bc.High(0));
			pde::host::kernel::DiffusionCentral2_1D<double, false>(rhsMf.Data(), 1, pad.data(), hx.data(), n, diff);
			pde::host::kernel::AdvectionCentral2_1D<double, true>(rhsMf.Data(), 1, pad.data(), hx.data(), n, vel);

			const auto op = pde::AssembleTridiagonal1D<provider, pde::Central2>(grid, vel, diff, bc);
			ASSERT_TRUE(op.isPeriodic);
			auto rhsMat = op.matrix * u;
			rhsMat[0] += op.topRight * u[n - 1];
			rhsMat[n - 1] += op.bottomLeft * u[0];

			EXPECT_LT(pde::LInfError(rhsMat.View(), rhsMf.View()), 1e-11);
		}

		// 2D Periodic Pure Diffusion: CSR vs matrix-free ApplyDiffusion2D
		{
			const std::size_t nx = 8;
			const std::size_t ny = 10;
			const auto grid = pde::Grid2D<double>::Periodic({ .min = 0.0, .max = 1.0, .count = nx }, { .min = 0.0, .max = 1.0, .count = ny });
			const auto bc = pde::BoundarySet2D<double>::Periodic();
			const double diff = 0.4;

			const auto u = pde::MakeField<provider>(grid, [](const double x, const double y) { return std::sin(twoPi * x) * std::cos(twoPi * y); });
			auto rhsMf = pde::MakeZeroField<provider>(grid);
			std::vector<double> buf;
			pde::host::kernel::ApplyDiffusion2D<double, 2>(rhsMf.Data(), rhsMf.LeadingDimension(), u.Data(), u.LeadingDimension(), grid, diff, bc, buf);

			const auto A = pde::AssembleCsr2D<provider, pde::Central2>(grid, { 0.0, 0.0 }, diff, bc);
			la::Vector<double, provider> uFlat(nx * ny);
			for (std::size_t j = 0; j < ny; ++j)
				for (std::size_t i = 0; i < nx; ++i)
					uFlat[i + j * nx] = u(i, j);
			la::Vector<double, provider> rhsCsr(nx * ny, 0.0);
			la::sparse::Dot(rhsCsr, A, uFlat);

			double maxErr = 0.0;
			for (std::size_t j = 0; j < ny; ++j)
				for (std::size_t i = 0; i < nx; ++i)
					maxErr = std::max(maxErr, std::abs(rhsCsr[i + j * nx] - rhsMf(i, j)));
			EXPECT_LT(maxErr, 1e-11);
		}

		// 3D Periodic Pure Diffusion: CSR vs matrix-free ApplyDiffusion3D
		{
			const std::size_t nx = 6;
			const std::size_t ny = 5;
			const std::size_t nz = 7;
			const auto grid = pde::Grid3D<double>::Periodic({ .min = 0.0, .max = 1.0, .count = nx }, { .min = 0.0, .max = 1.0, .count = ny },
															{ .min = 0.0, .max = 1.0, .count = nz });
			const auto bc = pde::BoundarySet3D<double>::Periodic();
			const double diff = 0.25;

			const auto u = pde::MakeField<provider>(grid, [](const double x, const double y, const double z)
													{ return std::sin(twoPi * x) * std::cos(twoPi * y) * std::sin(twoPi * z); });
			auto rhsMf = pde::MakeZeroField<provider>(grid);
			std::vector<double> buf;
			pde::host::kernel::ApplyDiffusion3D<double, 2>(rhsMf.Data(), rhsMf.StrideCol(), rhsMf.StrideSlice(), u.Data(), u.StrideCol(), u.StrideSlice(), grid, diff, bc, buf);

			const auto A = pde::AssembleCsr3D<provider, pde::Central2>(grid, { 0.0, 0.0, 0.0 }, diff, bc);
			la::Vector<double, provider> uFlat(nx * ny * nz);
			for (std::size_t k = 0; k < nz; ++k)
				for (std::size_t j = 0; j < ny; ++j)
					for (std::size_t i = 0; i < nx; ++i)
						uFlat[i + j * nx + k * nx * ny] = u(i, j, k);
			la::Vector<double, provider> rhsCsr(nx * ny * nz, 0.0);
			la::sparse::Dot(rhsCsr, A, uFlat);

			double maxErr = 0.0;
			for (std::size_t k = 0; k < nz; ++k)
				for (std::size_t j = 0; j < ny; ++j)
					for (std::size_t i = 0; i < nx; ++i)
						maxErr = std::max(maxErr, std::abs(rhsCsr[i + j * nx + k * nx * ny] - rhsMf(i, j, k)));
			EXPECT_LT(maxErr, 1e-11);
		}
	}
}	 // namespace

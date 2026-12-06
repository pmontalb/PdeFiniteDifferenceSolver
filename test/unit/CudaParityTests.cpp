#include <PdeSolver/PdeSolver.h>

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <numbers>
#include <vector>

#ifdef PDE_USE_CUDA

namespace
{
	constexpr double twoPi = 2.0 * std::numbers::pi_v<double>;
	constexpr auto hostProvider = la::host::defaultHostProvider;
	constexpr auto gpuProvider = la::Provider::Cuda;

	TEST(CudaParityTests, DiffusionNonUniform1DAnd2DAnd3D)
	{
		// 1D non-uniform grid with inhomogeneous Dirichlet BCs
		{
			constexpr std::size_t n = 33;
			std::vector<double> xs(n);
			for (std::size_t i = 0; i < n; ++i)
			{
				const double s = static_cast<double>(i) / static_cast<double>(n - 1);
				xs[i] = 0.5 * (1.0 - std::cos(std::numbers::pi_v<double> * s));
			}
			const auto grid = pde::Grid1D<double>::FromCoordinates({ xs });
			pde::BoundarySet1D<double> bc {};
			bc.SetLow(0, pde::BoundaryCondition<double>::Dirichlet(1.0));
			bc.SetHigh(0, pde::BoundaryCondition<double>::Dirichlet(2.0));

			const pde::ParabolicPde1D<double, hostProvider> hostProb { .grid = grid, .diffusion = 0.05, .bc = bc };
			const pde::ParabolicPde1D<double, gpuProvider> gpuProb { .grid = grid, .diffusion = 0.05, .bc = bc };

			auto uHost = pde::MakeField<hostProvider>(grid, [](const double x) { return 1.0 + x + 0.3 * std::sin(std::numbers::pi_v<double> * x); });
			auto uGpu = pde::MakeField<gpuProvider>(grid, [](const double x) { return 1.0 + x + 0.3 * std::sin(std::numbers::pi_v<double> * x); });

			const auto timeGrid = pde::TimeGrid<double>::Uniform(0.0, 0.01, 20);
			pde::Solver<decltype(hostProb), pde::Central2, pde::Rk4> hostSolver(hostProb);
			pde::Solver<decltype(gpuProb), pde::Central2, pde::Rk4> gpuSolver(gpuProb);
			hostSolver.Advance(uHost, timeGrid);
			gpuSolver.Advance(uGpu, timeGrid);

			la::Vector<double, hostProvider> uGpuHost(uGpu);
			EXPECT_LT(pde::LInfError(uHost.View(), uGpuHost.View()), 1e-12);
		}

		// 2D Central4 periodic diffusion (float)
		{
			constexpr std::size_t n = 32;
			const auto grid = pde::Grid2D<float>::Periodic({ .min = 0.0f, .max = 1.0f, .count = n }, { .min = 0.0f, .max = 1.0f, .count = n });
			const pde::ParabolicPde2D<float, hostProvider> hostProb { .grid = grid, .diffusion = 0.01f, .bc = pde::BoundarySet2D<float>::Periodic() };
			const pde::ParabolicPde2D<float, gpuProvider> gpuProb { .grid = grid, .diffusion = 0.01f, .bc = pde::BoundarySet2D<float>::Periodic() };

			const auto init = [](const float x, const float y)
			{ return std::sin(2.0f * std::numbers::pi_v<float> * x) * std::cos(2.0f * std::numbers::pi_v<float> * y); };
			auto uHost = pde::MakeField<hostProvider>(grid, init);
			auto uGpu = pde::MakeField<gpuProvider>(grid, init);

			const auto timeGrid = pde::TimeGrid<float>::Uniform(0.0f, 0.02f, 20);
			pde::Solver<decltype(hostProb), pde::Central4, pde::Rk4> hostSolver(hostProb);
			pde::Solver<decltype(gpuProb), pde::Central4, pde::Rk4> gpuSolver(gpuProb);
			hostSolver.Advance(uHost, timeGrid);
			gpuSolver.Advance(uGpu, timeGrid);

			la::Matrix<float, hostProvider> uGpuHost(uGpu);
			EXPECT_LT(pde::LInfError(pde::AsConstFlatVectorView<2, float, hostProvider>(uHost),
									 pde::AsConstFlatVectorView<2, float, hostProvider>(uGpuHost)),
					  1e-5f);
		}

		// 3D Central2 periodic diffusion (double)
		{
			constexpr std::size_t n = 12;
			const auto grid = pde::Grid3D<double>::Periodic({ .min = 0.0, .max = 1.0, .count = n }, { .min = 0.0, .max = 1.0, .count = n },
															{ .min = 0.0, .max = 1.0, .count = n });
			const pde::ParabolicPde3D<double, hostProvider> hostProb { .grid = grid, .diffusion = 0.02, .bc = pde::BoundarySet3D<double>::Periodic() };
			const pde::ParabolicPde3D<double, gpuProvider> gpuProb { .grid = grid, .diffusion = 0.02, .bc = pde::BoundarySet3D<double>::Periodic() };

			const auto init = [](const double x, const double y, const double z) { return std::sin(twoPi * x) * std::sin(twoPi * y) * std::sin(twoPi * z); };
			auto uHost = pde::MakeField<hostProvider>(grid, init);
			auto uGpu = pde::MakeField<gpuProvider>(grid, init);

			const auto timeGrid = pde::TimeGrid<double>::Uniform(0.0, 0.01, 10);
			pde::Solver<decltype(hostProb), pde::Central2, pde::SspRk3> hostSolver(hostProb);
			pde::Solver<decltype(gpuProb), pde::Central2, pde::SspRk3> gpuSolver(gpuProb);
			hostSolver.Advance(uHost, timeGrid);
			gpuSolver.Advance(uGpu, timeGrid);

			la::Tensor<double, hostProvider, la::TensorLayout::RowColSlice> uGpuHost(uGpu);
			EXPECT_LT(pde::LInfError(pde::AsConstFlatVectorView<3, double, hostProvider>(uHost),
									 pde::AsConstFlatVectorView<3, double, hostProvider>(uGpuHost)),
					  1e-12);
		}
	}

	TEST(CudaParityTests, AdvectionMusclAndWeno359Parity)
	{
		constexpr std::size_t n = 64;
		const auto grid = pde::Grid1D<double>::Periodic({ .min = 0.0, .max = 1.0, .count = n });
		const pde::AdvectionPde1D<double, hostProvider> hostProb { .grid = grid, .velocity = { 1.25 }, .bc = pde::BoundarySet1D<double>::Periodic() };
		const pde::AdvectionPde1D<double, gpuProvider> gpuProb { .grid = grid, .velocity = { 1.25 }, .bc = pde::BoundarySet1D<double>::Periodic() };
		const auto timeGrid = pde::TimeGrid<double>::Uniform(0.0, 0.2, 40);

		const auto checkScheme = [&]<typename SpaceSchemeT>()
		{
			auto uHost = pde::MakeField<hostProvider>(grid, [](const double x) { return std::sin(twoPi * x); });
			auto uGpu = pde::MakeField<gpuProvider>(grid, [](const double x) { return std::sin(twoPi * x); });

			pde::Solver<decltype(hostProb), SpaceSchemeT, pde::SspRk3> hostSolver(hostProb);
			pde::Solver<decltype(gpuProb), SpaceSchemeT, pde::SspRk3> gpuSolver(gpuProb);
			hostSolver.Advance(uHost, timeGrid);
			gpuSolver.Advance(uGpu, timeGrid);

			la::Vector<double, hostProvider> uGpuHost(uGpu);
			EXPECT_LT(pde::LInfError(uHost.View(), uGpuHost.View()), 1e-12);
		};

		checkScheme.template operator()<pde::Upwind1>();
		checkScheme.template operator()<pde::Central2>();
		checkScheme.template operator()<pde::MusclVanLeer>();
		checkScheme.template operator()<pde::Weno3Z>();
		checkScheme.template operator()<pde::Weno5Js>();
		checkScheme.template operator()<pde::Weno5Z>();
		checkScheme.template operator()<pde::Weno9Z>();
		checkScheme.template operator()<pde::Eno2>();
		checkScheme.template operator()<pde::Eno3>();
		checkScheme.template operator()<pde::Eno5>();
	}

	TEST(CudaParityTests, WaveVelocityVerletAndImplicit1DParity)
	{
		constexpr std::size_t n = 64;
		const auto grid = pde::Grid1D<double>::Periodic({ .min = 0.0, .max = 1.0, .count = n });

		// 1D Wave VelocityVerlet
		{
			const pde::WavePde1D<double, hostProvider> hostProb { .grid = grid, .waveSpeed = 1.5, .bc = pde::BoundarySet1D<double>::Periodic() };
			const pde::WavePde1D<double, gpuProvider> gpuProb { .grid = grid, .waveSpeed = 1.5, .bc = pde::BoundarySet1D<double>::Periodic() };

			auto uHost = pde::MakeField<hostProvider>(grid, [](const double x) { return std::sin(twoPi * x); });
			auto vHost = pde::MakeZeroField<hostProvider>(grid);
			auto uGpu = pde::MakeField<gpuProvider>(grid, [](const double x) { return std::sin(twoPi * x); });
			auto vGpu = pde::MakeZeroField<gpuProvider>(grid);

			const auto timeGrid = pde::TimeGrid<double>::Uniform(0.0, 0.25, 80);
			pde::Solver<decltype(hostProb), pde::Central2, pde::VelocityVerlet> hostSolver(hostProb);
			pde::Solver<decltype(gpuProb), pde::Central2, pde::VelocityVerlet> gpuSolver(gpuProb);
			hostSolver.Advance(uHost, vHost, timeGrid);
			gpuSolver.Advance(uGpu, vGpu, timeGrid);

			la::Vector<double, hostProvider> uGpuHost(uGpu);
			EXPECT_LT(pde::LInfError(uHost.View(), uGpuHost.View()), 1e-12);
		}

		// 1D Implicit TrBdf2 (periodic -> CyclicTridiagonalSolver on CUDA, zero D2H/H2D)
		{
			const pde::ParabolicPde1D<double, hostProvider> hostProb { .grid = grid, .diffusion = 0.1, .bc = pde::BoundarySet1D<double>::Periodic() };
			const pde::ParabolicPde1D<double, gpuProvider> gpuProb { .grid = grid, .diffusion = 0.1, .bc = pde::BoundarySet1D<double>::Periodic() };

			auto uHost = pde::MakeField<hostProvider>(grid, [](const double x) { return std::sin(twoPi * x); });
			auto uGpu = pde::MakeField<gpuProvider>(grid, [](const double x) { return std::sin(twoPi * x); });

			const auto timeGrid = pde::TimeGrid<double>::Uniform(0.0, 0.2, 20);
			pde::Solver<decltype(hostProb), pde::Central2, pde::TrBdf2> hostSolver(hostProb);
			pde::Solver<decltype(gpuProb), pde::Central2, pde::TrBdf2> gpuSolver(gpuProb);
			hostSolver.Advance(uHost, timeGrid);
			gpuSolver.Advance(uGpu, timeGrid);

			la::Vector<double, hostProvider> uGpuHost(uGpu);
			EXPECT_LT(pde::LInfError(uHost.View(), uGpuHost.View()), 1e-12);
		}
	}
}	 // namespace

#endif

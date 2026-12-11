#include <PdeSolver/All.h>

#ifdef PDE_USE_CUDA
	#include <cuda_runtime.h>
#endif

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <numbers>
#include <vector>

#ifdef PDE_USE_CUDA

namespace
{
	constexpr double twoPi = 2.0 * std::numbers::pi_v<double>;
	constexpr auto hostProvider = la::host::defaultHostDomain;
	constexpr auto gpuProvider = la::MemoryDomain::Device;

	template<typename RealT>
	[[nodiscard]] la::Vector<RealT, hostProvider> CopyVecToHost(const la::Vector<RealT, gpuProvider>& dev)
	{
		la::Vector<RealT, hostProvider> host(dev.Size());
		EXPECT_EQ(cudaMemcpy(host.Data(), dev.Data(), dev.Size() * sizeof(RealT), cudaMemcpyDeviceToHost), cudaSuccess);
		return host;
	}

	template<typename RealT>
	[[nodiscard]] la::Matrix<RealT, hostProvider> CopyMatToHost(const la::Matrix<RealT, gpuProvider>& dev)
	{
		la::Matrix<RealT, hostProvider> host(dev.Rows(), dev.Cols());
		EXPECT_EQ(cudaMemcpy2D(host.Data(), host.LeadingDimension() * sizeof(RealT), dev.Data(), dev.LeadingDimension() * sizeof(RealT),
							 dev.Rows() * sizeof(RealT), dev.Cols(), cudaMemcpyDeviceToHost),
				  cudaSuccess);
		return host;
	}

	template<typename RealT>
	[[nodiscard]] la::Tensor<RealT, hostProvider, la::TensorLayout::RowColSlice> CopyTenToHost(
		const la::Tensor<RealT, gpuProvider, la::TensorLayout::RowColSlice>& dev)
	{
		la::Tensor<RealT, hostProvider, la::TensorLayout::RowColSlice> host(dev.Rows(), dev.Cols(), dev.Slices());
		for (std::size_t s = 0; s < dev.Slices(); ++s)
		{
			auto hSlice = host.Slice(s);
			const auto dSlice = dev.Slice(s);
			EXPECT_EQ(cudaMemcpy2D(hSlice.Data(), hSlice.LeadingDimension() * sizeof(RealT), dSlice.Data(),
								 dSlice.LeadingDimension() * sizeof(RealT), dev.Rows() * sizeof(RealT), dev.Cols(), cudaMemcpyDeviceToHost),
					  cudaSuccess);
		}
		return host;
	}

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

			const auto timeGrid = pde::TimeGrid<double>::Uniform(0.0, 0.01, 200);
			pde::Solver<decltype(hostProb), pde::Central2, pde::Rk4> hostSolver(hostProb);
			pde::Solver<decltype(gpuProb), pde::Central2, pde::Rk4> gpuSolver(gpuProb);
			hostSolver.Advance(uHost, timeGrid);
			gpuSolver.Advance(uGpu, timeGrid);

			auto uGpuHost = CopyVecToHost(uGpu);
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

			auto uGpuHost = CopyMatToHost(uGpu);
			EXPECT_LT(pde::LInfError(uHost, uGpuHost), 1e-5f);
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

			auto uGpuHost = CopyTenToHost(uGpu);
			EXPECT_LT(pde::LInfError(uHost, uGpuHost), 1e-12);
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

			auto uGpuHost = CopyVecToHost(uGpu);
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

			auto uGpuHost = CopyVecToHost(uGpu);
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

			auto uGpuHost = CopyVecToHost(uGpu);
			EXPECT_LT(pde::LInfError(uHost.View(), uGpuHost.View()), 1e-12);
		}
	}

	TEST(CudaParityTests, Implicit2DQrParity)
	{
		const auto grid = pde::Grid2D<double>::Periodic({ .min = 0.0, .max = 1.0, .count = 16 }, { .min = 0.0, .max = 1.0, .count = 14 });
		const pde::ParabolicPde2D<double, hostProvider> hostProb { .grid = grid, .diffusion = 0.1, .bc = pde::BoundarySet2D<double>::Periodic() };
		const pde::ParabolicPde2D<double, gpuProvider> gpuProb { .grid = grid, .diffusion = 0.1, .bc = pde::BoundarySet2D<double>::Periodic() };

		auto uHost = pde::MakeField<hostProvider>(grid, [](const double x, const double y) { return std::sin(twoPi * x) * std::cos(twoPi * y); });
		auto uGpu = pde::MakeField<gpuProvider>(grid, [](const double x, const double y) { return std::sin(twoPi * x) * std::cos(twoPi * y); });

		const auto timeGrid = pde::TimeGrid<double>::Uniform(0.0, 0.1, 5);
		pde::Solver<decltype(hostProb), pde::Central2, pde::TrBdf2>(hostProb).Advance(uHost, timeGrid);
		pde::Solver<decltype(gpuProb), pde::Central2, pde::TrBdf2>(gpuProb).Advance(uGpu, timeGrid);

		auto uGpuHost = CopyMatToHost(uGpu);
		EXPECT_LT(pde::LInfError(uHost, uGpuHost), 1e-10);
	}

	TEST(CudaParityTests, Adi2DAnd3DParity)
	{
		// 2D Periodic Advection-Diffusion HundsdorferVerwerAdi
		{
			const auto grid = pde::Grid2D<double>::Periodic({ .min = 0.0, .max = 1.0, .count = 20 }, { .min = 0.0, .max = 1.0, .count = 18 });
			const pde::AdvectionDiffusionPde2D<double, hostProvider> hostProb {
				.grid = grid, .velocity = { 0.8, -0.5 }, .diffusion = 0.05, .bc = pde::BoundarySet2D<double>::Periodic()
			};
			const pde::AdvectionDiffusionPde2D<double, gpuProvider> gpuProb {
				.grid = grid, .velocity = { 0.8, -0.5 }, .diffusion = 0.05, .bc = pde::BoundarySet2D<double>::Periodic()
			};

			auto uHost = pde::MakeField<hostProvider>(grid, [](const double x, const double y) { return std::sin(twoPi * x) * std::cos(twoPi * y); });
			auto uGpu = pde::MakeField<gpuProvider>(grid, [](const double x, const double y) { return std::sin(twoPi * x) * std::cos(twoPi * y); });

			const auto timeGrid = pde::TimeGrid<double>::Uniform(0.0, 0.25, 10);
			pde::Solver<decltype(hostProb), pde::Central2, pde::HundsdorferVerwerAdi>(hostProb).Advance(uHost, timeGrid);
			pde::Solver<decltype(gpuProb), pde::Central2, pde::HundsdorferVerwerAdi>(gpuProb).Advance(uGpu, timeGrid);
			auto uGpuHost = CopyMatToHost(uGpu);
			EXPECT_LT(pde::LInfError(uHost, uGpuHost), 1e-12);
		}

		// 2D Dirichlet Parabolic PeacemanRachfordAdi
		{
			const auto grid = pde::Grid2D<double>::Uniform({ .min = 0.0, .max = 1.0, .count = 16 }, { .min = 0.0, .max = 1.0, .count = 14 });
			const auto bc = pde::BoundarySet2D<double>::All(pde::BoundaryCondition<double>::Dirichlet(0.0));
			const pde::ParabolicPde2D<double, hostProvider> hostProb { .grid = grid, .diffusion = 0.08, .bc = bc };
			const pde::ParabolicPde2D<double, gpuProvider> gpuProb { .grid = grid, .diffusion = 0.08, .bc = bc };

			auto uHost = pde::MakeField<hostProvider>(grid, [](const double x, const double y) { return std::sin(std::numbers::pi * x) * std::sin(std::numbers::pi * y); });
			auto uGpu = pde::MakeField<gpuProvider>(grid, [](const double x, const double y) { return std::sin(std::numbers::pi * x) * std::sin(std::numbers::pi * y); });

			const auto timeGrid = pde::TimeGrid<double>::Uniform(0.0, 0.2, 10);
			pde::Solver<decltype(hostProb), pde::Central2, pde::PeacemanRachfordAdi>(hostProb).Advance(uHost, timeGrid);
			pde::Solver<decltype(gpuProb), pde::Central2, pde::PeacemanRachfordAdi>(gpuProb).Advance(uGpu, timeGrid);
			auto uGpuHost = CopyMatToHost(uGpu);
			EXPECT_LT(pde::LInfError(uHost, uGpuHost), 1e-12);
		}

		// 3D Periodic Parabolic DouglasRachfordAdi & HundsdorferVerwerAdi
		{
			const auto grid = pde::Grid3D<double>::Periodic({ .min = 0.0, .max = 1.0, .count = 10 }, { .min = 0.0, .max = 1.0, .count = 9 },
															  { .min = 0.0, .max = 1.0, .count = 11 });
			const auto bc = pde::BoundarySet3D<double>::Periodic();
			const pde::ParabolicPde3D<double, hostProvider> hostProb { .grid = grid, .diffusion = 0.05, .bc = bc };
			const pde::ParabolicPde3D<double, gpuProvider> gpuProb { .grid = grid, .diffusion = 0.05, .bc = bc };

			auto uHost = pde::MakeField<hostProvider>(grid, [](const double x, const double y, const double z)
													  { return std::sin(twoPi * x) * std::cos(twoPi * y) * std::sin(twoPi * z); });
			auto uGpu = pde::MakeField<gpuProvider>(grid, [](const double x, const double y, const double z)
													 { return std::sin(twoPi * x) * std::cos(twoPi * y) * std::sin(twoPi * z); });

			const auto timeGrid = pde::TimeGrid<double>::Uniform(0.0, 0.15, 6);
			pde::Solver<decltype(hostProb), pde::Central2, pde::DouglasRachfordAdi>(hostProb).Advance(uHost, timeGrid);
			pde::Solver<decltype(gpuProb), pde::Central2, pde::DouglasRachfordAdi>(gpuProb).Advance(uGpu, timeGrid);
			{
				auto uGpuHost = CopyTenToHost(uGpu);
				EXPECT_LT(pde::LInfError(uHost, uGpuHost), 1e-12);
			}

			pde::Solver<decltype(hostProb), pde::Central2, pde::HundsdorferVerwerAdi>(hostProb).Advance(uHost, timeGrid);
			pde::Solver<decltype(gpuProb), pde::Central2, pde::HundsdorferVerwerAdi>(gpuProb).Advance(uGpu, timeGrid);
			{
				auto uGpuHost = CopyTenToHost(uGpu);
				EXPECT_LT(pde::LInfError(uHost, uGpuHost), 1e-12);
			}
		}
	}
}	 // namespace

#endif

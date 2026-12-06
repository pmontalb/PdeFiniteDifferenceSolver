#pragma once

#include <LinearAlgebra.h>
#include <PdeSolver/Core/BoundaryCondition.h>
#include <PdeSolver/Core/Grid.h>

#include <array>
#include <cstddef>
#include <functional>
#include <numbers>
#include <string_view>
#include <vector>

namespace viewer
{
	inline constexpr double twoPi = 2.0 * std::numbers::pi_v<double>;
	inline constexpr auto hostProvider = la::host::defaultHostProvider;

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
		DoublePeak = 3,
		WavePacket = 4,
		Triangle = 5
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
		SplitMusclCentral2 = 14,
		Eno2 = 15,
		Eno3 = 16,
		Eno5 = 17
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

	inline constexpr std::array<std::string_view, 2> fluxNames { "Linear Advection", "Inviscid Burgers" };
	inline constexpr std::array<std::string_view, 6> initNames { "Gaussian Pulse", "Sine Wave", "Step / Top-Hat", "Double Peak", "Wave Packet", "Triangle / Hat" };
	inline constexpr std::array<std::string_view, 5> bcNames { "Periodic", "Dirichlet", "Neumann", "Outflow", "Robin" };
	inline constexpr std::array<std::string_view, 3> gridSpacingNames { "Uniform", "Clustered Center", "Clustered Boundaries" };
	inline constexpr std::array<std::string_view, 3> waveV0Names { "Standing (v0 = 0)", "Traveling Right (+c)", "Traveling Left (-c)" };

	struct InitSpec
	{
		std::size_t kindIdx = static_cast<std::size_t>(InitKind::Gaussian);
		double amplitude = 1.0;
		double offset = 0.0;
		double centerX = 0.5;
		double centerY = 0.5;
		double centerZ = 0.5;
		double width = 0.12;
		double frequency = 1.0;
		double phase = 0.0;
		double separation = 0.30;
		std::size_t waveV0Mode = 0;
	};

	struct GridSpec1D
	{
		int nx = 128;
		double xMin = 0.0;
		double xMax = 1.0;
		std::size_t spacingIdx = 0;
		double stretch = 1.5;
	};

	struct GridSpec2D
	{
		int nx = 48;
		int ny = 48;
		double xMin = 0.0;
		double xMax = 1.0;
		double yMin = 0.0;
		double yMax = 1.0;
		std::size_t spacingIdx = 0;
		double stretch = 1.5;
	};

	struct BcSpec
	{
		std::size_t typeIdx = 0;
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
		InitSpec init {};
		GridSpec1D gridSpec {};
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
		InitSpec init {};
		GridSpec2D gridSpec {};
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

	struct StepperParams1D
	{
		PdeKind pdeKind = PdeKind::Heat;
		SpaceKind spaceKind = SpaceKind::Central2;
		TimeKind timeKind = TimeKind::TrBdf2;
		pde::Grid1D<double> grid {};
		pde::BoundarySet1D<double> bc {};
		double diffusion = 0.01;
		double velocity = 1.0;
		double waveSpeed = 1.0;
	};

	struct StepperParams2D
	{
		PdeKind pdeKind = PdeKind::Heat;
		SpaceKind spaceKind = SpaceKind::Central2;
		TimeKind timeKind = TimeKind::PeacemanRachfordAdi;
		pde::Grid2D<double> grid {};
		pde::BoundarySet2D<double> bc {};
		double diffusion = 0.008;
		double velX = 0.8;
		double velY = 0.5;
		double waveSpeed = 1.0;
	};

	struct StepperParams3D
	{
		TimeKind timeKind = TimeKind::DouglasRachfordAdi;
		pde::Grid3D<double> grid {};
		pde::BoundarySet3D<double> bc {};
		double diffusion = 0.02;
	};

	[[nodiscard]] std::vector<OptionItem> ValidSpaceOptions(PdeKind pdeKind);
	[[nodiscard]] std::vector<OptionItem> ValidTimeOptions(PdeKind pdeKind, SpaceKind spaceKind, std::size_t dim);

	[[nodiscard]] std::function<void(double)> BuildStepper1D(const StepperParams1D& params, la::Vector<double, hostProvider>& u,
															 la::Vector<double, hostProvider>& v);

	[[nodiscard]] std::function<void(double)> BuildStepper2D(const StepperParams2D& params, la::Matrix<double, hostProvider>& u,
															 la::Matrix<double, hostProvider>& v);

	[[nodiscard]] std::function<void(double)> BuildStepper3D(const StepperParams3D& params, la::Tensor<double, hostProvider, la::TensorLayout::RowColSlice>& u,
															 la::Tensor<double, hostProvider, la::TensorLayout::RowColSlice>& dummyV);
}	 // namespace viewer

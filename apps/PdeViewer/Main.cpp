#include "ConvergenceStudy.h"
#include "ViewerTypes.h"

#include <ImVis/ImVis.h>
#include <PdeSolver/Core/Diagnostics.h>
#include <PdeSolver/Core/FieldTypes.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <filesystem>
#include <format>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace
{
	using namespace viewer;

	[[nodiscard]] std::vector<double> BuildAxisCoords(const double minVal, const double maxVal, const std::size_t count, const bool periodic,
													  const std::size_t spacingIdx, const double stretch)
	{
		const double hi = std::max(maxVal, minVal + 0.1);
		const double len = hi - minVal;
		std::vector<double> coords(count);
		if (periodic || spacingIdx == 0 || count < 3)
		{
			const double denom = static_cast<double>(periodic ? count : (count - 1));
			for (std::size_t i = 0; i < count; ++i)
				coords[i] = minVal + len * (static_cast<double>(i) / denom);
			if (!periodic)
				coords[count - 1] = hi;
			return coords;
		}

		const double s = std::max(0.1, stretch);
		for (std::size_t i = 0; i < count; ++i)
		{
			const double xi = static_cast<double>(i) / static_cast<double>(count - 1);
			double mapped = xi;
			if (spacingIdx == 1)
			{
				const double t = 2.0 * xi - 1.0;
				mapped = 0.5 * (1.0 + std::sinh(s * t) / std::sinh(s));
			}
			else
			{
				const double t = 2.0 * xi - 1.0;
				mapped = 0.5 * (1.0 + std::tanh(s * t) / std::tanh(s));
			}
			coords[i] = minVal + len * mapped;
		}
		coords[0] = minVal;
		coords[count - 1] = hi;
		return coords;
	}

	[[nodiscard]] double EvalInit1D(const InitSpec& spec, const double x, const double xMin, const double xMax) noexcept
	{
		const double len = std::max(0.1, xMax - xMin);
		const double u = (x - xMin) / len;
		const double sigma = std::max(0.01, spec.width);
		const auto kind = static_cast<InitKind>(spec.kindIdx);
		double val = 0.0;
		switch (kind)
		{
			case InitKind::Gaussian:
			{
				const double dx = (u - spec.centerX) / sigma;
				val = std::exp(-dx * dx);
				break;
			}
			case InitKind::Sine: val = std::sin(twoPi * spec.frequency * u + spec.phase); break;
			case InitKind::Step: val = (std::abs(u - spec.centerX) <= spec.width) ? 1.0 : 0.0; break;
			case InitKind::DoublePeak:
			{
				const double c1 = spec.centerX - 0.5 * spec.separation;
				const double c2 = spec.centerX + 0.5 * spec.separation;
				const double d1 = (u - c1) / sigma;
				const double d2 = (u - c2) / sigma;
				val = std::exp(-d1 * d1) - 0.7 * std::exp(-d2 * d2);
				break;
			}
			case InitKind::WavePacket:
			{
				const double dx = (u - spec.centerX) / sigma;
				val = std::exp(-dx * dx) * std::cos(twoPi * spec.frequency * (u - spec.centerX) + spec.phase);
				break;
			}
			case InitKind::Triangle:
			default: val = std::max(0.0, 1.0 - std::abs(u - spec.centerX) / sigma); break;
		}
		return spec.offset + spec.amplitude * val;
	}

	[[nodiscard]] double EvalInit2D(const InitSpec& spec, const double x, const double y, const double xMin, const double xMax, const double yMin,
									const double yMax) noexcept
	{
		const double ux = (x - xMin) / std::max(0.1, xMax - xMin);
		const double uy = (y - yMin) / std::max(0.1, yMax - yMin);
		const double sigma = std::max(0.01, spec.width);
		const auto kind = static_cast<InitKind>(spec.kindIdx);
		double val = 0.0;
		switch (kind)
		{
			case InitKind::Gaussian:
			{
				const double dx = (ux - spec.centerX) / sigma;
				const double dy = (uy - spec.centerY) / sigma;
				val = std::exp(-(dx * dx + dy * dy));
				break;
			}
			case InitKind::Sine: val = std::sin(twoPi * spec.frequency * ux + spec.phase) * std::sin(twoPi * spec.frequency * uy + spec.phase); break;
			case InitKind::Step: val = (std::abs(ux - spec.centerX) <= spec.width && std::abs(uy - spec.centerY) <= spec.width) ? 1.0 : 0.0; break;
			case InitKind::DoublePeak:
			{
				const double c1 = spec.centerX - 0.5 * spec.separation;
				const double c2 = spec.centerX + 0.5 * spec.separation;
				const double d1x = (ux - c1) / sigma;
				const double d2x = (ux - c2) / sigma;
				const double dy = (uy - spec.centerY) / sigma;
				val = std::exp(-(d1x * d1x + dy * dy)) - 0.6 * std::exp(-(d2x * d2x + dy * dy));
				break;
			}
			case InitKind::WavePacket:
			{
				const double dx = (ux - spec.centerX) / sigma;
				const double dy = (uy - spec.centerY) / sigma;
				val = std::exp(-(dx * dx + dy * dy)) * std::cos(twoPi * spec.frequency * (ux - spec.centerX) + spec.phase);
				break;
			}
			case InitKind::Triangle:
			default:
			{
				const double r = std::hypot(ux - spec.centerX, uy - spec.centerY);
				val = std::max(0.0, 1.0 - r / sigma);
				break;
			}
		}
		return spec.offset + spec.amplitude * val;
	}

	[[nodiscard]] double EvalInit3D(const InitSpec& spec, const double x, const double y, const double z, const double boxLen) noexcept
	{
		const double invL = 1.0 / std::max(0.1, boxLen);
		const double ux = x * invL;
		const double uy = y * invL;
		const double uz = z * invL;
		const double sigma = std::max(0.02, spec.width);
		const auto kind = static_cast<InitKind>(spec.kindIdx);
		double val = 0.0;
		switch (kind)
		{
			case InitKind::Gaussian:
			{
				const double dx = (ux - spec.centerX) / sigma;
				const double dy = (uy - spec.centerY) / sigma;
				const double dz = (uz - spec.centerZ) / sigma;
				val = std::exp(-(dx * dx + dy * dy + dz * dz));
				break;
			}
			case InitKind::Sine:
				val = std::sin(twoPi * spec.frequency * ux + spec.phase) * std::sin(twoPi * spec.frequency * uy + spec.phase)
					* std::sin(twoPi * spec.frequency * uz + spec.phase);
				break;
			case InitKind::Step:
				val = (std::abs(ux - spec.centerX) <= spec.width && std::abs(uy - spec.centerY) <= spec.width && std::abs(uz - spec.centerZ) <= spec.width) ? 1.0
																																							: 0.0;
				break;
			case InitKind::DoublePeak:
			{
				const double c1 = spec.centerX - 0.5 * spec.separation;
				const double c2 = spec.centerX + 0.5 * spec.separation;
				const double d1x = (ux - c1) / sigma;
				const double d2x = (ux - c2) / sigma;
				const double dy = (uy - spec.centerY) / sigma;
				const double dz = (uz - spec.centerZ) / sigma;
				val = std::exp(-(d1x * d1x + dy * dy + dz * dz)) + 0.8 * std::exp(-(d2x * d2x + dy * dy + dz * dz));
				break;
			}
			case InitKind::WavePacket:
			{
				const double dx = (ux - spec.centerX) / sigma;
				const double dy = (uy - spec.centerY) / sigma;
				const double dz = (uz - spec.centerZ) / sigma;
				val = std::exp(-(dx * dx + dy * dy + dz * dz)) * std::cos(twoPi * spec.frequency * (ux - spec.centerX) + spec.phase);
				break;
			}
			case InitKind::Triangle:
			default:
			{
				const double r = std::sqrt((ux - spec.centerX) * (ux - spec.centerX) + (uy - spec.centerY) * (uy - spec.centerY)
										   + (uz - spec.centerZ) * (uz - spec.centerZ));
				val = std::max(0.0, 1.0 - r / sigma);
				break;
			}
		}
		return spec.offset + spec.amplitude * val;
	}

	bool RenderInitControls(std::string_view tag, InitSpec& spec, const int dims, const bool isWave)
	{
		bool changed = false;
		if (ImVis::Combo(std::format("Init##{}", tag), spec.kindIdx, initNames))
			changed = true;
		if (ImVis::Slider(std::format("Amplitude##{}", tag), spec.amplitude, -2.0, 2.0))
			changed = true;
		if (ImVis::Slider(std::format("Offset##{}", tag), spec.offset, -1.0, 1.0))
			changed = true;

		const auto kind = static_cast<InitKind>(spec.kindIdx);
		if (kind != InitKind::Sine)
		{
			if (ImVis::Slider(std::format("Center X##{}", tag), spec.centerX, 0.1, 0.9))
				changed = true;
			if (dims >= 2 && ImVis::Slider(std::format("Center Y##{}", tag), spec.centerY, 0.1, 0.9))
				changed = true;
			if (dims >= 3 && ImVis::Slider(std::format("Center Z##{}", tag), spec.centerZ, 0.1, 0.9))
				changed = true;
			if (ImVis::Slider(std::format("Width##{}", tag), spec.width, 0.02, 0.40))
				changed = true;
		}
		if (kind == InitKind::DoublePeak)
		{
			if (ImVis::Slider(std::format("Peak Sep##{}", tag), spec.separation, 0.05, 0.60))
				changed = true;
		}
		if (kind == InitKind::Sine || kind == InitKind::WavePacket)
		{
			if (ImVis::Slider(std::format("Freq k##{}", tag), spec.frequency, 0.5, 8.0))
				changed = true;
			if (ImVis::Slider(std::format("Phase##{}", tag), spec.phase, -3.14159, 3.14159))
				changed = true;
		}
		if (isWave)
		{
			if (ImVis::Combo(std::format("Init Vel v0##{}", tag), spec.waveV0Mode, waveV0Names))
				changed = true;
		}
		return changed;
	}

	bool RenderGridControls1D(std::string_view tag, GridSpec1D& gs, const bool isPeriodic)
	{
		bool changed = false;
		if (ImVis::Slider(std::format("Grid Nx##{}", tag), gs.nx, 16, 512))
			changed = true;
		if (ImVis::Slider(std::format("X Min##{}", tag), gs.xMin, -2.0, 1.5))
		{
			if (gs.xMax < gs.xMin + 0.2)
				gs.xMax = gs.xMin + 0.2;
			changed = true;
		}
		if (ImVis::Slider(std::format("X Max##{}", tag), gs.xMax, -1.5, 4.0))
		{
			if (gs.xMin > gs.xMax - 0.2)
				gs.xMin = gs.xMax - 0.2;
			changed = true;
		}
		if (!isPeriodic)
		{
			if (ImVis::Combo(std::format("Spacing##{}", tag), gs.spacingIdx, gridSpacingNames))
				changed = true;
			if (gs.spacingIdx != 0 && ImVis::Slider(std::format("Stretch##{}", tag), gs.stretch, 0.2, 4.0))
				changed = true;
		}
		return changed;
	}

	bool RenderGridControls2D(std::string_view tag, GridSpec2D& gs, const bool isPeriodic)
	{
		bool changed = false;
		if (ImVis::Slider(std::format("Grid Nx##2D_{}", tag), gs.nx, 16, 160))
			changed = true;
		if (ImVis::Slider(std::format("Grid Ny##2D_{}", tag), gs.ny, 16, 160))
			changed = true;
		if (ImVis::Slider(std::format("X Min##2D_{}", tag), gs.xMin, -2.0, 1.5))
		{
			if (gs.xMax < gs.xMin + 0.2)
				gs.xMax = gs.xMin + 0.2;
			changed = true;
		}
		if (ImVis::Slider(std::format("X Max##2D_{}", tag), gs.xMax, -1.5, 4.0))
		{
			if (gs.xMin > gs.xMax - 0.2)
				gs.xMin = gs.xMax - 0.2;
			changed = true;
		}
		if (ImVis::Slider(std::format("Y Min##2D_{}", tag), gs.yMin, -2.0, 1.5))
		{
			if (gs.yMax < gs.yMin + 0.2)
				gs.yMax = gs.yMin + 0.2;
			changed = true;
		}
		if (ImVis::Slider(std::format("Y Max##2D_{}", tag), gs.yMax, -1.5, 4.0))
		{
			if (gs.yMin > gs.yMax - 0.2)
				gs.yMin = gs.yMax - 0.2;
			changed = true;
		}
		if (!isPeriodic)
		{
			if (ImVis::Combo(std::format("Spacing##2D_{}", tag), gs.spacingIdx, gridSpacingNames))
				changed = true;
			if (gs.spacingIdx != 0 && ImVis::Slider(std::format("Stretch##2D_{}", tag), gs.stretch, 0.2, 4.0))
				changed = true;
		}
		return changed;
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
			const auto nx = static_cast<std::size_t>(std::clamp(cfg.gridSpec.nx, 8, 2048));
			const bool isPer = (cfg.bcLow.typeIdx == 0 && cfg.bcHigh.typeIdx == 0);
			auto xCoords = BuildAxisCoords(cfg.gridSpec.xMin, cfg.gridSpec.xMax, nx, isPer, cfg.gridSpec.spacingIdx, cfg.gridSpec.stretch);
			grid = pde::Grid1D<double>::FromCoordinates({ std::move(xCoords) });

			const double xMin = cfg.gridSpec.xMin;
			const double xMax = std::max(cfg.gridSpec.xMax, xMin + 0.1);
			u = pde::MakeField<hostProvider>(grid, [&](const double x) { return EvalInit1D(cfg.init, x, xMin, xMax); });
			if (cfg.pdeKind == PdeKind::Wave && cfg.init.waveV0Mode != 0)
			{
				const double sign = (cfg.init.waveV0Mode == 1) ? -cfg.waveSpeed : cfg.waveSpeed;
				const double eps = 1e-5 * (xMax - xMin);
				v = pde::MakeField<hostProvider>(grid, [&](const double x)
				{
					const double duDx = (EvalInit1D(cfg.init, x + eps, xMin, xMax) - EvalInit1D(cfg.init, x - eps, xMin, xMax)) / (2.0 * eps);
					return sign * duDx;
				});
			}
			else
			{
				v = pde::MakeZeroField<hostProvider>(grid);
			}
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

			stepFn = BuildStepper1D({ .pdeKind = cfg.pdeKind,
									  .spaceKind = spaceKind,
									  .timeKind = timeKind,
									  .grid = grid,
									  .bc = bc,
									  .diffusion = cfg.diffusion,
									  .velocity = cfg.velocity,
									  .waveSpeed = cfg.waveSpeed },
									u, v);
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
		std::size_t nx = 48;
		std::size_t ny = 48;
		double time = 0.0;
		std::size_t steps = 0;
		pde::Grid2D<double> grid {};
		la::Matrix<double, hostProvider> u {};
		la::Matrix<double, hostProvider> v {};
		la::RowWiseMatrix<double, hostProvider> displayMat {};
		std::function<void(double)> stepFn {};

		void SyncDisplay() noexcept
		{
			if (displayMat.Rows() != ny || displayMat.Cols() != nx)
				displayMat = la::RowWiseMatrix<double, hostProvider>(ny, nx);
			for (std::size_t j = 0; j < ny; ++j)
				for (std::size_t i = 0; i < nx; ++i)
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
			nx = static_cast<std::size_t>(std::clamp(cfg.gridSpec.nx, 8, 256));
			ny = static_cast<std::size_t>(std::clamp(cfg.gridSpec.ny, 8, 256));
			const bool perX = (cfg.bcLowX.typeIdx == 0 && cfg.bcHighX.typeIdx == 0);
			const bool perY = (cfg.bcLowY.typeIdx == 0 && cfg.bcHighY.typeIdx == 0);
			auto xCoords = BuildAxisCoords(cfg.gridSpec.xMin, cfg.gridSpec.xMax, nx, perX, cfg.gridSpec.spacingIdx, cfg.gridSpec.stretch);
			auto yCoords = BuildAxisCoords(cfg.gridSpec.yMin, cfg.gridSpec.yMax, ny, perY, cfg.gridSpec.spacingIdx, cfg.gridSpec.stretch);
			grid = pde::Grid2D<double>::FromCoordinates({ std::move(xCoords), std::move(yCoords) });

			const double xMin = cfg.gridSpec.xMin;
			const double xMax = std::max(cfg.gridSpec.xMax, xMin + 0.1);
			const double yMin = cfg.gridSpec.yMin;
			const double yMax = std::max(cfg.gridSpec.yMax, yMin + 0.1);
			u = pde::MakeField<hostProvider>(grid, [&](const double x, const double y) { return EvalInit2D(cfg.init, x, y, xMin, xMax, yMin, yMax); });
			if (cfg.pdeKind == PdeKind::Wave && cfg.init.waveV0Mode != 0)
			{
				const double sign = (cfg.init.waveV0Mode == 1) ? -cfg.waveSpeed : cfg.waveSpeed;
				const double eps = 1e-5 * (xMax - xMin);
				v = pde::MakeField<hostProvider>(grid, [&](const double x, const double y)
				{
					const double duDx = (EvalInit2D(cfg.init, x + eps, y, xMin, xMax, yMin, yMax) - EvalInit2D(cfg.init, x - eps, y, xMin, xMax, yMin, yMax))
									  / (2.0 * eps);
					return sign * duDx;
				});
			}
			else
			{
				v = pde::MakeZeroField<hostProvider>(grid);
			}
			SyncDisplay();

			const auto spaceOpts = ValidSpaceOptions(cfg.pdeKind);
			if (cfg.spaceChoice >= spaceOpts.size())
				cfg.spaceChoice = 0;
			const auto spaceKind = static_cast<SpaceKind>(spaceOpts[cfg.spaceChoice].kind);

			const auto timeOpts = ValidTimeOptions(cfg.pdeKind, spaceKind, 2);
			if (cfg.timeChoice >= timeOpts.size())
				cfg.timeChoice = 0;
			const auto timeKind = static_cast<TimeKind>(timeOpts[cfg.timeChoice].kind);

			stepFn = BuildStepper2D({ .pdeKind = cfg.pdeKind,
									  .spaceKind = spaceKind,
									  .timeKind = timeKind,
									  .grid = grid,
									  .bc = BuildBc(),
									  .diffusion = cfg.diffusion,
									  .velX = cfg.velX,
									  .velY = cfg.velY,
									  .waveSpeed = cfg.waveSpeed },
									u, v);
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
		int nGrid = 22;
		double boxLen = 1.0;
		InitSpec init { .kindIdx = static_cast<std::size_t>(InitKind::DoublePeak), .width = 0.15, .separation = 0.30 };
		std::size_t n = 22;
		std::size_t timeIdx = 0;
		std::size_t bcTypeIdx = 0;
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
			n = static_cast<std::size_t>(std::clamp(nGrid, 8, 48));
			const double len = std::max(0.2, boxLen);
			grid = (bcTypeIdx == 0)
					 ? pde::Grid3D<double>::Periodic({ .min = 0.0, .max = len, .count = n }, { .min = 0.0, .max = len, .count = n },
													 { .min = 0.0, .max = len, .count = n })
					 : pde::Grid3D<double>::Uniform({ .min = 0.0, .max = len, .count = n }, { .min = 0.0, .max = len, .count = n },
													{ .min = 0.0, .max = len, .count = n });

			const auto bc = (bcTypeIdx == 0)
							  ? pde::BoundarySet3D<double>::Periodic()
							  : pde::BoundarySet3D<double>::All(bcTypeIdx == 1 ? pde::BoundaryCondition<double>::Dirichlet(0.0)
																			   : pde::BoundaryCondition<double>::Neumann(0.0));

			u = pde::MakeField<hostProvider>(grid, [&](const double x, const double y, const double z) { return EvalInit3D(init, x, y, z, len); });
			SyncVolume();

			const TimeKind tk = (timeIdx == 0) ? TimeKind::DouglasRachfordAdi : ((timeIdx == 1) ? TimeKind::HundsdorferVerwerAdi : TimeKind::Rk4);
			stepFn = BuildStepper3D({ .timeKind = tk, .grid = grid, .bc = bc, .diffusion = diffusion }, u, dummyV);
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
			diffMat = la::RowWiseMatrix<double, hostProvider>(a.ny, a.nx);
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

		ImVis::SeparatorText(std::format("Grid ({})", tag));
		const bool isPer = (cfg.bcLow.typeIdx == 0 && cfg.bcHigh.typeIdx == 0);
		if (RenderGridControls1D(tag, cfg.gridSpec, isPer))
			changed = true;

		ImVis::SeparatorText(std::format("Initial Condition ({})", tag));
		if (RenderInitControls(tag, cfg.init, 1, cfg.pdeKind == PdeKind::Wave))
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

		ImVis::SeparatorText(std::format("Grid ({})", tag));
		const bool isPer = (cfg.bcLowX.typeIdx == 0 && cfg.bcHighX.typeIdx == 0 && cfg.bcLowY.typeIdx == 0 && cfg.bcHighY.typeIdx == 0);
		if (RenderGridControls2D(tag, cfg.gridSpec, isPer))
			changed = true;

		ImVis::SeparatorText(std::format("Initial Condition ({})", tag));
		if (RenderInitControls(std::format("2D_{}", tag), cfg.init, 2, cfg.pdeKind == PdeKind::Wave))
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
		for (std::size_t i = 0; i < uA.size(); ++i)
		{
			uA[i] = pair.a.u[i];
			u0A[i] = pair.a.u0[i];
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
			std::vector<double> uB(pair.b.u.Size());
			for (std::size_t i = 0; i < uB.size(); ++i)
				uB[i] = pair.b.u[i];

			const bool sameGrid = (pair.a.u.Size() == pair.b.u.Size());
			if (sameGrid)
			{
				const double lInf = pde::LInfError(pair.a.u.View(), pair.b.u.View());
				const double l2 = pde::L2Error(pair.a.u.View(), pair.b.u.View(), pair.a.grid);
				ImVis::Text(std::format("Setup A vs B Difference:   L_inf = {:.3e}    L_2 = {:.3e}", lInf, l2));
			}
			else
			{
				ImVis::Text(std::format("Setup A (Nx={}) vs Setup B (Nx={}) — different grid sizes", pair.a.u.Size(), pair.b.u.Size()));
			}

			const float topH = sameGrid ? std::max(200.0f, (avail.y - 34.0f) * 0.65f) : std::max(200.0f, avail.y - 30.0f);
			const float botH = std::max(140.0f, avail.y - topH - 34.0f);

			ImVis::Plot2D(std::format("Setup A vs Setup B##Overlay_{}", tag), { .size = { avail.x, topH } }, [&](ImVis::Axes2D& ax)
			{
				ax.XLabel("x").YLabel("u(x, t)").Legend(ImVis::LegendLocation::NorthEast);
				ax.Plot(xsA, u0A, "--C7", { .label = "u(x, 0)" });
				ax.Plot(xsB, uB, "-C1", { .label = "Setup B", .lineWidth = 1.8f });
				ax.Plot(xsA, uA, "-C0", { .label = "Setup A", .lineWidth = 2.6f });
			});

			if (sameGrid)
			{
				std::vector<double> diffAB(uA.size());
				for (std::size_t i = 0; i < uA.size(); ++i)
					diffAB[i] = uA[i] - uB[i];
				ImVis::Plot2D(std::format("Difference (u_A - u_B)##Diff_{}", tag), { .size = { avail.x, botH } }, [&](ImVis::Axes2D& ax)
				{
					ax.XLabel("x").YLabel("u_A - u_B");
					ax.Plot(xsA, diffAB, "-C3", { .label = "u_A - u_B", .lineWidth = 1.8f });
				});
			}
		}
	}

	void RenderView2D(std::string_view tag, Pair2D& pair, const ImVis::Colormap cmap, const bool showContours)
	{
		const ImVis::Vec2 avail = ImVis::GetContentRegionAvail();
		const double ax0 = pair.a.cfg.gridSpec.xMin;
		const double ax1 = std::max(pair.a.cfg.gridSpec.xMax, ax0 + 0.1);
		const double ay0 = pair.a.cfg.gridSpec.yMin;
		const double ay1 = std::max(pair.a.cfg.gridSpec.yMax, ay0 + 0.1);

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
								  ax.Imagesc(pair.a.displayMat, std::format("TexA_{}", tag), { ax0, ax1 }, { ay0, ay1 }, -1.0, 1.0, cmap, showContours,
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
								  ax.Surf(pair.a.displayMat, { .domainX = { ax0, ax1 }, .domainY = { ay0, ay1 }, .wireframe = false, .showEdges = false,
															   .floorContours = showContours });
							  });
			});
		}
		else
		{
			const double bx0 = pair.b.cfg.gridSpec.xMin;
			const double bx1 = std::max(pair.b.cfg.gridSpec.xMax, bx0 + 0.1);
			const double by0 = pair.b.cfg.gridSpec.yMin;
			const double by1 = std::max(pair.b.cfg.gridSpec.yMax, by0 + 0.1);
			const bool sameGrid = (pair.a.nx == pair.b.nx && pair.a.ny == pair.b.ny);

			double maxDiff = 0.0;
			if (sameGrid)
			{
				if (pair.diffMat.Rows() != pair.a.ny || pair.diffMat.Cols() != pair.a.nx)
					pair.diffMat = la::RowWiseMatrix<double, hostProvider>(pair.a.ny, pair.a.nx);
				double sumSqDiff = 0.0;
				for (std::size_t j = 0; j < pair.a.ny; ++j)
				{
					for (std::size_t i = 0; i < pair.a.nx; ++i)
					{
						const double d = std::abs(pair.a.displayMat(j, i) - pair.b.displayMat(j, i));
						pair.diffMat(j, i) = d;
						maxDiff = std::max(maxDiff, d);
						sumSqDiff += d * d;
					}
				}
				const double l2Diff = std::sqrt(sumSqDiff / static_cast<double>(pair.a.nx * pair.a.ny));
				ImVis::Text(std::format("Setup A vs B Difference:   L_inf = {:.3e}    L_2 = {:.3e}", maxDiff, l2Diff));
			}
			else
			{
				ImVis::Text(std::format("Setup A ({}x{}) vs Setup B ({}x{}) — different grid sizes", pair.a.nx, pair.a.ny, pair.b.nx, pair.b.ny));
			}

			const int numCols = sameGrid ? 3 : 2;
			const float colW = std::max(220.0f, (avail.x - 24.0f) / static_cast<float>(numCols));
			const float plotH = std::max(220.0f, avail.y - 28.0f);
			ImVis::Table(std::format("TblCmp_{}", tag), numCols, { .rowBg = false, .borders = false }, [&](const ImVis::TableScope& t)
			{
				t.NextRow();
				t.NextColumn();
				ImVis::Plot2D(std::format("Setup A##CmpA_{}", tag), { .size = { colW, plotH }, .equalAspect = true, .colormap = cmap }, [&](ImVis::Axes2D& ax)
				{
					ax.XLabel("x").YLabel("y");
					ax.Imagesc(pair.a.displayMat, std::format("TexCmpA_{}", tag), { ax0, ax1 }, { ay0, ay1 }, -1.0, 1.0, cmap, showContours,
							   ImVis::RenderBackend::GpuShader);
				});
				t.NextColumn();
				ImVis::Plot2D(std::format("Setup B##CmpB_{}", tag), { .size = { colW, plotH }, .equalAspect = true, .colormap = cmap }, [&](ImVis::Axes2D& ax)
				{
					ax.XLabel("x").YLabel("y");
					ax.Imagesc(pair.b.displayMat, std::format("TexCmpB_{}", tag), { bx0, bx1 }, { by0, by1 }, -1.0, 1.0, cmap, showContours,
							   ImVis::RenderBackend::GpuShader);
				});
				if (sameGrid)
				{
					t.NextColumn();
					const double diffScale = std::max(maxDiff, 1e-6);
					ImVis::Plot2D(std::format("|u_A - u_B|##CmpD_{}", tag), { .size = { colW, plotH }, .equalAspect = true, .colormap = ImVis::Colormap::Hot },
								  [&](ImVis::Axes2D& ax)
								  {
									  ax.XLabel("x").YLabel("y");
									  ax.Imagesc(pair.diffMat, std::format("TexCmpD_{}", tag), { ax0, ax1 }, { ay0, ay1 }, 0.0, diffScale, ImVis::Colormap::Hot,
												 false, ImVis::RenderBackend::GpuShader);
								  });
				}
			});
		}
	}
}	 // namespace

int main(const int argc, char** const argv)
{
	bool captureDocs = false;
	bool captureGifs = false;
	std::filesystem::path captureDir = "docs/images";
	for (int i = 1; i < argc; ++i)
	{
		const std::string_view arg(argv[i]);
		if (arg == "--capture-docs")
		{
			captureDocs = true;
			if (i + 1 < argc && argv[i + 1][0] != '-')
				captureDir = argv[++i];
		}
		else if (arg == "--capture-gifs")
		{
			captureGifs = true;
			if (i + 1 < argc && argv[i + 1][0] != '-')
				captureDir = argv[++i];
		}
	}

	const bool offscreenCapture = captureDocs || captureGifs;
	if (offscreenCapture)
		std::filesystem::create_directories(captureDir);

	ImVis::App app({ .title = "PdeViewer — Interactive 1D / 2D / 3D PDE Lab",
					 .width = captureGifs ? 1280 : (captureDocs ? 1440 : 1680),
					 .height = captureGifs ? 750 : (captureDocs ? 840 : 980),
					 .vsync = !offscreenCapture,
					 .visible = !offscreenCapture });
	if (!app.IsValid())
		return 1;

	Pair1D hyp1D {};
	hyp1D.a.cfg.pdeKind = PdeKind::Burgers;
	hyp1D.a.cfg.init.kindIdx = static_cast<std::size_t>(InitKind::Sine);
	hyp1D.a.cfg.spaceChoice = 0;
	hyp1D.b.cfg = hyp1D.a.cfg;
	hyp1D.b.cfg.spaceChoice = 4;
	hyp1D.Reset();

	Pair2D hyp2D {};
	hyp2D.a.cfg.pdeKind = PdeKind::LinearAdvection;
	hyp2D.a.cfg.init.kindIdx = static_cast<std::size_t>(InitKind::Gaussian);
	hyp2D.a.cfg.spaceChoice = 0;
	hyp2D.b.cfg = hyp2D.a.cfg;
	hyp2D.b.cfg.spaceChoice = 4;
	hyp2D.Reset();

	Pair1D wave1D {};
	wave1D.a.cfg.pdeKind = PdeKind::Wave;
	wave1D.a.cfg.init.kindIdx = static_cast<std::size_t>(InitKind::Gaussian);
	wave1D.a.cfg.timeChoice = 0;
	wave1D.b.cfg = wave1D.a.cfg;
	wave1D.b.cfg.timeChoice = 2;
	wave1D.Reset();

	Pair2D wave2D {};
	wave2D.a.cfg.pdeKind = PdeKind::Wave;
	wave2D.a.cfg.init.kindIdx = static_cast<std::size_t>(InitKind::DoublePeak);
	wave2D.a.cfg.timeChoice = 0;
	wave2D.b.cfg = wave2D.a.cfg;
	wave2D.b.cfg.spaceChoice = 1;
	wave2D.Reset();

	Pair1D heat1D {};
	heat1D.a.cfg.pdeKind = PdeKind::Heat;
	heat1D.a.cfg.init.kindIdx = static_cast<std::size_t>(InitKind::Step);
	heat1D.a.cfg.init.width = 0.15;
	heat1D.a.cfg.timeChoice = 0;
	heat1D.b.cfg = heat1D.a.cfg;
	heat1D.b.cfg.timeChoice = 4;
	heat1D.Reset();

	Pair2D heat2D {};
	heat2D.a.cfg.pdeKind = PdeKind::Heat;
	heat2D.a.cfg.init.kindIdx = static_cast<std::size_t>(InitKind::DoublePeak);
	heat2D.a.cfg.timeChoice = 0;
	heat2D.b.cfg = heat2D.a.cfg;
	heat2D.b.cfg.timeChoice = 2;
	heat2D.Reset();

	Pair1D advDiff1D {};
	advDiff1D.a.cfg.pdeKind = PdeKind::AdvectionDiffusion;
	advDiff1D.a.cfg.init.kindIdx = static_cast<std::size_t>(InitKind::Gaussian);
	advDiff1D.a.cfg.spaceChoice = 0;
	advDiff1D.a.cfg.timeChoice = 0;
	advDiff1D.b.cfg = advDiff1D.a.cfg;
	advDiff1D.b.cfg.spaceChoice = 2;
	advDiff1D.b.cfg.timeChoice = 0;
	advDiff1D.Reset();

	Pair2D advDiff2D {};
	advDiff2D.a.cfg.pdeKind = PdeKind::AdvectionDiffusion;
	advDiff2D.a.cfg.init.kindIdx = static_cast<std::size_t>(InitKind::Gaussian);
	advDiff2D.a.cfg.spaceChoice = 2;
	advDiff2D.a.cfg.timeChoice = 2;
	advDiff2D.b.cfg = advDiff2D.a.cfg;
	advDiff2D.b.cfg.timeChoice = 1;
	advDiff2D.Reset();

	Runner3D heat3D {};
	heat3D.Reset();

	ConvergenceStudyState convStudy {};
	convStudy.timeChoiceA = 0;
	convStudy.timeChoiceB = 2;

	struct DocShot
	{
		int tabIndex;
		std::string filename;
	};
	const std::array<DocShot, 5> docShots {
		DocShot { 0, "burgers_1d_comparison.png" },
		DocShot { 3, "wave_2d.png" },
		DocShot { 7, "advdiff_2d_comparison.png" },
		DocShot { 8, "heat_3d.png" },
		DocShot { 9, "convergence_order.png" }
	};
	std::size_t docShotIdx = 0;
	int docShotFrames = 0;

	struct GifShot
	{
		int tabIndex;
		std::string filename;
		int totalFrames;
		int stepsPerFrame;
	};
	const std::array<GifShot, 4> gifShots {
		GifShot { 0, "burgers_1d_comparison.gif", 45, 3 },
		GifShot { 3, "wave_2d.gif", 45, 2 },
		GifShot { 7, "advdiff_2d_comparison.gif", 45, 2 },
		GifShot { 8, "heat_3d.gif", 36, 1 }
	};
	std::size_t gifShotIdx = 0;
	int gifWarmupFrames = 0;
	std::size_t gifLastRecordedCount = 0;

	if (captureDocs)
	{
		// 1. Burgers 1D: WENO5-Z vs Central2 (shock capturing vs Gibbs oscillations)
		hyp1D.compare = true;
		hyp1D.a.cfg.pdeKind = PdeKind::Burgers;
		hyp1D.a.cfg.init.kindIdx = static_cast<std::size_t>(InitKind::Sine);
		hyp1D.a.cfg.spaceChoice = 0; // WENO5-Z
		hyp1D.b.cfg = hyp1D.a.cfg;
		hyp1D.b.cfg.spaceChoice = 9; // Central2
		hyp1D.Reset();
		for (int s = 0; s < 105; ++s)
			hyp1D.StepOnce();

		// 2. Wave 2D: symmetric Gaussian concentric ring wavefront
		wave2D.compare = false;
		wave2D.a.cfg.init.kindIdx = static_cast<std::size_t>(InitKind::Gaussian);
		wave2D.a.cfg.init.width = 0.08;
		wave2D.Reset();
		for (int s = 0; s < 58; ++s)
			wave2D.StepOnce();

		// 3. Advection-Diffusion 2D: Hundsdorfer-Verwer ADI vs Douglas-Rachford ADI
		advDiff2D.compare = true;
		advDiff2D.Reset();
		for (int s = 0; s < 55; ++s)
			advDiff2D.StepOnce();

		// 4. Parabolic 3D: Double Peak orthogonal slices + GPU ray-marched volume
		heat3D.Reset();
		for (int s = 0; s < 18; ++s)
			heat3D.StepOnce();

		// 5. Convergence Order: TR-BDF2 (2nd order) vs TR-TR-BDF3 (3rd order)
		convStudy.compare = true;
		convStudy.modeIdx = 0;
		convStudy.pdeIdx = 0;
		convStudy.timeChoiceA = 0; // TR-BDF2
		convStudy.timeChoiceB = 2; // TR-TR-BDF3
		convStudy.dirty = true;
	}

	if (captureGifs)
	{
		// 1. Burgers 1D: WENO5-Z vs Central2
		hyp1D.compare = true;
		hyp1D.a.cfg.pdeKind = PdeKind::Burgers;
		hyp1D.a.cfg.init.kindIdx = static_cast<std::size_t>(InitKind::Sine);
		hyp1D.a.cfg.spaceChoice = 0; // WENO5-Z
		hyp1D.b.cfg = hyp1D.a.cfg;
		hyp1D.b.cfg.spaceChoice = 9; // Central2
		hyp1D.Reset();

		// 2. Wave 2D: symmetric Gaussian concentric ring wavefront
		wave2D.compare = false;
		wave2D.a.cfg.init.kindIdx = static_cast<std::size_t>(InitKind::Gaussian);
		wave2D.a.cfg.init.width = 0.08;
		wave2D.Reset();

		// 3. Advection-Diffusion 2D: Hundsdorfer-Verwer ADI vs Douglas-Rachford ADI
		advDiff2D.compare = true;
		advDiff2D.Reset();

		// 4. Parabolic 3D: Double Peak orthogonal slices + GPU ray-marched volume
		heat3D.Reset();
	}

	ImVis::Camera3D camSlice = ImVis::Camera3D::View(-35.0f, 28.0f, 3.2f);
	ImVis::Camera3D camVol = ImVis::Camera3D::View(-40.0f, 25.0f, 3.2f);

	int activeTab = 0;
	bool playing = !offscreenCapture;
	int stepsPerFrame = 2;
	int gifFps = 20;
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
	const std::array<std::string_view, 11> convPdeNames {
		"Parabolic 1D (Heat)",
		"Hyperbolic 1D (Linear Adv)",
		"Hyperbolic 1D (Burgers)",
		"Wave 1D",
		"Advection-Diffusion 1D",
		"Parabolic 2D (Heat)",
		"Hyperbolic 2D (Linear Adv)",
		"Hyperbolic 2D (Burgers)",
		"Wave 2D",
		"Advection-Diffusion 2D",
		"Parabolic 3D (Heat)"
	};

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

	app.Run([&](const ImVis::FrameContext&)
	{
		const auto toggleGifRecording = [&]()
		{
			if (app.IsRecording())
			{
				const std::size_t frames = app.RecordedFrameCount();
				app.StopRecording();
				exportStatus = std::format("Saved pde_viewer.gif ({} frames)", frames);
			}
			else
			{
				app.StartRecording("pde_viewer.gif", gifFps);
				exportStatus = "Recording pde_viewer.gif...";
			}
		};

		if (!offscreenCapture)
		{
			if (ImVis::IsShortcutPressed(ImGuiKey_S))
			{
				app.RequestScreenshot("pde_viewer.png");
				exportStatus = "Saved pde_viewer.png";
			}
			if (ImVis::IsShortcutPressed(ImGuiKey_R) || ImVis::IsKeyPressed(ImGuiKey_F9))
			{
				toggleGifRecording();
			}
		}

		int forcedTab = -1;
		if (captureDocs && docShotIdx < docShots.size())
			forcedTab = docShots[docShotIdx].tabIndex;
		else if (captureGifs && gifShotIdx < gifShots.size())
			forcedTab = gifShots[gifShotIdx].tabIndex;
		if (forcedTab >= 0)
			activeTab = forcedTab;
		ImVis::MainMenuBar([&]()
		{
			ImVis::Menu("File", [&]()
			{
				if (ImVis::MenuItem("Export PNG (pde_viewer.png)", "Ctrl+S"))
				{
					app.RequestScreenshot("pde_viewer.png");
					exportStatus = "Saved pde_viewer.png";
				}
				if (ImVis::MenuItem(app.IsRecording() ? "Stop GIF Recording" : "Record GIF (pde_viewer.gif)", "Ctrl+R / F9"))
				{
					toggleGifRecording();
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
					ImVis::SeparatorText("Grid (3D)");
					if (ImVis::Slider("Grid N##3D", heat3D.nGrid, 10, 44))
						heat3D.Reset();
					if (ImVis::Slider("Box Size##3D", heat3D.boxLen, 0.5, 4.0))
						heat3D.Reset();
					ImVis::SeparatorText("Initial Condition (3D)");
					if (RenderInitControls("3D", heat3D.init, 3, false))
						heat3D.Reset();
					ImVis::SeparatorText("Volume View");
					ImVis::Slider("Slice X", sliceX, 0.0, heat3D.boxLen);
					ImVis::Slider("Slice Y", sliceY, 0.0, heat3D.boxLen);
					ImVis::Slider("Slice Z", sliceZ, 0.0, heat3D.boxLen);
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
					const std::size_t convDim = convStudy.ActiveDim();
					if (pk == PdeKind::Burgers)
					{
						const double tShock = convStudy.BurgersShockTime();
						ImVis::Text(std::format("Smooth shock time: t_s = {:.3f}{}", tShock, convStudy.tEnd >= tShock ? " (SHOCK FORMED!)" : " (smooth)"));
					}
					if (pk == PdeKind::Heat || pk == PdeKind::AdvectionDiffusion)
					{
						if (ImVis::Slider("Diffusion D##Conv", convStudy.diffusion, 0.005, 0.2))
							convStudy.dirty = true;
					}
					if (pk == PdeKind::LinearAdvection || pk == PdeKind::Burgers || pk == PdeKind::AdvectionDiffusion)
					{
						if (ImVis::Slider(convDim == 1 ? "Velocity##Conv" : "Vel X##Conv", convStudy.velocity, 0.2, 2.5))
							convStudy.dirty = true;
						if (convDim >= 2 && ImVis::Slider("Vel Y##Conv", convStudy.velY, 0.2, 2.5))
							convStudy.dirty = true;
					}
					if (pk == PdeKind::Wave)
					{
						if (ImVis::Slider("Wave Speed c##Conv", convStudy.waveSpeed, 0.2, 2.5))
							convStudy.dirty = true;
					}
					if (ImVis::Slider("Mode k##Conv", convStudy.wavenumber, 1, 4))
						convStudy.dirty = true;

					ImVis::SeparatorText("Grid / Step Sweep");
					if (ImVis::Checkbox("Auto-Stable N##Conv", convStudy.autoStable))
						convStudy.dirty = true;
					if (!(convDim == 3 && convStudy.modeIdx == 1))
					{
						if (ImVis::Slider("Base N##Conv", convStudy.baseN, 8, convDim == 2 && convStudy.modeIdx == 1 ? 16 : 256))
							convStudy.dirty = true;
						if (ImVis::Slider("Refinements##Conv", convStudy.numRefinements, 3, convDim == 1 ? 7 : (convDim == 2 ? 5 : 4)))
							convStudy.dirty = true;
					}
					if (convStudy.modeIdx == 0)
					{
						if (ImVis::Slider("Fixed Nx##Conv", convStudy.fixedNx, convDim == 3 ? 6 : 8, convDim == 3 ? 14 : (convDim == 2 ? 32 : 128)))
							convStudy.dirty = true;
					}
					else
					{
						if (ImVis::Slider("Fixed Nt##Conv", convStudy.fixedNt, 64, 4096))
							convStudy.dirty = true;
					}

					const auto spOpts = convStudy.ActiveSpaceOptions();

					ImVis::SeparatorText("Solver A");
					if (RenderOptionCombo("Space A##Conv", convStudy.spaceChoiceA, spOpts))
					{
						convStudy.timeChoiceA = 0;
						convStudy.dirty = true;
					}
					const auto spA = static_cast<SpaceKind>(spOpts[std::min(convStudy.spaceChoiceA, spOpts.size() - 1)].kind);
					if (RenderOptionCombo("Time A##Conv", convStudy.timeChoiceA, convStudy.ActiveTimeOptions(spA)))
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
						if (RenderOptionCombo("Time B##Conv", convStudy.timeChoiceB, convStudy.ActiveTimeOptions(spB)))
							convStudy.dirty = true;
					}

					if (ImVis::Button("Recompute Study", { 160.0f, 0.0f }))
						convStudy.dirty = true;

					ImVis::SeparatorText("Regression Slope (Order)");
					if (convStudy.resA.valid)
						ImVis::Text(std::format("A: p = {:.3f}  (R^2 = {:.5f})", convStudy.resA.slope, convStudy.resA.r2));
					else
						ImVis::Text("A: insufficient stable points (enable Auto-Stable N or raise Base N)");
					for (const auto& s : convStudy.resA.samples)
					{
						if (s.stable)
							ImVis::Text(std::format("  N={:<5} Linf={:.2e}", s.n, s.err));
						else
							ImVis::Text(std::format("  N={:<5} UNSTABLE", s.n));
					}
					if (convStudy.compare)
					{
						ImVis::Separator();
						if (convStudy.resB.valid)
							ImVis::Text(std::format("B: p = {:.3f}  (R^2 = {:.5f})", convStudy.resB.slope, convStudy.resB.r2));
						else
							ImVis::Text("B: insufficient stable points");
					}
					break;
				}
			}

			ImVis::SeparatorText("Appearance");
			ImVis::ColormapPicker("Colormap", cmap);
			ImVis::Checkbox("Overlay Contours", showContours);

			ImVis::SeparatorText("Export");
			ImVis::Slider("GIF FPS", gifFps, 5, 60);
			if (ImVis::Button(app.IsRecording() ? "Stop GIF Recording (Ctrl+R)" : "Record GIF (Ctrl+R)"))
				toggleGifRecording();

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
				ImVis::TabItem("Hyperbolic 1D", forcedTab == 0, [&]()
				{
					activeTab = 0;
					RenderView1D("Hyp1D", hyp1D);
				});

				ImVis::TabItem("Hyperbolic 2D", forcedTab == 1, [&]()
				{
					activeTab = 1;
					RenderView2D("Hyp2D", hyp2D, cmap, showContours);
				});

				ImVis::TabItem("Wave 1D", forcedTab == 2, [&]()
				{
					activeTab = 2;
					RenderView1D("Wave1D", wave1D);
				});

				ImVis::TabItem("Wave 2D", forcedTab == 3, [&]()
				{
					activeTab = 3;
					RenderView2D("Wave2D", wave2D, cmap, showContours);
				});

				ImVis::TabItem("Parabolic 1D", forcedTab == 4, [&]()
				{
					activeTab = 4;
					RenderView1D("Heat1D", heat1D);
				});

				ImVis::TabItem("Parabolic 2D", forcedTab == 5, [&]()
				{
					activeTab = 5;
					RenderView2D("Heat2D", heat2D, cmap, showContours);
				});

				ImVis::TabItem("Advection-Diffusion 1D", forcedTab == 6, [&]()
				{
					activeTab = 6;
					RenderView1D("AdvDiff1D", advDiff1D);
				});

				ImVis::TabItem("Advection-Diffusion 2D", forcedTab == 7, [&]()
				{
					activeTab = 7;
					RenderView2D("AdvDiff2D", advDiff2D, cmap, showContours);
				});

				ImVis::TabItem("Parabolic 3D", forcedTab == 8, [&]()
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
										  ax.Title("Slice3D - Parabolic 3D");
										  ax.Labels("x", "y", "z");
										  ax.Slice3D(volView, { .domainX = { 0.0, heat3D.boxLen }, .domainY = { 0.0, heat3D.boxLen }, .domainZ = { 0.0, heat3D.boxLen },
																.sliceX = sliceX, .sliceY = sliceY, .sliceZ = sliceZ });
									  });

						t.NextColumn();
						ImVis::Plot3D("3D Ray-Marched Volume##VolShow3D", camVol, { .size = { halfW - 76.0f, avail.y }, .colormap = cmap, .showColorbar = true },
									  [&](ImVis::Axes3D& ax)
									  {
										  ax.Title("VolShow - GPU Volume Render");
										  ax.Labels("x", "y", "z");
										  ax.VolShow(volView, { .domainX = { 0.0, heat3D.boxLen }, .domainY = { 0.0, heat3D.boxLen }, .domainZ = { 0.0, heat3D.boxLen },
																.opacityScale = volOpacity, .numSteps = 96 });
									  });
					});
				});

				ImVis::TabItem("Convergence Order", forcedTab == 9, [&]()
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

		if (captureDocs)
		{
			++docShotFrames;
			if (docShotIdx < docShots.size() && docShotFrames >= 5)
			{
				const auto outPath = captureDir / docShots[docShotIdx].filename;
				std::printf("Capturing %s...\n", outPath.string().c_str());
				app.RequestScreenshot(outPath);
				++docShotIdx;
				docShotFrames = 0;
			}
			else if (docShotIdx >= docShots.size() && docShotFrames >= 2)
			{
				app.RequestClose();
			}
		}

		if (captureGifs)
		{
			if (gifShotIdx < gifShots.size())
			{
				const auto& shot = gifShots[gifShotIdx];
				if (!app.IsRecording())
				{
					++gifWarmupFrames;
					if (gifWarmupFrames >= 4)
					{
						const auto outPath = captureDir / shot.filename;
						std::printf("Recording %s (%d frames)...\n", outPath.string().c_str(), shot.totalFrames);
						std::fflush(stdout);
						app.StartRecording(outPath, gifFps);
						gifLastRecordedCount = 0;
						gifWarmupFrames = 0;
					}
				}
				else
				{
					const std::size_t recCount = app.RecordedFrameCount();
					if (static_cast<int>(recCount) >= shot.totalFrames)
					{
						app.StopRecording();
						std::printf("Saved %s (%zu frames)\n", (captureDir / shot.filename).string().c_str(), recCount);
						std::fflush(stdout);
						++gifShotIdx;
						gifLastRecordedCount = 0;
						gifWarmupFrames = 0;
					}
					else if (recCount > gifLastRecordedCount)
					{
						gifLastRecordedCount = recCount;
						for (int s = 0; s < shot.stepsPerFrame; ++s)
							stepActiveTab();
					}
				}
			}
			else
			{
				app.RequestClose();
			}
		}
	});

	return 0;
}

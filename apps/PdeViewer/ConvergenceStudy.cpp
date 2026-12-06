#include "ConvergenceStudy.h"

#include <PdeSolver/Core/Diagnostics.h>
#include <PdeSolver/Core/FieldTypes.h>

#include <algorithm>
#include <cmath>
#include <limits>

namespace viewer
{
	namespace
	{
		[[nodiscard]] double ExplicitStabilityRadius(const TimeKind tk) noexcept
		{
			switch (tk)
			{
				case TimeKind::AdamsBashforth4: return 0.25;
				case TimeKind::AdamsBashforth3: return 0.45;
				case TimeKind::AdamsBashforth2: return 0.85;
				case TimeKind::Leapfrog: return 0.80;
				case TimeKind::ExplicitEuler:
				case TimeKind::ExplicitEulerWave: return 1.6;
				case TimeKind::Rk2:
				case TimeKind::RungeKuttaRalston:
				case TimeKind::SspRk2: return 1.6;
				case TimeKind::Rk3:
				case TimeKind::SspRk3: return 2.1;
				case TimeKind::Rk4:
				case TimeKind::RungeKuttaThreeEight: return 2.4;
				case TimeKind::LaxFriedrichs:
				case TimeKind::LaxWendroff:
				case TimeKind::MacCormack: return 0.85;
				case TimeKind::VelocityVerlet: return 1.6;
				default: return 0.0;
			}
		}

		[[nodiscard]] double ExpectedSpaceOrder(const SpaceKind sk) noexcept
		{
			switch (sk)
			{
				case SpaceKind::Weno9Js:
				case SpaceKind::Weno9Z: return 9.0;
				case SpaceKind::Weno5Js:
				case SpaceKind::Weno5Z:
				case SpaceKind::Eno5: return 5.0;
				case SpaceKind::Central4: return 4.0;
				case SpaceKind::Weno3Js:
				case SpaceKind::Weno3Z:
				case SpaceKind::Eno3: return 3.0;
				case SpaceKind::Eno2: return 2.0;
				case SpaceKind::Upwind1: return 1.0;
				default: return 2.0;
			}
		}

		[[nodiscard]] double ExpectedTimeOrder(const TimeKind tk) noexcept
		{
			switch (tk)
			{
				case TimeKind::Rkf45: return 5.0;
				case TimeKind::Rk4:
				case TimeKind::RungeKuttaThreeEight:
				case TimeKind::AdamsBashforth4:
				case TimeKind::AdamsMoulton4:
				case TimeKind::RungeKuttaGaussLegendre4: return 4.0;
				case TimeKind::Rk3:
				case TimeKind::SspRk3:
				case TimeKind::AdamsBashforth3:
				case TimeKind::AdamsMoulton3:
				case TimeKind::TrTrBdf3:
				case TimeKind::ImImBdf3:
				case TimeKind::RichardsonExtrapolation3:
				case TimeKind::Sdirk32Adaptive: return 3.0;
				case TimeKind::ExplicitEuler:
				case TimeKind::ExplicitEulerWave:
				case TimeKind::ImplicitEuler:
				case TimeKind::LaxFriedrichs: return 1.0;
				default: return 2.0;
			}
		}

		[[nodiscard]] double SolveBurgersCharacteristic(const double s, const double speedScale, const double t, const double meanVal, const double amp,
														const double kTwoPi) noexcept
		{
			double xi = s - speedScale * t * meanVal;
			for (int it = 0; it < 16; ++it)
			{
				const double u0 = meanVal + amp * std::sin(kTwoPi * xi);
				const double du0 = amp * kTwoPi * std::cos(kTwoPi * xi);
				const double f = xi + speedScale * t * u0 - s;
				const double df = 1.0 + speedScale * t * du0;
				if (std::abs(df) < 1e-12)
					break;
				const double delta = f / df;
				xi -= delta;
				if (std::abs(delta) < 1e-14)
					break;
			}
			return meanVal + amp * std::sin(kTwoPi * xi);
		}
	}	 // namespace

	std::size_t ConvergenceStudyState::ActiveDim() const noexcept
	{
		if (pdeIdx <= 4)
			return 1;
		if (pdeIdx <= 9)
			return 2;
		return 3;
	}

	PdeKind ConvergenceStudyState::ActivePdeKind() const noexcept
	{
		switch (pdeIdx)
		{
			case 0:
			case 5:
			case 10: return PdeKind::Heat;
			case 1:
			case 6: return PdeKind::LinearAdvection;
			case 2:
			case 7: return PdeKind::Burgers;
			case 3:
			case 8: return PdeKind::Wave;
			default: return PdeKind::AdvectionDiffusion;
		}
	}

	double ConvergenceStudyState::BurgersShockTime() const noexcept
	{
		constexpr double amp = 0.18;
		const double kTwoPi = twoPi * static_cast<double>(std::max(1, wavenumber));
		const double speedScale = (ActiveDim() == 1) ? std::abs(velocity) : std::abs(velocity + velY);
		return (speedScale > 1e-12) ? (1.0 / (speedScale * kTwoPi * amp)) : 1e9;
	}

	std::vector<OptionItem> ConvergenceStudyState::ActiveSpaceOptions() const
	{
		if (ActiveDim() == 3)
			return { { "Central2", static_cast<std::size_t>(SpaceKind::Central2) } };
		return ValidSpaceOptions(ActivePdeKind());
	}

	std::vector<OptionItem> ConvergenceStudyState::ActiveTimeOptions(const SpaceKind spaceKind) const
	{
		const std::size_t dim = ActiveDim();
		if (dim == 3)
		{
			return {
				{ "Douglas-Rachford ADI", static_cast<std::size_t>(TimeKind::DouglasRachfordAdi) },
				{ "Hundsdorfer-Verwer ADI", static_cast<std::size_t>(TimeKind::HundsdorferVerwerAdi) },
				{ "RK4 (Explicit)", static_cast<std::size_t>(TimeKind::Rk4) }
			};
		}
		return ValidTimeOptions(ActivePdeKind(), spaceKind, dim);
	}

	double ConvergenceStudyState::MaxSpectralRadius(const PdeKind pdeKind, const SpaceKind spaceKind, const std::size_t dim, const double h) const noexcept
	{
		const double dScale = static_cast<double>(dim);
		const double diffFactor = (spaceKind == SpaceKind::Central4) ? (16.0 / 3.0) : 4.0;
		const double advSpeed = (dim == 1) ? std::abs(velocity) : (std::abs(velocity) + std::abs(velY));
		switch (pdeKind)
		{
			case PdeKind::Heat: return dScale * diffFactor * diffusion / (h * h);
			case PdeKind::LinearAdvection: return 2.0 * advSpeed / h;
			case PdeKind::Burgers: return 2.0 * advSpeed * 0.8 / h;
			case PdeKind::Wave: return std::sqrt(dScale * diffFactor) * waveSpeed / h;
			default: return dScale * diffFactor * diffusion / (h * h) + 2.0 * advSpeed / h;
		}
	}

	ConvergenceResult ConvergenceStudyState::RunSingle(const std::size_t spaceChoice, const std::size_t timeChoice) const
	{
		ConvergenceResult res {};
		const std::size_t dim = ActiveDim();
		const PdeKind pdeKind = ActivePdeKind();
		const auto spaceOpts = ActiveSpaceOptions();
		const auto spaceKind = static_cast<SpaceKind>(spaceOpts[std::min(spaceChoice, spaceOpts.size() - 1)].kind);
		const auto timeOpts = ActiveTimeOptions(spaceKind);
		const auto timeKind = static_cast<TimeKind>(timeOpts[std::min(timeChoice, timeOpts.size() - 1)].kind);

		const double stabRadius = ExplicitStabilityRadius(timeKind);
		const double kWave = static_cast<double>(std::max(1, wavenumber));
		const double kTwoPi = twoPi * kWave;
		const std::size_t maxRef = (dim == 1) ? 7 : ((dim == 2) ? 5 : 4);
		const std::size_t nRef = static_cast<std::size_t>(std::clamp(numRefinements, 3, static_cast<int>(maxRef)));

		std::vector<std::size_t> sweepNs;
		if (dim == 3 && modeIdx == 1)
		{
			sweepNs = { 6, 8, 12, 16 };
		}
		else
		{
			const std::size_t capBase = (dim == 2 && modeIdx == 1) ? 16 : 1024;
			std::size_t startN = static_cast<std::size_t>(std::clamp(baseN, 8, static_cast<int>(capBase)));
			if (modeIdx == 0 && autoStable && stabRadius > 0.0)
			{
				const std::size_t nxFixed = (dim == 3) ? static_cast<std::size_t>(std::clamp(fixedNx, 6, 14))
													   : static_cast<std::size_t>(std::clamp(fixedNx, 8, dim == 2 ? 32 : 256));
				const double hFixed = 1.0 / static_cast<double>(nxFixed);
				const double maxLam = MaxSpectralRadius(pdeKind, spaceKind, dim, hFixed);
				const double minNt = std::ceil(tEnd * maxLam / stabRadius);
				while (static_cast<double>(startN) < minNt && startN < 8192)
					startN *= 2;
			}
			for (std::size_t r = 0; r < nRef; ++r)
			{
				const std::size_t nVal = startN << r;
				if (dim == 2 && modeIdx == 1 && nVal > 128)
					break;
				sweepNs.push_back(nVal);
			}
		}

		constexpr double burgersMean = 0.5;
		constexpr double burgersAmp = 0.18;

		const bool isSpaceTimeScheme = (timeKind == TimeKind::LaxFriedrichs || timeKind == TimeKind::LaxWendroff || timeKind == TimeKind::MacCormack);
		const bool needSemiDiscreteRef = (modeIdx == 0 && !isSpaceTimeScheme && !sweepNs.empty()
										  && (pdeKind == PdeKind::LinearAdvection || pdeKind == PdeKind::Burgers || pdeKind == PdeKind::AdvectionDiffusion));

		la::Vector<double, hostProvider> ref1D {};
		la::Matrix<double, hostProvider> ref2D {};
		if (needSemiDiscreteRef && dim == 1)
		{
			const std::size_t nxFixed = static_cast<std::size_t>(std::clamp(fixedNx, 8, 256));
			const double hFixed = 1.0 / static_cast<double>(nxFixed);
			const double maxLam = MaxSpectralRadius(pdeKind, spaceKind, 1, hFixed);
			const auto stabNt = static_cast<std::size_t>(std::ceil(tEnd * maxLam / 1.8)) + 8;
			const std::size_t ntRef = std::clamp(std::max({ 4 * sweepNs.back(), std::size_t { 512 }, stabNt }), std::size_t { 512 }, std::size_t { 16384 });
			const double dtRef = tEnd / static_cast<double>(ntRef);
			const auto gridRef = pde::Grid1D<double>::Periodic({ .min = 0.0, .max = 1.0, .count = nxFixed });
			const auto bcRef = pde::BoundarySet1D<double>::Periodic();
			ref1D = (pdeKind == PdeKind::Burgers)
					  ? pde::MakeField<hostProvider>(gridRef, [&](const double x) { return burgersMean + burgersAmp * std::sin(kTwoPi * x); })
					  : pde::MakeField<hostProvider>(gridRef, [&](const double x) { return std::sin(kTwoPi * x); });
			auto vRef = pde::MakeZeroField<hostProvider>(gridRef);
			const auto refStep = BuildStepper1D({ .pdeKind = pdeKind,
												  .spaceKind = spaceKind,
												  .timeKind = TimeKind::Rk4,
												  .grid = gridRef,
												  .bc = bcRef,
												  .diffusion = diffusion,
												  .velocity = velocity,
												  .waveSpeed = waveSpeed },
												ref1D, vRef);
			for (std::size_t s = 0; s < ntRef; ++s)
				refStep(dtRef);
		}
		else if (needSemiDiscreteRef && dim == 2)
		{
			const std::size_t nxFixed = static_cast<std::size_t>(std::clamp(fixedNx, 8, 32));
			const double hFixed = 1.0 / static_cast<double>(nxFixed);
			const double maxLam = MaxSpectralRadius(pdeKind, spaceKind, 2, hFixed);
			const auto stabNt = static_cast<std::size_t>(std::ceil(tEnd * maxLam / 1.8)) + 8;
			const std::size_t ntRef = std::clamp(std::max({ 4 * sweepNs.back(), std::size_t { 512 }, stabNt }), std::size_t { 512 }, std::size_t { 16384 });
			const double dtRef = tEnd / static_cast<double>(ntRef);
			const auto gridRef = pde::Grid2D<double>::Periodic({ .min = 0.0, .max = 1.0, .count = nxFixed }, { .min = 0.0, .max = 1.0, .count = nxFixed });
			const auto bcRef = pde::BoundarySet2D<double>::Periodic();
			ref2D = (pdeKind == PdeKind::Burgers)
					  ? pde::MakeField<hostProvider>(gridRef, [&](const double x, const double y) { return burgersMean + burgersAmp * std::sin(kTwoPi * (x + y)); })
					  : pde::MakeField<hostProvider>(gridRef, [&](const double x, const double y) { return std::sin(kTwoPi * x) * std::sin(kTwoPi * y); });
			auto vRef = pde::MakeZeroField<hostProvider>(gridRef);
			const auto refStep = BuildStepper2D({ .pdeKind = pdeKind,
												  .spaceKind = spaceKind,
												  .timeKind = TimeKind::Rk4,
												  .grid = gridRef,
												  .bc = bcRef,
												  .diffusion = diffusion,
												  .velX = velocity,
												  .velY = velY,
												  .waveSpeed = waveSpeed },
												ref2D, vRef);
			for (std::size_t s = 0; s < ntRef; ++s)
				refStep(dtRef);
		}

		for (const std::size_t nVal : sweepNs)
		{
			const std::size_t nxCap = (dim == 3) ? 14 : (dim == 2 ? 32 : 256);
			const std::size_t nx = (modeIdx == 0) ? static_cast<std::size_t>(std::clamp(fixedNx, 6, static_cast<int>(nxCap))) : nVal;
			const double h = 1.0 / static_cast<double>(nx);
			std::size_t nt = (modeIdx == 0) ? nVal : static_cast<std::size_t>(std::clamp(fixedNt, 32, 8192));
			if (modeIdx == 1 && autoStable)
			{
				if (stabRadius > 0.0)
				{
					const double maxLam = MaxSpectralRadius(pdeKind, spaceKind, dim, h);
					const auto reqNt = static_cast<std::size_t>(std::ceil(tEnd * maxLam / stabRadius)) + 4;
					nt = std::max(nt, reqNt);
				}
				// For high-order spatial schemes (e.g., WENO5/WENO9), scale dt ~ h^(p_space / p_time)
				// so temporal truncation error does not mask the spatial convergence rate.
				if (!isSpaceTimeScheme)
				{
					const double pSpace = ExpectedSpaceOrder(spaceKind);
					const double pTime = ExpectedTimeOrder(timeKind);
					if (pSpace > 2.5 && pTime >= 1.0)
					{
						const double omega = kTwoPi * std::max(0.5, (pdeKind == PdeKind::Wave) ? waveSpeed : std::abs(velocity));
						const double targetErr = std::max(1e-12, 0.05 * std::pow(kTwoPi * h, pSpace));
						const double reqDt = std::pow(targetErr, 1.0 / pTime) / std::max(1.0, omega);
						if (reqDt > 1e-9)
						{
							const auto accNt = static_cast<std::size_t>(std::ceil(tEnd / reqDt));
							nt = std::max(nt, accNt);
						}
					}
				}
				const std::size_t ntCap = (dim == 1) ? std::size_t { 16000 } : std::size_t { 2500 };
				nt = std::clamp(nt, std::size_t { 32 }, ntCap);
			}
			const double dt = tEnd / static_cast<double>(nt);

			double err = std::numeric_limits<double>::quiet_NaN();
			if (dim == 1)
			{
				const auto grid = pde::Grid1D<double>::Periodic({ .min = 0.0, .max = 1.0, .count = nx });
				const auto bc = pde::BoundarySet1D<double>::Periodic();
				auto u = (pdeKind == PdeKind::Burgers)
						   ? pde::MakeField<hostProvider>(grid, [&](const double x) { return burgersMean + burgersAmp * std::sin(kTwoPi * x); })
						   : pde::MakeField<hostProvider>(grid, [&](const double x) { return std::sin(kTwoPi * x); });
				auto v = pde::MakeZeroField<hostProvider>(grid);
				const auto stepFn = BuildStepper1D({ .pdeKind = pdeKind,
													 .spaceKind = spaceKind,
													 .timeKind = timeKind,
													 .grid = grid,
													 .bc = bc,
													 .diffusion = diffusion,
													 .velocity = velocity,
													 .waveSpeed = waveSpeed },
												   u, v);

				for (std::size_t s = 0; s < nt; ++s)
					stepFn(dt);

				if (needSemiDiscreteRef)
				{
					err = pde::LInfError(u.View(), ref1D.View());
				}
				else
				{
					la::Vector<double, hostProvider> exact {};
					if (pdeKind == PdeKind::Heat)
					{
						double lambda = -diffusion * kTwoPi * kTwoPi;
						if (modeIdx == 0)
						{
							lambda = (spaceKind == SpaceKind::Central4)
									   ? (diffusion * (-2.0 * std::cos(2.0 * kTwoPi * h) + 32.0 * std::cos(kTwoPi * h) - 30.0) / (12.0 * h * h))
									   : (diffusion * 2.0 * (std::cos(kTwoPi * h) - 1.0) / (h * h));
						}
						exact = pde::MakeField<hostProvider>(grid, [&](const double x) { return std::exp(lambda * tEnd) * std::sin(kTwoPi * x); });
					}
					else if (pdeKind == PdeKind::LinearAdvection)
					{
						exact = pde::MakeField<hostProvider>(grid, [&](const double x) { return std::sin(kTwoPi * (x - velocity * tEnd)); });
					}
					else if (pdeKind == PdeKind::Burgers)
					{
						exact = pde::MakeField<hostProvider>(grid, [&](const double x)
															 { return SolveBurgersCharacteristic(x, velocity, tEnd, burgersMean, burgersAmp, kTwoPi); });
					}
					else if (pdeKind == PdeKind::Wave)
					{
						double omega = kTwoPi * waveSpeed;
						if (modeIdx == 0)
						{
							const double c2 = waveSpeed * waveSpeed;
							const double lam = (spaceKind == SpaceKind::Central4)
												 ? (c2 * (-2.0 * std::cos(2.0 * kTwoPi * h) + 32.0 * std::cos(kTwoPi * h) - 30.0) / (12.0 * h * h))
												 : (c2 * 2.0 * (std::cos(kTwoPi * h) - 1.0) / (h * h));
							omega = std::sqrt(-lam);
						}
						exact = pde::MakeField<hostProvider>(grid, [&](const double x) { return std::sin(kTwoPi * x) * std::cos(omega * tEnd); });
					}
					else
					{
						exact = pde::MakeField<hostProvider>(grid, [&](const double x)
															 { return std::exp(-diffusion * kTwoPi * kTwoPi * tEnd) * std::sin(kTwoPi * (x - velocity * tEnd)); });
					}
					err = pde::LInfError(u.View(), exact.View());
				}
			}
			else if (dim == 2)
			{
				const auto grid = pde::Grid2D<double>::Periodic({ .min = 0.0, .max = 1.0, .count = nx }, { .min = 0.0, .max = 1.0, .count = nx });
				const auto bc = pde::BoundarySet2D<double>::Periodic();
				auto u = (pdeKind == PdeKind::Burgers)
						   ? pde::MakeField<hostProvider>(grid, [&](const double x, const double y) { return burgersMean + burgersAmp * std::sin(kTwoPi * (x + y)); })
						   : pde::MakeField<hostProvider>(grid, [&](const double x, const double y) { return std::sin(kTwoPi * x) * std::sin(kTwoPi * y); });
				auto v = pde::MakeZeroField<hostProvider>(grid);
				const auto stepFn = BuildStepper2D({ .pdeKind = pdeKind,
													 .spaceKind = spaceKind,
													 .timeKind = timeKind,
													 .grid = grid,
													 .bc = bc,
													 .diffusion = diffusion,
													 .velX = velocity,
													 .velY = velY,
													 .waveSpeed = waveSpeed },
												   u, v);

				for (std::size_t s = 0; s < nt; ++s)
					stepFn(dt);

				if (needSemiDiscreteRef)
				{
					err = pde::LInfError(pde::AsConstFlatVectorView<2, double, hostProvider>(u), pde::AsConstFlatVectorView<2, double, hostProvider>(ref2D));
				}
				else
				{
					la::Matrix<double, hostProvider> exact {};
					if (pdeKind == PdeKind::Heat)
					{
						double lambda = -2.0 * diffusion * kTwoPi * kTwoPi;
						if (modeIdx == 0)
						{
							const double lam1 = (spaceKind == SpaceKind::Central4)
												  ? (diffusion * (-2.0 * std::cos(2.0 * kTwoPi * h) + 32.0 * std::cos(kTwoPi * h) - 30.0) / (12.0 * h * h))
												  : (diffusion * 2.0 * (std::cos(kTwoPi * h) - 1.0) / (h * h));
							lambda = 2.0 * lam1;
						}
						exact = pde::MakeField<hostProvider>(grid, [&](const double x, const double y)
															 { return std::exp(lambda * tEnd) * std::sin(kTwoPi * x) * std::sin(kTwoPi * y); });
					}
					else if (pdeKind == PdeKind::LinearAdvection)
					{
						exact = pde::MakeField<hostProvider>(grid, [&](const double x, const double y)
															 { return std::sin(kTwoPi * (x - velocity * tEnd)) * std::sin(kTwoPi * (y - velY * tEnd)); });
					}
					else if (pdeKind == PdeKind::Burgers)
					{
						exact = pde::MakeField<hostProvider>(grid, [&](const double x, const double y)
															 { return SolveBurgersCharacteristic(x + y, velocity + velY, tEnd, burgersMean, burgersAmp, kTwoPi); });
					}
					else if (pdeKind == PdeKind::Wave)
					{
						double omega = std::sqrt(2.0) * kTwoPi * waveSpeed;
						if (modeIdx == 0)
						{
							const double c2 = waveSpeed * waveSpeed;
							const double lam1 = (spaceKind == SpaceKind::Central4)
												  ? (c2 * (-2.0 * std::cos(2.0 * kTwoPi * h) + 32.0 * std::cos(kTwoPi * h) - 30.0) / (12.0 * h * h))
												  : (c2 * 2.0 * (std::cos(kTwoPi * h) - 1.0) / (h * h));
							omega = std::sqrt(-2.0 * lam1);
						}
						exact = pde::MakeField<hostProvider>(grid, [&](const double x, const double y)
															 { return std::sin(kTwoPi * x) * std::sin(kTwoPi * y) * std::cos(omega * tEnd); });
					}
					else
					{
						exact = pde::MakeField<hostProvider>(grid, [&](const double x, const double y)
															 {
																 return std::exp(-2.0 * diffusion * kTwoPi * kTwoPi * tEnd) * std::sin(kTwoPi * (x - velocity * tEnd))
																	  * std::sin(kTwoPi * (y - velY * tEnd));
															 });
					}
					err = pde::LInfError(pde::AsConstFlatVectorView<2, double, hostProvider>(u), pde::AsConstFlatVectorView<2, double, hostProvider>(exact));
				}
			}
			else
			{
				const auto grid = pde::Grid3D<double>::Periodic({ .min = 0.0, .max = 1.0, .count = nx }, { .min = 0.0, .max = 1.0, .count = nx },
																{ .min = 0.0, .max = 1.0, .count = nx });
				const auto bc = pde::BoundarySet3D<double>::Periodic();
				auto u = pde::MakeField<hostProvider>(grid, [&](const double x, const double y, const double z)
													  { return std::sin(kTwoPi * x) * std::sin(kTwoPi * y) * std::sin(kTwoPi * z); });
				auto dummyV = pde::MakeZeroField<hostProvider>(grid);
				const auto stepFn = BuildStepper3D({ .timeKind = timeKind, .grid = grid, .bc = bc, .diffusion = diffusion }, u, dummyV);

				double lambda = -3.0 * diffusion * kTwoPi * kTwoPi;
				if (modeIdx == 0)
					lambda = 3.0 * diffusion * 2.0 * (std::cos(kTwoPi * h) - 1.0) / (h * h);
				const auto exact = pde::MakeField<hostProvider>(grid, [&](const double x, const double y, const double z)
																{ return std::exp(lambda * tEnd) * std::sin(kTwoPi * x) * std::sin(kTwoPi * y) * std::sin(kTwoPi * z); });

				for (std::size_t s = 0; s < nt; ++s)
					stepFn(dt);
				err = pde::LInfError(pde::AsConstFlatVectorView<3, double, hostProvider>(u), pde::AsConstFlatVectorView<3, double, hostProvider>(exact));
			}

			const double stepVal = (modeIdx == 0) ? dt : h;
			const bool isStable = std::isfinite(err) && err > 0.0 && err < 1e4;
			res.samples.push_back({ .n = nVal, .step = stepVal, .err = err, .stable = isStable });
			if (isStable)
			{
				res.log2H.push_back(std::log2(stepVal));
				res.log2Err.push_back(std::log2(err));
			}
			else
			{
				++res.unstableCount;
			}
		}

		// Filter out points near double-precision roundoff floor (err < ~3.6e-12 => log2Err < -38.0)
		constexpr double roundoffFloorLog2 = -38.0;
		double sumX = 0.0;
		double sumY = 0.0;
		double sumXX = 0.0;
		double sumXY = 0.0;
		std::size_t fitCount = 0;
		for (std::size_t i = 0; i < res.log2H.size(); ++i)
		{
			if (res.log2Err[i] > roundoffFloorLog2)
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
					if (res.log2Err[i] > roundoffFloorLog2)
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

	void ConvergenceStudyState::Run()
	{
		resA = RunSingle(spaceChoiceA, timeChoiceA);
		if (compare)
			resB = RunSingle(spaceChoiceB, timeChoiceB);
		dirty = false;
	}
}	 // namespace viewer

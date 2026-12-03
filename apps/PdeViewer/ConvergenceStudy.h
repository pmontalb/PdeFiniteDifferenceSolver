#pragma once

#include "ViewerTypes.h"

#include <cstddef>
#include <vector>

namespace viewer
{
	struct ConvergenceSample
	{
		std::size_t n = 0;
		double step = 0.0;
		double err = 0.0;
		bool stable = false;
	};

	struct ConvergenceResult
	{
		std::vector<ConvergenceSample> samples {};
		std::vector<double> log2H {};
		std::vector<double> log2Err {};
		std::vector<double> fitY {};
		double slope = 0.0;
		double r2 = 0.0;
		std::size_t unstableCount = 0;
		bool valid = false;
	};

	struct ConvergenceStudyState
	{
		std::size_t modeIdx = 0; // 0: Temporal (vs dt), 1: Spatial (vs h)
		// 0: Heat 1D, 1: Linear Adv 1D, 2: Burgers 1D, 3: Wave 1D, 4: AdvDiff 1D,
		// 5: Heat 2D, 6: Linear Adv 2D, 7: Burgers 2D, 8: Wave 2D, 9: AdvDiff 2D, 10: Heat 3D
		std::size_t pdeIdx = 0;
		std::size_t spaceChoiceA = 0;
		std::size_t timeChoiceA = 0;
		bool compare = false;
		std::size_t spaceChoiceB = 0;
		std::size_t timeChoiceB = 1;
		double tEnd = 0.25;
		double diffusion = 0.05;
		double velocity = 1.0;
		double velY = 0.5;
		double waveSpeed = 1.0;
		int wavenumber = 1;
		int baseN = 16;
		int numRefinements = 5;
		int fixedNx = 16;
		int fixedNt = 400;
		bool autoStable = true;

		ConvergenceResult resA {};
		ConvergenceResult resB {};
		bool dirty = true;

		[[nodiscard]] std::size_t ActiveDim() const noexcept;
		[[nodiscard]] PdeKind ActivePdeKind() const noexcept;
		[[nodiscard]] double BurgersShockTime() const noexcept;
		[[nodiscard]] std::vector<OptionItem> ActiveSpaceOptions() const;
		[[nodiscard]] std::vector<OptionItem> ActiveTimeOptions(SpaceKind spaceKind) const;
		[[nodiscard]] double MaxSpectralRadius(PdeKind pdeKind, SpaceKind spaceKind, std::size_t dim, double h) const noexcept;
		[[nodiscard]] ConvergenceResult RunSingle(std::size_t spaceChoice, std::size_t timeChoice) const;
		void Run();
	};
}	 // namespace viewer

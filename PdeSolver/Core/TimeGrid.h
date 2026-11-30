#pragma once

#include <cassert>
#include <concepts>
#include <cstddef>
#include <utility>
#include <vector>

namespace pde
{
	template<std::floating_point RealT = double>
	class TimeGrid
	{
	public:
		using RealType = RealT;

		TimeGrid() noexcept = default;

		[[nodiscard]] static TimeGrid Uniform(const RealT t0, const RealT tEnd, const std::size_t nSteps) noexcept
		{
			assert(nSteps >= 1);
			assert(tEnd > t0);

			std::vector<RealT> times(nSteps + 1);
			const RealT dt = (tEnd - t0) / static_cast<RealT>(nSteps);
			for (std::size_t i = 0; i < nSteps; ++i)
				times[i] = t0 + static_cast<RealT>(i) * dt;
			times[nSteps] = tEnd;
			return FromTimes(std::move(times));
		}

		[[nodiscard]] static TimeGrid UniformDt(const RealT t0, const RealT dt, const std::size_t nSteps) noexcept
		{
			assert(nSteps >= 1);
			assert(dt > RealT { 0 });

			std::vector<RealT> times(nSteps + 1);
			for (std::size_t i = 0; i <= nSteps; ++i)
				times[i] = t0 + static_cast<RealT>(i) * dt;
			return FromTimes(std::move(times));
		}

		[[nodiscard]] static TimeGrid FromTimes(std::vector<RealT> times) noexcept
		{
			assert(times.size() >= 2);
			for (std::size_t i = 0; i + 1 < times.size(); ++i)
				assert(times[i + 1] > times[i]);

			TimeGrid grid {};
			grid._times = std::move(times);
			return grid;
		}

		[[nodiscard]] std::size_t NumSteps() const noexcept { return _times.empty() ? 0 : _times.size() - 1; }
		[[nodiscard]] std::size_t NumPoints() const noexcept { return _times.size(); }

		[[nodiscard]] RealT StepSize(const std::size_t stepIndex) const noexcept
		{
			assert(stepIndex + 1 < _times.size());
			return _times[stepIndex + 1] - _times[stepIndex];
		}

		[[nodiscard]] RealT TimeAt(const std::size_t pointIndex) const noexcept
		{
			assert(pointIndex < _times.size());
			return _times[pointIndex];
		}

		[[nodiscard]] RealT StartTime() const noexcept
		{
			assert(!_times.empty());
			return _times.front();
		}

		[[nodiscard]] RealT EndTime() const noexcept
		{
			assert(!_times.empty());
			return _times.back();
		}

		[[nodiscard]] const std::vector<RealT>& Times() const noexcept { return _times; }

	private:
		std::vector<RealT> _times {};
	};
}	 // namespace pde

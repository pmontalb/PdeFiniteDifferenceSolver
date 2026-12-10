#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <limits>
#include <utility>
#include <vector>

namespace pde
{
	template<std::floating_point RealT = double>
	struct AxisSpec
	{
		// Lower coordinate bound of the axis.
		RealT min = 0;
		// Upper coordinate bound of the axis.
		RealT max = 1;
		// Number of grid nodes along the axis.
		std::size_t count = 128;
	};

	template<std::size_t DimT, std::floating_point RealT = double>
		requires (DimT >= 1 && DimT <= 3)
	class Grid
	{
	public:
		static constexpr std::size_t dimensions = DimT;
		using RealType = RealT;

		Grid() noexcept = default;

		[[nodiscard]] static Grid Uniform(const std::array<AxisSpec<RealT>, DimT>& axes) noexcept
		{
			std::array<std::vector<RealT>, DimT> coords {};
			for (std::size_t axis = 0; axis < DimT; ++axis)
			{
				const auto& spec = axes[axis];
				assert(spec.count >= 2);
				assert(spec.max > spec.min);

				std::vector<RealT> axisCoords(spec.count);
				const auto dx = (spec.max - spec.min) / static_cast<RealT>(spec.count - 1);
				for (std::size_t i = 0; i + 1 < spec.count; ++i)
					axisCoords[i] = spec.min + static_cast<RealT>(i) * dx;
				if (spec.count > 0)
					axisCoords[spec.count - 1] = spec.max;
				coords[axis] = std::move(axisCoords);
			}
			return FromCoordinates(std::move(coords));
		}

		[[nodiscard]] static Grid Uniform(const AxisSpec<RealT>& xAxis) noexcept
			requires (DimT == 1)
		{
			return Uniform(std::array<AxisSpec<RealT>, 1> { xAxis });
		}

		[[nodiscard]] static Grid Uniform(const AxisSpec<RealT>& xAxis, const AxisSpec<RealT>& yAxis) noexcept
			requires (DimT == 2)
		{
			return Uniform(std::array<AxisSpec<RealT>, 2> { xAxis, yAxis });
		}

		[[nodiscard]] static Grid Uniform(const AxisSpec<RealT>& xAxis, const AxisSpec<RealT>& yAxis, const AxisSpec<RealT>& zAxis) noexcept
			requires (DimT == 3)
		{
			return Uniform(std::array<AxisSpec<RealT>, 3> { xAxis, yAxis, zAxis });
		}

		// Periodic uniform grid on [min, max): count distinct nodes x_i = min + i * (max - min) / count.
		[[nodiscard]] static Grid Periodic(const std::array<AxisSpec<RealT>, DimT>& axes) noexcept
		{
			std::array<std::vector<RealT>, DimT> coords {};
			for (std::size_t axis = 0; axis < DimT; ++axis)
			{
				const auto& spec = axes[axis];
				assert(spec.count >= 2);
				assert(spec.max > spec.min);

				std::vector<RealT> axisCoords(spec.count);
				const auto dx = (spec.max - spec.min) / static_cast<RealT>(spec.count);
				for (std::size_t i = 0; i < spec.count; ++i)
					axisCoords[i] = spec.min + static_cast<RealT>(i) * dx;
				coords[axis] = std::move(axisCoords);
			}
			return FromCoordinates(std::move(coords));
		}

		[[nodiscard]] static Grid Periodic(const AxisSpec<RealT>& xAxis) noexcept
			requires (DimT == 1)
		{
			return Periodic(std::array<AxisSpec<RealT>, 1> { xAxis });
		}

		[[nodiscard]] static Grid Periodic(const AxisSpec<RealT>& xAxis, const AxisSpec<RealT>& yAxis) noexcept
			requires (DimT == 2)
		{
			return Periodic(std::array<AxisSpec<RealT>, 2> { xAxis, yAxis });
		}

		[[nodiscard]] static Grid Periodic(const AxisSpec<RealT>& xAxis, const AxisSpec<RealT>& yAxis, const AxisSpec<RealT>& zAxis) noexcept
			requires (DimT == 3)
		{
			return Periodic(std::array<AxisSpec<RealT>, 3> { xAxis, yAxis, zAxis });
		}

		[[nodiscard]] static Grid FromCoordinates(std::array<std::vector<RealT>, DimT> coords) noexcept
		{
			Grid grid {};
			grid._coords = std::move(coords);
			for (std::size_t axis = 0; axis < DimT; ++axis)
			{
				const auto& axisCoords = grid._coords[axis];
				assert(axisCoords.size() >= 2);

				std::vector<RealT> axisSpacings(axisCoords.size() - 1);
				for (std::size_t i = 0; i + 1 < axisCoords.size(); ++i)
				{
					const auto h = axisCoords[i + 1] - axisCoords[i];
					assert(h > 0);
					axisSpacings[i] = h;
				}
				grid._spacings[axis] = std::move(axisSpacings);
			}
			return grid;
		}

		[[nodiscard]] std::size_t Count(const std::size_t axis) const noexcept
		{
			assert(axis < DimT);
			return _coords[axis].size();
		}

		[[nodiscard]] std::size_t TotalPoints() const noexcept
		{
			std::size_t total = 1;
			for (std::size_t axis = 0; axis < DimT; ++axis)
				total *= _coords[axis].size();
			return total;
		}

		[[nodiscard]] RealT MinSpacing(const std::size_t axis) const noexcept
		{
			assert(axis < DimT);
			assert(!_spacings[axis].empty());
			return *std::min_element(_spacings[axis].begin(), _spacings[axis].end());
		}

		[[nodiscard]] RealT MinSpacing() const noexcept
		{
			RealT minH = std::numeric_limits<RealT>::max();
			for (std::size_t axis = 0; axis < DimT; ++axis)
				minH = std::min(minH, MinSpacing(axis));
			return minH;
		}

		[[nodiscard]] RealT MaxSpacing(const std::size_t axis) const noexcept
		{
			assert(axis < DimT);
			assert(!_spacings[axis].empty());
			return *std::max_element(_spacings[axis].begin(), _spacings[axis].end());
		}

		[[nodiscard]] RealT DomainMin(const std::size_t axis) const noexcept
		{
			assert(axis < DimT && !_coords[axis].empty());
			return _coords[axis].front();
		}

		[[nodiscard]] RealT DomainMax(const std::size_t axis) const noexcept
		{
			assert(axis < DimT && !_coords[axis].empty());
			return _coords[axis].back();
		}

		[[nodiscard]] const std::vector<RealT>& Coordinates(const std::size_t axis) const noexcept
		{
			assert(axis < DimT);
			return _coords[axis];
		}

		[[nodiscard]] const std::vector<RealT>& Spacings(const std::size_t axis) const noexcept
		{
			assert(axis < DimT);
			return _spacings[axis];
		}

	private:
		std::array<std::vector<RealT>, DimT> _coords {};
		std::array<std::vector<RealT>, DimT> _spacings {};
	};

	template<std::floating_point RealT = double>
	using Grid1D = Grid<1, RealT>;

	template<std::floating_point RealT = double>
	using Grid2D = Grid<2, RealT>;

	template<std::floating_point RealT = double>
	using Grid3D = Grid<3, RealT>;
}	 // namespace pde

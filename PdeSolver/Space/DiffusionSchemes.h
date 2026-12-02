#pragma once

#include <cstddef>

namespace pde
{
	struct Central2
	{
		static constexpr std::size_t order = 2;
		static constexpr std::size_t ghostCells = 1;
	};

	struct Central4
	{
		static constexpr std::size_t order = 4;
		static constexpr std::size_t ghostCells = 2;
	};
}	 // namespace pde

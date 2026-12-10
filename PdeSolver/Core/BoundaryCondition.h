#pragma once

#include <array>
#include <cassert>
#include <concepts>
#include <cstddef>

namespace pde
{
	enum class BoundaryType
	{
		Dirichlet,
		Neumann,
		Robin,
		Periodic,
		Outflow
	};

	template<std::floating_point RealT = double>
	struct BoundaryCondition
	{
		// Type of boundary condition applied at the face.
		BoundaryType type = BoundaryType::Dirichlet;
		// Prescribed boundary value, flux, or Robin right-hand side.
		RealT value = 0;
		// Coefficient multiplying the solution u in Robin conditions.
		RealT alpha = 1;
		// Coefficient multiplying the normal derivative du/dn in Robin conditions.
		RealT beta = 0;

		[[nodiscard]] static constexpr BoundaryCondition Dirichlet(const RealT val = 0) noexcept
		{
			return BoundaryCondition { .type = BoundaryType::Dirichlet, .value = val, .alpha = 1, .beta = 0 };
		}

		[[nodiscard]] static constexpr BoundaryCondition Neumann(const RealT flux = 0) noexcept
		{
			return BoundaryCondition { .type = BoundaryType::Neumann, .value = flux, .alpha = 0, .beta = 1 };
		}

		[[nodiscard]] static constexpr BoundaryCondition Robin(const RealT a, const RealT b, const RealT rhs) noexcept
		{
			return BoundaryCondition { .type = BoundaryType::Robin, .value = rhs, .alpha = a, .beta = b };
		}

		[[nodiscard]] static constexpr BoundaryCondition Periodic() noexcept
		{
			return BoundaryCondition { .type = BoundaryType::Periodic, .value = 0, .alpha = 0, .beta = 0 };
		}

		[[nodiscard]] static constexpr BoundaryCondition Outflow() noexcept
		{
			return BoundaryCondition { .type = BoundaryType::Outflow, .value = 0, .alpha = 0, .beta = 0 };
		}
	};

	// Face indexing: 2 * axis + 0 (min face), 2 * axis + 1 (max face).
	template<std::size_t DimT, std::floating_point RealT = double>
		requires (DimT >= 1 && DimT <= 3)
	struct BoundarySet
	{
		static constexpr std::size_t dimensions = DimT;
		static constexpr std::size_t numFaces = 2 * DimT;

		// Boundary conditions indexed as 2 * axis for low and 2 * axis + 1 for high.
		std::array<BoundaryCondition<RealT>, numFaces> faces {};

		[[nodiscard]] static constexpr BoundarySet All(const BoundaryCondition<RealT>& bc) noexcept
		{
			BoundarySet set {};
			for (std::size_t i = 0; i < numFaces; ++i)
				set.faces[i] = bc;
			return set;
		}

		[[nodiscard]] static constexpr BoundarySet Periodic() noexcept { return All(BoundaryCondition<RealT>::Periodic()); }

		[[nodiscard]] constexpr const BoundaryCondition<RealT>& Low(const std::size_t axis) const noexcept
		{
			assert(axis < DimT);
			return faces[2 * axis];
		}

		[[nodiscard]] constexpr BoundaryCondition<RealT>& Low(const std::size_t axis) noexcept
		{
			assert(axis < DimT);
			return faces[2 * axis];
		}

		[[nodiscard]] constexpr const BoundaryCondition<RealT>& High(const std::size_t axis) const noexcept
		{
			assert(axis < DimT);
			return faces[2 * axis + 1];
		}

		[[nodiscard]] constexpr BoundaryCondition<RealT>& High(const std::size_t axis) noexcept
		{
			assert(axis < DimT);
			return faces[2 * axis + 1];
		}

		constexpr void SetLow(const std::size_t axis, const BoundaryCondition<RealT>& bc) noexcept
		{
			assert(axis < DimT);
			faces[2 * axis] = bc;
		}

		constexpr void SetHigh(const std::size_t axis, const BoundaryCondition<RealT>& bc) noexcept
		{
			assert(axis < DimT);
			faces[2 * axis + 1] = bc;
		}

		[[nodiscard]] constexpr bool IsAxisPeriodic(const std::size_t axis) const noexcept
		{
			assert(axis < DimT);
			return faces[2 * axis].type == BoundaryType::Periodic && faces[2 * axis + 1].type == BoundaryType::Periodic;
		}
	};

	template<std::floating_point RealT = double>
	using BoundarySet1D = BoundarySet<1, RealT>;

	template<std::floating_point RealT = double>
	using BoundarySet2D = BoundarySet<2, RealT>;

	template<std::floating_point RealT = double>
	using BoundarySet3D = BoundarySet<3, RealT>;
}	 // namespace pde

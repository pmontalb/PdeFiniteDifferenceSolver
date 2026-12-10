#pragma once

#include "PdeSolver/Core/BoundaryCondition.h"
#include "PdeSolver/Core/Grid.h"

#include <LinearAlgebra.h>

#include <concepts>
#include <cstddef>

namespace pde
{
	// Pure Parabolic PDE: u_t = div(D grad u)
	template<std::size_t DimT, std::floating_point RealT = double, la::MemoryDomain ProviderT = la::defaultMemoryDomain>
		requires (DimT >= 1 && DimT <= 3)
	struct ParabolicPde
	{
		using RealType = RealT;
		static constexpr std::size_t dimensions = DimT;
		static constexpr la::MemoryDomain provider = ProviderT;
		static constexpr std::size_t timeOrder = 1;

		// Spatial grid on which the parabolic equation is discretized.
		Grid<DimT, RealT> grid {};

		// Isotropic scalar diffusion coefficient.
		RealT diffusion = 1;

		// Boundary conditions on all domain faces.
		BoundarySet<DimT, RealT> bc = BoundarySet<DimT, RealT>::All(BoundaryCondition<RealT>::Dirichlet());
	};

	template<std::floating_point RealT = double, la::MemoryDomain ProviderT = la::defaultMemoryDomain>
	using ParabolicPde1D = ParabolicPde<1, RealT, ProviderT>;

	template<std::floating_point RealT = double, la::MemoryDomain ProviderT = la::defaultMemoryDomain>
	using ParabolicPde2D = ParabolicPde<2, RealT, ProviderT>;

	template<std::floating_point RealT = double, la::MemoryDomain ProviderT = la::defaultMemoryDomain>
	using ParabolicPde3D = ParabolicPde<3, RealT, ProviderT>;
}	 // namespace pde

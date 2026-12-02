#pragma once

#include "PdeSolver/Core/BoundaryCondition.h"
#include "PdeSolver/Core/Grid.h"

#include <LinearAlgebra.h>

#include <concepts>
#include <cstddef>

namespace pde
{
	// Pure Parabolic PDE: u_t = div(D grad u)
	template<std::size_t DimT, std::floating_point RealT = double, la::Provider ProviderT = la::defaultProvider>
		requires (DimT >= 1 && DimT <= 3)
	struct ParabolicPde
	{
		using RealType = RealT;
		static constexpr std::size_t dimensions = DimT;
		static constexpr la::Provider provider = ProviderT;
		static constexpr std::size_t timeOrder = 1;

		Grid<DimT, RealT> grid {};
		RealT diffusion = RealT { 1 };
		BoundarySet<DimT, RealT> bc = BoundarySet<DimT, RealT>::All(BoundaryCondition<RealT>::Dirichlet());
	};

	template<std::floating_point RealT = double, la::Provider ProviderT = la::defaultProvider>
	using ParabolicPde1D = ParabolicPde<1, RealT, ProviderT>;

	template<std::floating_point RealT = double, la::Provider ProviderT = la::defaultProvider>
	using ParabolicPde2D = ParabolicPde<2, RealT, ProviderT>;

	template<std::floating_point RealT = double, la::Provider ProviderT = la::defaultProvider>
	using ParabolicPde3D = ParabolicPde<3, RealT, ProviderT>;
}	 // namespace pde

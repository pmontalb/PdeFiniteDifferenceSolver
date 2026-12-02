#pragma once

#include "PdeSolver/Core/BoundaryCondition.h"
#include "PdeSolver/Core/Grid.h"

#include <LinearAlgebra.h>

#include <concepts>
#include <cstddef>

namespace pde
{
	// Pure 2nd-order Hyperbolic Wave PDE: u_tt = c^2 * laplacian(u)
	template<std::size_t DimT, std::floating_point RealT = double, la::Provider ProviderT = la::defaultProvider>
		requires (DimT >= 1 && DimT <= 3)
	struct WavePde
	{
		using RealType = RealT;
		static constexpr std::size_t dimensions = DimT;
		static constexpr la::Provider provider = ProviderT;
		static constexpr std::size_t timeOrder = 2;

		Grid<DimT, RealT> grid {};
		RealT waveSpeed = RealT { 1 };
		BoundarySet<DimT, RealT> bc = BoundarySet<DimT, RealT>::All(BoundaryCondition<RealT>::Dirichlet());
	};

	template<std::floating_point RealT = double, la::Provider ProviderT = la::defaultProvider>
	using WavePde1D = WavePde<1, RealT, ProviderT>;

	template<std::floating_point RealT = double, la::Provider ProviderT = la::defaultProvider>
	using WavePde2D = WavePde<2, RealT, ProviderT>;

	template<std::floating_point RealT = double, la::Provider ProviderT = la::defaultProvider>
	using WavePde3D = WavePde<3, RealT, ProviderT>;
}	 // namespace pde

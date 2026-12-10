#pragma once

#include "PdeSolver/Core/BoundaryCondition.h"
#include "PdeSolver/Core/Grid.h"

#include <LinearAlgebra.h>

#include <concepts>
#include <cstddef>

namespace pde
{
	// Pure 2nd-order Hyperbolic Wave PDE: u_tt = c^2 * laplacian(u)
	template<std::size_t DimT, std::floating_point RealT = double, la::MemoryDomain ProviderT = la::defaultMemoryDomain>
		requires (DimT >= 1 && DimT <= 3)
	struct WavePde
	{
		using RealType = RealT;
		static constexpr std::size_t dimensions = DimT;
		static constexpr la::MemoryDomain provider = ProviderT;
		static constexpr std::size_t timeOrder = 2;

		// Spatial grid on which the wave equation is discretized.
		Grid<DimT, RealT> grid {};

		// Wave propagation speed c.
		RealT waveSpeed = 1;

		// Boundary conditions on all domain faces.
		BoundarySet<DimT, RealT> bc = BoundarySet<DimT, RealT>::All(BoundaryCondition<RealT>::Dirichlet());
	};

	template<std::floating_point RealT = double, la::MemoryDomain ProviderT = la::defaultMemoryDomain>
	using WavePde1D = WavePde<1, RealT, ProviderT>;

	template<std::floating_point RealT = double, la::MemoryDomain ProviderT = la::defaultMemoryDomain>
	using WavePde2D = WavePde<2, RealT, ProviderT>;

	template<std::floating_point RealT = double, la::MemoryDomain ProviderT = la::defaultMemoryDomain>
	using WavePde3D = WavePde<3, RealT, ProviderT>;
}	 // namespace pde

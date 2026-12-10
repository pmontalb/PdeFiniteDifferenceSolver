#pragma once

#include "PdeSolver/Core/BoundaryCondition.h"
#include "PdeSolver/Core/Grid.h"

#include <LinearAlgebra.h>

#include <array>
#include <concepts>
#include <cstddef>

namespace pde
{
	// Advection-Diffusion PDE: u_t + a . grad(u) = div(D grad u)
	template<std::size_t DimT, std::floating_point RealT = double, la::MemoryDomain ProviderT = la::defaultMemoryDomain>
		requires (DimT >= 1 && DimT <= 3)
	struct AdvectionDiffusionPde
	{
		using RealType = RealT;
		static constexpr std::size_t dimensions = DimT;
		static constexpr la::MemoryDomain provider = ProviderT;
		static constexpr std::size_t timeOrder = 1;

		// Spatial grid on which the equation is discretized.
		Grid<DimT, RealT> grid {};

		// Constant advection velocity vector along each axis.
		std::array<RealT, DimT> velocity {};

		// Isotropic scalar diffusion coefficient.
		RealT diffusion = RealT { 0.01 };

		// Boundary conditions on all domain faces.
		BoundarySet<DimT, RealT> bc = BoundarySet<DimT, RealT>::Periodic();
	};

	template<std::floating_point RealT = double, la::MemoryDomain ProviderT = la::defaultMemoryDomain>
	using AdvectionDiffusionPde1D = AdvectionDiffusionPde<1, RealT, ProviderT>;

	template<std::floating_point RealT = double, la::MemoryDomain ProviderT = la::defaultMemoryDomain>
	using AdvectionDiffusionPde2D = AdvectionDiffusionPde<2, RealT, ProviderT>;

	template<std::floating_point RealT = double, la::MemoryDomain ProviderT = la::defaultMemoryDomain>
	using AdvectionDiffusionPde3D = AdvectionDiffusionPde<3, RealT, ProviderT>;
}	 // namespace pde

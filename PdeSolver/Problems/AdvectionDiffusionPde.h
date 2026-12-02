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
	template<std::size_t DimT, std::floating_point RealT = double, la::Provider ProviderT = la::defaultProvider>
		requires (DimT >= 1 && DimT <= 3)
	struct AdvectionDiffusionPde
	{
		using RealType = RealT;
		static constexpr std::size_t dimensions = DimT;
		static constexpr la::Provider provider = ProviderT;
		static constexpr std::size_t timeOrder = 1;

		Grid<DimT, RealT> grid {};
		std::array<RealT, DimT> velocity {};
		RealT diffusion = RealT { 0.01 };
		BoundarySet<DimT, RealT> bc = BoundarySet<DimT, RealT>::Periodic();
	};

	template<std::floating_point RealT = double, la::Provider ProviderT = la::defaultProvider>
	using AdvectionDiffusionPde1D = AdvectionDiffusionPde<1, RealT, ProviderT>;

	template<std::floating_point RealT = double, la::Provider ProviderT = la::defaultProvider>
	using AdvectionDiffusionPde2D = AdvectionDiffusionPde<2, RealT, ProviderT>;

	template<std::floating_point RealT = double, la::Provider ProviderT = la::defaultProvider>
	using AdvectionDiffusionPde3D = AdvectionDiffusionPde<3, RealT, ProviderT>;
}	 // namespace pde

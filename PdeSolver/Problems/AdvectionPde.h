#pragma once

#include "PdeSolver/Core/BoundaryCondition.h"
#include "PdeSolver/Core/Grid.h"
#include "PdeSolver/Space/AdvectionSchemes.h"

#include <LinearAlgebra.h>

#include <array>
#include <concepts>
#include <cstddef>

namespace pde
{
	// Pure 1st-order Hyperbolic PDE:
	//   Linear:  u_t + sum_d a_d * d_d u = 0
	//   Burgers: u_t + sum_d a_d * d_d (0.5 * u^2) = 0
	template<std::size_t DimT, std::floating_point RealT = double, la::MemoryDomain DomainT = la::defaultMemoryDomain, AdvectionFluxType FluxTypeT = AdvectionFluxType::Linear>
		requires (DimT >= 1 && DimT <= 3)
	struct AdvectionPde
	{
		using RealType = RealT;
		static constexpr std::size_t dimensions = DimT;
		static constexpr la::MemoryDomain domain = DomainT;
		static constexpr std::size_t timeOrder = 1;
		static constexpr AdvectionFluxType fluxType = FluxTypeT;

		// Spatial grid on which the advection equation is discretized.
		Grid<DimT, RealT> grid {};

		// Constant advection velocity vector along each axis.
		std::array<RealT, DimT> velocity {};

		// Boundary conditions on all domain faces.
		BoundarySet<DimT, RealT> bc = BoundarySet<DimT, RealT>::Periodic();
	};

	template<std::floating_point RealT = double, la::MemoryDomain DomainT = la::defaultMemoryDomain, AdvectionFluxType FluxTypeT = AdvectionFluxType::Linear>
	using AdvectionPde1D = AdvectionPde<1, RealT, DomainT, FluxTypeT>;

	template<std::floating_point RealT = double, la::MemoryDomain DomainT = la::defaultMemoryDomain, AdvectionFluxType FluxTypeT = AdvectionFluxType::Linear>
	using AdvectionPde2D = AdvectionPde<2, RealT, DomainT, FluxTypeT>;

	template<std::floating_point RealT = double, la::MemoryDomain DomainT = la::defaultMemoryDomain, AdvectionFluxType FluxTypeT = AdvectionFluxType::Linear>
	using AdvectionPde3D = AdvectionPde<3, RealT, DomainT, FluxTypeT>;
}	 // namespace pde

#pragma once

#include "PdeSolver/Core/FieldTypes.h"
#include "PdeSolver/Problems/AdvectionDiffusionPde.h"
#include "PdeSolver/Problems/AdvectionPde.h"
#include "PdeSolver/Problems/ParabolicPde.h"
#include "PdeSolver/Problems/WavePde.h"
#include "PdeSolver/Space/AdvectionSchemes.h"
#include "PdeSolver/Space/DiffusionSchemes.h"
#include "PdeSolver/Space/SparseAssembly.h"

#include <LinearAlgebra.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <type_traits>
#include <vector>

namespace pde
{
	template<std::floating_point RealT>
	[[nodiscard]] consteval RealT DefaultIterativeTolerance() noexcept
	{
		if constexpr (std::is_same_v<RealT, float>)
			return 1e-5f;
		else
			return static_cast<RealT>(1e-11);
	}

	// Computes the inhomogeneous BC contribution scale * b_bc along a 1D axis and adds it to rhs.
	template<typename AdvSchemeT = Central2, std::floating_point RealT>
	inline void AddAxisBoundaryRhs1D(RealT* const __restrict rhs, const std::size_t stride, const std::vector<RealT>& spacings, const RealT velocity,
									 const RealT diffusion, const BoundaryCondition<RealT>& lowBc, const BoundaryCondition<RealT>& highBc, const RealT scale) noexcept
	{
		const std::size_t n = spacings.size() + 1;
		LA_ASSUME(n >= 2);

		// Low boundary (i = 0)
		if (lowBc.type == BoundaryType::Dirichlet || lowBc.type == BoundaryType::Neumann || lowBc.type == BoundaryType::Robin)
		{
			const RealT hMinus = spacings.front();
			const RealT hPlus = spacings.front();
			const RealT hAvg = hMinus;
			RealT cMinus = diffusion / (hMinus * hAvg);
			if constexpr (std::is_same_v<AdvSchemeT, Central2>)
				cMinus += velocity * hPlus / (hMinus * (hMinus + hPlus));
			else if (velocity >= RealT { 0 })
				cMinus += velocity / hMinus;

			RealT contrib = RealT { 0 };
			if (lowBc.type == BoundaryType::Dirichlet)
				contrib = RealT { 2 } * lowBc.value * cMinus;
			else if (lowBc.type == BoundaryType::Neumann)
				contrib = RealT { 2 } * hMinus * lowBc.value * cMinus;
			else
				contrib = (RealT { 2 } * hMinus * lowBc.value / lowBc.beta) * cMinus;

			rhs[0] += scale * contrib;
		}

		// High boundary (i = n - 1)
		if (highBc.type == BoundaryType::Dirichlet || highBc.type == BoundaryType::Neumann || highBc.type == BoundaryType::Robin)
		{
			const RealT hMinus = spacings.back();
			const RealT hPlus = spacings.back();
			const RealT hAvg = hPlus;
			RealT cPlus = diffusion / (hPlus * hAvg);
			if constexpr (std::is_same_v<AdvSchemeT, Central2>)
				cPlus += -velocity * hMinus / (hPlus * (hMinus + hPlus));
			else if (velocity < RealT { 0 })
				cPlus += -velocity / hPlus;

			RealT contrib = RealT { 0 };
			if (highBc.type == BoundaryType::Dirichlet)
				contrib = RealT { 2 } * highBc.value * cPlus;
			else if (highBc.type == BoundaryType::Neumann)
				contrib = RealT { 2 } * hPlus * highBc.value * cPlus;
			else
				contrib = (RealT { 2 } * hPlus * highBc.value / highBc.beta) * cPlus;

			rhs[(n - 1) * stride] += scale * contrib;
		}
	}

	template<typename AdvSchemeT = Central2, std::size_t DimT, std::floating_point RealT>
	inline void AddBoundaryRhs(auto&& rhs, const Grid<DimT, RealT>& grid, const std::array<RealT, DimT>& velocity, const RealT diffusion,
							   const BoundarySet<DimT, RealT>& bc, const RealT scale) noexcept
	{
		constexpr la::Provider provider = std::remove_cvref_t<decltype(rhs)>::ProviderValue;
		if constexpr (la::OnHost<provider>())
		{
			if constexpr (DimT == 1)
			{
				AddAxisBoundaryRhs1D<AdvSchemeT>(rhs.Data(), 1, grid.Spacings(0), velocity[0], diffusion, bc.Low(0), bc.High(0), scale);
			}
			else if constexpr (DimT == 2)
			{
				const std::size_t nx = grid.Count(0);
				const std::size_t ny = grid.Count(1);
				const std::size_t ld = rhs.LeadingDimension();
				for (std::size_t j = 0; j < ny; ++j)
					AddAxisBoundaryRhs1D<AdvSchemeT>(rhs.Data() + j * ld, 1, grid.Spacings(0), velocity[0], diffusion, bc.Low(0), bc.High(0), scale);
				for (std::size_t i = 0; i < nx; ++i)
					AddAxisBoundaryRhs1D<AdvSchemeT>(rhs.Data() + i, ld, grid.Spacings(1), velocity[1], diffusion, bc.Low(1), bc.High(1), scale);
			}
			else
			{
				const std::size_t nx = grid.Count(0);
				const std::size_t ny = grid.Count(1);
				const std::size_t nz = grid.Count(2);
				const std::size_t sCol = rhs.StrideCol();
				const std::size_t sSlice = rhs.StrideSlice();
				for (std::size_t k = 0; k < nz; ++k)
					for (std::size_t j = 0; j < ny; ++j)
						AddAxisBoundaryRhs1D<AdvSchemeT>(rhs.Data() + j * sCol + k * sSlice, 1, grid.Spacings(0), velocity[0], diffusion, bc.Low(0), bc.High(0), scale);
				for (std::size_t k = 0; k < nz; ++k)
					for (std::size_t i = 0; i < nx; ++i)
						AddAxisBoundaryRhs1D<AdvSchemeT>(rhs.Data() + i + k * sSlice, sCol, grid.Spacings(1), velocity[1], diffusion, bc.Low(1), bc.High(1), scale);
				for (std::size_t j = 0; j < ny; ++j)
					for (std::size_t i = 0; i < nx; ++i)
						AddAxisBoundaryRhs1D<AdvSchemeT>(rhs.Data() + i + j * sCol, sSlice, grid.Spacings(2), velocity[2], diffusion, bc.Low(2), bc.High(2), scale);
			}
		}
	}

	// Helper to extract velocity & diffusion from any linear PDE problem.
	template<typename ProblemT>
	[[nodiscard]] constexpr std::array<typename ProblemT::RealType, ProblemT::dimensions> ProblemVelocity(const ProblemT& problem) noexcept
	{
		using RealT = typename ProblemT::RealType;
		constexpr std::size_t dim = ProblemT::dimensions;
		if constexpr (requires { problem.velocity; })
			return problem.velocity;
		else
		{
			std::array<RealT, dim> zeros {};
			zeros.fill(RealT { 0 });
			return zeros;
		}
	}

	template<typename ProblemT>
	[[nodiscard]] constexpr typename ProblemT::RealType ProblemDiffusion(const ProblemT& problem) noexcept
	{
		using RealT = typename ProblemT::RealType;
		if constexpr (requires { problem.diffusion; })
			return problem.diffusion;
		else if constexpr (requires { problem.waveSpeed; })
			return problem.waveSpeed * problem.waveSpeed;
		else
			return RealT { 0 };
	}

	template<typename ProblemT>
	inline constexpr bool isSymmetricLinearProblem = !requires(const ProblemT& p) { p.velocity; };

	// Factored linear system (I - alpha * L) for 1D (tridiagonal / cyclic) or 2D/3D (CSR CG / BiCGSTAB).
	// Factored once per step and reused across multiple stages (e.g. TR-BDF2, TR-TR-BDF3).
	template<std::size_t DimT, std::floating_point RealT, la::Provider ProviderT, bool IsSymmetricT = true>
	class FactoredImplicitOperator
	{
	public:
		template<typename AdvSchemeT = Central2>
		bool Factor(const Grid<DimT, RealT>& grid, const std::array<RealT, DimT>& velocity, const RealT diffusion, const BoundarySet<DimT, RealT>& bc,
					const RealT alpha) noexcept
		{
			if constexpr (DimT == 1)
			{
				_op1D = AssembleTridiagonal1D<ProviderT, AdvSchemeT>(grid, velocity[0], diffusion, bc, -alpha, RealT { 1 });
				if (_op1D.isPeriodic)
					return _cyclicSolver.Factor(_op1D.matrix, _op1D.bottomLeft, _op1D.topRight);
				else
				{
					if constexpr (la::OnHost<ProviderT>())
						return _babeSolver.Factor(_op1D.matrix);
					else
						return _tridiagSolver.Factor(_op1D.matrix);
				}
			}
			else
			{
				if constexpr (DimT == 2)
					_csr = AssembleCsr2D<ProviderT, AdvSchemeT>(grid, velocity, diffusion, bc, -alpha, RealT { 1 });
				else
					_csr = AssembleCsr3D<ProviderT, AdvSchemeT>(grid, velocity, diffusion, bc, -alpha, RealT { 1 });

				const std::size_t maxIter = std::max<std::size_t>(200, 4 * _csr.Rows());
				if constexpr (IsSymmetricT)
				{
					_cgSolver = la::sparse::CgSolver<RealT, ProviderT>(maxIter, DefaultIterativeTolerance<RealT>());
					return _cgSolver.Factor(_csr);
				}
				else
				{
					_bicgSolver = la::sparse::BiCgStabSolver<RealT, ProviderT>(maxIter, DefaultIterativeTolerance<RealT>());
					return _bicgSolver.Factor(_csr);
				}
			}
		}

		// Solves A * x = b. x and b must be distinct for iterative solvers; x may contain an initial guess.
		bool Solve(auto&& x, const auto& b) noexcept
		{
			auto flatX = AsFlatVectorView<DimT, RealT, ProviderT>(x);
			const auto flatB = AsConstFlatVectorView<DimT, RealT, ProviderT>(b);
			if constexpr (DimT == 1)
			{
				if (_op1D.isPeriodic)
					return _cyclicSolver.Solve(flatX, flatB);
				else
				{
					if constexpr (la::OnHost<ProviderT>())
						return _babeSolver.Solve(flatX, flatB);
					else
						return _tridiagSolver.Solve(flatX, flatB);
				}
			}
			else
			{
				if constexpr (IsSymmetricT)
					return _cgSolver.Solve(flatX, flatB);
				else
					return _bicgSolver.Solve(flatX, flatB);
			}
		}

	private:
		TridiagonalOperator1D<RealT, ProviderT> _op1D {};
		la::BurnAtBothEndsTridiagonalSolver<RealT, ProviderT> _babeSolver {};
		la::TridiagonalSolver<RealT, ProviderT> _tridiagSolver {};
		la::CyclicTridiagonalSolver<RealT, ProviderT> _cyclicSolver {};

		la::SparseMatrix<RealT, ProviderT, la::SparseFormat::CSR> _csr {};
		la::sparse::CgSolver<RealT, ProviderT> _cgSolver {};
		la::sparse::BiCgStabSolver<RealT, ProviderT> _bicgSolver {};
	};
}	 // namespace pde

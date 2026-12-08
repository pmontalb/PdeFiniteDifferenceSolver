#pragma once

#include "PdeSolver/Core/FieldTypes.h"
#include "PdeSolver/Kernels/Device/Diffusion.h"
#include "PdeSolver/Kernels/Host/Diffusion.h"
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
#include <variant>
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
		host::kernel::AddAxisBoundaryRhs1D<RealT, AdvSchemeT>(rhs, stride, spacings, velocity, diffusion, lowBc, highBc, scale);
	}

	template<typename AdvSchemeT = Central2, std::size_t DimT, std::floating_point RealT>
	inline void AddBoundaryRhs(auto&& rhs, const Grid<DimT, RealT>& grid, const std::array<RealT, DimT>& velocity, const RealT diffusion,
							   const BoundarySet<DimT, RealT>& bc, const RealT scale) noexcept
	{
		constexpr la::MemoryDomain provider = std::remove_cvref_t<decltype(rhs)>::DomainValue;
		if constexpr (la::OnHost<provider>())
		{
			if constexpr (DimT == 1)
				host::kernel::AddBoundaryRhs1D<RealT, AdvSchemeT>(rhs.Data(), grid, velocity[0], diffusion, bc, scale);
			else if constexpr (DimT == 2)
				host::kernel::AddBoundaryRhs2D<RealT, AdvSchemeT>(rhs.Data(), rhs.LeadingDimension(), grid, velocity, diffusion, bc, scale);
			else
				host::kernel::AddBoundaryRhs3D<RealT, AdvSchemeT>(rhs.Data(), rhs.StrideCol(), rhs.StrideSlice(), grid, velocity, diffusion, bc, scale);
		}
		else
		{
			if constexpr (DimT == 1)
				device::kernel::AddBoundaryRhs1D<RealT, AdvSchemeT>(rhs.Data(), grid, velocity[0], diffusion, bc, scale);
			else if constexpr (DimT == 2)
				device::kernel::AddBoundaryRhs2D<RealT, AdvSchemeT>(rhs.Data(), rhs.LeadingDimension(), grid, velocity, diffusion, bc, scale);
			else
				device::kernel::AddBoundaryRhs3D<RealT, AdvSchemeT>(rhs.Data(), rhs.StrideCol(), rhs.StrideSlice(), grid, velocity, diffusion, bc, scale);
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
	template<std::size_t DimT, std::floating_point RealT, la::MemoryDomain ProviderT, bool IsSymmetricT = true>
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
				if constexpr (la::OnHost<ProviderT>())
				{
					if constexpr (DimT == 2)
						_csr = AssembleCsr2D<ProviderT, AdvSchemeT>(grid, velocity, diffusion, bc, -alpha, 1);
					else
						_csr = AssembleCsr3D<ProviderT, AdvSchemeT>(grid, velocity, diffusion, bc, -alpha, 1);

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
				else
				{
					assert(false && "2D/3D full implicit CSR iterative solvers require a host provider; use explicit or 1D implicit on CUDA");
					return false;
				}
			}
		}

		// Solves A * x = b. x and b must be distinct for iterative solvers; x may contain an initial guess.
		bool Solve(auto&& x, const auto& b) noexcept
		{
			if constexpr (DimT == 1)
			{
				auto flatX = AsFlatVectorView<DimT, RealT, ProviderT>(x);
				const auto flatB = AsConstFlatVectorView<DimT, RealT, ProviderT>(b);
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
				if constexpr (la::OnHost<ProviderT>())
				{
					const auto solveFlat = [&](auto&& vx, const auto& vb) noexcept -> bool
					{
						if constexpr (IsSymmetricT)
							return _cgSolver.Solve(vx, vb);
						else
							return _bicgSolver.Solve(vx, vb);
					};

					if (IsContiguousField<DimT>(x) && IsContiguousField<DimT>(b))
						return solveFlat(AsFlatVectorView<DimT, RealT, ProviderT>(x), AsConstFlatVectorView<DimT, RealT, ProviderT>(b));

					const std::size_t nTotal = FieldElementCount<DimT>(x);
					la::Vector<RealT, ProviderT> vecX(nTotal);
					la::Vector<RealT, ProviderT> vecB(nTotal);
					PackFieldToVector<DimT, RealT, ProviderT>(vecX.View(), x);
					PackFieldToVector<DimT, RealT, ProviderT>(vecB.View(), b);
					const bool ok = solveFlat(vecX.View(), vecB.View());
					if (ok)
						UnpackVectorToField<DimT, RealT, ProviderT>(x, vecX.View());
					return ok;
				}
				else
				{
					assert(false);
					return false;
				}
			}
		}

	private:
		using HostBabeSolver = std::conditional_t<la::OnHost<ProviderT>(), la::BurnAtBothEndsTridiagonalSolver<RealT, ProviderT>, std::monostate>;
		using HostCgSolver = std::conditional_t<la::OnHost<ProviderT>(), la::sparse::CgSolver<RealT, ProviderT>, std::monostate>;
		using HostBiCgSolver = std::conditional_t<la::OnHost<ProviderT>(), la::sparse::BiCgStabSolver<RealT, ProviderT>, std::monostate>;

		TridiagonalOperator1D<RealT, ProviderT> _op1D {};
		HostBabeSolver _babeSolver {};
		la::ThomasTridiagonalSolver<RealT, ProviderT> _tridiagSolver {};
		la::CyclicTridiagonalSolver<RealT, ProviderT> _cyclicSolver {};

		la::SparseMatrix<RealT, ProviderT, la::SparseFormat::CSR> _csr {};
		HostCgSolver _cgSolver {};
		HostBiCgSolver _bicgSolver {};
	};
}	 // namespace pde

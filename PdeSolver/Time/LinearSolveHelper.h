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
		constexpr la::MemoryDomain domain = std::remove_cvref_t<decltype(rhs)>::DomainValue;
		if constexpr (la::OnHost<domain>())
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
		constexpr auto dim = ProblemT::dimensions;
		if constexpr (requires { problem.velocity; })
			return problem.velocity;
		else
		{
			std::array<RealT, dim> zeros {};
			zeros.fill(0);
			return zeros;
		}
	}

	template<typename ProblemT>
	[[nodiscard]] constexpr typename ProblemT::RealType ProblemDiffusion(const ProblemT& problem) noexcept
	{
		if constexpr (requires { problem.diffusion; })
			return problem.diffusion;
		else if constexpr (requires { problem.waveSpeed; })
			return problem.waveSpeed * problem.waveSpeed;
		else
			return 0;
	}

	template<typename ProblemT>
	inline constexpr bool isSymmetricLinearProblem = !requires(const ProblemT& p) { p.velocity; };

	// Factored linear system (I - alpha * L) for 1D (tridiagonal / cyclic) or 2D/3D (CSR CG / BiCGSTAB).
	// Factored once per step and reused across multiple stages (e.g. TR-BDF2, TR-TR-BDF3).
	template<std::size_t DimT, std::floating_point RealT, la::MemoryDomain DomainT, bool IsSymmetricT = true>
	class FactoredImplicitOperator
	{
	public:
		template<typename AdvSchemeT = Central2>
		bool Factor(const Grid<DimT, RealT>& grid, const std::array<RealT, DimT>& velocity, const RealT diffusion, const BoundarySet<DimT, RealT>& bc,
					const RealT alpha) noexcept
		{
			if constexpr (DimT == 1)
			{
				_op1D = AssembleTridiagonal1D<DomainT, AdvSchemeT>(grid, velocity[0], diffusion, bc, -alpha, 1);
				if (_op1D.isPeriodic)
					return _cyclicSolver.Factor(_op1D.matrix, _op1D.bottomLeft, _op1D.topRight);
				else
				{
					if constexpr (la::OnHost<DomainT>())
						return _babeSolver.Factor(_op1D.matrix);
					else
						return _tridiagSolver.Factor(_op1D.matrix);
				}
			}
			else
			{
				if constexpr (DimT == 2)
					_csr = AssembleCsr2D<DomainT, AdvSchemeT>(grid, velocity, diffusion, bc, -alpha, 1);
				else
					_csr = AssembleCsr3D<DomainT, AdvSchemeT>(grid, velocity, diffusion, bc, -alpha, 1);

				if constexpr (la::OnHost<DomainT>())
				{
					const auto maxIter = std::max<std::size_t>(200, 4 * _csr.Rows());
					if constexpr (IsSymmetricT)
					{
						_cgSolver = la::sparse::CgSolver<RealT, DomainT>(maxIter, DefaultIterativeTolerance<RealT>());
						return _cgSolver.Factor(_csr);
					}
					else
					{
						_bicgSolver = la::sparse::BiCgStabSolver<RealT, DomainT>(maxIter, DefaultIterativeTolerance<RealT>());
						return _bicgSolver.Factor(_csr);
					}
				}
				else
				{
#ifdef PDE_USE_CUDA
					const auto nTotal = _csr.Rows();
					if (_qrSol.Rows() != nTotal || _qrSol.Cols() != 1)
					{
						_qrSol = la::Matrix<RealT, DomainT>(nTotal, 1);
						_qrRhs = la::Matrix<RealT, DomainT>(nTotal, 1);
					}
					return _qrSolver.Precompute(_csr);
#else
					assert(false);
					return false;
#endif
				}
			}
		}

		// Solves A * x = b. x and b must be distinct for iterative solvers; x may contain an initial guess.
		bool Solve(auto&& x, const auto& b) noexcept
		{
			if constexpr (DimT == 1)
			{
				auto flatX = AsFlatVectorView<DimT, RealT, DomainT>(x);
				const auto flatB = AsConstFlatVectorView<DimT, RealT, DomainT>(b);
				if (_op1D.isPeriodic)
					return _cyclicSolver.Solve(flatX, flatB);
				else
				{
					if constexpr (la::OnHost<DomainT>())
						return _babeSolver.Solve(flatX, flatB);
					else
						return _tridiagSolver.Solve(flatX, flatB);
				}
			}
			else
			{
				if constexpr (la::OnHost<DomainT>())
				{
					const auto solveFlat = [&](auto&& vx, const auto& vb) noexcept -> bool
					{
						if constexpr (IsSymmetricT)
							return _cgSolver.Solve(vx, vb);
						else
							return _bicgSolver.Solve(vx, vb);
					};

					if (IsContiguousField<DimT>(x) && IsContiguousField<DimT>(b))
						return solveFlat(AsFlatVectorView<DimT, RealT, DomainT>(x), AsConstFlatVectorView<DimT, RealT, DomainT>(b));

					const auto nTotal = FieldElementCount<DimT>(x);
					la::Vector<RealT, DomainT> vecX(nTotal);
					la::Vector<RealT, DomainT> vecB(nTotal);
					PackFieldToVector<DimT, RealT, DomainT>(vecX.View(), x);
					PackFieldToVector<DimT, RealT, DomainT>(vecB.View(), b);
					const auto ok = solveFlat(vecX.View(), vecB.View());
					if (ok)
						UnpackVectorToField<DimT, RealT, DomainT>(x, vecX.View());
					return ok;
				}
				else
				{
#ifdef PDE_USE_CUDA
					const auto nTotal = FieldElementCount<DimT>(x);
					bool ok = false;
					if (IsContiguousField<DimT>(b))
					{
						const la::MatrixView<const RealT, DomainT> bView(b.Data(), nTotal, 1, nTotal);
						ok = _qrSolver.Solve(_qrSol, bView);
					}
					else
					{
						PackFieldToVector<DimT, RealT, DomainT>(_qrRhs.Column(0), b);
						ok = _qrSolver.Solve(_qrSol, _qrRhs.View());
					}
					if (ok)
					{
						if (IsContiguousField<DimT>(x))
							la::Copy(AsFlatVectorView<DimT, RealT, DomainT>(x), _qrSol.Column(0));
						else
							UnpackVectorToField<DimT, RealT, DomainT>(x, _qrSol.Column(0));
					}
					return ok;
#else
					assert(false);
					return false;
#endif
				}
			}
		}

	private:
		using HostBabeSolver = std::conditional_t<la::OnHost<DomainT>(), la::BurnAtBothEndsTridiagonalSolver<RealT, DomainT>, std::monostate>;
		using HostCgSolver = std::conditional_t<la::OnHost<DomainT>(), la::sparse::CgSolver<RealT, DomainT>, std::monostate>;
		using HostBiCgSolver = std::conditional_t<la::OnHost<DomainT>(), la::sparse::BiCgStabSolver<RealT, DomainT>, std::monostate>;
#ifdef PDE_USE_CUDA
		using DeviceQrSolver = std::conditional_t<!la::OnHost<DomainT>(), la::QrSparseSolver<RealT, DomainT>, std::monostate>;
		using DeviceBufferMatrix = std::conditional_t<!la::OnHost<DomainT>(), la::Matrix<RealT, DomainT>, std::monostate>;
#else
		using DeviceQrSolver = std::monostate;
		using DeviceBufferMatrix = std::monostate;
#endif

		TridiagonalOperator1D<RealT, DomainT> _op1D {};
		HostBabeSolver _babeSolver {};
		la::ThomasTridiagonalSolver<RealT, DomainT> _tridiagSolver {};
		la::CyclicTridiagonalSolver<RealT, DomainT> _cyclicSolver {};

		la::SparseMatrix<RealT, DomainT, la::SparseFormat::CSR> _csr {};
		HostCgSolver _cgSolver {};
		HostBiCgSolver _bicgSolver {};
		DeviceQrSolver _qrSolver {};
		DeviceBufferMatrix _qrSol {};
		DeviceBufferMatrix _qrRhs {};
	};
}	 // namespace pde

#pragma once

#include "PdeSolver/Core/BoundaryCondition.h"
#include "PdeSolver/Core/Grid.h"
#include "PdeSolver/Core/Macros.h"
#include "PdeSolver/Space/AdvectionSchemes.h"
#include "PdeSolver/Space/DiffusionSchemes.h"

#include <LinearAlgebra.h>

#include <concepts>
#include <cstddef>
#include <type_traits>
#include <vector>

namespace pde
{
	template<std::floating_point RealT, la::MemoryDomain ProviderT = la::defaultMemoryDomain>
	struct TridiagonalOperator1D
	{
		// Tridiagonal matrix holding the lower, main, and upper diagonals.
		la::TridiagonalMatrix<RealT, ProviderT> matrix {};
		// Corner entry at (n - 1, 0) for periodic boundary wrap-around.
		RealT bottomLeft = 0;
		// Corner entry at (0, n - 1) for periodic boundary wrap-around.
		RealT topRight = 0;
		// Whether the operator includes periodic wrap-around corner entries.
		bool isPeriodic = false;
	};

	// Assembles the 1D finite-difference operator:
	//   A = diagShift * I + scale * (diffusion * d^2/dx^2 - velocity * d/dx)
	// Supports arbitrary (uniform or non-uniform) spacings and Periodic / Dirichlet / Neumann / Outflow BCs.
	// AdvSchemeT may be Central2 or Upwind1.
	template<la::MemoryDomain ProviderT = la::defaultMemoryDomain, typename AdvSchemeT = Central2, std::floating_point RealT>
		requires (std::is_same_v<AdvSchemeT, Central2> || std::is_same_v<AdvSchemeT, Upwind1>)
	[[nodiscard]] inline TridiagonalOperator1D<RealT, ProviderT> AssembleTridiagonalAxis(const std::vector<RealT>& spacings, const std::type_identity_t<RealT> velocity,
																						 const std::type_identity_t<RealT> diffusion, const BoundaryCondition<RealT>& lowBc,
																						 const BoundaryCondition<RealT>& highBc, const std::type_identity_t<RealT> scale = 1,
																						 const std::type_identity_t<RealT> diagShift = 0) noexcept
	{
		const auto n = spacings.size() + 1;
		PDE_ASSUME(n >= 2);

		std::vector<RealT> lower(n, 0);
		std::vector<RealT> diag(n, diagShift);
		std::vector<RealT> upper(n, 0);
		RealT bottomLeft = 0;
		RealT topRight = 0;
		const auto periodic = (lowBc.type == BoundaryType::Periodic && highBc.type == BoundaryType::Periodic);

		for (std::size_t i = 0; i < n; ++i)
		{
			const auto hMinus = (i == 0) ? spacings.front() : spacings[i - 1];
			const auto hPlus = (i + 1 == n) ? spacings.back() : spacings[i];
			const auto hAvg = RealT { 0.5 } * (hMinus + hPlus);

			// Diffusion: D * ((u_{i+1} - u_i)/hPlus - (u_i - u_{i-1})/hMinus) / hAvg
			RealT cMinus = diffusion / (hMinus * hAvg);
			RealT cZero = -diffusion * (1 / hMinus + 1 / hPlus) / hAvg;
			RealT cPlus = diffusion / (hPlus * hAvg);

			// Advection: -a * du/dx
			if constexpr (std::is_same_v<AdvSchemeT, Central2>)
			{
				const auto sumH = hMinus + hPlus;
				cMinus += velocity * hPlus / (hMinus * sumH);
				cZero += -velocity * (hPlus - hMinus) / (hMinus * hPlus);
				cPlus += -velocity * hMinus / (hPlus * sumH);
			}
			else
			{
				if (velocity >= 0)
				{
					cMinus += velocity / hMinus;
					cZero += -velocity / hMinus;
				}
				else
				{
					cZero += velocity / hPlus;
					cPlus += -velocity / hPlus;
				}
			}

			cMinus *= scale;
			cZero *= scale;
			cPlus *= scale;

			if (i == 0)
			{
				if (periodic)
				{
					topRight = cMinus;
					diag[0] += cZero;
					upper[0] = cPlus;
				}
				else if (lowBc.type == BoundaryType::Dirichlet)
				{
					// Odd reflection around boundary value: u_{-1} = 2*g - u_1 => coeff of u_1 shifts by -cMinus
					diag[0] += cZero;
					upper[0] = cPlus - cMinus;
				}
				else if (lowBc.type == BoundaryType::Neumann)
				{
					// u_{-1} = u_1 + 2*h*g => coeff of u_1 shifts by +cMinus
					diag[0] += cZero;
					upper[0] = cPlus + cMinus;
				}
				else if (lowBc.type == BoundaryType::Outflow)
				{
					// u_{-1} = u_0 => coeff of u_0 shifts by +cMinus
					diag[0] += cZero + cMinus;
					upper[0] = cPlus;
				}
				else
				{
					// Robin: alpha * u_0 + beta * (u_{-1} - u_1) / (2*h) = g
					const auto coeffU0 = -2 * hMinus * lowBc.alpha / lowBc.beta;
					diag[0] += cZero + cMinus * coeffU0;
					upper[0] = cPlus + cMinus;
				}
			}
			else if (i + 1 == n)
			{
				if (periodic)
				{
					lower[n - 1] = cMinus;
					diag[n - 1] += cZero;
					bottomLeft = cPlus;
				}
				else if (highBc.type == BoundaryType::Dirichlet)
				{
					lower[n - 1] = cMinus - cPlus;
					diag[n - 1] += cZero;
				}
				else if (highBc.type == BoundaryType::Neumann)
				{
					lower[n - 1] = cMinus + cPlus;
					diag[n - 1] += cZero;
				}
				else if (highBc.type == BoundaryType::Outflow)
				{
					lower[n - 1] = cMinus;
					diag[n - 1] += cZero + cPlus;
				}
				else
				{
					const auto coeffUN = -2 * hPlus * highBc.alpha / highBc.beta;
					lower[n - 1] = cMinus + cPlus;
					diag[n - 1] += cZero + cPlus * coeffUN;
				}
			}
			else
			{
				lower[i] = cMinus;
				diag[i] += cZero;
				upper[i] = cPlus;
			}
		}

		TridiagonalOperator1D<RealT, ProviderT> op {};
		op.matrix = la::TridiagonalMatrix<RealT, ProviderT>(la::Vector<RealT, ProviderT>(lower), la::Vector<RealT, ProviderT>(diag), la::Vector<RealT, ProviderT>(upper));
		op.bottomLeft = bottomLeft;
		op.topRight = topRight;
		op.isPeriodic = periodic;
		return op;
	}

	template<la::MemoryDomain ProviderT = la::defaultMemoryDomain, typename AdvSchemeT = Central2, std::floating_point RealT>
	[[nodiscard]] inline TridiagonalOperator1D<RealT, ProviderT> AssembleTridiagonal1D(const Grid1D<RealT>& grid, const std::type_identity_t<RealT> velocity,
																					   const std::type_identity_t<RealT> diffusion, const BoundarySet1D<RealT>& bc,
																					   const std::type_identity_t<RealT> scale = 1,
																					   const std::type_identity_t<RealT> diagShift = 0) noexcept
	{
		return AssembleTridiagonalAxis<ProviderT, AdvSchemeT>(grid.Spacings(0), velocity, diffusion, bc.Low(0), bc.High(0), scale, diagShift);
	}

	// Assembles a 2D CSR operator: A = diagShift * I + scale * (D * laplacian - vx * d/dx - vy * d/dy)
	// Indexing matches column-major la::Matrix: flatIdx(i, j) = i + j * nx.
	template<la::MemoryDomain ProviderT = la::defaultMemoryDomain, typename AdvSchemeT = Central2, std::floating_point RealT>
	[[nodiscard]] inline la::SparseMatrix<RealT, ProviderT, la::SparseFormat::CSR> AssembleCsr2D(const Grid2D<RealT>& grid, const std::array<RealT, 2>& velocity,
																								 const std::type_identity_t<RealT> diffusion, const BoundarySet2D<RealT>& bc,
																								 const std::type_identity_t<RealT> scale = 1,
																								 const std::type_identity_t<RealT> diagShift = 0) noexcept
	{
		const auto nx = grid.Count(0);
		const auto ny = grid.Count(1);
		const auto total = nx * ny;

		const auto opX = AssembleTridiagonalAxis<la::host::defaultHostDomain, AdvSchemeT>(grid.Spacings(0), velocity[0], diffusion, bc.Low(0), bc.High(0), scale, 0);
		const auto opY = AssembleTridiagonalAxis<la::host::defaultHostDomain, AdvSchemeT>(grid.Spacings(1), velocity[1], diffusion, bc.Low(1), bc.High(1), scale, 0);

		const auto& lx = opX.matrix.GetLowerDiagonal();
		const auto& dx = opX.matrix.GetDiagonal();
		const auto& ux = opX.matrix.GetUpperDiagonal();
		const auto& ly = opY.matrix.GetLowerDiagonal();
		const auto& dy = opY.matrix.GetDiagonal();
		const auto& uy = opY.matrix.GetUpperDiagonal();

		using Triple = la::SparseKeyValueTriple<RealT>;
		std::vector<Triple> triples;
		triples.reserve(5 * total);

		const auto idx = [nx](const std::size_t i, const std::size_t j) noexcept { return i + j * nx; };

		for (std::size_t j = 0; j < ny; ++j)
		{
			for (std::size_t i = 0; i < nx; ++i)
			{
				const auto row = idx(i, j);
				triples.push_back(Triple { row, row, diagShift + dx[i] + dy[j] });

				if (i > 0)
					triples.push_back(Triple { row, idx(i - 1, j), lx[i] });
				else if (opX.isPeriodic)
					triples.push_back(Triple { row, idx(nx - 1, j), opX.topRight });

				if (i + 1 < nx)
					triples.push_back(Triple { row, idx(i + 1, j), ux[i] });
				else if (opX.isPeriodic)
					triples.push_back(Triple { row, idx(0, j), opX.bottomLeft });

				if (j > 0)
					triples.push_back(Triple { row, idx(i, j - 1), ly[j] });
				else if (opY.isPeriodic)
					triples.push_back(Triple { row, idx(i, ny - 1), opY.topRight });

				if (j + 1 < ny)
					triples.push_back(Triple { row, idx(i, j + 1), uy[j] });
				else if (opY.isPeriodic)
					triples.push_back(Triple { row, idx(i, 0), opY.bottomLeft });
			}
		}

		return la::SparseMatrix<RealT, ProviderT, la::SparseFormat::CSR>(triples, total, total);
	}

	// Assembles a 3D CSR operator: A = diagShift * I + scale * (D * laplacian - v . grad)
	// Indexing matches ColumnRowDepthTensor: flatIdx(i, j, k) = i + j * nx + k * nx * ny.
	template<la::MemoryDomain ProviderT = la::defaultMemoryDomain, typename AdvSchemeT = Central2, std::floating_point RealT>
	[[nodiscard]] inline la::SparseMatrix<RealT, ProviderT, la::SparseFormat::CSR> AssembleCsr3D(const Grid3D<RealT>& grid, const std::array<RealT, 3>& velocity,
																								 const std::type_identity_t<RealT> diffusion, const BoundarySet3D<RealT>& bc,
																								 const std::type_identity_t<RealT> scale = 1,
																								 const std::type_identity_t<RealT> diagShift = 0) noexcept
	{
		const auto nx = grid.Count(0);
		const auto ny = grid.Count(1);
		const auto nz = grid.Count(2);
		const auto total = nx * ny * nz;

		const auto opX = AssembleTridiagonalAxis<la::host::defaultHostDomain, AdvSchemeT>(grid.Spacings(0), velocity[0], diffusion, bc.Low(0), bc.High(0), scale, 0);
		const auto opY = AssembleTridiagonalAxis<la::host::defaultHostDomain, AdvSchemeT>(grid.Spacings(1), velocity[1], diffusion, bc.Low(1), bc.High(1), scale, 0);
		const auto opZ = AssembleTridiagonalAxis<la::host::defaultHostDomain, AdvSchemeT>(grid.Spacings(2), velocity[2], diffusion, bc.Low(2), bc.High(2), scale, 0);

		const auto& lx = opX.matrix.GetLowerDiagonal();
		const auto& dx = opX.matrix.GetDiagonal();
		const auto& ux = opX.matrix.GetUpperDiagonal();
		const auto& ly = opY.matrix.GetLowerDiagonal();
		const auto& dy = opY.matrix.GetDiagonal();
		const auto& uy = opY.matrix.GetUpperDiagonal();
		const auto& lz = opZ.matrix.GetLowerDiagonal();
		const auto& dz = opZ.matrix.GetDiagonal();
		const auto& uz = opZ.matrix.GetUpperDiagonal();

		using Triple = la::SparseKeyValueTriple<RealT>;
		std::vector<Triple> triples;
		triples.reserve(7 * total);

		const auto idx = [nx, ny](const std::size_t i, const std::size_t j, const std::size_t k) noexcept { return i + j * nx + k * nx * ny; };

		for (std::size_t k = 0; k < nz; ++k)
		{
			for (std::size_t j = 0; j < ny; ++j)
			{
				for (std::size_t i = 0; i < nx; ++i)
				{
					const auto row = idx(i, j, k);
					triples.push_back(Triple { row, row, diagShift + dx[i] + dy[j] + dz[k] });

					if (i > 0)
						triples.push_back(Triple { row, idx(i - 1, j, k), lx[i] });
					else if (opX.isPeriodic)
						triples.push_back(Triple { row, idx(nx - 1, j, k), opX.topRight });

					if (i + 1 < nx)
						triples.push_back(Triple { row, idx(i + 1, j, k), ux[i] });
					else if (opX.isPeriodic)
						triples.push_back(Triple { row, idx(0, j, k), opX.bottomLeft });

					if (j > 0)
						triples.push_back(Triple { row, idx(i, j - 1, k), ly[j] });
					else if (opY.isPeriodic)
						triples.push_back(Triple { row, idx(i, ny - 1, k), opY.topRight });

					if (j + 1 < ny)
						triples.push_back(Triple { row, idx(i, j + 1, k), uy[j] });
					else if (opY.isPeriodic)
						triples.push_back(Triple { row, idx(i, 0, k), opY.bottomLeft });

					if (k > 0)
						triples.push_back(Triple { row, idx(i, j, k - 1), lz[k] });
					else if (opZ.isPeriodic)
						triples.push_back(Triple { row, idx(i, j, nz - 1), opZ.topRight });

					if (k + 1 < nz)
						triples.push_back(Triple { row, idx(i, j, k + 1), uz[k] });
					else if (opZ.isPeriodic)
						triples.push_back(Triple { row, idx(i, j, 0), opZ.bottomLeft });
				}
			}
		}

		return la::SparseMatrix<RealT, ProviderT, la::SparseFormat::CSR>(triples, total, total);
	}
}	 // namespace pde

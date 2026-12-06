#pragma once

#include "PdeSolver/Core/FieldTypes.h"
#include "PdeSolver/Space/SparseAssembly.h"
#include "PdeSolver/Space/SpatialOperator.h"
#include "PdeSolver/Time/LinearSolveHelper.h"

#include <LinearAlgebra.h>

#include <array>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <type_traits>
#include <vector>

namespace pde
{
	// 2D 2nd-order Peaceman-Rachford ADI.
	struct PeacemanRachfordAdi
	{
		static constexpr std::size_t order = 2;
	};

	// 2D & 3D 2nd-order Douglas-Gunn / Douglas-Rachford ADI (theta = 1/2).
	struct DouglasRachfordAdi
	{
		static constexpr std::size_t order = 2;
	};

	// 2D & 3D 2nd-order L-stable Hundsdorfer-Verwer ADI (theta = 1 - 1/sqrt(2)).
	struct HundsdorferVerwerAdi
	{
		static constexpr std::size_t order = 2;
	};

	template<typename T>
	inline constexpr bool isAdiTimeScheme =
		std::is_same_v<T, PeacemanRachfordAdi> || std::is_same_v<T, DouglasRachfordAdi> || std::is_same_v<T, HundsdorferVerwerAdi>;

	template<std::floating_point RealT>
	[[nodiscard]] consteval RealT HundsdorferVerwerTheta() noexcept
	{
		double x = 1.4142135623730950488;
		for (int i = 0; i < 6; ++i)
			x = 0.5 * (x + 2.0 / x);
		return static_cast<RealT>(1.0 - 1.0 / x);
	}

	template<std::size_t DimT, std::floating_point RealT, la::MemoryDomain ProviderT>
	struct AdiWorkspace
	{
		FieldStorageT<DimT, RealT, ProviderT> bufA {};
		FieldStorageT<DimT, RealT, ProviderT> bufB {};
		FieldStorageT<DimT, RealT, ProviderT> bufC {};
		FieldStorageT<DimT, RealT, ProviderT> bufD {};
		la::Matrix<RealT, ProviderT> gatherMat {};
		SpatialScratch<DimT, RealT, ProviderT> spatialScratch {};

		void EnsureAllocated(const Grid<DimT, RealT>& grid, const bool needExtra) noexcept
		{
			if (bufA.Empty())
				bufA = MakeZeroField<ProviderT>(grid);
			if (bufB.Empty())
				bufB = MakeZeroField<ProviderT>(grid);
			if (needExtra)
			{
				if (bufC.Empty())
					bufC = MakeZeroField<ProviderT>(grid);
				if (bufD.Empty())
					bufD = MakeZeroField<ProviderT>(grid);
			}
		}
	};

	// Applies the 1D directional operator L_axis(u) along axis AxisT (0=x, 1=y, 2=z) on a 2D/3D field.
	template<std::size_t AxisT, typename AdvSchemeT, std::size_t DimT, std::floating_point RealT>
	inline void ApplyDirectionalOperator(auto&& out, const auto& u, const Grid<DimT, RealT>& grid, const RealT velocity, const RealT diffusion,
										 const BoundarySet<DimT, RealT>& bc, std::vector<RealT>& lineBuf) noexcept
	{
		constexpr la::MemoryDomain provider = std::remove_cvref_t<decltype(out)>::DomainValue;
		static_assert(la::OnHost<provider>(), "Host directional operator requires a host provider");
		const auto& h = grid.Spacings(AxisT);
		const std::size_t n = grid.Count(AxisT);
		if (lineBuf.size() < n + 2)
			lineBuf.resize(n + 2);

		const auto evalLine = [&](RealT* const dst, const std::size_t strideDst, const RealT* const src, const std::size_t strideSrc)
		{
			host::kernel::FillGhostCells1D<RealT, 1>(lineBuf.data(), src, n, strideSrc, h.front(), h.back(), bc.Low(AxisT), bc.High(AxisT));
			host::kernel::DiffusionCentral2_1D<RealT, false>(dst, strideDst, lineBuf.data(), h.data(), n, diffusion);
			if (!la::IsEqual(velocity, RealT { 0 }))
			{
				if constexpr (std::is_same_v<AdvSchemeT, Central2>)
					host::kernel::AdvectionCentral2_1D<RealT, true>(dst, strideDst, lineBuf.data(), h.data(), n, velocity);
				else
					host::kernel::AdvectionUpwind1_1D<RealT, true>(dst, strideDst, lineBuf.data(), h.data(), n, velocity);
			}
		};

		if constexpr (DimT == 2)
		{
			const std::size_t nx = grid.Count(0);
			const std::size_t ny = grid.Count(1);
			if constexpr (AxisT == 0)
			{
				for (std::size_t j = 0; j < ny; ++j)
					evalLine(out.Data() + j * out.LeadingDimension(), 1, u.Data() + j * u.LeadingDimension(), 1);
			}
			else
			{
				for (std::size_t i = 0; i < nx; ++i)
					evalLine(out.Data() + i, out.LeadingDimension(), u.Data() + i, u.LeadingDimension());
			}
		}
		else
		{
			const std::size_t nx = grid.Count(0);
			const std::size_t ny = grid.Count(1);
			const std::size_t nz = grid.Count(2);
			if constexpr (AxisT == 0)
			{
				for (std::size_t k = 0; k < nz; ++k)
					for (std::size_t j = 0; j < ny; ++j)
						evalLine(out.Data() + j * out.StrideCol() + k * out.StrideSlice(), 1, u.Data() + j * u.StrideCol() + k * u.StrideSlice(), 1);
			}
			else if constexpr (AxisT == 1)
			{
				for (std::size_t k = 0; k < nz; ++k)
					for (std::size_t i = 0; i < nx; ++i)
						evalLine(out.Data() + i + k * out.StrideSlice(), out.StrideCol(), u.Data() + i + k * u.StrideSlice(), u.StrideCol());
			}
			else
			{
				for (std::size_t j = 0; j < ny; ++j)
					for (std::size_t i = 0; i < nx; ++i)
						evalLine(out.Data() + i + j * out.StrideCol(), out.StrideSlice(), u.Data() + i + j * u.StrideCol(), u.StrideSlice());
			}
		}
	}

	// Factored 1D axis solver for ADI sweeps along axis AxisT (handles both tridiagonal and periodic cyclic systems).
	template<std::floating_point RealT, la::MemoryDomain ProviderT>
	class AdiAxisSolver
	{
	public:
		template<typename AdvSchemeT>
		bool Factor(const std::vector<RealT>& spacings, const RealT velocity, const RealT diffusion, const BoundaryCondition<RealT>& lowBc,
					const BoundaryCondition<RealT>& highBc, const RealT alpha) noexcept
		{
			_op = AssembleTridiagonalAxis<ProviderT, AdvSchemeT>(spacings, velocity, diffusion, lowBc, highBc, -alpha, RealT { 1 });
			if (_op.isPeriodic)
				return _cyclic.Factor(_op.matrix, _op.bottomLeft, _op.topRight);
			return _tridiag.Factor(_op.matrix);
		}

		// Solves (I - alpha * L_axis) x = x in-place across all lines of a 2D or 3D field.
		template<std::size_t AxisT, typename AdvSchemeT, std::size_t DimT>
		void SolveInPlace(auto&& field, const Grid<DimT, RealT>& grid, const RealT velocity, const RealT diffusion, const BoundarySet<DimT, RealT>& bc,
						  const RealT alpha, la::Matrix<RealT, ProviderT>& gatherMat) const noexcept
		{
			const auto& h = grid.Spacings(AxisT);
			const auto& lowBc = bc.Low(AxisT);
			const auto& highBc = bc.High(AxisT);

			if constexpr (DimT == 2)
			{
				const std::size_t nx = grid.Count(0);
				const std::size_t ny = grid.Count(1);
				const std::size_t ld = field.LeadingDimension();

				if constexpr (AxisT == 0)
				{
					for (std::size_t j = 0; j < ny; ++j)
						AddAxisBoundaryRhs1D<AdvSchemeT>(field.Data() + j * ld, 1, h, velocity, diffusion, lowBc, highBc, alpha);

					if (!(_op.isPeriodic ? _cyclic.Solve(field) : _tridiag.Solve(field)))
					{
						assert(false);
						return;
					}
				}
				else
				{
					for (std::size_t i = 0; i < nx; ++i)
						AddAxisBoundaryRhs1D<AdvSchemeT>(field.Data() + i, ld, h, velocity, diffusion, lowBc, highBc, alpha);

					if (!_op.isPeriodic && ld == nx)
					{
						// Direct row-major view along Y (zero transpose, SIMD SolveRowWise!)
						la::DenseMatrixView<RealT, ProviderT, la::MatrixLayout::RowMajor, la::Dynamic, la::Dynamic, la::Dynamic, la::Dynamic> rowView(field.Data(), ny, nx, nx);
						if (!_tridiag.Solve(rowView))
						{
							assert(false);
							return;
						}
					}
					else
					{
						if (gatherMat.Rows() != ny || gatherMat.Cols() != nx)
							gatherMat = la::Matrix<RealT, ProviderT>(ny, nx);
						for (std::size_t i = 0; i < nx; ++i)
							for (std::size_t j = 0; j < ny; ++j)
								gatherMat(j, i) = field(i, j);

						if (!(_op.isPeriodic ? _cyclic.Solve(gatherMat) : _tridiag.Solve(gatherMat)))
						{
							assert(false);
							return;
						}

						for (std::size_t i = 0; i < nx; ++i)
							for (std::size_t j = 0; j < ny; ++j)
								field(i, j) = gatherMat(j, i);
					}
				}
			}
			else
			{
				const std::size_t nx = grid.Count(0);
				const std::size_t ny = grid.Count(1);
				const std::size_t nz = grid.Count(2);
				const std::size_t sCol = field.StrideCol();
				const std::size_t sSlice = field.StrideSlice();

				if constexpr (AxisT == 0)
				{
					for (std::size_t k = 0; k < nz; ++k)
						for (std::size_t j = 0; j < ny; ++j)
							AddAxisBoundaryRhs1D<AdvSchemeT>(field.Data() + j * sCol + k * sSlice, 1, h, velocity, diffusion, lowBc, highBc, alpha);

					// Contiguous nx x (ny * nz) column-major view!
					la::DenseMatrixView<RealT, ProviderT, la::MatrixLayout::ColumnMajor, la::Dynamic, la::Dynamic, la::Dynamic, la::Dynamic> matView(field.Data(), nx, ny * nz,
																																					 nx);
					if (!(_op.isPeriodic ? _cyclic.Solve(matView) : _tridiag.Solve(matView)))
					{
						assert(false);
						return;
					}
				}
				else if constexpr (AxisT == 1)
				{
					for (std::size_t k = 0; k < nz; ++k)
						for (std::size_t i = 0; i < nx; ++i)
							AddAxisBoundaryRhs1D<AdvSchemeT>(field.Data() + i + k * sSlice, sCol, h, velocity, diffusion, lowBc, highBc, alpha);

					const std::size_t nBatches = nx * nz;
					if (gatherMat.Rows() != ny || gatherMat.Cols() != nBatches)
						gatherMat = la::Matrix<RealT, ProviderT>(ny, nBatches);

					for (std::size_t k = 0; k < nz; ++k)
						for (std::size_t i = 0; i < nx; ++i)
						{
							const std::size_t col = i + k * nx;
							for (std::size_t j = 0; j < ny; ++j)
								gatherMat(j, col) = field(i, j, k);
						}

					if (!(_op.isPeriodic ? _cyclic.Solve(gatherMat) : _tridiag.Solve(gatherMat)))
					{
						assert(false);
						return;
					}

					for (std::size_t k = 0; k < nz; ++k)
						for (std::size_t i = 0; i < nx; ++i)
						{
							const std::size_t col = i + k * nx;
							for (std::size_t j = 0; j < ny; ++j)
								field(i, j, k) = gatherMat(j, col);
						}
				}
				else
				{
					for (std::size_t j = 0; j < ny; ++j)
						for (std::size_t i = 0; i < nx; ++i)
							AddAxisBoundaryRhs1D<AdvSchemeT>(field.Data() + i + j * sCol, sSlice, h, velocity, diffusion, lowBc, highBc, alpha);

					const std::size_t nBatches = nx * ny;
					if (gatherMat.Rows() != nz || gatherMat.Cols() != nBatches)
						gatherMat = la::Matrix<RealT, ProviderT>(nz, nBatches);

					for (std::size_t j = 0; j < ny; ++j)
						for (std::size_t i = 0; i < nx; ++i)
						{
							const std::size_t col = i + j * nx;
							for (std::size_t k = 0; k < nz; ++k)
								gatherMat(k, col) = field(i, j, k);
						}

					if (!(_op.isPeriodic ? _cyclic.Solve(gatherMat) : _tridiag.Solve(gatherMat)))
					{
						assert(false);
						return;
					}

					for (std::size_t j = 0; j < ny; ++j)
						for (std::size_t i = 0; i < nx; ++i)
						{
							const std::size_t col = i + j * nx;
							for (std::size_t k = 0; k < nz; ++k)
								field(i, j, k) = gatherMat(k, col);
						}
				}
			}
		}

	private:
		TridiagonalOperator1D<RealT, ProviderT> _op {};
		la::ThomasTridiagonalSolver<RealT, ProviderT> _tridiag {};
		la::CyclicTridiagonalSolver<RealT, ProviderT> _cyclic {};
	};

	template<typename TimeSchemeT, typename SpaceSchemeT, typename ProblemT>
		requires isAdiTimeScheme<TimeSchemeT>
	inline void StepAdi(auto&& uNext, const auto& uCurr, const typename ProblemT::RealType dt, const ProblemT& problem,
						AdiWorkspace<ProblemT::dimensions, typename ProblemT::RealType, ProblemT::provider>& ws) noexcept
	{
		constexpr std::size_t dim = ProblemT::dimensions;
		static_assert(dim == 2 || dim == 3, "ADI integrators require a 2D or 3D PDE problem");
		using RealT = typename ProblemT::RealType;
		constexpr la::MemoryDomain provider = ProblemT::provider;
		using AdvScheme = typename SpaceSchemeTraits<SpaceSchemeT>::AdvectionScheme;
		using DiffScheme = typename SpaceSchemeTraits<SpaceSchemeT>::DiffusionScheme;
		static_assert(std::is_same_v<DiffScheme, Central2>, "ADI integrators require Central2 diffusion");
		static_assert(std::is_same_v<AdvScheme, Central2> || std::is_same_v<AdvScheme, Upwind1>, "ADI integrators require Central2 or Upwind1 advection");

		const auto vel = ProblemVelocity(problem);
		const RealT diff = ProblemDiffusion(problem);
		auto flatNext = AsFlatVectorView<dim, RealT, provider>(uNext);
		const auto flatCurr = AsConstFlatVectorView<dim, RealT, provider>(uCurr);

		if constexpr (std::is_same_v<TimeSchemeT, PeacemanRachfordAdi>)
		{
			static_assert(dim == 2, "PeacemanRachfordAdi is defined for 2D problems; use DouglasRachfordAdi or HundsdorferVerwerAdi for 3D");
			ws.EnsureAllocated(problem.grid, false);
			const RealT halfDt = RealT { 0.5 } * dt;

			AdiAxisSolver<RealT, provider> solverX {};
			AdiAxisSolver<RealT, provider> solverY {};
			if (!solverX.template Factor<AdvScheme>(problem.grid.Spacings(0), vel[0], diff, problem.bc.Low(0), problem.bc.High(0), halfDt)
				|| !solverY.template Factor<AdvScheme>(problem.grid.Spacings(1), vel[1], diff, problem.bc.Low(1), problem.bc.High(1), halfDt))
			{
				assert(false);
				return;
			}

			// Half-step 1: (I - 0.5*dt*Lx) u* = u^n + 0.5*dt*Ly(u^n)
			ApplyDirectionalOperator<1, AdvScheme>(ws.bufA, uCurr, problem.grid, vel[1], diff, problem.bc, ws.spatialScratch.lineBuf);
			auto flatA = AsFlatVectorView<2, RealT, provider>(ws.bufA);
			la::ScaledMultiplyAdd(flatA, flatCurr, RealT { 1 }, halfDt);
			solverX.template SolveInPlace<0, AdvScheme>(ws.bufA, problem.grid, vel[0], diff, problem.bc, halfDt, ws.gatherMat);

			// Half-step 2: (I - 0.5*dt*Ly) u^{n+1} = u* + 0.5*dt*Lx(u*)
			ApplyDirectionalOperator<0, AdvScheme>(ws.bufB, ws.bufA, problem.grid, vel[0], diff, problem.bc, ws.spatialScratch.lineBuf);
			auto flatB = AsFlatVectorView<2, RealT, provider>(ws.bufB);
			la::ScaledMultiplyAdd(flatB, AsConstFlatVectorView<2, RealT, provider>(ws.bufA), RealT { 1 }, halfDt);
			solverY.template SolveInPlace<1, AdvScheme>(ws.bufB, problem.grid, vel[1], diff, problem.bc, halfDt, ws.gatherMat);

			la::Copy(flatNext, AsConstFlatVectorView<2, RealT, provider>(ws.bufB));
		}
		else if constexpr (std::is_same_v<TimeSchemeT, DouglasRachfordAdi>)
		{
			ws.EnsureAllocated(problem.grid, false);
			const RealT alpha = RealT { 0.5 } * dt;

			// y0 = u^n + dt * L(u^n)
			EvaluateRhs<SpaceSchemeT>(ws.bufA, uCurr, problem, ws.spatialScratch);
			auto flatY = AsFlatVectorView<dim, RealT, provider>(ws.bufA);
			const auto flatLd = AsConstFlatVectorView<dim, RealT, provider>(ws.bufB);
			la::ScaledMultiplyAdd(flatY, flatCurr, RealT { 1 }, dt);

			// Sweep X
			{
				ApplyDirectionalOperator<0, AdvScheme>(ws.bufB, uCurr, problem.grid, vel[0], diff, problem.bc, ws.spatialScratch.lineBuf);
				la::ScaledMultiplyAddEqual(flatY, flatLd, -alpha);
				AdiAxisSolver<RealT, provider> solverX {};
				if (!solverX.template Factor<AdvScheme>(problem.grid.Spacings(0), vel[0], diff, problem.bc.Low(0), problem.bc.High(0), alpha))
				{
					assert(false);
					return;
				}
				solverX.template SolveInPlace<0, AdvScheme>(ws.bufA, problem.grid, vel[0], diff, problem.bc, alpha, ws.gatherMat);
			}

			// Sweep Y
			{
				ApplyDirectionalOperator<1, AdvScheme>(ws.bufB, uCurr, problem.grid, vel[1], diff, problem.bc, ws.spatialScratch.lineBuf);
				la::ScaledMultiplyAddEqual(flatY, flatLd, -alpha);
				AdiAxisSolver<RealT, provider> solverY {};
				if (!solverY.template Factor<AdvScheme>(problem.grid.Spacings(1), vel[1], diff, problem.bc.Low(1), problem.bc.High(1), alpha))
				{
					assert(false);
					return;
				}
				solverY.template SolveInPlace<1, AdvScheme>(ws.bufA, problem.grid, vel[1], diff, problem.bc, alpha, ws.gatherMat);
			}

			// Sweep Z (3D)
			if constexpr (dim == 3)
			{
				ApplyDirectionalOperator<2, AdvScheme>(ws.bufB, uCurr, problem.grid, vel[2], diff, problem.bc, ws.spatialScratch.lineBuf);
				la::ScaledMultiplyAddEqual(flatY, flatLd, -alpha);
				AdiAxisSolver<RealT, provider> solverZ {};
				if (!solverZ.template Factor<AdvScheme>(problem.grid.Spacings(2), vel[2], diff, problem.bc.Low(2), problem.bc.High(2), alpha))
				{
					assert(false);
					return;
				}
				solverZ.template SolveInPlace<2, AdvScheme>(ws.bufA, problem.grid, vel[2], diff, problem.bc, alpha, ws.gatherMat);
			}

			la::Copy(flatNext, AsConstFlatVectorView<dim, RealT, provider>(ws.bufA));
		}
		else if constexpr (std::is_same_v<TimeSchemeT, HundsdorferVerwerAdi>)
		{
			ws.EnsureAllocated(problem.grid, true);
			constexpr RealT theta = HundsdorferVerwerTheta<RealT>();
			const RealT alpha = theta * dt;

			// Factor axis solvers ONCE and reuse for both predictor and corrector sweeps
			AdiAxisSolver<RealT, provider> solverX {};
			AdiAxisSolver<RealT, provider> solverY {};
			AdiAxisSolver<RealT, provider> solverZ {};
			if (!solverX.template Factor<AdvScheme>(problem.grid.Spacings(0), vel[0], diff, problem.bc.Low(0), problem.bc.High(0), alpha)
				|| !solverY.template Factor<AdvScheme>(problem.grid.Spacings(1), vel[1], diff, problem.bc.Low(1), problem.bc.High(1), alpha))
			{
				assert(false);
				return;
			}
			if constexpr (dim == 3)
			{
				if (!solverZ.template Factor<AdvScheme>(problem.grid.Spacings(2), vel[2], diff, problem.bc.Low(2), problem.bc.High(2), alpha))
				{
					assert(false);
					return;
				}
			}

			auto flatY = AsFlatVectorView<dim, RealT, provider>(ws.bufA);
			const auto flatLd = AsConstFlatVectorView<dim, RealT, provider>(ws.bufB);
			auto flatY0 = AsFlatVectorView<dim, RealT, provider>(ws.bufC);
			auto flatYPred = AsFlatVectorView<dim, RealT, provider>(ws.bufD);

			// Predictor: y0 = u^n + dt * L(u^n)
			EvaluateRhs<SpaceSchemeT>(ws.bufC, uCurr, problem, ws.spatialScratch);
			la::ScaledMultiplyAdd(flatY0, flatCurr, RealT { 1 }, dt);
			la::Copy(flatY, AsConstFlatVectorView<dim, RealT, provider>(ws.bufC));

			// Predictor sweeps
			ApplyDirectionalOperator<0, AdvScheme>(ws.bufB, uCurr, problem.grid, vel[0], diff, problem.bc, ws.spatialScratch.lineBuf);
			la::ScaledMultiplyAddEqual(flatY, flatLd, -alpha);
			solverX.template SolveInPlace<0, AdvScheme>(ws.bufA, problem.grid, vel[0], diff, problem.bc, alpha, ws.gatherMat);

			ApplyDirectionalOperator<1, AdvScheme>(ws.bufB, uCurr, problem.grid, vel[1], diff, problem.bc, ws.spatialScratch.lineBuf);
			la::ScaledMultiplyAddEqual(flatY, flatLd, -alpha);
			solverY.template SolveInPlace<1, AdvScheme>(ws.bufA, problem.grid, vel[1], diff, problem.bc, alpha, ws.gatherMat);

			if constexpr (dim == 3)
			{
				ApplyDirectionalOperator<2, AdvScheme>(ws.bufB, uCurr, problem.grid, vel[2], diff, problem.bc, ws.spatialScratch.lineBuf);
				la::ScaledMultiplyAddEqual(flatY, flatLd, -alpha);
				solverZ.template SolveInPlace<2, AdvScheme>(ws.bufA, problem.grid, vel[2], diff, problem.bc, alpha, ws.gatherMat);
			}

			// Save yPred = y_Dim
			la::Copy(flatYPred, AsConstFlatVectorView<dim, RealT, provider>(ws.bufA));

			// Corrector: yTilde0 = y0 + 0.5 * dt * (L(yPred) - L(u^n))
			// Note: L(u^n) = (y0 - u^n) / dt, so yTilde0 = 0.5 * u^n + 0.5 * y0 + 0.5 * dt * L(yPred)
			EvaluateRhs<SpaceSchemeT>(ws.bufA, ws.bufD, problem, ws.spatialScratch);
			la::Scale(flatY, RealT { 0.5 } * dt);
			la::ScaledMultiplyAddEqual(flatY, flatCurr, RealT { 0.5 });
			la::ScaledMultiplyAddEqual(flatY, AsConstFlatVectorView<dim, RealT, provider>(ws.bufC), RealT { 0.5 });

			// Corrector sweeps using the SAME factored axis solvers!
			ApplyDirectionalOperator<0, AdvScheme>(ws.bufB, ws.bufD, problem.grid, vel[0], diff, problem.bc, ws.spatialScratch.lineBuf);
			la::ScaledMultiplyAddEqual(flatY, flatLd, -alpha);
			solverX.template SolveInPlace<0, AdvScheme>(ws.bufA, problem.grid, vel[0], diff, problem.bc, alpha, ws.gatherMat);

			ApplyDirectionalOperator<1, AdvScheme>(ws.bufB, ws.bufD, problem.grid, vel[1], diff, problem.bc, ws.spatialScratch.lineBuf);
			la::ScaledMultiplyAddEqual(flatY, flatLd, -alpha);
			solverY.template SolveInPlace<1, AdvScheme>(ws.bufA, problem.grid, vel[1], diff, problem.bc, alpha, ws.gatherMat);

			if constexpr (dim == 3)
			{
				ApplyDirectionalOperator<2, AdvScheme>(ws.bufB, ws.bufD, problem.grid, vel[2], diff, problem.bc, ws.spatialScratch.lineBuf);
				la::ScaledMultiplyAddEqual(flatY, flatLd, -alpha);
				solverZ.template SolveInPlace<2, AdvScheme>(ws.bufA, problem.grid, vel[2], diff, problem.bc, alpha, ws.gatherMat);
			}

			la::Copy(flatNext, AsConstFlatVectorView<dim, RealT, provider>(ws.bufA));
		}
	}
}	 // namespace pde

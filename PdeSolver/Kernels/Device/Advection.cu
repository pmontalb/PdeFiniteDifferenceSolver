#include "Advection.h"
#include "Boundary.cuh"

#include <cuda_runtime.h>

#include <cmath>

namespace pde::device::kernel
{
	namespace
	{
		template<typename RealT, AdvectionFluxType FluxTypeT>
		__device__ __forceinline__ RealT EvalFlux(const RealT u, const RealT velocity) noexcept
		{
			if constexpr (FluxTypeT == AdvectionFluxType::Linear)
				return velocity * u;
			else
				return RealT { 0.5 } * velocity * u * u;
		}

		template<typename RealT, FluxLimiter LimiterT>
		__device__ __forceinline__ RealT EvalLimiter(const RealT slopeRatio) noexcept
		{
			if (slopeRatio <= 0)
				return 0;

			if constexpr (LimiterT == FluxLimiter::Minmod)
				return (slopeRatio < 1) ? slopeRatio : 1;
			else if constexpr (LimiterT == FluxLimiter::VanLeer)
				return (2 * slopeRatio) / (1 + slopeRatio);
			else if constexpr (LimiterT == FluxLimiter::Superbee)
			{
				const auto firstBound = (2 * slopeRatio < 1) ? (2 * slopeRatio) : 1;
				const auto secondBound = (slopeRatio < 2) ? slopeRatio : 2;
				return (firstBound > secondBound) ? firstBound : secondBound;
			}
			else
			{
				const auto doubleRatio = 2 * slopeRatio;
				const auto averageRatio = RealT { 0.5 } * (1 + slopeRatio);
				const auto minCandidate = (doubleRatio < averageRatio) ? doubleRatio : averageRatio;
				return (minCandidate < 2) ? minCandidate : 2;
			}
		}

		template<typename RealT, typename AdvSchemeT, AdvectionFluxType FluxTypeT>
		__device__ __forceinline__ RealT AdvectionStencil1D(const RealT* const __restrict__ line, const RealT* const __restrict__ spacings, const std::size_t i,
															const std::size_t n, const std::size_t stride, const RealT velocity, const BoundaryCondition<RealT> lowBc,
															const BoundaryCondition<RealT> highBc) noexcept
		{
			const auto hLow = spacings[0];
			const auto hHigh = spacings[n - 2];
			const auto hMinus = (i == 0) ? hLow : spacings[i - 1];
			const auto hPlus = (i + 1 == n) ? hHigh : spacings[i];

			if constexpr (std::is_same_v<AdvSchemeT, Upwind1>)
			{
				const auto u0 = line[i * stride];
				const auto speed = (FluxTypeT == AdvectionFluxType::Linear) ? velocity : (velocity * u0);
				if (speed >= 0)
				{
					const auto um1 = ReadStencilLeft1D(line, i, 1, n, stride, hLow, lowBc);
					return -(EvalFlux<RealT, FluxTypeT>(u0, velocity) - EvalFlux<RealT, FluxTypeT>(um1, velocity)) / hMinus;
				}
				const auto up1 = ReadStencilRight1D(line, i, 1, n, stride, hHigh, highBc);
				return -(EvalFlux<RealT, FluxTypeT>(up1, velocity) - EvalFlux<RealT, FluxTypeT>(u0, velocity)) / hPlus;
			}
			else if constexpr (std::is_same_v<AdvSchemeT, Central2>)
			{
				const auto fluxCenter = EvalFlux<RealT, FluxTypeT>(line[i * stride], velocity);
				const auto fluxMinus = EvalFlux<RealT, FluxTypeT>(ReadStencilLeft1D(line, i, 1, n, stride, hLow, lowBc), velocity);
				const auto fluxPlus = EvalFlux<RealT, FluxTypeT>(ReadStencilRight1D(line, i, 1, n, stride, hHigh, highBc), velocity);
				const auto totalSpacing = hMinus + hPlus;
				return -((hMinus / (hPlus * totalSpacing)) * (fluxPlus - fluxCenter) + (hPlus / (hMinus * totalSpacing)) * (fluxCenter - fluxMinus));
			}
			else
			{
				constexpr auto epsilon = std::is_same_v<RealT, float> ? static_cast<RealT>(1e-12f) : static_cast<RealT>(1e-30);
				const auto averageSpacing = RealT { 0.5 } * (hMinus + hPlus);
				const auto um2 = ReadStencilLeft1D(line, i, 2, n, stride, hLow, lowBc);
				const auto um1 = ReadStencilLeft1D(line, i, 1, n, stride, hLow, lowBc);
				const auto u0 = line[i * stride];
				const auto up1 = ReadStencilRight1D(line, i, 1, n, stride, hHigh, highBc);
				const auto up2 = ReadStencilRight1D(line, i, 2, n, stride, hHigh, highBc);

				// Numerical flux at the cell interface between uLeftInner and uRightInner.
				const auto interfaceFlux = [&](const RealT uLeftOuter, const RealT uLeftInner, const RealT uRightInner, const RealT uRightOuter) -> RealT
				{
					const auto duMinus = uLeftInner - uLeftOuter;
					const auto du0 = uRightInner - uLeftInner;
					const auto duPlus = uRightOuter - uRightInner;
					const auto absDu0 = (du0 >= 0) ? du0 : -du0;
					const auto leftSlopeRatio = (absDu0 > epsilon) ? (duMinus / du0) : 0;
					const auto rightSlopeRatio = (absDu0 > epsilon) ? (duPlus / du0) : 0;
					const auto uLeft = uLeftInner + RealT { 0.5 } * EvalLimiter<RealT, AdvSchemeT::limiter>(leftSlopeRatio) * du0;
					const auto uRight = uRightInner - RealT { 0.5 } * EvalLimiter<RealT, AdvSchemeT::limiter>(rightSlopeRatio) * du0;

					if constexpr (FluxTypeT == AdvectionFluxType::Linear)
						return (velocity >= 0) ? (velocity * uLeft) : (velocity * uRight);
					else
					{
						const auto absVelocity = (velocity >= 0) ? velocity : -velocity;
						const auto absLeft = (uLeft >= 0) ? uLeft : -uLeft;
						const auto absRight = (uRight >= 0) ? uRight : -uRight;
						const auto maxWaveSpeed = absVelocity * ((absLeft > absRight) ? absLeft : absRight);
						const auto fluxLeft = EvalFlux<RealT, FluxTypeT>(uLeft, velocity);
						const auto fluxRight = EvalFlux<RealT, FluxTypeT>(uRight, velocity);
						return RealT { 0.5 } * (fluxLeft + fluxRight - maxWaveSpeed * (uRight - uLeft));
					}
				};

				const auto fluxLeft = interfaceFlux(um2, um1, u0, up1);
				const auto fluxRight = interfaceFlux(um1, u0, up1, up2);
				return -(fluxRight - fluxLeft) / averageSpacing;
			}
		}

		template<typename RealT, typename AdvSchemeT, AdvectionFluxType FluxTypeT, bool AccumulateT>
		__global__ void Advection1DKernel(RealT* const __restrict__ rhs, const RealT* const __restrict__ u, const RealT* const __restrict__ hx, const std::size_t n,
										  const RealT vx, const BoundaryCondition<RealT> lowX, const BoundaryCondition<RealT> highX)
		{
			const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
			if (i >= n)
				return;

			const auto val = AdvectionStencil1D<RealT, AdvSchemeT, FluxTypeT>(u, hx, i, n, 1, vx, lowX, highX);
			if constexpr (AccumulateT)
				rhs[i] += val;
			else
				rhs[i] = val;
		}

		template<typename RealT, typename AdvSchemeT, AdvectionFluxType FluxTypeT, bool AccumulateT>
		__global__ void Advection2DKernel(RealT* const __restrict__ rhs, const std::size_t ldRhs, const RealT* const __restrict__ u, const std::size_t ldU,
										  const RealT* const __restrict__ hx, const RealT* const __restrict__ hy, const std::size_t nx, const std::size_t ny,
										  const RealT vx, const RealT vy, const BoundaryCondition<RealT> lowX, const BoundaryCondition<RealT> highX, const BoundaryCondition<RealT> lowY,
										  const BoundaryCondition<RealT> highY)
		{
			const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
			const auto j = static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
			if (i >= nx || j >= ny)
				return;

			const auto dx = AdvectionStencil1D<RealT, AdvSchemeT, FluxTypeT>(u + j * ldU, hx, i, nx, 1, vx, lowX, highX);
			const auto dy = AdvectionStencil1D<RealT, AdvSchemeT, FluxTypeT>(u + i, hy, j, ny, ldU, vy, lowY, highY);
			const auto val = dx + dy;
			if constexpr (AccumulateT)
				rhs[i + j * ldRhs] += val;
			else
				rhs[i + j * ldRhs] = val;
		}

		template<typename RealT, typename AdvSchemeT, AdvectionFluxType FluxTypeT, bool AccumulateT>
		__global__ void Advection3DKernel(RealT* const __restrict__ rhs, const std::size_t sColRhs, const std::size_t sSliceRhs, const RealT* const __restrict__ u,
										  const std::size_t sColU, const std::size_t sSliceU, const RealT* const __restrict__ hx, const RealT* const __restrict__ hy,
										  const RealT* const __restrict__ hz, const std::size_t nx, const std::size_t ny, const std::size_t nz, const RealT vx,
										  const RealT vy, const RealT vz, const BoundaryCondition<RealT> lowX, const BoundaryCondition<RealT> highX, const BoundaryCondition<RealT> lowY,
										  const BoundaryCondition<RealT> highY, const BoundaryCondition<RealT> lowZ, const BoundaryCondition<RealT> highZ)
		{
			const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
			const auto j = static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
			const auto k = static_cast<std::size_t>(blockIdx.z) * blockDim.z + threadIdx.z;
			if (i >= nx || j >= ny || k >= nz)
				return;

			const auto dx = AdvectionStencil1D<RealT, AdvSchemeT, FluxTypeT>(u + j * sColU + k * sSliceU, hx, i, nx, 1, vx, lowX, highX);
			const auto dy = AdvectionStencil1D<RealT, AdvSchemeT, FluxTypeT>(u + i + k * sSliceU, hy, j, ny, sColU, vy, lowY, highY);
			const auto dz = AdvectionStencil1D<RealT, AdvSchemeT, FluxTypeT>(u + i + j * sColU, hz, k, nz, sSliceU, vz, lowZ, highZ);
			const auto val = dx + dy + dz;
			if constexpr (AccumulateT)
				rhs[i + j * sColRhs + k * sSliceRhs] += val;
			else
				rhs[i + j * sColRhs + k * sSliceRhs] = val;
		}
	}	 // namespace

	namespace detail
	{
		template<typename RealT, typename AdvSchemeT, AdvectionFluxType FluxTypeT, bool AccumulateT>
		void ApplyAdvection1D(RealT* const __restrict rhs, const RealT* const __restrict u, const RealT* const __restrict dSpacingsX, const Grid1D<RealT>& grid,
							  const RealT velocity, const BoundarySet1D<RealT>& bc) noexcept
		{
			static_assert(std::floating_point<RealT>);
			static_assert(!isWenoScheme<AdvSchemeT> && !isEnoScheme<AdvSchemeT>);
			const auto n = grid.Count(0);
			constexpr auto block = 256;
			const auto gridDim = static_cast<unsigned int>((n + block - 1) / block);
			Advection1DKernel<RealT, AdvSchemeT, FluxTypeT, AccumulateT><<<gridDim, block>>>(rhs, u, dSpacingsX, n, velocity, bc.Low(0), bc.High(0));
		}

		template<typename RealT, typename AdvSchemeT, AdvectionFluxType FluxTypeT, bool AccumulateT>
		void ApplyAdvection2D(RealT* const __restrict rhs, const std::size_t ldRhs, const RealT* const __restrict u, const std::size_t ldU,
							  const RealT* const __restrict dSpacingsX, const RealT* const __restrict dSpacingsY, const Grid2D<RealT>& grid,
							  const std::array<RealT, 2>& velocity, const BoundarySet2D<RealT>& bc) noexcept
		{
			static_assert(std::floating_point<RealT>);
			static_assert(!isWenoScheme<AdvSchemeT> && !isEnoScheme<AdvSchemeT>);
			const auto nx = grid.Count(0);
			const auto ny = grid.Count(1);
			const dim3 block(16, 16);
			const dim3 gridDim(static_cast<unsigned int>((nx + block.x - 1) / block.x), static_cast<unsigned int>((ny + block.y - 1) / block.y));
			Advection2DKernel<RealT, AdvSchemeT, FluxTypeT, AccumulateT><<<gridDim, block>>>(rhs, ldRhs, u, ldU, dSpacingsX, dSpacingsY, nx, ny, velocity[0], velocity[1],
																							 bc.Low(0), bc.High(0), bc.Low(1), bc.High(1));
		}

		template<typename RealT, typename AdvSchemeT, AdvectionFluxType FluxTypeT, bool AccumulateT>
		void ApplyAdvection3D(RealT* const __restrict rhs, const std::size_t strideColRhs, const std::size_t strideSliceRhs, const RealT* const __restrict u,
							  const std::size_t strideColU, const std::size_t strideSliceU, const RealT* const __restrict dSpacingsX,
							  const RealT* const __restrict dSpacingsY, const RealT* const __restrict dSpacingsZ, const Grid3D<RealT>& grid,
							  const std::array<RealT, 3>& velocity, const BoundarySet3D<RealT>& bc) noexcept
		{
			static_assert(std::floating_point<RealT>);
			static_assert(!isWenoScheme<AdvSchemeT> && !isEnoScheme<AdvSchemeT>);
			const auto nx = grid.Count(0);
			const auto ny = grid.Count(1);
			const auto nz = grid.Count(2);
			const dim3 block(8, 8, 4);
			const dim3 gridDim(static_cast<unsigned int>((nx + block.x - 1) / block.x), static_cast<unsigned int>((ny + block.y - 1) / block.y),
							   static_cast<unsigned int>((nz + block.z - 1) / block.z));
			Advection3DKernel<RealT, AdvSchemeT, FluxTypeT, AccumulateT><<<gridDim, block>>>(rhs, strideColRhs, strideSliceRhs, u, strideColU, strideSliceU, dSpacingsX,
																							 dSpacingsY, dSpacingsZ, nx, ny, nz, velocity[0], velocity[1], velocity[2],
																							 bc.Low(0), bc.High(0), bc.Low(1),
																							 bc.High(1), bc.Low(2), bc.High(2));
		}

#define PDE_INST_ADV_SCHEME_123(RealT, SchemeT, FluxT, AccT)                                                                                                     \
	template void ApplyAdvection1D<RealT, SchemeT, FluxT, AccT>(RealT* const __restrict, const RealT* const __restrict, const RealT* const __restrict,           \
																const Grid1D<RealT>&, const RealT, const BoundarySet1D<RealT>&) noexcept;                        \
	template void ApplyAdvection2D<RealT, SchemeT, FluxT, AccT>(RealT* const __restrict, const std::size_t, const RealT* const __restrict, const std::size_t,    \
																const RealT* const __restrict, const RealT* const __restrict, const Grid2D<RealT>&,              \
																const std::array<RealT, 2>&, const BoundarySet2D<RealT>&) noexcept;                              \
	template void ApplyAdvection3D<RealT, SchemeT, FluxT, AccT>(RealT* const __restrict, const std::size_t, const std::size_t, const RealT* const __restrict,    \
																const std::size_t, const std::size_t, const RealT* const __restrict,                             \
																const RealT* const __restrict, const RealT* const __restrict, const Grid3D<RealT>&,              \
																const std::array<RealT, 3>&, const BoundarySet3D<RealT>&) noexcept

#define PDE_INST_ADV_FOR_REAL(RealT)                                                                              \
	PDE_INST_ADV_SCHEME_123(RealT, Upwind1, AdvectionFluxType::Linear, false);                                    \
	PDE_INST_ADV_SCHEME_123(RealT, Upwind1, AdvectionFluxType::Linear, true);                                     \
	PDE_INST_ADV_SCHEME_123(RealT, Upwind1, AdvectionFluxType::Burgers, false);                                   \
	PDE_INST_ADV_SCHEME_123(RealT, Upwind1, AdvectionFluxType::Burgers, true);                                    \
	PDE_INST_ADV_SCHEME_123(RealT, Central2, AdvectionFluxType::Linear, false);                                   \
	PDE_INST_ADV_SCHEME_123(RealT, Central2, AdvectionFluxType::Linear, true);                                    \
	PDE_INST_ADV_SCHEME_123(RealT, Central2, AdvectionFluxType::Burgers, false);                                  \
	PDE_INST_ADV_SCHEME_123(RealT, Central2, AdvectionFluxType::Burgers, true);                                   \
	PDE_INST_ADV_SCHEME_123(RealT, MusclMinmod, AdvectionFluxType::Linear, false);                                \
	PDE_INST_ADV_SCHEME_123(RealT, MusclMinmod, AdvectionFluxType::Linear, true);                                 \
	PDE_INST_ADV_SCHEME_123(RealT, MusclVanLeer, AdvectionFluxType::Linear, false);                               \
	PDE_INST_ADV_SCHEME_123(RealT, MusclVanLeer, AdvectionFluxType::Linear, true);                                \
	PDE_INST_ADV_SCHEME_123(RealT, MusclSuperbee, AdvectionFluxType::Linear, false);                              \
	PDE_INST_ADV_SCHEME_123(RealT, MusclSuperbee, AdvectionFluxType::Linear, true);                               \
	PDE_INST_ADV_SCHEME_123(RealT, MusclMc, AdvectionFluxType::Linear, false);                                    \
	PDE_INST_ADV_SCHEME_123(RealT, MusclMc, AdvectionFluxType::Linear, true);                                     \
	PDE_INST_ADV_SCHEME_123(RealT, MusclMinmod, AdvectionFluxType::Burgers, false);                               \
	PDE_INST_ADV_SCHEME_123(RealT, MusclVanLeer, AdvectionFluxType::Burgers, false);                              \
	PDE_INST_ADV_SCHEME_123(RealT, MusclSuperbee, AdvectionFluxType::Burgers, false);                             \
	PDE_INST_ADV_SCHEME_123(RealT, MusclMc, AdvectionFluxType::Burgers, false)

	PDE_INST_ADV_FOR_REAL(float);
	PDE_INST_ADV_FOR_REAL(double);

#undef PDE_INST_ADV_FOR_REAL
#undef PDE_INST_ADV_SCHEME_123
	}	 // namespace detail
}	 // namespace pde::device::kernel

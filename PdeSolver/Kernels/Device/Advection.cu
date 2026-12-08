#include "Advection.h"
#include "Boundary.cuh"

#include <cuda_runtime.h>

#include <cmath>

namespace pde::device::kernel
{
	namespace
	{
		template<typename RealT, AdvectionFluxType FluxTypeT>
		__device__ __forceinline__ RealT EvalFlux(const RealT u, const RealT vel) noexcept
		{
			if constexpr (FluxTypeT == AdvectionFluxType::Linear)
				return vel * u;
			else
				return RealT { 0.5 } * vel * u * u;
		}

		template<typename RealT, FluxLimiter LimiterT>
		__device__ __forceinline__ RealT EvalLimiter(const RealT r) noexcept
		{
			if (r <= RealT { 0 })
				return RealT { 0 };

			if constexpr (LimiterT == FluxLimiter::Minmod)
				return (r < RealT { 1 }) ? r : RealT { 1 };
			else if constexpr (LimiterT == FluxLimiter::VanLeer)
				return (RealT { 2 } * r) / (RealT { 1 } + r);
			else if constexpr (LimiterT == FluxLimiter::Superbee)
			{
				const RealT a = (RealT { 2 } * r < RealT { 1 }) ? (RealT { 2 } * r) : RealT { 1 };
				const RealT b = (r < RealT { 2 }) ? r : RealT { 2 };
				return (a > b) ? a : b;
			}
			else
			{
				const RealT a = RealT { 2 } * r;
				const RealT b = RealT { 0.5 } * (RealT { 1 } + r);
				const RealT ab = (a < b) ? a : b;
				return (ab < RealT { 2 }) ? ab : RealT { 2 };
			}
		}

		template<typename RealT, typename AdvSchemeT, AdvectionFluxType FluxTypeT>
		__device__ __forceinline__ RealT AdvectionStencil1D(const RealT* const __restrict__ line, const RealT* const __restrict__ spacings, const std::size_t i,
															const std::size_t n, const std::size_t stride, const RealT vel, const BoundaryCondition<RealT> lowBc,
															const BoundaryCondition<RealT> highBc) noexcept
		{
			const std::ptrdiff_t idx = static_cast<std::ptrdiff_t>(i);
			const RealT hLow = spacings[0];
			const RealT hHigh = spacings[n - 2];
			const RealT hMinus = (i == 0) ? hLow : spacings[i - 1];
			const RealT hPlus = (i + 1 == n) ? hHigh : spacings[i];

			if constexpr (std::is_same_v<AdvSchemeT, Upwind1>)
			{
				const RealT u0 = line[i * stride];
				const RealT speed = (FluxTypeT == AdvectionFluxType::Linear) ? vel : (vel * u0);
				if (speed >= 0)
				{
					const RealT um1 = ReadStencil1D(line, idx - 1, n, stride, hLow, hHigh, lowBc, highBc);
					return -(EvalFlux<RealT, FluxTypeT>(u0, vel) - EvalFlux<RealT, FluxTypeT>(um1, vel)) / hMinus;
				}
				const RealT up1 = ReadStencil1D(line, idx + 1, n, stride, hLow, hHigh, lowBc, highBc);
				return -(EvalFlux<RealT, FluxTypeT>(up1, vel) - EvalFlux<RealT, FluxTypeT>(u0, vel)) / hPlus;
			}
			else if constexpr (std::is_same_v<AdvSchemeT, Central2>)
			{
				const RealT f0 = EvalFlux<RealT, FluxTypeT>(line[i * stride], vel);
				const RealT fM = EvalFlux<RealT, FluxTypeT>(ReadStencil1D(line, idx - 1, n, stride, hLow, hHigh, lowBc, highBc), vel);
				const RealT fP = EvalFlux<RealT, FluxTypeT>(ReadStencil1D(line, idx + 1, n, stride, hLow, hHigh, lowBc, highBc), vel);
				const RealT sumH = hMinus + hPlus;
				return -((hMinus / (hPlus * sumH)) * (fP - f0) + (hPlus / (hMinus * sumH)) * (f0 - fM));
			}
			else
			{
				constexpr RealT eps = std::is_same_v<RealT, float> ? static_cast<RealT>(1e-12f) : static_cast<RealT>(1e-30);
				const RealT hAvg = RealT { 0.5 } * (hMinus + hPlus);
				const RealT um2 = ReadStencil1D(line, idx - 2, n, stride, hLow, hHigh, lowBc, highBc);
				const RealT um1 = ReadStencil1D(line, idx - 1, n, stride, hLow, hHigh, lowBc, highBc);
				const RealT u0 = line[i * stride];
				const RealT up1 = ReadStencil1D(line, idx + 1, n, stride, hLow, hHigh, lowBc, highBc);
				const RealT up2 = ReadStencil1D(line, idx + 2, n, stride, hLow, hHigh, lowBc, highBc);

				const auto ifaceFlux = [&](const RealT a, const RealT b, const RealT c, const RealT d) -> RealT
				{
					const RealT dm = b - a;
					const RealT d0 = c - b;
					const RealT dp = d - c;
					const RealT absD0 = (d0 >= 0) ? d0 : -d0;
					const RealT rL = (absD0 > eps) ? (dm / d0) : 0;
					const RealT rR = (absD0 > eps) ? (dp / d0) : 0;
					const RealT uL = b + RealT { 0.5 } * EvalLimiter<RealT, AdvSchemeT::limiter>(rL) * d0;
					const RealT uR = c - RealT { 0.5 } * EvalLimiter<RealT, AdvSchemeT::limiter>(rR) * d0;

					if constexpr (FluxTypeT == AdvectionFluxType::Linear)
						return (vel >= 0) ? (vel * uL) : (vel * uR);
					else
					{
						const RealT absV = (vel >= 0) ? vel : -vel;
						const RealT absL = (uL >= 0) ? uL : -uL;
						const RealT absR = (uR >= 0) ? uR : -uR;
						const RealT alpha = absV * ((absL > absR) ? absL : absR);
						const RealT fL = EvalFlux<RealT, FluxTypeT>(uL, vel);
						const RealT fR = EvalFlux<RealT, FluxTypeT>(uR, vel);
						return RealT { 0.5 } * (fL + fR - alpha * (uR - uL));
					}
				};

				const RealT fLeft = ifaceFlux(um2, um1, u0, up1);
				const RealT fRight = ifaceFlux(um1, u0, up1, up2);
				return -(fRight - fLeft) / hAvg;
			}
		}

		template<typename RealT, typename AdvSchemeT, AdvectionFluxType FluxTypeT, bool AccumulateT>
		__global__ void Advection1DKernel(RealT* const __restrict__ rhs, const RealT* const __restrict__ u, const RealT* const __restrict__ hx, const std::size_t n,
										  const RealT vx, const BoundaryCondition<RealT> lowX, const BoundaryCondition<RealT> highX)
		{
			const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
			if (i >= n)
				return;

			const RealT val = AdvectionStencil1D<RealT, AdvSchemeT, FluxTypeT>(u, hx, i, n, 1, vx, lowX, highX);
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
			const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
			const std::size_t j = static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
			if (i >= nx || j >= ny)
				return;

			const RealT dx = AdvectionStencil1D<RealT, AdvSchemeT, FluxTypeT>(u + j * ldU, hx, i, nx, 1, vx, lowX, highX);
			const RealT dy = AdvectionStencil1D<RealT, AdvSchemeT, FluxTypeT>(u + i, hy, j, ny, ldU, vy, lowY, highY);
			const RealT val = dx + dy;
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
			const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
			const std::size_t j = static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
			const std::size_t k = static_cast<std::size_t>(blockIdx.z) * blockDim.z + threadIdx.z;
			if (i >= nx || j >= ny || k >= nz)
				return;

			const RealT dx = AdvectionStencil1D<RealT, AdvSchemeT, FluxTypeT>(u + j * sColU + k * sSliceU, hx, i, nx, 1, vx, lowX, highX);
			const RealT dy = AdvectionStencil1D<RealT, AdvSchemeT, FluxTypeT>(u + i + k * sSliceU, hy, j, ny, sColU, vy, lowY, highY);
			const RealT dz = AdvectionStencil1D<RealT, AdvSchemeT, FluxTypeT>(u + i + j * sColU, hz, k, nz, sSliceU, vz, lowZ, highZ);
			const RealT val = dx + dy + dz;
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
			const std::size_t n = grid.Count(0);
			constexpr unsigned int block = 256;
			const unsigned int gridDim = static_cast<unsigned int>((n + block - 1) / block);
			Advection1DKernel<RealT, AdvSchemeT, FluxTypeT, AccumulateT><<<gridDim, block>>>(rhs, u, dSpacingsX, n, velocity, bc.Low(0), bc.High(0));
		}

		template<typename RealT, typename AdvSchemeT, AdvectionFluxType FluxTypeT, bool AccumulateT>
		void ApplyAdvection2D(RealT* const __restrict rhs, const std::size_t ldRhs, const RealT* const __restrict u, const std::size_t ldU,
							  const RealT* const __restrict dSpacingsX, const RealT* const __restrict dSpacingsY, const Grid2D<RealT>& grid,
							  const std::array<RealT, 2>& velocity, const BoundarySet2D<RealT>& bc) noexcept
		{
			static_assert(std::floating_point<RealT>);
			static_assert(!isWenoScheme<AdvSchemeT> && !isEnoScheme<AdvSchemeT>);
			const std::size_t nx = grid.Count(0);
			const std::size_t ny = grid.Count(1);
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
			const std::size_t nx = grid.Count(0);
			const std::size_t ny = grid.Count(1);
			const std::size_t nz = grid.Count(2);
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

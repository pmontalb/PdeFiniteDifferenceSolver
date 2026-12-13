#include "Weno.h"
#include "Weno.cuh"
#include "Boundary.cuh"

#include <cuda_runtime.h>

#include <cmath>

namespace pde::device::kernel
{
	namespace
	{
		template<typename RealT>
		__device__ __forceinline__ RealT DeviceAbs(const RealT x) noexcept
		{
			return (x >= 0) ? x : -x;
		}

		template<typename RealT, std::size_t OrderT, WenoWeighting WeightingT, AdvectionFluxType FluxTypeT>
		__device__ __forceinline__ RealT WenoStencil1D(const RealT* const __restrict__ line, const std::size_t i, const std::size_t n, const std::size_t stride,
													   const RealT h, const RealT vel, const BoundaryCondition<RealT> lowBc, const BoundaryCondition<RealT> highBc) noexcept
		{
			// Sub-stencil width r = (OrderT + 1) / 2 equals the stencil reach past each boundary (u_{-r} and u_{n-1+r}).
			constexpr auto r = (OrderT + 1) / 2;
			constexpr auto width = 2 * r + 1;

			// Load local stencil u[i - r .. i + r] into registers
			RealT uLoc[width];
			RealT maxAbsU = 0;
			for (std::size_t s = 0; s < width; ++s)
			{
				const auto val = ReadStencilWindow1D(line, i, s, r, n, stride, h, h, lowBc, highBc);
				uLoc[s] = val;
				if constexpr (FluxTypeT == AdvectionFluxType::Burgers)
				{
					const auto a = DeviceAbs(val);
					if (a > maxAbsU)
						maxAbsU = a;
				}
			}

			const auto alpha = (FluxTypeT == AdvectionFluxType::Linear) ? DeviceAbs(vel) : (RealT { 1.1 } * DeviceAbs(vel) * maxAbsU);

			const auto fp = [&](const int s) -> RealT
			{
				const auto uVal = uLoc[s];
				const auto fVal = (FluxTypeT == AdvectionFluxType::Linear) ? (vel * uVal) : (RealT { 0.5 } * vel * uVal * uVal);
				return RealT { 0.5 } * (fVal + alpha * uVal);
			};
			const auto fm = [&](const int s) -> RealT
			{
				const auto uVal = uLoc[s];
				const auto fVal = (FluxTypeT == AdvectionFluxType::Linear) ? (vel * uVal) : (RealT { 0.5 } * vel * uVal * uVal);
				return RealT { 0.5 } * (fVal - alpha * uVal);
			};

			// Reconstruct fHat_{i - 1/2} and fHat_{i + 1/2} (uLoc[r] corresponds to cell i)
			RealT fLeft = 0;
			RealT fRight = 0;
			if constexpr (OrderT == 3)
			{
				const auto fPlusL = Weno3Reconstruct<RealT, WeightingT>(fp(0), fp(1), fp(2));
				const auto fMinusL = Weno3Reconstruct<RealT, WeightingT>(fm(3), fm(2), fm(1));
				fLeft = fPlusL + fMinusL;

				const auto fPlusR = Weno3Reconstruct<RealT, WeightingT>(fp(1), fp(2), fp(3));
				const auto fMinusR = Weno3Reconstruct<RealT, WeightingT>(fm(4), fm(3), fm(2));
				fRight = fPlusR + fMinusR;
			}
			else if constexpr (OrderT == 5)
			{
				const auto fPlusL = Weno5Reconstruct<RealT, WeightingT>(fp(0), fp(1), fp(2), fp(3), fp(4));
				const auto fMinusL = Weno5Reconstruct<RealT, WeightingT>(fm(5), fm(4), fm(3), fm(2), fm(1));
				fLeft = fPlusL + fMinusL;

				const auto fPlusR = Weno5Reconstruct<RealT, WeightingT>(fp(1), fp(2), fp(3), fp(4), fp(5));
				const auto fMinusR = Weno5Reconstruct<RealT, WeightingT>(fm(6), fm(5), fm(4), fm(3), fm(2));
				fRight = fPlusR + fMinusR;
			}
			else
			{
				const auto fPlusL = Weno9Reconstruct<RealT, WeightingT>(fp(0), fp(1), fp(2), fp(3), fp(4), fp(5), fp(6), fp(7), fp(8));
				const auto fMinusL = Weno9Reconstruct<RealT, WeightingT>(fm(9), fm(8), fm(7), fm(6), fm(5), fm(4), fm(3), fm(2), fm(1));
				fLeft = fPlusL + fMinusL;

				const auto fPlusR = Weno9Reconstruct<RealT, WeightingT>(fp(1), fp(2), fp(3), fp(4), fp(5), fp(6), fp(7), fp(8), fp(9));
				const auto fMinusR = Weno9Reconstruct<RealT, WeightingT>(fm(10), fm(9), fm(8), fm(7), fm(6), fm(5), fm(4), fm(3), fm(2));
				fRight = fPlusR + fMinusR;
			}

			return -(fRight - fLeft) / h;
		}

		template<typename RealT, std::size_t OrderT, WenoWeighting WeightingT, AdvectionFluxType FluxTypeT, bool AccumulateT>
		__global__ void Weno1DKernel(RealT* const __restrict__ rhs, const RealT* const __restrict__ u, const std::size_t n, const RealT hx, const RealT vx,
									 const BoundaryCondition<RealT> lowX, const BoundaryCondition<RealT> highX)
		{
			const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
			if (i >= n)
				return;

			const auto val = WenoStencil1D<RealT, OrderT, WeightingT, FluxTypeT>(u, i, n, 1, hx, vx, lowX, highX);
			if constexpr (AccumulateT)
				rhs[i] += val;
			else
				rhs[i] = val;
		}

		template<typename RealT, std::size_t OrderT, WenoWeighting WeightingT, AdvectionFluxType FluxTypeT, bool AccumulateT>
		__global__ void Weno2DKernel(RealT* const __restrict__ rhs, const std::size_t ldRhs, const RealT* const __restrict__ u, const std::size_t ldU,
									 const std::size_t nx, const std::size_t ny, const RealT hx, const RealT hy, const RealT vx, const RealT vy,
									 const BoundaryCondition<RealT> lowX, const BoundaryCondition<RealT> highX, const BoundaryCondition<RealT> lowY, const BoundaryCondition<RealT> highY)
		{
			const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
			const auto j = static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
			if (i >= nx || j >= ny)
				return;

			const auto dx = WenoStencil1D<RealT, OrderT, WeightingT, FluxTypeT>(u + j * ldU, i, nx, 1, hx, vx, lowX, highX);
			const auto dy = WenoStencil1D<RealT, OrderT, WeightingT, FluxTypeT>(u + i, j, ny, ldU, hy, vy, lowY, highY);
			const auto val = dx + dy;
			if constexpr (AccumulateT)
				rhs[i + j * ldRhs] += val;
			else
				rhs[i + j * ldRhs] = val;
		}

		template<typename RealT, std::size_t OrderT, WenoWeighting WeightingT, AdvectionFluxType FluxTypeT, bool AccumulateT>
		__global__ void Weno3DKernel(RealT* const __restrict__ rhs, const std::size_t sColRhs, const std::size_t sSliceRhs, const RealT* const __restrict__ u,
									 const std::size_t sColU, const std::size_t sSliceU, const std::size_t nx, const std::size_t ny, const std::size_t nz,
									 const RealT hx, const RealT hy, const RealT hz, const RealT vx, const RealT vy, const RealT vz, const BoundaryCondition<RealT> lowX,
									 const BoundaryCondition<RealT> highX, const BoundaryCondition<RealT> lowY, const BoundaryCondition<RealT> highY, const BoundaryCondition<RealT> lowZ,
									 const BoundaryCondition<RealT> highZ)
		{
			const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
			const auto j = static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
			const auto k = static_cast<std::size_t>(blockIdx.z) * blockDim.z + threadIdx.z;
			if (i >= nx || j >= ny || k >= nz)
				return;

			const auto dx = WenoStencil1D<RealT, OrderT, WeightingT, FluxTypeT>(u + j * sColU + k * sSliceU, i, nx, 1, hx, vx, lowX, highX);
			const auto dy = WenoStencil1D<RealT, OrderT, WeightingT, FluxTypeT>(u + i + k * sSliceU, j, ny, sColU, hy, vy, lowY, highY);
			const auto dz = WenoStencil1D<RealT, OrderT, WeightingT, FluxTypeT>(u + i + j * sColU, k, nz, sSliceU, hz, vz, lowZ, highZ);
			const auto val = dx + dy + dz;
			if constexpr (AccumulateT)
				rhs[i + j * sColRhs + k * sSliceRhs] += val;
			else
				rhs[i + j * sColRhs + k * sSliceRhs] = val;
		}
	}	 // namespace

	template<typename RealT, std::size_t OrderT, WenoWeighting WeightingT, AdvectionFluxType FluxTypeT, bool AccumulateT>
	void ApplyWeno1D(RealT* const __restrict rhs, const RealT* const __restrict u, const Grid1D<RealT>& grid, const RealT velocity,
					 const BoundarySet1D<RealT>& bc) noexcept
	{
		static_assert(std::floating_point<RealT>);
		static_assert(OrderT == 3 || OrderT == 5 || OrderT == 9);
		const auto n = grid.Count(0);
		constexpr auto block = 256;
		const auto gridDim = static_cast<unsigned int>((n + block - 1) / block);
		Weno1DKernel<RealT, OrderT, WeightingT, FluxTypeT, AccumulateT><<<gridDim, block>>>(rhs, u, n, grid.Spacings(0).front(), velocity, bc.Low(0),
																							bc.High(0));
	}

	template<typename RealT, std::size_t OrderT, WenoWeighting WeightingT, AdvectionFluxType FluxTypeT, bool AccumulateT>
	void ApplyWeno2D(RealT* const __restrict rhs, const std::size_t ldRhs, const RealT* const __restrict u, const std::size_t ldU, const Grid2D<RealT>& grid,
					 const std::array<RealT, 2>& velocity, const BoundarySet2D<RealT>& bc) noexcept
	{
		static_assert(std::floating_point<RealT>);
		static_assert(OrderT == 3 || OrderT == 5 || OrderT == 9);
		const auto nx = grid.Count(0);
		const auto ny = grid.Count(1);
		const dim3 block(16, 16);
		const dim3 gridDim(static_cast<unsigned int>((nx + block.x - 1) / block.x), static_cast<unsigned int>((ny + block.y - 1) / block.y));
		Weno2DKernel<RealT, OrderT, WeightingT, FluxTypeT, AccumulateT><<<gridDim, block>>>(rhs, ldRhs, u, ldU, nx, ny, grid.Spacings(0).front(),
																							grid.Spacings(1).front(), velocity[0], velocity[1], bc.Low(0),
																							bc.High(0), bc.Low(1), bc.High(1));
	}

	template<typename RealT, std::size_t OrderT, WenoWeighting WeightingT, AdvectionFluxType FluxTypeT, bool AccumulateT>
	void ApplyWeno3D(RealT* const __restrict rhs, const std::size_t strideColRhs, const std::size_t strideSliceRhs, const RealT* const __restrict u,
					 const std::size_t strideColU, const std::size_t strideSliceU, const Grid3D<RealT>& grid, const std::array<RealT, 3>& velocity,
					 const BoundarySet3D<RealT>& bc) noexcept
	{
		static_assert(std::floating_point<RealT>);
		static_assert(OrderT == 3 || OrderT == 5 || OrderT == 9);
		const auto nx = grid.Count(0);
		const auto ny = grid.Count(1);
		const auto nz = grid.Count(2);
		const dim3 block(8, 8, 4);
		const dim3 gridDim(static_cast<unsigned int>((nx + block.x - 1) / block.x), static_cast<unsigned int>((ny + block.y - 1) / block.y),
						   static_cast<unsigned int>((nz + block.z - 1) / block.z));
		Weno3DKernel<RealT, OrderT, WeightingT, FluxTypeT, AccumulateT><<<gridDim, block>>>(rhs, strideColRhs, strideSliceRhs, u, strideColU, strideSliceU, nx, ny, nz,
																							grid.Spacings(0).front(), grid.Spacings(1).front(), grid.Spacings(2).front(),
																							velocity[0], velocity[1], velocity[2], bc.Low(0),
																							bc.High(0), bc.Low(1), bc.High(1),
																							bc.Low(2), bc.High(2));
	}

#define PDE_INST_WENO_123(RealT, OrderT, WeightT, FluxT, AccT)                                                                                                   \
	template void ApplyWeno1D<RealT, OrderT, WeightT, FluxT, AccT>(RealT* const __restrict, const RealT* const __restrict, const Grid1D<RealT>&, const RealT,    \
																   const BoundarySet1D<RealT>&) noexcept;                                                        \
	template void ApplyWeno2D<RealT, OrderT, WeightT, FluxT, AccT>(RealT* const __restrict, const std::size_t, const RealT* const __restrict, const std::size_t, \
																   const Grid2D<RealT>&, const std::array<RealT, 2>&, const BoundarySet2D<RealT>&) noexcept;     \
	template void ApplyWeno3D<RealT, OrderT, WeightT, FluxT, AccT>(RealT* const __restrict, const std::size_t, const std::size_t, const RealT* const __restrict, \
																   const std::size_t, const std::size_t, const Grid3D<RealT>&, const std::array<RealT, 3>&,      \
																   const BoundarySet3D<RealT>&) noexcept

#define PDE_INST_WENO_ORDER(RealT, OrderT)                                                                          \
	PDE_INST_WENO_123(RealT, OrderT, WenoWeighting::JiangShu, AdvectionFluxType::Linear, false);                    \
	PDE_INST_WENO_123(RealT, OrderT, WenoWeighting::JiangShu, AdvectionFluxType::Linear, true);                     \
	PDE_INST_WENO_123(RealT, OrderT, WenoWeighting::Z, AdvectionFluxType::Linear, false);                           \
	PDE_INST_WENO_123(RealT, OrderT, WenoWeighting::Z, AdvectionFluxType::Linear, true);                            \
	PDE_INST_WENO_123(RealT, OrderT, WenoWeighting::JiangShu, AdvectionFluxType::Burgers, false);                   \
	PDE_INST_WENO_123(RealT, OrderT, WenoWeighting::Z, AdvectionFluxType::Burgers, false)

	PDE_INST_WENO_ORDER(float, 3);
	PDE_INST_WENO_ORDER(float, 5);
	PDE_INST_WENO_ORDER(float, 9);
	PDE_INST_WENO_ORDER(double, 3);
	PDE_INST_WENO_ORDER(double, 5);
	PDE_INST_WENO_ORDER(double, 9);

#undef PDE_INST_WENO_ORDER
#undef PDE_INST_WENO_123
}	 // namespace pde::device::kernel

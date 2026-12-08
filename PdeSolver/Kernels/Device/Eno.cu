#include "Eno.h"
#include "Boundary.cuh"

#include <cuda_runtime.h>

namespace pde::device::kernel
{
	namespace
	{
		template<typename RealT>
		__device__ __forceinline__ RealT DeviceAbs(const RealT x) noexcept
		{
			return (x >= RealT { 0 }) ? x : -x;
		}

		template<typename RealT>
		__device__ __forceinline__ RealT Eno2Reconstruct(const RealT fm1, const RealT f0, const RealT fp1) noexcept
		{
			if (DeviceAbs(f0 - fm1) <= DeviceAbs(fp1 - f0))
				return -RealT { 0.5 } * fm1 + RealT { 1.5 } * f0;
			return RealT { 0.5 } * (f0 + fp1);
		}

		template<typename RealT>
		__device__ __forceinline__ RealT Eno3Reconstruct(const RealT fm2, const RealT fm1, const RealT f0, const RealT fp1, const RealT fp2) noexcept
		{
			constexpr RealT inv6 = RealT { 1 } / RealT { 6 };
			const RealT d1m1 = f0 - fm1;
			const RealT d10 = fp1 - f0;
			const RealT d2m1 = d10 - d1m1;

			if (DeviceAbs(d1m1) <= DeviceAbs(d10))
			{
				const RealT d2m2 = d1m1 - (fm1 - fm2);
				if (DeviceAbs(d2m2) <= DeviceAbs(d2m1))
					return (RealT { 2 } * fm2 - RealT { 7 } * fm1 + RealT { 11 } * f0) * inv6;
				return (-fm1 + RealT { 5 } * f0 + RealT { 2 } * fp1) * inv6;
			}

			const RealT d20 = (fp2 - fp1) - d10;
			if (DeviceAbs(d2m1) <= DeviceAbs(d20))
				return (-fm1 + RealT { 5 } * f0 + RealT { 2 } * fp1) * inv6;
			return (RealT { 2 } * f0 + RealT { 5 } * fp1 - fp2) * inv6;
		}

		template<typename RealT>
		__device__ __forceinline__ RealT Eno5Reconstruct(const RealT fm4, const RealT fm3, const RealT fm2, const RealT fm1, const RealT f0, const RealT fp1,
														 const RealT fp2, const RealT fp3, const RealT fp4) noexcept
		{
			constexpr RealT inv60 = RealT { 1 } / RealT { 60 };
			RealT dd[9] { fm4, fm3, fm2, fm1, f0, fp1, fp2, fp3, fp4 };
			int left = 4;

			for (int level = 1; level < 5; ++level)
			{
				for (int j = 0; j < 9 - level; ++j)
					dd[j] = dd[j + 1] - dd[j];
				if (DeviceAbs(dd[left - 1]) <= DeviceAbs(dd[left]))
					--left;
			}

			switch (left)
			{
				case 0: return (RealT { 12 } * fm4 - RealT { 63 } * fm3 + RealT { 137 } * fm2 - RealT { 163 } * fm1 + RealT { 137 } * f0) * inv60;
				case 1: return (-RealT { 3 } * fm3 + RealT { 17 } * fm2 - RealT { 43 } * fm1 + RealT { 77 } * f0 + RealT { 12 } * fp1) * inv60;
				case 2: return (RealT { 2 } * fm2 - RealT { 13 } * fm1 + RealT { 47 } * f0 + RealT { 27 } * fp1 - RealT { 3 } * fp2) * inv60;
				case 3: return (-RealT { 3 } * fm1 + RealT { 27 } * f0 + RealT { 47 } * fp1 - RealT { 13 } * fp2 + RealT { 2 } * fp3) * inv60;
				default: return (RealT { 12 } * f0 + RealT { 77 } * fp1 - RealT { 43 } * fp2 + RealT { 17 } * fp3 - RealT { 3 } * fp4) * inv60;
			}
		}

		template<typename RealT, std::size_t OrderT, AdvectionFluxType FluxTypeT>
		__device__ __forceinline__ RealT EnoStencil1D(const RealT* const __restrict__ line, const std::size_t i, const std::size_t n, const std::size_t stride,
													  const RealT h, const RealT vel, const BoundaryCondition<RealT> lowBc, const BoundaryCondition<RealT> highBc) noexcept
		{
			constexpr int r = static_cast<int>(OrderT);
			constexpr int width = 2 * r + 1;
			const std::ptrdiff_t idx = static_cast<std::ptrdiff_t>(i);

			RealT uLoc[width];
			RealT maxAbsU = RealT { 0 };
			for (int s = 0; s < width; ++s)
			{
				const RealT val = ReadStencil1D(line, idx + (s - r), n, stride, h, h, lowBc, highBc);
				uLoc[s] = val;
				if constexpr (FluxTypeT == AdvectionFluxType::Burgers)
				{
					const RealT a = DeviceAbs(val);
					if (a > maxAbsU)
						maxAbsU = a;
				}
			}

			const RealT alpha = (FluxTypeT == AdvectionFluxType::Linear) ? DeviceAbs(vel) : (RealT { 1.1 } * DeviceAbs(vel) * maxAbsU);

			const auto fp = [&](const int s) -> RealT
			{
				const RealT uVal = uLoc[s];
				const RealT fVal = (FluxTypeT == AdvectionFluxType::Linear) ? (vel * uVal) : (RealT { 0.5 } * vel * uVal * uVal);
				return RealT { 0.5 } * (fVal + alpha * uVal);
			};
			const auto fm = [&](const int s) -> RealT
			{
				const RealT uVal = uLoc[s];
				const RealT fVal = (FluxTypeT == AdvectionFluxType::Linear) ? (vel * uVal) : (RealT { 0.5 } * vel * uVal * uVal);
				return RealT { 0.5 } * (fVal - alpha * uVal);
			};

			RealT fLeft = RealT { 0 };
			RealT fRight = RealT { 0 };
			if constexpr (OrderT == 2)
			{
				fLeft = Eno2Reconstruct<RealT>(fp(0), fp(1), fp(2)) + Eno2Reconstruct<RealT>(fm(3), fm(2), fm(1));
				fRight = Eno2Reconstruct<RealT>(fp(1), fp(2), fp(3)) + Eno2Reconstruct<RealT>(fm(4), fm(3), fm(2));
			}
			else if constexpr (OrderT == 3)
			{
				fLeft = Eno3Reconstruct<RealT>(fp(0), fp(1), fp(2), fp(3), fp(4)) + Eno3Reconstruct<RealT>(fm(5), fm(4), fm(3), fm(2), fm(1));
				fRight = Eno3Reconstruct<RealT>(fp(1), fp(2), fp(3), fp(4), fp(5)) + Eno3Reconstruct<RealT>(fm(6), fm(5), fm(4), fm(3), fm(2));
			}
			else
			{
				fLeft = Eno5Reconstruct<RealT>(fp(0), fp(1), fp(2), fp(3), fp(4), fp(5), fp(6), fp(7), fp(8)) +
						Eno5Reconstruct<RealT>(fm(9), fm(8), fm(7), fm(6), fm(5), fm(4), fm(3), fm(2), fm(1));
				fRight = Eno5Reconstruct<RealT>(fp(1), fp(2), fp(3), fp(4), fp(5), fp(6), fp(7), fp(8), fp(9)) +
						 Eno5Reconstruct<RealT>(fm(10), fm(9), fm(8), fm(7), fm(6), fm(5), fm(4), fm(3), fm(2));
			}

			return -(fRight - fLeft) / h;
		}

		template<typename RealT, std::size_t OrderT, AdvectionFluxType FluxTypeT, bool AccumulateT>
		__global__ void Eno1DKernel(RealT* const __restrict__ rhs, const RealT* const __restrict__ u, const std::size_t n, const RealT hx, const RealT vx,
									const BoundaryCondition<RealT> lowX, const BoundaryCondition<RealT> highX)
		{
			const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
			if (i >= n)
				return;

			const RealT val = EnoStencil1D<RealT, OrderT, FluxTypeT>(u, i, n, 1, hx, vx, lowX, highX);
			if constexpr (AccumulateT)
				rhs[i] += val;
			else
				rhs[i] = val;
		}

		template<typename RealT, std::size_t OrderT, AdvectionFluxType FluxTypeT, bool AccumulateT>
		__global__ void Eno2DKernel(RealT* const __restrict__ rhs, const std::size_t ldRhs, const RealT* const __restrict__ u, const std::size_t ldU,
									const std::size_t nx, const std::size_t ny, const RealT hx, const RealT hy, const RealT vx, const RealT vy,
									const BoundaryCondition<RealT> lowX, const BoundaryCondition<RealT> highX, const BoundaryCondition<RealT> lowY,
									const BoundaryCondition<RealT> highY)
		{
			const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
			const std::size_t j = static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
			if (i >= nx || j >= ny)
				return;

			const RealT dx = EnoStencil1D<RealT, OrderT, FluxTypeT>(u + j * ldU, i, nx, 1, hx, vx, lowX, highX);
			const RealT dy = EnoStencil1D<RealT, OrderT, FluxTypeT>(u + i, j, ny, ldU, hy, vy, lowY, highY);
			const RealT val = dx + dy;
			if constexpr (AccumulateT)
				rhs[i + j * ldRhs] += val;
			else
				rhs[i + j * ldRhs] = val;
		}

		template<typename RealT, std::size_t OrderT, AdvectionFluxType FluxTypeT, bool AccumulateT>
		__global__ void Eno3DKernel(RealT* const __restrict__ rhs, const std::size_t sColRhs, const std::size_t sSliceRhs, const RealT* const __restrict__ u,
									const std::size_t sColU, const std::size_t sSliceU, const std::size_t nx, const std::size_t ny, const std::size_t nz,
									const RealT hx, const RealT hy, const RealT hz, const RealT vx, const RealT vy, const RealT vz,
									const BoundaryCondition<RealT> lowX, const BoundaryCondition<RealT> highX, const BoundaryCondition<RealT> lowY,
									const BoundaryCondition<RealT> highY, const BoundaryCondition<RealT> lowZ, const BoundaryCondition<RealT> highZ)
		{
			const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
			const std::size_t j = static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
			const std::size_t k = static_cast<std::size_t>(blockIdx.z) * blockDim.z + threadIdx.z;
			if (i >= nx || j >= ny || k >= nz)
				return;

			const RealT dx = EnoStencil1D<RealT, OrderT, FluxTypeT>(u + j * sColU + k * sSliceU, i, nx, 1, hx, vx, lowX, highX);
			const RealT dy = EnoStencil1D<RealT, OrderT, FluxTypeT>(u + i + k * sSliceU, j, ny, sColU, hy, vy, lowY, highY);
			const RealT dz = EnoStencil1D<RealT, OrderT, FluxTypeT>(u + i + j * sColU, k, nz, sSliceU, hz, vz, lowZ, highZ);
			const RealT val = dx + dy + dz;
			if constexpr (AccumulateT)
				rhs[i + j * sColRhs + k * sSliceRhs] += val;
			else
				rhs[i + j * sColRhs + k * sSliceRhs] = val;
		}
	}	 // namespace

	template<typename RealT, std::size_t OrderT, AdvectionFluxType FluxTypeT, bool AccumulateT>
	void ApplyEno1D(RealT* const __restrict rhs, const RealT* const __restrict u, const Grid1D<RealT>& grid, const RealT velocity,
					const BoundarySet1D<RealT>& bc) noexcept
	{
		static_assert(std::floating_point<RealT>);
		static_assert(OrderT == 2 || OrderT == 3 || OrderT == 5);
		const std::size_t n = grid.Count(0);
		constexpr unsigned int block = 256;
		const unsigned int gridDim = static_cast<unsigned int>((n + block - 1) / block);
		Eno1DKernel<RealT, OrderT, FluxTypeT, AccumulateT><<<gridDim, block>>>(rhs, u, n, grid.Spacings(0).front(), velocity, bc.Low(0), bc.High(0));
	}

	template<typename RealT, std::size_t OrderT, AdvectionFluxType FluxTypeT, bool AccumulateT>
	void ApplyEno2D(RealT* const __restrict rhs, const std::size_t ldRhs, const RealT* const __restrict u, const std::size_t ldU, const Grid2D<RealT>& grid,
					const std::array<RealT, 2>& velocity, const BoundarySet2D<RealT>& bc) noexcept
	{
		static_assert(std::floating_point<RealT>);
		static_assert(OrderT == 2 || OrderT == 3 || OrderT == 5);
		const std::size_t nx = grid.Count(0);
		const std::size_t ny = grid.Count(1);
		const dim3 block(16, 16);
		const dim3 gridDim(static_cast<unsigned int>((nx + block.x - 1) / block.x), static_cast<unsigned int>((ny + block.y - 1) / block.y));
		Eno2DKernel<RealT, OrderT, FluxTypeT, AccumulateT><<<gridDim, block>>>(rhs, ldRhs, u, ldU, nx, ny, grid.Spacings(0).front(),
																				grid.Spacings(1).front(), velocity[0], velocity[1], bc.Low(0), bc.High(0),
																				bc.Low(1), bc.High(1));
	}

	template<typename RealT, std::size_t OrderT, AdvectionFluxType FluxTypeT, bool AccumulateT>
	void ApplyEno3D(RealT* const __restrict rhs, const std::size_t strideColRhs, const std::size_t strideSliceRhs, const RealT* const __restrict u,
					const std::size_t strideColU, const std::size_t strideSliceU, const Grid3D<RealT>& grid, const std::array<RealT, 3>& velocity,
					const BoundarySet3D<RealT>& bc) noexcept
	{
		static_assert(std::floating_point<RealT>);
		static_assert(OrderT == 2 || OrderT == 3 || OrderT == 5);
		const std::size_t nx = grid.Count(0);
		const std::size_t ny = grid.Count(1);
		const std::size_t nz = grid.Count(2);
		const dim3 block(8, 8, 4);
		const dim3 gridDim(static_cast<unsigned int>((nx + block.x - 1) / block.x), static_cast<unsigned int>((ny + block.y - 1) / block.y),
						   static_cast<unsigned int>((nz + block.z - 1) / block.z));
		Eno3DKernel<RealT, OrderT, FluxTypeT, AccumulateT><<<gridDim, block>>>(rhs, strideColRhs, strideSliceRhs, u, strideColU, strideSliceU, nx, ny, nz,
																				grid.Spacings(0).front(), grid.Spacings(1).front(), grid.Spacings(2).front(),
																				velocity[0], velocity[1], velocity[2], bc.Low(0), bc.High(0), bc.Low(1),
																				bc.High(1), bc.Low(2), bc.High(2));
	}

#define PDE_INST_ENO_123(RealT, OrderT, FluxT, AccT)                                                                                                             \
	template void ApplyEno1D<RealT, OrderT, FluxT, AccT>(RealT* const __restrict, const RealT* const __restrict, const Grid1D<RealT>&, const RealT,              \
														 const BoundarySet1D<RealT>&) noexcept;                                                                  \
	template void ApplyEno2D<RealT, OrderT, FluxT, AccT>(RealT* const __restrict, const std::size_t, const RealT* const __restrict, const std::size_t,           \
														 const Grid2D<RealT>&, const std::array<RealT, 2>&, const BoundarySet2D<RealT>&) noexcept;               \
	template void ApplyEno3D<RealT, OrderT, FluxT, AccT>(RealT* const __restrict, const std::size_t, const std::size_t, const RealT* const __restrict,           \
														 const std::size_t, const std::size_t, const Grid3D<RealT>&, const std::array<RealT, 3>&,                \
														 const BoundarySet3D<RealT>&) noexcept

#define PDE_INST_ENO_ORDER(RealT, OrderT)                                                                           \
	PDE_INST_ENO_123(RealT, OrderT, AdvectionFluxType::Linear, false);                                              \
	PDE_INST_ENO_123(RealT, OrderT, AdvectionFluxType::Linear, true);                                               \
	PDE_INST_ENO_123(RealT, OrderT, AdvectionFluxType::Burgers, false)

	PDE_INST_ENO_ORDER(float, 2);
	PDE_INST_ENO_ORDER(float, 3);
	PDE_INST_ENO_ORDER(float, 5);
	PDE_INST_ENO_ORDER(double, 2);
	PDE_INST_ENO_ORDER(double, 3);
	PDE_INST_ENO_ORDER(double, 5);

#undef PDE_INST_ENO_ORDER
#undef PDE_INST_ENO_123
}	 // namespace pde::device::kernel

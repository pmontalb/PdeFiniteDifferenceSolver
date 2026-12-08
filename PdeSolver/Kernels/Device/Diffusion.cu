#include "Diffusion.h"
#include "Boundary.cuh"

#include <cuda_runtime.h>

namespace pde::device::kernel
{
	namespace
	{
		template<typename RealT, std::size_t OrderT>
		__device__ __forceinline__ RealT DiffusionStencil1D(const RealT* const __restrict__ line, const RealT* const __restrict__ spacings, const std::size_t i,
															const std::size_t n, const std::size_t stride, const RealT coeff, const BoundaryCondition<RealT> lowBc,
															const BoundaryCondition<RealT> highBc) noexcept
		{
			const std::ptrdiff_t idx = static_cast<std::ptrdiff_t>(i);
			const RealT hLow = spacings[0];
			const RealT hHigh = spacings[n - 2];
			const RealT u0 = line[i * stride];
			const RealT um1 = ReadStencil1D(line, idx - 1, n, stride, hLow, hHigh, lowBc, highBc);
			const RealT up1 = ReadStencil1D(line, idx + 1, n, stride, hLow, hHigh, lowBc, highBc);
			if constexpr (OrderT == 2)
			{
				const RealT hMinus = (i == 0) ? hLow : spacings[i - 1];
				const RealT hPlus = (i + 1 == n) ? hHigh : spacings[i];
				const RealT hAvg = RealT { 0.5 } * (hMinus + hPlus);
				return coeff * ((up1 - u0) / hPlus - (u0 - um1) / hMinus) / hAvg;
			}
			else
			{
				const RealT h = hLow;
				const RealT um2 = ReadStencil1D(line, idx - 2, n, stride, h, h, lowBc, highBc);
				const RealT up2 = ReadStencil1D(line, idx + 2, n, stride, h, h, lowBc, highBc);
				return (coeff / (RealT { 12 } * h * h)) * (-um2 + RealT { 16 } * um1 - RealT { 30 } * u0 + RealT { 16 } * up1 - up2);
			}
		}

		template<typename RealT, std::size_t OrderT, bool AccumulateT>
		__global__ void Diffusion1DKernel(RealT* const __restrict__ rhs, const RealT* const __restrict__ u, const RealT* const __restrict__ hx, const std::size_t n,
										  const RealT coeff, const BoundaryCondition<RealT> lowX, const BoundaryCondition<RealT> highX)
		{
			const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
			if (i >= n)
				return;

			const RealT val = DiffusionStencil1D<RealT, OrderT>(u, hx, i, n, 1, coeff, lowX, highX);
			if constexpr (AccumulateT)
				rhs[i] += val;
			else
				rhs[i] = val;
		}

		template<typename RealT, std::size_t OrderT, bool AccumulateT>
		__global__ void Diffusion2DKernel(RealT* const __restrict__ rhs, const std::size_t ldRhs, const RealT* const __restrict__ u, const std::size_t ldU,
										  const RealT* const __restrict__ hx, const RealT* const __restrict__ hy, const std::size_t nx, const std::size_t ny,
										  const RealT coeff, const BoundaryCondition<RealT> lowX, const BoundaryCondition<RealT> highX, const BoundaryCondition<RealT> lowY,
										  const BoundaryCondition<RealT> highY)
		{
			const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
			const std::size_t j = static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
			if (i >= nx || j >= ny)
				return;

			const RealT dxx = DiffusionStencil1D<RealT, OrderT>(u + j * ldU, hx, i, nx, 1, coeff, lowX, highX);
			const RealT dyy = DiffusionStencil1D<RealT, OrderT>(u + i, hy, j, ny, ldU, coeff, lowY, highY);
			const RealT val = dxx + dyy;
			if constexpr (AccumulateT)
				rhs[i + j * ldRhs] += val;
			else
				rhs[i + j * ldRhs] = val;
		}

		template<typename RealT, std::size_t OrderT, bool AccumulateT>
		__global__ void Diffusion3DKernel(RealT* const __restrict__ rhs, const std::size_t sColRhs, const std::size_t sSliceRhs, const RealT* const __restrict__ u,
										  const std::size_t sColU, const std::size_t sSliceU, const RealT* const __restrict__ hx, const RealT* const __restrict__ hy,
										  const RealT* const __restrict__ hz, const std::size_t nx, const std::size_t ny, const std::size_t nz, const RealT coeff,
										  const BoundaryCondition<RealT> lowX, const BoundaryCondition<RealT> highX, const BoundaryCondition<RealT> lowY, const BoundaryCondition<RealT> highY,
										  const BoundaryCondition<RealT> lowZ, const BoundaryCondition<RealT> highZ)
		{
			const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
			const std::size_t j = static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
			const std::size_t k = static_cast<std::size_t>(blockIdx.z) * blockDim.z + threadIdx.z;
			if (i >= nx || j >= ny || k >= nz)
				return;

			const RealT dxx = DiffusionStencil1D<RealT, OrderT>(u + j * sColU + k * sSliceU, hx, i, nx, 1, coeff, lowX, highX);
			const RealT dyy = DiffusionStencil1D<RealT, OrderT>(u + i + k * sSliceU, hy, j, ny, sColU, coeff, lowY, highY);
			const RealT dzz = DiffusionStencil1D<RealT, OrderT>(u + i + j * sColU, hz, k, nz, sSliceU, coeff, lowZ, highZ);
			const RealT val = dxx + dyy + dzz;
			if constexpr (AccumulateT)
				rhs[i + j * sColRhs + k * sSliceRhs] += val;
			else
				rhs[i + j * sColRhs + k * sSliceRhs] = val;
		}

		template<typename RealT, typename AdvSchemeT>
		__device__ __forceinline__ RealT ComputeLowBcContrib(const RealT h, const RealT velocity, const RealT diffusion, const BoundaryCondition<RealT> bc, const RealT scale) noexcept
		{
			RealT cMinus = diffusion / (h * h);
			if constexpr (std::is_same_v<AdvSchemeT, Central2>)
				cMinus += velocity / (2 * h);
			else if (velocity >= 0)
				cMinus += velocity / h;

			switch (bc.type)
			{
				case BoundaryType::Dirichlet: return scale * 2 * bc.value * cMinus;
				case BoundaryType::Neumann: return scale * 2 * h * bc.value * cMinus;
				case BoundaryType::Robin: return scale * (2 * h * bc.value / bc.beta) * cMinus;
				case BoundaryType::Periodic:
				case BoundaryType::Outflow:
				default: return 0;
			}
		}

		template<typename RealT, typename AdvSchemeT>
		__device__ __forceinline__ RealT ComputeHighBcContrib(const RealT h, const RealT velocity, const RealT diffusion, const BoundaryCondition<RealT> bc, const RealT scale) noexcept
		{
			RealT cPlus = diffusion / (h * h);
			if constexpr (std::is_same_v<AdvSchemeT, Central2>)
				cPlus += -velocity / (2 * h);
			else if (velocity < 0)
				cPlus += -velocity / h;

			switch (bc.type)
			{
				case BoundaryType::Dirichlet: return scale * 2 * bc.value * cPlus;
				case BoundaryType::Neumann: return scale * 2 * h * bc.value * cPlus;
				case BoundaryType::Robin: return scale * (2 * h * bc.value / bc.beta) * cPlus;
				case BoundaryType::Periodic:
				case BoundaryType::Outflow:
				default: return 0;
			}
		}

		template<typename RealT, typename AdvSchemeT>
		__global__ void AddBoundaryRhs1DKernel(RealT* const __restrict__ rhs, const std::size_t n, const RealT hLow, const RealT hHigh, const RealT velocity,
											   const RealT diffusion, const BoundaryCondition<RealT> lowBc, const BoundaryCondition<RealT> highBc, const RealT scale)
		{
			if (blockIdx.x == 0 && threadIdx.x == 0)
			{
				rhs[0] += ComputeLowBcContrib<RealT, AdvSchemeT>(hLow, velocity, diffusion, lowBc, scale);
				rhs[n - 1] += ComputeHighBcContrib<RealT, AdvSchemeT>(hHigh, velocity, diffusion, highBc, scale);
			}
		}

		template<typename RealT, typename AdvSchemeT>
		__global__ void AddBoundaryRhs2DKernel(RealT* const __restrict__ rhs, const std::size_t ldRhs, const std::size_t nx, const std::size_t ny, const RealT hxLow,
											   const RealT hxHigh, const RealT hyLow, const RealT hyHigh, const RealT vx, const RealT vy, const RealT diffusion,
											   const BoundaryCondition<RealT> lowX, const BoundaryCondition<RealT> highX, const BoundaryCondition<RealT> lowY, const BoundaryCondition<RealT> highY,
											   const RealT scale)
		{
			const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
			const std::size_t j = static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
			if (i >= nx || j >= ny)
				return;

			RealT add = 0;
			if (i == 0)
				add += ComputeLowBcContrib<RealT, AdvSchemeT>(hxLow, vx, diffusion, lowX, scale);
			if (i + 1 == nx)
				add += ComputeHighBcContrib<RealT, AdvSchemeT>(hxHigh, vx, diffusion, highX, scale);
			if (j == 0)
				add += ComputeLowBcContrib<RealT, AdvSchemeT>(hyLow, vy, diffusion, lowY, scale);
			if (j + 1 == ny)
				add += ComputeHighBcContrib<RealT, AdvSchemeT>(hyHigh, vy, diffusion, highY, scale);

			if (add != 0)
				rhs[i + j * ldRhs] += add;
		}

		template<typename RealT, typename AdvSchemeT>
		__global__ void AddBoundaryRhs3DKernel(RealT* const __restrict__ rhs, const std::size_t sCol, const std::size_t sSlice, const std::size_t nx, const std::size_t ny,
											   const std::size_t nz, const RealT hxLow, const RealT hxHigh, const RealT hyLow, const RealT hyHigh, const RealT hzLow,
											   const RealT hzHigh, const RealT vx, const RealT vy, const RealT vz, const RealT diffusion, const BoundaryCondition<RealT> lowX,
											   const BoundaryCondition<RealT> highX, const BoundaryCondition<RealT> lowY, const BoundaryCondition<RealT> highY, const BoundaryCondition<RealT> lowZ,
											   const BoundaryCondition<RealT> highZ, const RealT scale)
		{
			const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
			const std::size_t j = static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
			const std::size_t k = static_cast<std::size_t>(blockIdx.z) * blockDim.z + threadIdx.z;
			if (i >= nx || j >= ny || k >= nz)
				return;

			RealT add = 0;
			if (i == 0)
				add += ComputeLowBcContrib<RealT, AdvSchemeT>(hxLow, vx, diffusion, lowX, scale);
			if (i + 1 == nx)
				add += ComputeHighBcContrib<RealT, AdvSchemeT>(hxHigh, vx, diffusion, highX, scale);
			if (j == 0)
				add += ComputeLowBcContrib<RealT, AdvSchemeT>(hyLow, vy, diffusion, lowY, scale);
			if (j + 1 == ny)
				add += ComputeHighBcContrib<RealT, AdvSchemeT>(hyHigh, vy, diffusion, highY, scale);
			if (k == 0)
				add += ComputeLowBcContrib<RealT, AdvSchemeT>(hzLow, vz, diffusion, lowZ, scale);
			if (k + 1 == nz)
				add += ComputeHighBcContrib<RealT, AdvSchemeT>(hzHigh, vz, diffusion, highZ, scale);

			if (add != 0)
				rhs[i + j * sCol + k * sSlice] += add;
		}
	}	 // namespace

	template<typename RealT, std::size_t OrderT, bool AccumulateT>
	void ApplyDiffusion1D(RealT* const __restrict rhs, const RealT* const __restrict u, const RealT* const __restrict dSpacingsX, const Grid1D<RealT>& grid,
						  const RealT coeff, const BoundarySet1D<RealT>& bc) noexcept
	{
		static_assert(std::floating_point<RealT>);
		static_assert(OrderT == 2 || OrderT == 4);
		const std::size_t n = grid.Count(0);
		constexpr unsigned int block = 256;
		const unsigned int gridDim = static_cast<unsigned int>((n + block - 1) / block);
		Diffusion1DKernel<RealT, OrderT, AccumulateT><<<gridDim, block>>>(rhs, u, dSpacingsX, n, coeff, bc.Low(0), bc.High(0));
	}

	template<typename RealT, std::size_t OrderT, bool AccumulateT>
	void ApplyDiffusion2D(RealT* const __restrict rhs, const std::size_t ldRhs, const RealT* const __restrict u, const std::size_t ldU,
						  const RealT* const __restrict dSpacingsX, const RealT* const __restrict dSpacingsY, const Grid2D<RealT>& grid, const RealT coeff,
						  const BoundarySet2D<RealT>& bc) noexcept
	{
		static_assert(std::floating_point<RealT>);
		static_assert(OrderT == 2 || OrderT == 4);
		const std::size_t nx = grid.Count(0);
		const std::size_t ny = grid.Count(1);
		const dim3 block(16, 16);
		const dim3 gridDim(static_cast<unsigned int>((nx + block.x - 1) / block.x), static_cast<unsigned int>((ny + block.y - 1) / block.y));
		Diffusion2DKernel<RealT, OrderT, AccumulateT><<<gridDim, block>>>(rhs, ldRhs, u, ldU, dSpacingsX, dSpacingsY, nx, ny, coeff, bc.Low(0),
																		  bc.High(0), bc.Low(1), bc.High(1));
	}

	template<typename RealT, std::size_t OrderT, bool AccumulateT>
	void ApplyDiffusion3D(RealT* const __restrict rhs, const std::size_t strideColRhs, const std::size_t strideSliceRhs, const RealT* const __restrict u,
						  const std::size_t strideColU, const std::size_t strideSliceU, const RealT* const __restrict dSpacingsX,
						  const RealT* const __restrict dSpacingsY, const RealT* const __restrict dSpacingsZ, const Grid3D<RealT>& grid, const RealT coeff,
						  const BoundarySet3D<RealT>& bc) noexcept
	{
		static_assert(std::floating_point<RealT>);
		static_assert(OrderT == 2 || OrderT == 4);
		const std::size_t nx = grid.Count(0);
		const std::size_t ny = grid.Count(1);
		const std::size_t nz = grid.Count(2);
		const dim3 block(8, 8, 4);
		const dim3 gridDim(static_cast<unsigned int>((nx + block.x - 1) / block.x), static_cast<unsigned int>((ny + block.y - 1) / block.y),
						   static_cast<unsigned int>((nz + block.z - 1) / block.z));
		Diffusion3DKernel<RealT, OrderT, AccumulateT><<<gridDim, block>>>(rhs, strideColRhs, strideSliceRhs, u, strideColU, strideSliceU, dSpacingsX, dSpacingsY,
																		  dSpacingsZ, nx, ny, nz, coeff, bc.Low(0), bc.High(0),
																		  bc.Low(1), bc.High(1), bc.Low(2), bc.High(2));
	}

	template<typename RealT, typename AdvSchemeT>
	void AddBoundaryRhs1D(RealT* const __restrict rhs, const Grid1D<RealT>& grid, const RealT velocity, const RealT diffusion, const BoundarySet1D<RealT>& bc,
						  const RealT scale) noexcept
	{
		static_assert(std::floating_point<RealT>);
		static_assert(std::is_same_v<AdvSchemeT, Central2> || std::is_same_v<AdvSchemeT, Upwind1>);
		AddBoundaryRhs1DKernel<RealT, AdvSchemeT><<<1, 1>>>(rhs, grid.Count(0), grid.Spacings(0).front(), grid.Spacings(0).back(), velocity, diffusion,
															bc.Low(0), bc.High(0), scale);
	}

	template<typename RealT, typename AdvSchemeT>
	void AddBoundaryRhs2D(RealT* const __restrict rhs, const std::size_t ldRhs, const Grid2D<RealT>& grid, const std::array<RealT, 2>& velocity, const RealT diffusion,
						  const BoundarySet2D<RealT>& bc, const RealT scale) noexcept
	{
		static_assert(std::floating_point<RealT>);
		static_assert(std::is_same_v<AdvSchemeT, Central2> || std::is_same_v<AdvSchemeT, Upwind1>);
		const std::size_t nx = grid.Count(0);
		const std::size_t ny = grid.Count(1);
		const dim3 block(16, 16);
		const dim3 gridDim(static_cast<unsigned int>((nx + block.x - 1) / block.x), static_cast<unsigned int>((ny + block.y - 1) / block.y));
		AddBoundaryRhs2DKernel<RealT, AdvSchemeT><<<gridDim, block>>>(rhs, ldRhs, nx, ny, grid.Spacings(0).front(), grid.Spacings(0).back(), grid.Spacings(1).front(),
																	  grid.Spacings(1).back(), velocity[0], velocity[1], diffusion, bc.Low(0),
																	  bc.High(0), bc.Low(1), bc.High(1), scale);
	}

	template<typename RealT, typename AdvSchemeT>
	void AddBoundaryRhs3D(RealT* const __restrict rhs, const std::size_t strideColRhs, const std::size_t strideSliceRhs, const Grid3D<RealT>& grid,
						  const std::array<RealT, 3>& velocity, const RealT diffusion, const BoundarySet3D<RealT>& bc, const RealT scale) noexcept
	{
		static_assert(std::floating_point<RealT>);
		static_assert(std::is_same_v<AdvSchemeT, Central2> || std::is_same_v<AdvSchemeT, Upwind1>);
		const std::size_t nx = grid.Count(0);
		const std::size_t ny = grid.Count(1);
		const std::size_t nz = grid.Count(2);
		const dim3 block(8, 8, 4);
		const dim3 gridDim(static_cast<unsigned int>((nx + block.x - 1) / block.x), static_cast<unsigned int>((ny + block.y - 1) / block.y),
						   static_cast<unsigned int>((nz + block.z - 1) / block.z));
		AddBoundaryRhs3DKernel<RealT, AdvSchemeT><<<gridDim, block>>>(rhs, strideColRhs, strideSliceRhs, nx, ny, nz, grid.Spacings(0).front(), grid.Spacings(0).back(),
																	  grid.Spacings(1).front(), grid.Spacings(1).back(), grid.Spacings(2).front(),
																	  grid.Spacings(2).back(), velocity[0], velocity[1], velocity[2], diffusion, bc.Low(0),
																	  bc.High(0), bc.Low(1), bc.High(1), bc.Low(2),
																	  bc.High(2), scale);
	}

#define PDE_INST_DIFF_123(RealT, OrderT, AccT)                                                                                                                   \
	template void ApplyDiffusion1D<RealT, OrderT, AccT>(RealT* const __restrict, const RealT* const __restrict, const RealT* const __restrict,                   \
														const Grid1D<RealT>&, const RealT, const BoundarySet1D<RealT>&) noexcept;                                \
	template void ApplyDiffusion2D<RealT, OrderT, AccT>(RealT* const __restrict, const std::size_t, const RealT* const __restrict, const std::size_t,            \
														const RealT* const __restrict, const RealT* const __restrict, const Grid2D<RealT>&, const RealT,         \
														const BoundarySet2D<RealT>&) noexcept;                                                                   \
	template void ApplyDiffusion3D<RealT, OrderT, AccT>(RealT* const __restrict, const std::size_t, const std::size_t, const RealT* const __restrict,            \
														const std::size_t, const std::size_t, const RealT* const __restrict, const RealT* const __restrict,      \
														const RealT* const __restrict, const Grid3D<RealT>&, const RealT, const BoundarySet3D<RealT>&) noexcept

	PDE_INST_DIFF_123(float, 2, false);
	PDE_INST_DIFF_123(float, 2, true);
	PDE_INST_DIFF_123(float, 4, false);
	PDE_INST_DIFF_123(float, 4, true);
	PDE_INST_DIFF_123(double, 2, false);
	PDE_INST_DIFF_123(double, 2, true);
	PDE_INST_DIFF_123(double, 4, false);
	PDE_INST_DIFF_123(double, 4, true);

#undef PDE_INST_DIFF_123

	template void AddBoundaryRhs1D<float, Central2>(float* const __restrict, const Grid1D<float>&, const float, const float, const BoundarySet1D<float>&,
													const float) noexcept;
	template void AddBoundaryRhs1D<float, Upwind1>(float* const __restrict, const Grid1D<float>&, const float, const float, const BoundarySet1D<float>&,
												   const float) noexcept;
	template void AddBoundaryRhs1D<double, Central2>(double* const __restrict, const Grid1D<double>&, const double, const double, const BoundarySet1D<double>&,
													 const double) noexcept;
	template void AddBoundaryRhs1D<double, Upwind1>(double* const __restrict, const Grid1D<double>&, const double, const double, const BoundarySet1D<double>&,
													const double) noexcept;

	template void AddBoundaryRhs2D<float, Central2>(float* const __restrict, const std::size_t, const Grid2D<float>&, const std::array<float, 2>&, const float,
													const BoundarySet2D<float>&, const float) noexcept;
	template void AddBoundaryRhs2D<float, Upwind1>(float* const __restrict, const std::size_t, const Grid2D<float>&, const std::array<float, 2>&, const float,
												   const BoundarySet2D<float>&, const float) noexcept;
	template void AddBoundaryRhs2D<double, Central2>(double* const __restrict, const std::size_t, const Grid2D<double>&, const std::array<double, 2>&, const double,
													 const BoundarySet2D<double>&, const double) noexcept;
	template void AddBoundaryRhs2D<double, Upwind1>(double* const __restrict, const std::size_t, const Grid2D<double>&, const std::array<double, 2>&, const double,
													const BoundarySet2D<double>&, const double) noexcept;

	template void AddBoundaryRhs3D<float, Central2>(float* const __restrict, const std::size_t, const std::size_t, const Grid3D<float>&, const std::array<float, 3>&,
													const float, const BoundarySet3D<float>&, const float) noexcept;
	template void AddBoundaryRhs3D<float, Upwind1>(float* const __restrict, const std::size_t, const std::size_t, const Grid3D<float>&, const std::array<float, 3>&,
												   const float, const BoundarySet3D<float>&, const float) noexcept;
	template void AddBoundaryRhs3D<double, Central2>(double* const __restrict, const std::size_t, const std::size_t, const Grid3D<double>&, const std::array<double, 3>&,
													 const double, const BoundarySet3D<double>&, const double) noexcept;
	template void AddBoundaryRhs3D<double, Upwind1>(double* const __restrict, const std::size_t, const std::size_t, const Grid3D<double>&, const std::array<double, 3>&,
													const double, const BoundarySet3D<double>&, const double) noexcept;
}	 // namespace pde::device::kernel

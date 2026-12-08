#include "Adi.h"
#include "Boundary.cuh"

#include <cuda_runtime.h>

#include <type_traits>

namespace pde::device::kernel
{
	namespace
	{
		template<typename RealT, typename AdvSchemeT>
		__device__ __forceinline__ RealT DirectionalStencil1D(const RealT* const __restrict__ line, const RealT* const __restrict__ spacings, const std::size_t i,
															  const std::size_t n, const std::size_t stride, const RealT velocity, const RealT diffusion,
															  const BoundaryCondition<RealT> lowBc, const BoundaryCondition<RealT> highBc) noexcept
		{
			const std::ptrdiff_t idx = static_cast<std::ptrdiff_t>(i);
			const RealT hLow = spacings[0];
			const RealT hHigh = spacings[n - 2];
			const RealT hMinus = (i == 0) ? hLow : spacings[i - 1];
			const RealT hPlus = (i + 1 == n) ? hHigh : spacings[i];
			const RealT hAvg = RealT { 0.5 } * (hMinus + hPlus);

			const RealT u0 = line[i * stride];
			const RealT um1 = ReadStencil1D(line, idx - 1, n, stride, hLow, hHigh, lowBc, highBc);
			const RealT up1 = ReadStencil1D(line, idx + 1, n, stride, hLow, hHigh, lowBc, highBc);

			RealT val = diffusion * ((up1 - u0) / hPlus - (u0 - um1) / hMinus) / hAvg;
			if (velocity != RealT { 0 })
			{
				if constexpr (std::is_same_v<AdvSchemeT, Central2>)
				{
					const RealT sumH = hMinus + hPlus;
					val += -velocity * ((hMinus / (hPlus * sumH)) * (up1 - u0) + (hPlus / (hMinus * sumH)) * (u0 - um1));
				}
				else
				{
					if (velocity >= RealT { 0 })
						val += -velocity * (u0 - um1) / hMinus;
					else
						val += -velocity * (up1 - u0) / hPlus;
				}
			}
			return val;
		}

		template<typename RealT, typename AdvSchemeT>
		__device__ __forceinline__ RealT ComputeLowAxisBcContrib(const RealT h, const RealT velocity, const RealT diffusion, const BoundaryCondition<RealT> bc,
																 const RealT scale) noexcept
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
		__device__ __forceinline__ RealT ComputeHighAxisBcContrib(const RealT h, const RealT velocity, const RealT diffusion, const BoundaryCondition<RealT> bc,
																  const RealT scale) noexcept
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

		template<typename RealT, typename AdvSchemeT, std::size_t AxisT>
		__global__ void DirectionalOperator2DKernel(RealT* const __restrict__ out, const std::size_t ldOut, const RealT* const __restrict__ u,
													const std::size_t ldU, const RealT* const __restrict__ spacings, const std::size_t nx, const std::size_t ny,
													const RealT velocity, const RealT diffusion, const BoundaryCondition<RealT> lowBc,
													const BoundaryCondition<RealT> highBc)
		{
			const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
			const std::size_t j = static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
			if (i >= nx || j >= ny)
				return;

			if constexpr (AxisT == 0)
				out[i + j * ldOut] = DirectionalStencil1D<RealT, AdvSchemeT>(u + j * ldU, spacings, i, nx, 1, velocity, diffusion, lowBc, highBc);
			else
				out[i + j * ldOut] = DirectionalStencil1D<RealT, AdvSchemeT>(u + i, spacings, j, ny, ldU, velocity, diffusion, lowBc, highBc);
		}

		template<typename RealT, typename AdvSchemeT, std::size_t AxisT>
		__global__ void DirectionalOperator3DKernel(RealT* const __restrict__ out, const std::size_t sColOut, const std::size_t sSliceOut,
													const RealT* const __restrict__ u, const std::size_t sColU, const std::size_t sSliceU,
													const RealT* const __restrict__ spacings, const std::size_t nx, const std::size_t ny, const std::size_t nz,
													const RealT velocity, const RealT diffusion, const BoundaryCondition<RealT> lowBc,
													const BoundaryCondition<RealT> highBc)
		{
			const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
			const std::size_t j = static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
			const std::size_t k = static_cast<std::size_t>(blockIdx.z) * blockDim.z + threadIdx.z;
			if (i >= nx || j >= ny || k >= nz)
				return;

			if constexpr (AxisT == 0)
				out[i + j * sColOut + k * sSliceOut] =
					DirectionalStencil1D<RealT, AdvSchemeT>(u + j * sColU + k * sSliceU, spacings, i, nx, 1, velocity, diffusion, lowBc, highBc);
			else if constexpr (AxisT == 1)
				out[i + j * sColOut + k * sSliceOut] =
					DirectionalStencil1D<RealT, AdvSchemeT>(u + i + k * sSliceU, spacings, j, ny, sColU, velocity, diffusion, lowBc, highBc);
			else
				out[i + j * sColOut + k * sSliceOut] =
					DirectionalStencil1D<RealT, AdvSchemeT>(u + i + j * sColU, spacings, k, nz, sSliceU, velocity, diffusion, lowBc, highBc);
		}

		template<typename RealT, typename AdvSchemeT, std::size_t AxisT>
		__global__ void AddAxisBoundaryRhs2DKernel(RealT* const __restrict__ field, const std::size_t ld, const RealT hLow, const RealT hHigh,
												   const std::size_t nx, const std::size_t ny, const RealT velocity, const RealT diffusion,
												   const BoundaryCondition<RealT> lowBc, const BoundaryCondition<RealT> highBc, const RealT alpha)
		{
			const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
			const RealT lowContrib = ComputeLowAxisBcContrib<RealT, AdvSchemeT>(hLow, velocity, diffusion, lowBc, alpha);
			const RealT highContrib = ComputeHighAxisBcContrib<RealT, AdvSchemeT>(hHigh, velocity, diffusion, highBc, alpha);
			if constexpr (AxisT == 0)
			{
				if (idx < ny)
				{
					if (lowContrib != 0)
						field[idx * ld] += lowContrib;
					if (highContrib != 0)
						field[(nx - 1) + idx * ld] += highContrib;
				}
			}
			else
			{
				if (idx < nx)
				{
					if (lowContrib != 0)
						field[idx] += lowContrib;
					if (highContrib != 0)
						field[idx + (ny - 1) * ld] += highContrib;
				}
			}
		}

		template<typename RealT, typename AdvSchemeT, std::size_t AxisT>
		__global__ void AddAxisBoundaryRhs3DKernel(RealT* const __restrict__ field, const std::size_t sCol, const std::size_t sSlice, const RealT hLow,
												   const RealT hHigh, const std::size_t nx, const std::size_t ny, const std::size_t nz, const RealT velocity,
												   const RealT diffusion, const BoundaryCondition<RealT> lowBc, const BoundaryCondition<RealT> highBc,
												   const RealT alpha)
		{
			const std::size_t a = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
			const std::size_t b = static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
			const RealT lowContrib = ComputeLowAxisBcContrib<RealT, AdvSchemeT>(hLow, velocity, diffusion, lowBc, alpha);
			const RealT highContrib = ComputeHighAxisBcContrib<RealT, AdvSchemeT>(hHigh, velocity, diffusion, highBc, alpha);
			if constexpr (AxisT == 0)
			{
				if (a < ny && b < nz)
				{
					const std::size_t base = a * sCol + b * sSlice;
					if (lowContrib != 0)
						field[base] += lowContrib;
					if (highContrib != 0)
						field[(nx - 1) + base] += highContrib;
				}
			}
			else if constexpr (AxisT == 1)
			{
				if (a < nx && b < nz)
				{
					const std::size_t base = a + b * sSlice;
					if (lowContrib != 0)
						field[base] += lowContrib;
					if (highContrib != 0)
						field[base + (ny - 1) * sCol] += highContrib;
				}
			}
			else
			{
				if (a < nx && b < ny)
				{
					const std::size_t base = a + b * sCol;
					if (lowContrib != 0)
						field[base] += lowContrib;
					if (highContrib != 0)
						field[base + (nz - 1) * sSlice] += highContrib;
				}
			}
		}

		template<typename RealT, bool GatherT>
		__global__ void GatherScatter2DYKernel(RealT* const __restrict__ gatherMat, const std::size_t ldGather, RealT* const __restrict__ field,
												 const std::size_t ldField, const std::size_t nx, const std::size_t ny)
		{
			const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
			const std::size_t j = static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
			if (i >= nx || j >= ny)
				return;

			if constexpr (GatherT)
				gatherMat[j + i * ldGather] = field[i + j * ldField];
			else
				field[i + j * ldField] = gatherMat[j + i * ldGather];
		}

		template<typename RealT, bool GatherT>
		__global__ void GatherScatter3DYKernel(RealT* const __restrict__ gatherMat, const std::size_t ldGather, RealT* const __restrict__ field,
												 const std::size_t sCol, const std::size_t sSlice, const std::size_t nx, const std::size_t ny,
												 const std::size_t nz)
		{
			const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
			const std::size_t j = static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
			const std::size_t k = static_cast<std::size_t>(blockIdx.z) * blockDim.z + threadIdx.z;
			if (i >= nx || j >= ny || k >= nz)
				return;

			const std::size_t col = i + k * nx;
			if constexpr (GatherT)
				gatherMat[j + col * ldGather] = field[i + j * sCol + k * sSlice];
			else
				field[i + j * sCol + k * sSlice] = gatherMat[j + col * ldGather];
		}

		template<typename RealT, bool GatherT>
		__global__ void GatherScatter3DZKernel(RealT* const __restrict__ gatherMat, const std::size_t ldGather, RealT* const __restrict__ field,
												 const std::size_t sCol, const std::size_t sSlice, const std::size_t nx, const std::size_t ny,
												 const std::size_t nz)
		{
			const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
			const std::size_t j = static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
			const std::size_t k = static_cast<std::size_t>(blockIdx.z) * blockDim.z + threadIdx.z;
			if (i >= nx || j >= ny || k >= nz)
				return;

			const std::size_t col = i + j * nx;
			if constexpr (GatherT)
				gatherMat[k + col * ldGather] = field[i + j * sCol + k * sSlice];
			else
				field[i + j * sCol + k * sSlice] = gatherMat[k + col * ldGather];
		}
	}	 // namespace

	template<typename RealT, typename AdvSchemeT, std::size_t AxisT>
	void ApplyDirectionalOperator2D(RealT* const __restrict out, const std::size_t ldOut, const RealT* const __restrict u, const std::size_t ldU,
									  const RealT* const __restrict dSpacings, const std::size_t nx, const std::size_t ny, const RealT velocity,
									  const RealT diffusion, const BoundaryCondition<RealT> lowBc, const BoundaryCondition<RealT> highBc) noexcept
	{
		static_assert(std::floating_point<RealT>);
		static_assert(std::is_same_v<AdvSchemeT, Central2> || std::is_same_v<AdvSchemeT, Upwind1>);
		static_assert(AxisT < 2);
		const dim3 block(16, 16);
		const dim3 grid(static_cast<unsigned int>((nx + block.x - 1) / block.x), static_cast<unsigned int>((ny + block.y - 1) / block.y));
		DirectionalOperator2DKernel<RealT, AdvSchemeT, AxisT><<<grid, block>>>(out, ldOut, u, ldU, dSpacings, nx, ny, velocity, diffusion, lowBc, highBc);
	}

	template<typename RealT, typename AdvSchemeT, std::size_t AxisT>
	void ApplyDirectionalOperator3D(RealT* const __restrict out, const std::size_t sColOut, const std::size_t sSliceOut, const RealT* const __restrict u,
									  const std::size_t sColU, const std::size_t sSliceU, const RealT* const __restrict dSpacings, const std::size_t nx,
									  const std::size_t ny, const std::size_t nz, const RealT velocity, const RealT diffusion,
									  const BoundaryCondition<RealT> lowBc, const BoundaryCondition<RealT> highBc) noexcept
	{
		static_assert(std::floating_point<RealT>);
		static_assert(std::is_same_v<AdvSchemeT, Central2> || std::is_same_v<AdvSchemeT, Upwind1>);
		static_assert(AxisT < 3);
		const dim3 block(8, 8, 4);
		const dim3 grid(static_cast<unsigned int>((nx + block.x - 1) / block.x), static_cast<unsigned int>((ny + block.y - 1) / block.y),
						static_cast<unsigned int>((nz + block.z - 1) / block.z));
		DirectionalOperator3DKernel<RealT, AdvSchemeT, AxisT><<<grid, block>>>(out, sColOut, sSliceOut, u, sColU, sSliceU, dSpacings, nx, ny, nz, velocity,
																				diffusion, lowBc, highBc);
	}

	template<typename RealT, typename AdvSchemeT, std::size_t AxisT>
	void AddAxisBoundaryRhs2D(RealT* const __restrict field, const std::size_t ld, const RealT hLow, const RealT hHigh, const std::size_t nx,
							  const std::size_t ny, const RealT velocity, const RealT diffusion, const BoundaryCondition<RealT> lowBc,
							  const BoundaryCondition<RealT> highBc, const RealT alpha) noexcept
	{
		static_assert(std::floating_point<RealT>);
		static_assert(std::is_same_v<AdvSchemeT, Central2> || std::is_same_v<AdvSchemeT, Upwind1>);
		static_assert(AxisT < 2);
		const std::size_t nLines = (AxisT == 0) ? ny : nx;
		constexpr unsigned int block = 256;
		const unsigned int grid = static_cast<unsigned int>((nLines + block - 1) / block);
		AddAxisBoundaryRhs2DKernel<RealT, AdvSchemeT, AxisT><<<grid, block>>>(field, ld, hLow, hHigh, nx, ny, velocity, diffusion, lowBc, highBc, alpha);
	}

	template<typename RealT, typename AdvSchemeT, std::size_t AxisT>
	void AddAxisBoundaryRhs3D(RealT* const __restrict field, const std::size_t sCol, const std::size_t sSlice, const RealT hLow, const RealT hHigh,
							  const std::size_t nx, const std::size_t ny, const std::size_t nz, const RealT velocity, const RealT diffusion,
							  const BoundaryCondition<RealT> lowBc, const BoundaryCondition<RealT> highBc, const RealT alpha) noexcept
	{
		static_assert(std::floating_point<RealT>);
		static_assert(std::is_same_v<AdvSchemeT, Central2> || std::is_same_v<AdvSchemeT, Upwind1>);
		static_assert(AxisT < 3);
		const std::size_t na = (AxisT == 0) ? ny : nx;
		const std::size_t nb = (AxisT == 2) ? ny : nz;
		const dim3 block(16, 16);
		const dim3 grid(static_cast<unsigned int>((na + block.x - 1) / block.x), static_cast<unsigned int>((nb + block.y - 1) / block.y));
		AddAxisBoundaryRhs3DKernel<RealT, AdvSchemeT, AxisT><<<grid, block>>>(field, sCol, sSlice, hLow, hHigh, nx, ny, nz, velocity, diffusion, lowBc, highBc,
																			  alpha);
	}

	template<typename RealT, bool GatherT>
	void GatherScatter2DY(RealT* const __restrict gatherMat, const std::size_t ldGather, RealT* const __restrict field, const std::size_t ldField,
						  const std::size_t nx, const std::size_t ny) noexcept
	{
		static_assert(std::floating_point<RealT>);
		const dim3 block(16, 16);
		const dim3 grid(static_cast<unsigned int>((nx + block.x - 1) / block.x), static_cast<unsigned int>((ny + block.y - 1) / block.y));
		GatherScatter2DYKernel<RealT, GatherT><<<grid, block>>>(gatherMat, ldGather, field, ldField, nx, ny);
	}

	template<typename RealT, bool GatherT>
	void GatherScatter3DY(RealT* const __restrict gatherMat, const std::size_t ldGather, RealT* const __restrict field, const std::size_t sCol,
						  const std::size_t sSlice, const std::size_t nx, const std::size_t ny, const std::size_t nz) noexcept
	{
		static_assert(std::floating_point<RealT>);
		const dim3 block(8, 8, 4);
		const dim3 grid(static_cast<unsigned int>((nx + block.x - 1) / block.x), static_cast<unsigned int>((ny + block.y - 1) / block.y),
						static_cast<unsigned int>((nz + block.z - 1) / block.z));
		GatherScatter3DYKernel<RealT, GatherT><<<grid, block>>>(gatherMat, ldGather, field, sCol, sSlice, nx, ny, nz);
	}

	template<typename RealT, bool GatherT>
	void GatherScatter3DZ(RealT* const __restrict gatherMat, const std::size_t ldGather, RealT* const __restrict field, const std::size_t sCol,
						  const std::size_t sSlice, const std::size_t nx, const std::size_t ny, const std::size_t nz) noexcept
	{
		static_assert(std::floating_point<RealT>);
		const dim3 block(8, 8, 4);
		const dim3 grid(static_cast<unsigned int>((nx + block.x - 1) / block.x), static_cast<unsigned int>((ny + block.y - 1) / block.y),
						static_cast<unsigned int>((nz + block.z - 1) / block.z));
		GatherScatter3DZKernel<RealT, GatherT><<<grid, block>>>(gatherMat, ldGather, field, sCol, sSlice, nx, ny, nz);
	}

#define PDE_INST_ADI_2D_AXIS(RealT, AdvSchemeT, AxisT)                                                                                                          \
	template void ApplyDirectionalOperator2D<RealT, AdvSchemeT, AxisT>(RealT* const __restrict, const std::size_t, const RealT* const __restrict,               \
																	   const std::size_t, const RealT* const __restrict, const std::size_t, const std::size_t,  \
																	   const RealT, const RealT, const BoundaryCondition<RealT>,                                \
																	   const BoundaryCondition<RealT>) noexcept;                                                \
	template void AddAxisBoundaryRhs2D<RealT, AdvSchemeT, AxisT>(RealT* const __restrict, const std::size_t, const RealT, const RealT, const std::size_t,       \
																 const std::size_t, const RealT, const RealT, const BoundaryCondition<RealT>,                   \
																 const BoundaryCondition<RealT>, const RealT) noexcept

#define PDE_INST_ADI_3D_AXIS(RealT, AdvSchemeT, AxisT)                                                                                                          \
	template void ApplyDirectionalOperator3D<RealT, AdvSchemeT, AxisT>(RealT* const __restrict, const std::size_t, const std::size_t,                           \
																	   const RealT* const __restrict, const std::size_t, const std::size_t,                     \
																	   const RealT* const __restrict, const std::size_t, const std::size_t, const std::size_t,  \
																	   const RealT, const RealT, const BoundaryCondition<RealT>,                                \
																	   const BoundaryCondition<RealT>) noexcept;                                                \
	template void AddAxisBoundaryRhs3D<RealT, AdvSchemeT, AxisT>(RealT* const __restrict, const std::size_t, const std::size_t, const RealT, const RealT,       \
																 const std::size_t, const std::size_t, const std::size_t, const RealT, const RealT,             \
																 const BoundaryCondition<RealT>, const BoundaryCondition<RealT>, const RealT) noexcept

#define PDE_INST_ADI_FOR_REAL(RealT)                                                                                                                            \
	PDE_INST_ADI_2D_AXIS(RealT, Central2, 0);                                                                                                                   \
	PDE_INST_ADI_2D_AXIS(RealT, Central2, 1);                                                                                                                   \
	PDE_INST_ADI_2D_AXIS(RealT, Upwind1, 0);                                                                                                                    \
	PDE_INST_ADI_2D_AXIS(RealT, Upwind1, 1);                                                                                                                    \
	PDE_INST_ADI_3D_AXIS(RealT, Central2, 0);                                                                                                                   \
	PDE_INST_ADI_3D_AXIS(RealT, Central2, 1);                                                                                                                   \
	PDE_INST_ADI_3D_AXIS(RealT, Central2, 2);                                                                                                                   \
	PDE_INST_ADI_3D_AXIS(RealT, Upwind1, 0);                                                                                                                    \
	PDE_INST_ADI_3D_AXIS(RealT, Upwind1, 1);                                                                                                                    \
	PDE_INST_ADI_3D_AXIS(RealT, Upwind1, 2);                                                                                                                    \
	template void GatherScatter2DY<RealT, true>(RealT* const __restrict, const std::size_t, RealT* const __restrict, const std::size_t, const std::size_t,      \
												const std::size_t) noexcept;                                                                                    \
	template void GatherScatter2DY<RealT, false>(RealT* const __restrict, const std::size_t, RealT* const __restrict, const std::size_t, const std::size_t,     \
												 const std::size_t) noexcept;                                                                                   \
	template void GatherScatter3DY<RealT, true>(RealT* const __restrict, const std::size_t, RealT* const __restrict, const std::size_t, const std::size_t,      \
												const std::size_t, const std::size_t, const std::size_t) noexcept;                                              \
	template void GatherScatter3DY<RealT, false>(RealT* const __restrict, const std::size_t, RealT* const __restrict, const std::size_t, const std::size_t,     \
												 const std::size_t, const std::size_t, const std::size_t) noexcept;                                             \
	template void GatherScatter3DZ<RealT, true>(RealT* const __restrict, const std::size_t, RealT* const __restrict, const std::size_t, const std::size_t,      \
												const std::size_t, const std::size_t, const std::size_t) noexcept;                                              \
	template void GatherScatter3DZ<RealT, false>(RealT* const __restrict, const std::size_t, RealT* const __restrict, const std::size_t, const std::size_t,     \
												 const std::size_t, const std::size_t, const std::size_t) noexcept

	PDE_INST_ADI_FOR_REAL(float);
	PDE_INST_ADI_FOR_REAL(double);

#undef PDE_INST_ADI_FOR_REAL
#undef PDE_INST_ADI_3D_AXIS
#undef PDE_INST_ADI_2D_AXIS
}	 // namespace pde::device::kernel

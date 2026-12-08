#include "Weno.h"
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
			return (x >= RealT { 0 }) ? x : -x;
		}

		template<typename RealT, WenoWeighting WeightingT>
		__device__ __forceinline__ RealT Weno3Reconstruct(const RealT fm1, const RealT f0, const RealT fp1) noexcept
		{
			constexpr RealT eps = DefaultWenoEpsilon<RealT, WeightingT>();
			constexpr RealT d0 = RealT { 1 } / RealT { 3 };
			constexpr RealT d1 = RealT { 2 } / RealT { 3 };

			const RealT q0 = -RealT { 0.5 } * fm1 + RealT { 1.5 } * f0;
			const RealT q1 = RealT { 0.5 } * f0 + RealT { 0.5 } * fp1;
			const RealT b0 = (f0 - fm1) * (f0 - fm1);
			const RealT b1 = (fp1 - f0) * (fp1 - f0);

			RealT a0 = RealT { 0 };
			RealT a1 = RealT { 0 };
			if constexpr (WeightingT == WenoWeighting::JiangShu)
			{
				const RealT inv0 = RealT { 1 } / (eps + b0);
				const RealT inv1 = RealT { 1 } / (eps + b1);
				a0 = d0 * inv0 * inv0;
				a1 = d1 * inv1 * inv1;
			}
			else
			{
				const RealT tau3 = DeviceAbs(b0 - b1);
				const RealT r0 = tau3 / (eps + b0);
				const RealT r1 = tau3 / (eps + b1);
				a0 = d0 * (RealT { 1 } + r0 * r0);
				a1 = d1 * (RealT { 1 } + r1 * r1);
			}
			return (a0 * q0 + a1 * q1) / (a0 + a1);
		}

		template<typename RealT, WenoWeighting WeightingT>
		__device__ __forceinline__ RealT Weno5Reconstruct(const RealT fm2, const RealT fm1, const RealT f0, const RealT fp1, const RealT fp2) noexcept
		{
			constexpr RealT eps = DefaultWenoEpsilon<RealT, WeightingT>();
			constexpr RealT c13_12 = RealT { 13 } / RealT { 12 };
			constexpr RealT c1_4 = RealT { 0.25 };
			constexpr RealT d0 = RealT { 0.1 };
			constexpr RealT d1 = RealT { 0.6 };
			constexpr RealT d2 = RealT { 0.3 };

			const RealT q0 = (RealT { 2 } * fm2 - RealT { 7 } * fm1 + RealT { 11 } * f0) / RealT { 6 };
			const RealT q1 = (-fm1 + RealT { 5 } * f0 + RealT { 2 } * fp1) / RealT { 6 };
			const RealT q2 = (RealT { 2 } * f0 + RealT { 5 } * fp1 - fp2) / RealT { 6 };

			const RealT t0a = fm2 - RealT { 2 } * fm1 + f0;
			const RealT t0b = fm2 - RealT { 4 } * fm1 + RealT { 3 } * f0;
			const RealT b0 = c13_12 * t0a * t0a + c1_4 * t0b * t0b;

			const RealT t1a = fm1 - RealT { 2 } * f0 + fp1;
			const RealT t1b = fm1 - fp1;
			const RealT b1 = c13_12 * t1a * t1a + c1_4 * t1b * t1b;

			const RealT t2a = f0 - RealT { 2 } * fp1 + fp2;
			const RealT t2b = RealT { 3 } * f0 - RealT { 4 } * fp1 + fp2;
			const RealT b2 = c13_12 * t2a * t2a + c1_4 * t2b * t2b;

			RealT a0 = RealT { 0 };
			RealT a1 = RealT { 0 };
			RealT a2 = RealT { 0 };
			if constexpr (WeightingT == WenoWeighting::JiangShu)
			{
				const RealT inv0 = RealT { 1 } / (eps + b0);
				const RealT inv1 = RealT { 1 } / (eps + b1);
				const RealT inv2 = RealT { 1 } / (eps + b2);
				a0 = d0 * inv0 * inv0;
				a1 = d1 * inv1 * inv1;
				a2 = d2 * inv2 * inv2;
			}
			else
			{
				const RealT tau5 = DeviceAbs(b0 - b2);
				const RealT r0 = tau5 / (eps + b0);
				const RealT r1 = tau5 / (eps + b1);
				const RealT r2 = tau5 / (eps + b2);
				a0 = d0 * (RealT { 1 } + r0 * r0);
				a1 = d1 * (RealT { 1 } + r1 * r1);
				a2 = d2 * (RealT { 1 } + r2 * r2);
			}
			return (a0 * q0 + a1 * q1 + a2 * q2) / (a0 + a1 + a2);
		}

		template<typename RealT>
		__device__ __forceinline__ RealT Weno9SmoothnessFromDerivs(const RealT c1, const RealT c2, const RealT c3, const RealT c4) noexcept
		{
			constexpr RealT w2 = RealT { 13 } / RealT { 12 };
			constexpr RealT w3 = RealT { 1043 } / RealT { 960 };
			constexpr RealT w4 = RealT { 87617 } / RealT { 80640 };
			constexpr RealT w13 = RealT { 1 } / RealT { 12 };
			constexpr RealT w24 = RealT { 7 } / RealT { 80 };
			return c1 * c1 + w2 * c2 * c2 + w3 * c3 * c3 + w4 * c4 * c4 + w13 * c1 * c3 + w24 * c2 * c4;
		}

		template<typename RealT, WenoWeighting WeightingT>
		__device__ __forceinline__ RealT Weno9Reconstruct(const RealT fm4, const RealT fm3, const RealT fm2, const RealT fm1, const RealT f0, const RealT fp1,
																const RealT fp2, const RealT fp3, const RealT fp4) noexcept
		{
			constexpr RealT eps = DefaultWenoEpsilon<RealT, WeightingT>();
			constexpr RealT inv60 = RealT { 1 } / RealT { 60 };
			constexpr RealT inv12 = RealT { 1 } / RealT { 12 };
			constexpr RealT half = RealT { 0.5 };

			constexpr RealT d0 = RealT { 1 } / RealT { 126 };
			constexpr RealT d1 = RealT { 20 } / RealT { 126 };
			constexpr RealT d2 = RealT { 60 } / RealT { 126 };
			constexpr RealT d3 = RealT { 40 } / RealT { 126 };
			constexpr RealT d4 = RealT { 5 } / RealT { 126 };

			const RealT q0 = (RealT { 12 } * fm4 - RealT { 63 } * fm3 + RealT { 137 } * fm2 - RealT { 163 } * fm1 + RealT { 137 } * f0) * inv60;
			const RealT q1 = (-RealT { 3 } * fm3 + RealT { 17 } * fm2 - RealT { 43 } * fm1 + RealT { 77 } * f0 + RealT { 12 } * fp1) * inv60;
			const RealT q2 = (RealT { 2 } * fm2 - RealT { 13 } * fm1 + RealT { 47 } * f0 + RealT { 27 } * fp1 - RealT { 3 } * fp2) * inv60;
			const RealT q3 = (-RealT { 3 } * fm1 + RealT { 27 } * f0 + RealT { 47 } * fp1 - RealT { 13 } * fp2 + RealT { 2 } * fp3) * inv60;
			const RealT q4 = (RealT { 12 } * f0 + RealT { 77 } * fp1 - RealT { 43 } * fp2 + RealT { 17 } * fp3 - RealT { 3 } * fp4) * inv60;

			const RealT b0 = Weno9SmoothnessFromDerivs(
				(RealT { 3 } * fm4 - RealT { 16 } * fm3 + RealT { 36 } * fm2 - RealT { 48 } * fm1 + RealT { 25 } * f0) * inv12,
				(RealT { 11 } * fm4 - RealT { 56 } * fm3 + RealT { 114 } * fm2 - RealT { 104 } * fm1 + RealT { 35 } * f0) * inv12,
				(RealT { 3 } * fm4 - RealT { 14 } * fm3 + RealT { 24 } * fm2 - RealT { 18 } * fm1 + RealT { 5 } * f0) * half,
				fm4 - RealT { 4 } * fm3 + RealT { 6 } * fm2 - RealT { 4 } * fm1 + f0);

			const RealT b1 = Weno9SmoothnessFromDerivs(
				(-fm3 + RealT { 6 } * fm2 - RealT { 18 } * fm1 + RealT { 10 } * f0 + RealT { 3 } * fp1) * inv12,
				(-fm3 + RealT { 4 } * fm2 + RealT { 6 } * fm1 - RealT { 20 } * f0 + RealT { 11 } * fp1) * inv12,
				(fm3 - RealT { 6 } * fm2 + RealT { 12 } * fm1 - RealT { 10 } * f0 + RealT { 3 } * fp1) * half,
				fm3 - RealT { 4 } * fm2 + RealT { 6 } * fm1 - RealT { 4 } * f0 + fp1);

			const RealT b2 = Weno9SmoothnessFromDerivs(
				(fm2 - RealT { 8 } * fm1 + RealT { 8 } * fp1 - fp2) * inv12,
				(-fm2 + RealT { 16 } * fm1 - RealT { 30 } * f0 + RealT { 16 } * fp1 - fp2) * inv12,
				(-fm2 + RealT { 2 } * fm1 - RealT { 2 } * fp1 + fp2) * half,
				fm2 - RealT { 4 } * fm1 + RealT { 6 } * f0 - RealT { 4 } * fp1 + fp2);

			const RealT b3 = Weno9SmoothnessFromDerivs(
				(-RealT { 3 } * fm1 - RealT { 10 } * f0 + RealT { 18 } * fp1 - RealT { 6 } * fp2 + fp3) * inv12,
				(RealT { 11 } * fm1 - RealT { 20 } * f0 + RealT { 6 } * fp1 + RealT { 4 } * fp2 - fp3) * inv12,
				(-RealT { 3 } * fm1 + RealT { 10 } * f0 - RealT { 12 } * fp1 + RealT { 6 } * fp2 - fp3) * half,
				fm1 - RealT { 4 } * f0 + RealT { 6 } * fp1 - RealT { 4 } * fp2 + fp3);

			const RealT b4 = Weno9SmoothnessFromDerivs(
				(-RealT { 25 } * f0 + RealT { 48 } * fp1 - RealT { 36 } * fp2 + RealT { 16 } * fp3 - RealT { 3 } * fp4) * inv12,
				(RealT { 35 } * f0 - RealT { 104 } * fp1 + RealT { 114 } * fp2 - RealT { 56 } * fp3 + RealT { 11 } * fp4) * inv12,
				(-RealT { 5 } * f0 + RealT { 18 } * fp1 - RealT { 24 } * fp2 + RealT { 14 } * fp3 - RealT { 3 } * fp4) * half,
				f0 - RealT { 4 } * fp1 + RealT { 6 } * fp2 - RealT { 4 } * fp3 + fp4);

			RealT a0 = RealT { 0 };
			RealT a1 = RealT { 0 };
			RealT a2 = RealT { 0 };
			RealT a3 = RealT { 0 };
			RealT a4 = RealT { 0 };
			if constexpr (WeightingT == WenoWeighting::JiangShu)
			{
				const RealT invB0 = RealT { 1 } / (eps + b0);
				const RealT invB1 = RealT { 1 } / (eps + b1);
				const RealT invB2 = RealT { 1 } / (eps + b2);
				const RealT invB3 = RealT { 1 } / (eps + b3);
				const RealT invB4 = RealT { 1 } / (eps + b4);
				a0 = d0 * invB0 * invB0;
				a1 = d1 * invB1 * invB1;
				a2 = d2 * invB2 * invB2;
				a3 = d3 * invB3 * invB3;
				a4 = d4 * invB4 * invB4;
			}
			else
			{
				const RealT tau9 = DeviceAbs(b0 - b4);
				const RealT r0 = tau9 / (eps + b0);
				const RealT r1 = tau9 / (eps + b1);
				const RealT r2 = tau9 / (eps + b2);
				const RealT r3 = tau9 / (eps + b3);
				const RealT r4 = tau9 / (eps + b4);
				a0 = d0 * (RealT { 1 } + r0 * r0);
				a1 = d1 * (RealT { 1 } + r1 * r1);
				a2 = d2 * (RealT { 1 } + r2 * r2);
				a3 = d3 * (RealT { 1 } + r3 * r3);
				a4 = d4 * (RealT { 1 } + r4 * r4);
			}
			return (a0 * q0 + a1 * q1 + a2 * q2 + a3 * q3 + a4 * q4) / (a0 + a1 + a2 + a3 + a4);
		}

		template<typename RealT, std::size_t OrderT, WenoWeighting WeightingT, AdvectionFluxType FluxTypeT>
		__device__ __forceinline__ RealT WenoStencil1D(const RealT* const __restrict__ line, const std::size_t i, const std::size_t n, const std::size_t stride,
													   const RealT h, const RealT vel, const BoundaryCondition<RealT> lowBc, const BoundaryCondition<RealT> highBc) noexcept
		{
			constexpr int r = static_cast<int>((OrderT + 1) / 2);
			constexpr int width = 2 * r + 1;
			const std::ptrdiff_t idx = static_cast<std::ptrdiff_t>(i);

			// Load local stencil u[idx - r .. idx + r] into registers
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

			// Reconstruct fHat_{i - 1/2} and fHat_{i + 1/2} (uLoc[r] corresponds to cell i)
			RealT fLeft = RealT { 0 };
			RealT fRight = RealT { 0 };
			if constexpr (OrderT == 3)
			{
				const RealT fPlusL = Weno3Reconstruct<RealT, WeightingT>(fp(0), fp(1), fp(2));
				const RealT fMinusL = Weno3Reconstruct<RealT, WeightingT>(fm(3), fm(2), fm(1));
				fLeft = fPlusL + fMinusL;

				const RealT fPlusR = Weno3Reconstruct<RealT, WeightingT>(fp(1), fp(2), fp(3));
				const RealT fMinusR = Weno3Reconstruct<RealT, WeightingT>(fm(4), fm(3), fm(2));
				fRight = fPlusR + fMinusR;
			}
			else if constexpr (OrderT == 5)
			{
				const RealT fPlusL = Weno5Reconstruct<RealT, WeightingT>(fp(0), fp(1), fp(2), fp(3), fp(4));
				const RealT fMinusL = Weno5Reconstruct<RealT, WeightingT>(fm(5), fm(4), fm(3), fm(2), fm(1));
				fLeft = fPlusL + fMinusL;

				const RealT fPlusR = Weno5Reconstruct<RealT, WeightingT>(fp(1), fp(2), fp(3), fp(4), fp(5));
				const RealT fMinusR = Weno5Reconstruct<RealT, WeightingT>(fm(6), fm(5), fm(4), fm(3), fm(2));
				fRight = fPlusR + fMinusR;
			}
			else
			{
				const RealT fPlusL = Weno9Reconstruct<RealT, WeightingT>(fp(0), fp(1), fp(2), fp(3), fp(4), fp(5), fp(6), fp(7), fp(8));
				const RealT fMinusL = Weno9Reconstruct<RealT, WeightingT>(fm(9), fm(8), fm(7), fm(6), fm(5), fm(4), fm(3), fm(2), fm(1));
				fLeft = fPlusL + fMinusL;

				const RealT fPlusR = Weno9Reconstruct<RealT, WeightingT>(fp(1), fp(2), fp(3), fp(4), fp(5), fp(6), fp(7), fp(8), fp(9));
				const RealT fMinusR = Weno9Reconstruct<RealT, WeightingT>(fm(10), fm(9), fm(8), fm(7), fm(6), fm(5), fm(4), fm(3), fm(2));
				fRight = fPlusR + fMinusR;
			}

			return -(fRight - fLeft) / h;
		}

		template<typename RealT, std::size_t OrderT, WenoWeighting WeightingT, AdvectionFluxType FluxTypeT, bool AccumulateT>
		__global__ void Weno1DKernel(RealT* const __restrict__ rhs, const RealT* const __restrict__ u, const std::size_t n, const RealT hx, const RealT vx,
									 const BoundaryCondition<RealT> lowX, const BoundaryCondition<RealT> highX)
		{
			const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
			if (i >= n)
				return;

			const RealT val = WenoStencil1D<RealT, OrderT, WeightingT, FluxTypeT>(u, i, n, 1, hx, vx, lowX, highX);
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
			const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
			const std::size_t j = static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
			if (i >= nx || j >= ny)
				return;

			const RealT dx = WenoStencil1D<RealT, OrderT, WeightingT, FluxTypeT>(u + j * ldU, i, nx, 1, hx, vx, lowX, highX);
			const RealT dy = WenoStencil1D<RealT, OrderT, WeightingT, FluxTypeT>(u + i, j, ny, ldU, hy, vy, lowY, highY);
			const RealT val = dx + dy;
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
			const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
			const std::size_t j = static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
			const std::size_t k = static_cast<std::size_t>(blockIdx.z) * blockDim.z + threadIdx.z;
			if (i >= nx || j >= ny || k >= nz)
				return;

			const RealT dx = WenoStencil1D<RealT, OrderT, WeightingT, FluxTypeT>(u + j * sColU + k * sSliceU, i, nx, 1, hx, vx, lowX, highX);
			const RealT dy = WenoStencil1D<RealT, OrderT, WeightingT, FluxTypeT>(u + i + k * sSliceU, j, ny, sColU, hy, vy, lowY, highY);
			const RealT dz = WenoStencil1D<RealT, OrderT, WeightingT, FluxTypeT>(u + i + j * sColU, k, nz, sSliceU, hz, vz, lowZ, highZ);
			const RealT val = dx + dy + dz;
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
		const std::size_t n = grid.Count(0);
		constexpr unsigned int block = 256;
		const unsigned int gridDim = static_cast<unsigned int>((n + block - 1) / block);
		Weno1DKernel<RealT, OrderT, WeightingT, FluxTypeT, AccumulateT><<<gridDim, block>>>(rhs, u, n, grid.Spacings(0).front(), velocity, bc.Low(0),
																							bc.High(0));
	}

	template<typename RealT, std::size_t OrderT, WenoWeighting WeightingT, AdvectionFluxType FluxTypeT, bool AccumulateT>
	void ApplyWeno2D(RealT* const __restrict rhs, const std::size_t ldRhs, const RealT* const __restrict u, const std::size_t ldU, const Grid2D<RealT>& grid,
					 const std::array<RealT, 2>& velocity, const BoundarySet2D<RealT>& bc) noexcept
	{
		static_assert(std::floating_point<RealT>);
		static_assert(OrderT == 3 || OrderT == 5 || OrderT == 9);
		const std::size_t nx = grid.Count(0);
		const std::size_t ny = grid.Count(1);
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
		const std::size_t nx = grid.Count(0);
		const std::size_t ny = grid.Count(1);
		const std::size_t nz = grid.Count(2);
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

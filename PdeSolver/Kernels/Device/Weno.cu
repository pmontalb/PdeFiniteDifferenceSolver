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
			return (x >= 0) ? x : -x;
		}

		template<typename RealT, WenoWeighting WeightingT>
		__device__ __forceinline__ RealT Weno3Reconstruct(const RealT fm1, const RealT f0, const RealT fp1) noexcept
		{
			constexpr auto eps = DefaultWenoEpsilon<RealT, WeightingT>();
			// Ideal linear weights that yield 3rd-order accuracy on smooth solutions.
			constexpr auto d0 = RealT { 1 } / RealT { 3 };
			constexpr auto d1 = RealT { 2 } / RealT { 3 };

			// Candidate 2-point reconstructions and their smoothness indicators.
			const auto q0 = -RealT { 0.5 } * fm1 + RealT { 1.5 } * f0;
			const auto q1 = RealT { 0.5 } * f0 + RealT { 0.5 } * fp1;
			const auto b0 = (f0 - fm1) * (f0 - fm1);
			const auto b1 = (fp1 - f0) * (fp1 - f0);

			// Compute unnormalized nonlinear weights favoring smoother sub-stencils.
			RealT a0 = 0;
			RealT a1 = 0;
			if constexpr (WeightingT == WenoWeighting::JiangShu)
			{
				const auto inv0 = 1 / (eps + b0);
				const auto inv1 = 1 / (eps + b1);
				a0 = d0 * inv0 * inv0;
				a1 = d1 * inv1 * inv1;
			}
			else
			{
				// Borges WENO-Z uses global smoothness tau3 = |b0 - b1| to preserve accuracy at extrema.
				const auto tau3 = DeviceAbs(b0 - b1);
				const auto r0 = tau3 / (eps + b0);
				const auto r1 = tau3 / (eps + b1);
				a0 = d0 * (1 + r0 * r0);
				a1 = d1 * (1 + r1 * r1);
			}
			// Normalized convex combination of the candidate reconstructions.
			return (a0 * q0 + a1 * q1) / (a0 + a1);
		}

		template<typename RealT, WenoWeighting WeightingT>
		__device__ __forceinline__ RealT Weno5Reconstruct(const RealT fm2, const RealT fm1, const RealT f0, const RealT fp1, const RealT fp2) noexcept
		{
			constexpr auto eps = DefaultWenoEpsilon<RealT, WeightingT>();
			constexpr auto c13_12 = RealT { 13 } / RealT { 12 };
			constexpr auto c1_4 = RealT { 0.25 };
			// Ideal linear weights that yield 5th-order accuracy on smooth solutions.
			constexpr auto d0 = RealT { 0.1 };
			constexpr auto d1 = RealT { 0.6 };
			constexpr auto d2 = RealT { 0.3 };

			// Candidate 3-point reconstructions at x_{i + 1/2}.
			const auto q0 = (2 * fm2 - 7 * fm1 + 11 * f0) / 6;
			const auto q1 = (-fm1 + 5 * f0 + 2 * fp1) / 6;
			const auto q2 = (2 * f0 + 5 * fp1 - fp2) / 6;

			// Jiang-Shu smoothness indicators combining 1st and 2nd divided differences.
			const auto t0a = fm2 - 2 * fm1 + f0;
			const auto t0b = fm2 - 4 * fm1 + 3 * f0;
			const auto b0 = c13_12 * t0a * t0a + c1_4 * t0b * t0b;

			const auto t1a = fm1 - 2 * f0 + fp1;
			const auto t1b = fm1 - fp1;
			const auto b1 = c13_12 * t1a * t1a + c1_4 * t1b * t1b;

			const auto t2a = f0 - 2 * fp1 + fp2;
			const auto t2b = 3 * f0 - 4 * fp1 + fp2;
			const auto b2 = c13_12 * t2a * t2a + c1_4 * t2b * t2b;

			// Compute unnormalized nonlinear weights favoring smoother sub-stencils.
			RealT a0 = 0;
			RealT a1 = 0;
			RealT a2 = 0;
			if constexpr (WeightingT == WenoWeighting::JiangShu)
			{
				const auto inv0 = 1 / (eps + b0);
				const auto inv1 = 1 / (eps + b1);
				const auto inv2 = 1 / (eps + b2);
				a0 = d0 * inv0 * inv0;
				a1 = d1 * inv1 * inv1;
				a2 = d2 * inv2 * inv2;
			}
			else
			{
				// Borges WENO-Z uses global smoothness tau5 = |b0 - b2| to preserve accuracy at extrema.
				const auto tau5 = DeviceAbs(b0 - b2);
				const auto r0 = tau5 / (eps + b0);
				const auto r1 = tau5 / (eps + b1);
				const auto r2 = tau5 / (eps + b2);
				a0 = d0 * (1 + r0 * r0);
				a1 = d1 * (1 + r1 * r1);
				a2 = d2 * (1 + r2 * r2);
			}
			// Normalized convex combination of the candidate reconstructions.
			return (a0 * q0 + a1 * q1 + a2 * q2) / (a0 + a1 + a2);
		}

		template<typename RealT>
		__device__ __forceinline__ RealT Weno9SmoothnessFromDerivs(const RealT c1, const RealT c2, const RealT c3, const RealT c4) noexcept
		{
			// Evaluate Balsara & Shu (2000) smoothness indicator from scaled 1st..4th derivatives c1..c4 (h^m f^(m) at xi = 0).
			constexpr auto w2 = RealT { 13 } / RealT { 12 };
			constexpr auto w3 = RealT { 1043 } / RealT { 960 };
			constexpr auto w4 = RealT { 87617 } / RealT { 80640 };
			constexpr auto w13 = RealT { 1 } / RealT { 12 };
			constexpr auto w24 = RealT { 7 } / RealT { 80 };
			return c1 * c1 + w2 * c2 * c2 + w3 * c3 * c3 + w4 * c4 * c4 + w13 * c1 * c3 + w24 * c2 * c4;
		}

		template<typename RealT, WenoWeighting WeightingT>
		__device__ __forceinline__ RealT Weno9Reconstruct(const RealT fm4, const RealT fm3, const RealT fm2, const RealT fm1, const RealT f0, const RealT fp1,
																const RealT fp2, const RealT fp3, const RealT fp4) noexcept
		{
			constexpr auto eps = DefaultWenoEpsilon<RealT, WeightingT>();
			constexpr auto inv60 = RealT { 1 } / RealT { 60 };
			constexpr auto inv12 = RealT { 1 } / RealT { 12 };
			constexpr auto half = RealT { 0.5 };

			// Ideal linear weights that yield 9th-order accuracy on smooth solutions.
			constexpr auto d0 = RealT { 1 } / RealT { 126 };
			constexpr auto d1 = RealT { 20 } / RealT { 126 };
			constexpr auto d2 = RealT { 60 } / RealT { 126 };
			constexpr auto d3 = RealT { 40 } / RealT { 126 };
			constexpr auto d4 = RealT { 5 } / RealT { 126 };

			const auto q0 = (12 * fm4 - 63 * fm3 + 137 * fm2 - 163 * fm1 + 137 * f0) * inv60;
			const auto q1 = (-3 * fm3 + 17 * fm2 - 43 * fm1 + 77 * f0 + 12 * fp1) * inv60;
			const auto q2 = (2 * fm2 - 13 * fm1 + 47 * f0 + 27 * fp1 - 3 * fp2) * inv60;
			const auto q3 = (-3 * fm1 + 27 * f0 + 47 * fp1 - 13 * fp2 + 2 * fp3) * inv60;
			const auto q4 = (12 * f0 + 77 * fp1 - 43 * fp2 + 17 * fp3 - 3 * fp4) * inv60;

			const auto b0 = Weno9SmoothnessFromDerivs(
				(3 * fm4 - 16 * fm3 + 36 * fm2 - 48 * fm1 + 25 * f0) * inv12,
				(11 * fm4 - 56 * fm3 + 114 * fm2 - 104 * fm1 + 35 * f0) * inv12,
				(3 * fm4 - 14 * fm3 + 24 * fm2 - 18 * fm1 + 5 * f0) * half,
				fm4 - 4 * fm3 + 6 * fm2 - 4 * fm1 + f0);

			const auto b1 = Weno9SmoothnessFromDerivs(
				(-fm3 + 6 * fm2 - 18 * fm1 + 10 * f0 + 3 * fp1) * inv12,
				(-fm3 + 4 * fm2 + 6 * fm1 - 20 * f0 + 11 * fp1) * inv12,
				(fm3 - 6 * fm2 + 12 * fm1 - 10 * f0 + 3 * fp1) * half,
				fm3 - 4 * fm2 + 6 * fm1 - 4 * f0 + fp1);

			const auto b2 = Weno9SmoothnessFromDerivs(
				(fm2 - 8 * fm1 + 8 * fp1 - fp2) * inv12,
				(-fm2 + 16 * fm1 - 30 * f0 + 16 * fp1 - fp2) * inv12,
				(-fm2 + 2 * fm1 - 2 * fp1 + fp2) * half,
				fm2 - 4 * fm1 + 6 * f0 - 4 * fp1 + fp2);

			const auto b3 = Weno9SmoothnessFromDerivs(
				(-3 * fm1 - 10 * f0 + 18 * fp1 - 6 * fp2 + fp3) * inv12,
				(11 * fm1 - 20 * f0 + 6 * fp1 + 4 * fp2 - fp3) * inv12,
				(-3 * fm1 + 10 * f0 - 12 * fp1 + 6 * fp2 - fp3) * half,
				fm1 - 4 * f0 + 6 * fp1 - 4 * fp2 + fp3);

			const auto b4 = Weno9SmoothnessFromDerivs(
				(-25 * f0 + 48 * fp1 - 36 * fp2 + 16 * fp3 - 3 * fp4) * inv12,
				(35 * f0 - 104 * fp1 + 114 * fp2 - 56 * fp3 + 11 * fp4) * inv12,
				(-5 * f0 + 18 * fp1 - 24 * fp2 + 14 * fp3 - 3 * fp4) * half,
				f0 - 4 * fp1 + 6 * fp2 - 4 * fp3 + fp4);

			// Compute unnormalized nonlinear weights favoring smoother sub-stencils.
			RealT a0 = 0;
			RealT a1 = 0;
			RealT a2 = 0;
			RealT a3 = 0;
			RealT a4 = 0;
			if constexpr (WeightingT == WenoWeighting::JiangShu)
			{
				const auto invB0 = 1 / (eps + b0);
				const auto invB1 = 1 / (eps + b1);
				const auto invB2 = 1 / (eps + b2);
				const auto invB3 = 1 / (eps + b3);
				const auto invB4 = 1 / (eps + b4);
				a0 = d0 * invB0 * invB0;
				a1 = d1 * invB1 * invB1;
				a2 = d2 * invB2 * invB2;
				a3 = d3 * invB3 * invB3;
				a4 = d4 * invB4 * invB4;
			}
			else
			{
				// WENO-Z uses global smoothness tau9 = |b0 - b4| to preserve accuracy at extrema.
				const auto tau9 = DeviceAbs(b0 - b4);
				const auto r0 = tau9 / (eps + b0);
				const auto r1 = tau9 / (eps + b1);
				const auto r2 = tau9 / (eps + b2);
				const auto r3 = tau9 / (eps + b3);
				const auto r4 = tau9 / (eps + b4);
				a0 = d0 * (1 + r0 * r0);
				a1 = d1 * (1 + r1 * r1);
				a2 = d2 * (1 + r2 * r2);
				a3 = d3 * (1 + r3 * r3);
				a4 = d4 * (1 + r4 * r4);
			}
			// Normalized convex combination of the candidate reconstructions.
			return (a0 * q0 + a1 * q1 + a2 * q2 + a3 * q3 + a4 * q4) / (a0 + a1 + a2 + a3 + a4);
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

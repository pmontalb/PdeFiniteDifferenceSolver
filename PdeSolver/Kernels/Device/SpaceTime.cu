#include "SpaceTime.h"
#include "Boundary.cuh"

#include <cuda_runtime.h>

namespace pde::device::kernel
{
	namespace
	{
		template<typename RealT, AdvectionFluxType FluxTypeT>
		__device__ __forceinline__ RealT EvalFluxDev(const RealT u, const RealT vel) noexcept
		{
			if constexpr (FluxTypeT == AdvectionFluxType::Linear)
				return vel * u;
			else
				return RealT { 0.5 } * vel * u * u;
		}

		template<typename RealT, AdvectionFluxType FluxTypeT>
		__global__ void StepLaxFriedrichs1DKernel(RealT* const __restrict__ uOut, const std::size_t strideOut,
												   const RealT* const __restrict__ uIn, const std::size_t strideIn,
												   const std::size_t n, const RealT hLow, const RealT hHigh,
												   const BoundaryCondition<RealT> lowBc, const BoundaryCondition<RealT> highBc,
												   const RealT velocity, const RealT dt)
		{
			const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
			if (i >= n)
				return;

			const RealT uM = ReadStencilLeft1D(uIn, i, 1, n, strideIn, hLow, lowBc);
			const RealT uP = ReadStencilRight1D(uIn, i, 1, n, strideIn, hHigh, highBc);
			const RealT fP = EvalFluxDev<RealT, FluxTypeT>(uP, velocity);
			const RealT fM = EvalFluxDev<RealT, FluxTypeT>(uM, velocity);
			const RealT lambda = dt / (RealT { 2 } * hLow);
			uOut[i * strideOut] = RealT { 0.5 } * (uP + uM) - lambda * (fP - fM);
		}

		template<typename RealT, AdvectionFluxType FluxTypeT>
		__global__ void HalfStepLaxWendroff1DKernel(const RealT* const __restrict__ uIn, const std::size_t strideIn,
													   RealT* const __restrict__ uHalf,
													   const std::size_t n, const RealT hLow, const RealT hHigh,
													   const BoundaryCondition<RealT> lowBc, const BoundaryCondition<RealT> highBc,
													   const RealT velocity, const RealT dt)
		{
			const std::size_t k = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
			if (k > n)
				return;

			const RealT uL = (k == 0) ? ReadStencilLeft1D(uIn, 0, 1, n, strideIn, hLow, lowBc) : uIn[(k - 1) * strideIn];
			const RealT uR = (k == n) ? ReadStencilRight1D(uIn, n - 1, 1, n, strideIn, hHigh, highBc) : uIn[k * strideIn];
			const RealT fL = EvalFluxDev<RealT, FluxTypeT>(uL, velocity);
			const RealT fR = EvalFluxDev<RealT, FluxTypeT>(uR, velocity);
			const RealT halfLambda = RealT { 0.5 } * dt / hLow;
			uHalf[k] = RealT { 0.5 } * (uL + uR) - halfLambda * (fR - fL);
		}

		template<typename RealT, AdvectionFluxType FluxTypeT>
		__global__ void FinalStepLaxWendroff1DKernel(RealT* const __restrict__ uOut, const std::size_t strideOut,
														const RealT* const __restrict__ uIn, const std::size_t strideIn,
														const RealT* const __restrict__ uHalf,
														const std::size_t n, const RealT h, const RealT velocity, const RealT dt)
		{
			const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
			if (i >= n)
				return;

			const RealT fL = EvalFluxDev<RealT, FluxTypeT>(uHalf[i], velocity);
			const RealT fR = EvalFluxDev<RealT, FluxTypeT>(uHalf[i + 1], velocity);
			const RealT lambda = dt / h;
			uOut[i * strideOut] = uIn[i * strideIn] - lambda * (fR - fL);
		}

		template<typename RealT, AdvectionFluxType FluxTypeT>
		__global__ void PredictorMacCormack1DKernel(const RealT* const __restrict__ uIn, const std::size_t strideIn,
													  RealT* const __restrict__ uPred,
													  const std::size_t n, const RealT hLow, const RealT hHigh,
													  const BoundaryCondition<RealT> lowBc, const BoundaryCondition<RealT> highBc,
													  const RealT velocity, const RealT dt)
		{
			const std::size_t k = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
			if (k > n)
				return;

			const RealT u0 = (k == 0) ? ReadStencilLeft1D(uIn, 0, 1, n, strideIn, hLow, lowBc) : uIn[(k - 1) * strideIn];
			const RealT u1 = (k == n) ? ReadStencilRight1D(uIn, n - 1, 1, n, strideIn, hHigh, highBc) : uIn[k * strideIn];
			const RealT f0 = EvalFluxDev<RealT, FluxTypeT>(u0, velocity);
			const RealT f1 = EvalFluxDev<RealT, FluxTypeT>(u1, velocity);
			uPred[k] = u0 - (dt / hLow) * (f1 - f0);
		}

		template<typename RealT, AdvectionFluxType FluxTypeT>
		__global__ void CorrectorMacCormack1DKernel(RealT* const __restrict__ uOut, const std::size_t strideOut,
													  const RealT* const __restrict__ uIn, const std::size_t strideIn,
													  const RealT* const __restrict__ uPred,
													  const std::size_t n, const RealT h, const RealT velocity, const RealT dt)
		{
			const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
			if (i >= n)
				return;

			const RealT fCurr = EvalFluxDev<RealT, FluxTypeT>(uPred[i + 1], velocity);
			const RealT fPrev = EvalFluxDev<RealT, FluxTypeT>(uPred[i], velocity);
			const RealT lambda = dt / h;
			uOut[i * strideOut] = RealT { 0.5 } * (uIn[i * strideIn] + uPred[i + 1] - lambda * (fCurr - fPrev));
		}
	}	 // namespace

	template<std::floating_point RealT, AdvectionFluxType FluxTypeT>
	void StepLaxFriedrichs1D(RealT* const __restrict uOut, const std::size_t strideOut,
							 const RealT* const __restrict uIn, const std::size_t strideIn,
							 const std::size_t n, const RealT hLow, const RealT hHigh,
							 const BoundaryCondition<RealT>& lowBc, const BoundaryCondition<RealT>& highBc,
							 const RealT velocity, const RealT dt) noexcept
	{
		constexpr unsigned int block = 256;
		const unsigned int grid = static_cast<unsigned int>((n + block - 1) / block);
		StepLaxFriedrichs1DKernel<RealT, FluxTypeT><<<grid, block>>>(uOut, strideOut, uIn, strideIn, n, hLow, hHigh, lowBc, highBc, velocity, dt);
	}

	template<std::floating_point RealT, AdvectionFluxType FluxTypeT>
	void StepLaxWendroff1D(RealT* const __restrict uOut, const std::size_t strideOut,
						   const RealT* const __restrict uIn, const std::size_t strideIn,
						   RealT* const __restrict uHalf,
						   const std::size_t n, const RealT hLow, const RealT hHigh,
						   const BoundaryCondition<RealT>& lowBc, const BoundaryCondition<RealT>& highBc,
						   const RealT velocity, const RealT dt) noexcept
	{
		constexpr unsigned int block = 256;
		const unsigned int gridHalf = static_cast<unsigned int>((n + 1 + block - 1) / block);
		HalfStepLaxWendroff1DKernel<RealT, FluxTypeT><<<gridHalf, block>>>(uIn, strideIn, uHalf, n, hLow, hHigh, lowBc, highBc, velocity, dt);
		const unsigned int grid = static_cast<unsigned int>((n + block - 1) / block);
		FinalStepLaxWendroff1DKernel<RealT, FluxTypeT><<<grid, block>>>(uOut, strideOut, uIn, strideIn, uHalf, n, hLow, velocity, dt);
	}

	template<std::floating_point RealT, AdvectionFluxType FluxTypeT>
	void StepMacCormack1D(RealT* const __restrict uOut, const std::size_t strideOut,
						  const RealT* const __restrict uIn, const std::size_t strideIn,
						  RealT* const __restrict uPred,
						  const std::size_t n, const RealT hLow, const RealT hHigh,
						  const BoundaryCondition<RealT>& lowBc, const BoundaryCondition<RealT>& highBc,
						  const RealT velocity, const RealT dt) noexcept
	{
		constexpr unsigned int block = 256;
		const unsigned int gridHalf = static_cast<unsigned int>((n + 1 + block - 1) / block);
		PredictorMacCormack1DKernel<RealT, FluxTypeT><<<gridHalf, block>>>(uIn, strideIn, uPred, n, hLow, hHigh, lowBc, highBc, velocity, dt);
		const unsigned int grid = static_cast<unsigned int>((n + block - 1) / block);
		CorrectorMacCormack1DKernel<RealT, FluxTypeT><<<grid, block>>>(uOut, strideOut, uIn, strideIn, uPred, n, hLow, velocity, dt);
	}

#define PDE_INST_ST(RealT, FluxT)                                                                                                             \
	template void StepLaxFriedrichs1D<RealT, FluxT>(RealT* const __restrict, const std::size_t, const RealT* const __restrict,                \
													const std::size_t, const std::size_t, const RealT, const RealT,                           \
													const BoundaryCondition<RealT>&, const BoundaryCondition<RealT>&,                         \
													const RealT, const RealT) noexcept;                                                       \
	template void StepLaxWendroff1D<RealT, FluxT>(RealT* const __restrict, const std::size_t, const RealT* const __restrict,                  \
												  const std::size_t, RealT* const __restrict, const std::size_t, const RealT,                 \
												  const RealT, const BoundaryCondition<RealT>&, const BoundaryCondition<RealT>&,              \
												  const RealT, const RealT) noexcept;                                                         \
	template void StepMacCormack1D<RealT, FluxT>(RealT* const __restrict, const std::size_t, const RealT* const __restrict,                   \
												 const std::size_t, RealT* const __restrict, const std::size_t, const RealT,                  \
												 const RealT, const BoundaryCondition<RealT>&, const BoundaryCondition<RealT>&,               \
												 const RealT, const RealT) noexcept

	PDE_INST_ST(float, AdvectionFluxType::Linear);
	PDE_INST_ST(float, AdvectionFluxType::Burgers);
	PDE_INST_ST(double, AdvectionFluxType::Linear);
	PDE_INST_ST(double, AdvectionFluxType::Burgers);

#undef PDE_INST_ST
}	 // namespace pde::device::kernel

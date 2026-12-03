#pragma once

#include "Boundary.h"
#include "PdeSolver/Core/Grid.h"
#include "PdeSolver/Problems/AdvectionPde.h"
#include "PdeSolver/Space/AdvectionSchemes.h"

#include <Utilities/Assert.h>

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>

namespace pde::host::kernel
{
	template<std::floating_point RealT, AdvectionFluxType FluxTypeT>
	[[nodiscard]] LA_ALWAYS_INLINE constexpr RealT EvalFlux(const RealT u, const RealT velocity) noexcept
	{
		if constexpr (FluxTypeT == AdvectionFluxType::Linear)
			return velocity * u;
		else
			return RealT { 0.5 } * velocity * u * u;
	}

	template<std::floating_point RealT, FluxLimiter LimiterT>
	[[nodiscard]] LA_ALWAYS_INLINE constexpr RealT EvalLimiter(const RealT r) noexcept
	{
		if (r <= RealT { 0 })
			return RealT { 0 };

		if constexpr (LimiterT == FluxLimiter::Minmod)
			return std::min(RealT { 1 }, r);
		else if constexpr (LimiterT == FluxLimiter::VanLeer)
			return (RealT { 2 } * r) / (RealT { 1 } + r);
		else if constexpr (LimiterT == FluxLimiter::Superbee)
			return std::max(std::min(RealT { 2 } * r, RealT { 1 }), std::min(r, RealT { 2 }));
		else
			return std::min({ RealT { 2 } * r, RealT { 0.5 } * (RealT { 1 } + r), RealT { 2 } });
	}

	// 1st-order upwind RHS: rhs = -df(u)/dx (supports non-uniform spacings). uPadded has 1 ghost cell per side.
	template<std::floating_point RealT, bool AccumulateT = false, AdvectionFluxType FluxTypeT = AdvectionFluxType::Linear>
	LA_ALWAYS_INLINE void AdvectionUpwind1_1D(RealT* const __restrict rhs, const std::size_t strideOut, const RealT* const __restrict uPadded,
											  const RealT* const __restrict spacings, const std::size_t n, const RealT velocity) noexcept
	{
		LA_ASSUME(rhs != nullptr && uPadded != nullptr && spacings != nullptr && n >= 2);
		const RealT* const __restrict u = uPadded + 1;

		if constexpr (FluxTypeT == AdvectionFluxType::Linear)
		{
			if (velocity >= 0)
			{
				for (std::size_t i = 0; i < n; ++i)
				{
					const RealT hMinus = (i == 0) ? spacings[0] : spacings[i - 1];
					const RealT val = -velocity * (u[i] - u[i - 1]) / hMinus;
					if constexpr (AccumulateT)
						rhs[i * strideOut] += val;
					else
						rhs[i * strideOut] = val;
				}
			}
			else
			{
				for (std::size_t i = 0; i < n; ++i)
				{
					const RealT hPlus = (i + 1 == n) ? spacings[n - 2] : spacings[i];
					const RealT val = -velocity * (u[i + 1] - u[i]) / hPlus;
					if constexpr (AccumulateT)
						rhs[i * strideOut] += val;
					else
						rhs[i * strideOut] = val;
				}
			}
		}
		else
		{
			for (std::size_t i = 0; i < n; ++i)
			{
				const RealT speed = velocity * u[i];
				RealT val = 0;
				if (speed >= 0)
				{
					const RealT hMinus = (i == 0) ? spacings[0] : spacings[i - 1];
					val = -(EvalFlux<RealT, FluxTypeT>(u[i], velocity) - EvalFlux<RealT, FluxTypeT>(u[i - 1], velocity)) / hMinus;
				}
				else
				{
					const RealT hPlus = (i + 1 == n) ? spacings[n - 2] : spacings[i];
					val = -(EvalFlux<RealT, FluxTypeT>(u[i + 1], velocity) - EvalFlux<RealT, FluxTypeT>(u[i], velocity)) / hPlus;
				}
				if constexpr (AccumulateT)
					rhs[i * strideOut] += val;
				else
					rhs[i * strideOut] = val;
			}
		}
	}

	// 2nd-order central RHS: rhs = -df(u)/dx (supports non-uniform spacings). uPadded has 1 ghost cell per side.
	template<std::floating_point RealT, bool AccumulateT = false, AdvectionFluxType FluxTypeT = AdvectionFluxType::Linear>
	LA_ALWAYS_INLINE void AdvectionCentral2_1D(RealT* const __restrict rhs, const std::size_t strideOut, const RealT* const __restrict uPadded,
											   const RealT* const __restrict spacings, const std::size_t n, const RealT velocity) noexcept
	{
		LA_ASSUME(rhs != nullptr && uPadded != nullptr && spacings != nullptr && n >= 2);
		const RealT* const __restrict u = uPadded + 1;

		for (std::size_t i = 0; i < n; ++i)
		{
			const RealT hMinus = (i == 0) ? spacings[0] : spacings[i - 1];
			const RealT hPlus = (i + 1 == n) ? spacings[n - 2] : spacings[i];
			const RealT fM = EvalFlux<RealT, FluxTypeT>(u[i - 1], velocity);
			const RealT f0 = EvalFlux<RealT, FluxTypeT>(u[i], velocity);
			const RealT fP = EvalFlux<RealT, FluxTypeT>(u[i + 1], velocity);
			const RealT dfDx = (hMinus / (hPlus * (hMinus + hPlus))) * (fP - f0) + (hPlus / (hMinus * (hMinus + hPlus))) * (f0 - fM);
			const RealT val = -dfDx;
			if constexpr (AccumulateT)
				rhs[i * strideOut] += val;
			else
				rhs[i * strideOut] = val;
		}
	}

	// 2nd-order MUSCL-TVD finite-volume RHS: rhs_i = -(F_{i+1/2} - F_{i-1/2}) / h with Rusanov/upwind numerical flux.
	// uPadded has 2 ghost cells per side (length n + 4).
	template<std::floating_point RealT, FluxLimiter LimiterT, AdvectionFluxType FluxTypeT = AdvectionFluxType::Linear, bool AccumulateT = false>
	LA_ALWAYS_INLINE void AdvectionMusclTvd1D(RealT* const __restrict rhs, const std::size_t strideOut, const RealT* const __restrict uPadded, const std::size_t n,
											  const RealT h, const RealT velocity) noexcept
	{
		LA_ASSUME(rhs != nullptr && uPadded != nullptr && n >= 2 && h > RealT { 0 });
		const RealT* const __restrict u = uPadded + 2;
		const RealT invH = RealT { 1 } / h;
		constexpr RealT eps = []() consteval -> RealT
		{
			if constexpr (std::is_same_v<RealT, float>)
				return 1e-12f;
			else
				return static_cast<RealT>(1e-30);
		}();

		const auto ifaceFlux = [&](const std::ptrdiff_t idx) LA_NOEXCEPT_ALWAYS_INLINE -> RealT
		{
			const RealT dm = u[idx] - u[idx - 1];
			const RealT d0 = u[idx + 1] - u[idx];
			const RealT dp = u[idx + 2] - u[idx + 1];

			const RealT rL = (std::abs(d0) > eps) ? (dm / d0) : RealT { 0 };
			const RealT rR = (std::abs(d0) > eps) ? (dp / d0) : RealT { 0 };

			const RealT uL = u[idx] + RealT { 0.5 } * EvalLimiter<RealT, LimiterT>(rL) * d0;
			const RealT uR = u[idx + 1] - RealT { 0.5 } * EvalLimiter<RealT, LimiterT>(rR) * d0;

			if constexpr (FluxTypeT == AdvectionFluxType::Linear)
				return (velocity >= RealT { 0 }) ? (velocity * uL) : (velocity * uR);
			else
			{
				const RealT alpha = std::abs(velocity) * std::max(std::abs(uL), std::abs(uR));
				const RealT fL = EvalFlux<RealT, FluxTypeT>(uL, velocity);
				const RealT fR = EvalFlux<RealT, FluxTypeT>(uR, velocity);
				return RealT { 0.5 } * (fL + fR - alpha * (uR - uL));
			}
		};

		RealT fLeft = ifaceFlux(-1);
		for (std::size_t i = 0; i < n; ++i)
		{
			const RealT fRight = ifaceFlux(static_cast<std::ptrdiff_t>(i));
			const RealT val = -(fRight - fLeft) * invH;
			if constexpr (AccumulateT)
				rhs[i * strideOut] += val;
			else
				rhs[i * strideOut] = val;
			fLeft = fRight;
		}
	}
}	 // namespace pde::host::kernel

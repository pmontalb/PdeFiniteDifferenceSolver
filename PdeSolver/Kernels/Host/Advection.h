#pragma once

#include "Boundary.h"
#include "PdeSolver/Core/Grid.h"
#include "PdeSolver/Core/Macros.h"
#include "PdeSolver/Problems/AdvectionPde.h"
#include "PdeSolver/Space/AdvectionSchemes.h"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>

namespace pde::host::kernel
{
	template<std::floating_point RealT, AdvectionFluxType FluxTypeT>
	[[nodiscard]] PDE_ALWAYS_INLINE constexpr RealT EvalFlux(const RealT u, const RealT velocity) noexcept
	{
		if constexpr (FluxTypeT == AdvectionFluxType::Linear)
			return velocity * u;
		else
			return RealT { 0.5 } * velocity * u * u;
	}

	template<std::floating_point RealT, FluxLimiter LimiterT>
	[[nodiscard]] PDE_ALWAYS_INLINE constexpr RealT EvalLimiter(const RealT slopeRatio) noexcept
	{
		if (slopeRatio <= 0)
			return 0;

		if constexpr (LimiterT == FluxLimiter::Minmod)
			return std::min(RealT { 1 }, slopeRatio);
		else if constexpr (LimiterT == FluxLimiter::VanLeer)
			return (2 * slopeRatio) / (1 + slopeRatio);
		else if constexpr (LimiterT == FluxLimiter::Superbee)
			return std::max(std::min(RealT { 2 } * slopeRatio, RealT { 1 }), std::min(slopeRatio, RealT { 2 }));
		else
			return std::min({ RealT { 2 } * slopeRatio, RealT { 0.5 } * (RealT { 1 } + slopeRatio), RealT { 2 } });
	}

	// 1st-order upwind RHS: rhs = -df(u)/dx (supports non-uniform spacings). uPadded has 1 ghost cell per side.
	template<std::floating_point RealT, bool AccumulateT = false, AdvectionFluxType FluxTypeT = AdvectionFluxType::Linear>
	PDE_ALWAYS_INLINE void AdvectionUpwind1_1D(RealT* const __restrict rhs, const std::size_t strideOut, const RealT* const __restrict uPadded,
											  const RealT* const __restrict spacings, const std::size_t n, const RealT velocity) noexcept
	{
		PDE_ASSUME(rhs != nullptr && uPadded != nullptr && spacings != nullptr && n >= 2);

		if constexpr (FluxTypeT == AdvectionFluxType::Linear)
		{
			if (velocity >= 0)
			{
				for (std::size_t i = 0; i < n; ++i)
				{
					const auto hMinus = (i == 0) ? spacings[0] : spacings[i - 1];
					const auto val = -velocity * (uPadded[i + 1] - uPadded[i]) / hMinus;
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
					const auto hPlus = (i + 1 == n) ? spacings[n - 2] : spacings[i];
					const auto val = -velocity * (uPadded[i + 2] - uPadded[i + 1]) / hPlus;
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
				const auto speed = velocity * uPadded[i + 1];
				RealT val = 0;
				if (speed >= 0)
				{
					const auto hMinus = (i == 0) ? spacings[0] : spacings[i - 1];
					val = -(EvalFlux<RealT, FluxTypeT>(uPadded[i + 1], velocity) - EvalFlux<RealT, FluxTypeT>(uPadded[i], velocity)) / hMinus;
				}
				else
				{
					const auto hPlus = (i + 1 == n) ? spacings[n - 2] : spacings[i];
					val = -(EvalFlux<RealT, FluxTypeT>(uPadded[i + 2], velocity) - EvalFlux<RealT, FluxTypeT>(uPadded[i + 1], velocity)) / hPlus;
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
	PDE_ALWAYS_INLINE void AdvectionCentral2_1D(RealT* const __restrict rhs, const std::size_t strideOut, const RealT* const __restrict uPadded,
											   const RealT* const __restrict spacings, const std::size_t n, const RealT velocity) noexcept
	{
		PDE_ASSUME(rhs != nullptr && uPadded != nullptr && spacings != nullptr && n >= 2);

		for (std::size_t i = 0; i < n; ++i)
		{
			const auto hPlus = (i + 1 == n) ? spacings[n - 2] : spacings[i];
			const auto hMinus = (i == 0) ? spacings[0] : spacings[i - 1];

			const auto fluxMinus = EvalFlux<RealT, FluxTypeT>(uPadded[i], velocity);
			const auto fluxCenter = EvalFlux<RealT, FluxTypeT>(uPadded[i + 1], velocity);
			const auto fluxPlus = EvalFlux<RealT, FluxTypeT>(uPadded[i + 2], velocity);

			const auto oneOverHleft = (hMinus / (hPlus * (hMinus + hPlus)));
			const auto halfFluxDerLeft = (fluxPlus - fluxCenter) * oneOverHleft;

			const auto oneOverHright = (hPlus / (hMinus * (hMinus + hPlus)));
			const auto halfFluxDerRight = (fluxCenter - fluxMinus) * oneOverHright;
			const auto fluxDerivative = halfFluxDerLeft + halfFluxDerRight;

			const auto rhsValue = -fluxDerivative;
			if constexpr (AccumulateT)
				rhs[i * strideOut] += rhsValue;
			else
				rhs[i * strideOut] = rhsValue;
		}
	}

	// 2nd-order MUSCL-TVD finite-volume RHS: rhs_i = -(F_{i+1/2} - F_{i-1/2}) / h with Rusanov/upwind numerical flux.
	// uPadded has 2 ghost cells per side (length n + 4).
	template<std::floating_point RealT, FluxLimiter LimiterT, AdvectionFluxType FluxTypeT = AdvectionFluxType::Linear, bool AccumulateT = false>
	PDE_ALWAYS_INLINE void AdvectionMusclTvd1D(RealT* const __restrict rhs, const std::size_t strideOut, const RealT* const __restrict uPadded, const std::size_t n,
											  const RealT h, const RealT velocity) noexcept
	{
		PDE_ASSUME(rhs != nullptr && uPadded != nullptr && n >= 2 && h > 0);
		const auto invSpacing = 1 / h;
		constexpr auto epsilon = []() consteval -> RealT
		{
			if constexpr (std::is_same_v<RealT, float>)
				return 1e-12f;
			else
				return static_cast<RealT>(1e-30);
		}();

		// Numerical flux at cell interface iface (0..n) between uPadded[iface + 1] and uPadded[iface + 2].
		const auto interfaceFlux = [&](const std::size_t iface) PDE_NOEXCEPT_ALWAYS_INLINE -> RealT
		{
			const auto duMinus = uPadded[iface + 1] - uPadded[iface];
			const auto du0 = uPadded[iface + 2] - uPadded[iface + 1];
			const auto duPlus = uPadded[iface + 3] - uPadded[iface + 2];

			const auto leftSlopeRatio = std::abs(du0) > epsilon ? duMinus / du0 : 0;
			const auto rightSlopeRatio = std::abs(du0) > epsilon ? duPlus / du0 : 0;

			// Slope-limited MUSCL-TVD (Monotonic Upstream-centered Scheme for Conservation Laws, Total Variation Diminishing) interface states.
			// evaluate u_{iface + 1/2}
			const auto uLeft = uPadded[iface + 1] + RealT { 0.5 } * EvalLimiter<RealT, LimiterT>(leftSlopeRatio) * du0;
			// evaluate u_{iface + 1 + 1/2}
			const auto uRight = uPadded[iface + 2] - RealT { 0.5 } * EvalLimiter<RealT, LimiterT>(rightSlopeRatio) * du0;

			if constexpr (FluxTypeT == AdvectionFluxType::Linear)
			{
				const auto uVal = velocity >= 0 ? uLeft : uRight;
				return velocity * uVal;
			}
			else
			{
				const auto maxWaveSpeed = std::abs(velocity) * std::max(std::abs(uLeft), std::abs(uRight));
				const auto fluxLeft = EvalFlux<RealT, FluxTypeT>(uLeft, velocity);
				const auto fluxRight = EvalFlux<RealT, FluxTypeT>(uRight, velocity);
				return RealT { 0.5 } * (fluxLeft + fluxRight - maxWaveSpeed * (uRight - uLeft));
			}
		};

		auto fluxLeft = interfaceFlux(0);
		for (std::size_t i = 0; i < n; ++i)
		{
			const auto fluxRight = interfaceFlux(i + 1);
			const auto rhsValue = -(fluxRight - fluxLeft) * invSpacing;
			if constexpr (AccumulateT)
				rhs[i * strideOut] += rhsValue;
			else
				rhs[i * strideOut] = rhsValue;
			fluxLeft = fluxRight;
		}
	}
}	 // namespace pde::host::kernel

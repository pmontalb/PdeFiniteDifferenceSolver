#pragma once

#include "Advection.h"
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
	// ------------------------------------------------------------------------
	// ENO2 (r = 2, 2nd order) interface reconstruction via Newton divided differences
	// ------------------------------------------------------------------------
	template<std::floating_point RealT>
	[[nodiscard]] LA_ALWAYS_INLINE constexpr RealT Eno2Reconstruct(const RealT fm1, const RealT f0, const RealT fp1) noexcept
	{
		if (std::abs(f0 - fm1) <= std::abs(fp1 - f0))
			return -RealT { 0.5 } * fm1 + RealT { 1.5 } * f0;
		return RealT { 0.5 } * (f0 + fp1);
	}

	// ------------------------------------------------------------------------
	// ENO3 (r = 3, 3rd order) interface reconstruction via Newton divided differences
	// ------------------------------------------------------------------------
	template<std::floating_point RealT>
	[[nodiscard]] LA_ALWAYS_INLINE constexpr RealT Eno3Reconstruct(const RealT fm2, const RealT fm1, const RealT f0, const RealT fp1, const RealT fp2) noexcept
	{
		constexpr RealT inv6 = RealT { 1 } / RealT { 6 };
		const RealT d1m1 = f0 - fm1;
		const RealT d10 = fp1 - f0;
		const RealT d2m1 = d10 - d1m1;

		if (std::abs(d1m1) <= std::abs(d10))
		{
			const RealT d2m2 = d1m1 - (fm1 - fm2);
			if (std::abs(d2m2) <= std::abs(d2m1))
				return (RealT { 2 } * fm2 - RealT { 7 } * fm1 + RealT { 11 } * f0) * inv6;
			return (-fm1 + RealT { 5 } * f0 + RealT { 2 } * fp1) * inv6;
		}

		const RealT d20 = (fp2 - fp1) - d10;
		if (std::abs(d2m1) <= std::abs(d20))
			return (-fm1 + RealT { 5 } * f0 + RealT { 2 } * fp1) * inv6;
		return (RealT { 2 } * f0 + RealT { 5 } * fp1 - fp2) * inv6;
	}

	// ------------------------------------------------------------------------
	// ENO5 (r = 5, 5th order) interface reconstruction via Newton divided differences
	// ------------------------------------------------------------------------
	template<std::floating_point RealT>
	[[nodiscard]] LA_ALWAYS_INLINE constexpr RealT Eno5Reconstruct(const RealT fm4, const RealT fm3, const RealT fm2, const RealT fm1, const RealT f0, const RealT fp1,
																	const RealT fp2, const RealT fp3, const RealT fp4) noexcept
	{
		constexpr RealT inv60 = RealT { 1 } / RealT { 60 };
		RealT dd[9] { fm4, fm3, fm2, fm1, f0, fp1, fp2, fp3, fp4 };
		std::size_t left = 4;

		for (std::size_t level = 1; level < 5; ++level)
		{
			for (std::size_t j = 0; j < 9 - level; ++j)
				dd[j] = dd[j + 1] - dd[j];
			if (std::abs(dd[left - 1]) <= std::abs(dd[left]))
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

	// Unified 1D ENO2 / ENO3 / ENO5 conservative flux derivative RHS: rhs_i = -(f_{i+1/2} - f_{i-1/2}) / h.
	// Uses Lax-Friedrichs flux splitting for Burgers and exact upwind flux for Linear advection.
	// uPadded has ghost = OrderT cells per side (2 for ENO2, 3 for ENO3, 5 for ENO5).
	template<std::floating_point RealT, std::size_t OrderT, AdvectionFluxType FluxTypeT = AdvectionFluxType::Linear, bool AccumulateT = false>
		requires (OrderT == 2 || OrderT == 3 || OrderT == 5)
	inline void EnoFluxDerivative1D(RealT* const __restrict rhs, const std::size_t strideOut, const RealT* const __restrict uPadded, const std::size_t n, const RealT h,
									const RealT velocity) noexcept
	{
		LA_ASSUME(rhs != nullptr && uPadded != nullptr && n >= 2 && h > RealT { 0 });
		constexpr std::size_t ghost = OrderT;
		const RealT* const __restrict u = uPadded + ghost;
		const RealT invH = RealT { 1 } / h;

		RealT alpha = std::abs(velocity);
		if constexpr (FluxTypeT == AdvectionFluxType::Burgers)
		{
			RealT maxAbsU = RealT { 0 };
			for (std::size_t i = 0; i < n + 2 * ghost; ++i)
				maxAbsU = std::max(maxAbsU, std::abs(uPadded[i]));
			alpha = static_cast<RealT>(1.1) * std::abs(velocity) * maxAbsU;
		}

		const auto fPlus = [&](const std::ptrdiff_t idx) LA_NOEXCEPT_ALWAYS_INLINE -> RealT
		{
			const RealT ui = u[idx];
			if constexpr (FluxTypeT == AdvectionFluxType::Linear)
				return velocity * ui;
			else
				return RealT { 0.5 } * (EvalFlux<RealT, FluxTypeT>(ui, velocity) + alpha * ui);
		};

		const auto fMinus = [&](const std::ptrdiff_t idx) LA_NOEXCEPT_ALWAYS_INLINE -> RealT
		{
			const RealT ui = u[idx];
			if constexpr (FluxTypeT == AdvectionFluxType::Linear)
				return velocity * ui;
			else
				return RealT { 0.5 } * (EvalFlux<RealT, FluxTypeT>(ui, velocity) - alpha * ui);
		};

		const auto reconstructPlus = [&](const std::ptrdiff_t i) LA_NOEXCEPT_ALWAYS_INLINE -> RealT
		{
			if constexpr (OrderT == 2)
				return Eno2Reconstruct<RealT>(fPlus(i - 1), fPlus(i), fPlus(i + 1));
			else if constexpr (OrderT == 3)
				return Eno3Reconstruct<RealT>(fPlus(i - 2), fPlus(i - 1), fPlus(i), fPlus(i + 1), fPlus(i + 2));
			else
				return Eno5Reconstruct<RealT>(fPlus(i - 4), fPlus(i - 3), fPlus(i - 2), fPlus(i - 1), fPlus(i), fPlus(i + 1), fPlus(i + 2), fPlus(i + 3),
											  fPlus(i + 4));
		};

		const auto reconstructMinus = [&](const std::ptrdiff_t i) LA_NOEXCEPT_ALWAYS_INLINE -> RealT
		{
			if constexpr (OrderT == 2)
				return Eno2Reconstruct<RealT>(fMinus(i + 2), fMinus(i + 1), fMinus(i));
			else if constexpr (OrderT == 3)
				return Eno3Reconstruct<RealT>(fMinus(i + 3), fMinus(i + 2), fMinus(i + 1), fMinus(i), fMinus(i - 1));
			else
				return Eno5Reconstruct<RealT>(fMinus(i + 5), fMinus(i + 4), fMinus(i + 3), fMinus(i + 2), fMinus(i + 1), fMinus(i), fMinus(i - 1), fMinus(i - 2),
											  fMinus(i - 3));
		};

		const auto ifaceFlux = [&](const std::ptrdiff_t i) LA_NOEXCEPT_ALWAYS_INLINE -> RealT
		{
			if constexpr (FluxTypeT == AdvectionFluxType::Linear)
				return (velocity >= RealT { 0 }) ? reconstructPlus(i) : reconstructMinus(i);
			else
				return reconstructPlus(i) + reconstructMinus(i);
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

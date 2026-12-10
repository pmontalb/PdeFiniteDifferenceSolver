#pragma once

#include "Advection.h"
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
	// ------------------------------------------------------------------------
	// ENO2 (r = 2, 2nd order) interface reconstruction via Newton divided differences
	// ------------------------------------------------------------------------
	template<std::floating_point RealT>
	[[nodiscard]] PDE_ALWAYS_INLINE constexpr RealT Eno2Reconstruct(const RealT fm1, const RealT f0, const RealT fp1) noexcept
	{
		// Pick the 2-point stencil with the smaller 1st divided difference around f0.
		if (std::abs(f0 - fm1) <= std::abs(fp1 - f0))
			return RealT { 1.5 } * f0 - RealT { 0.5 } * fm1;
		return RealT { 0.5 } * (f0 + fp1);
	}

	// ------------------------------------------------------------------------
	// ENO3 (r = 3, 3rd order) interface reconstruction via Newton divided differences
	// ------------------------------------------------------------------------
	template<std::floating_point RealT>
	[[nodiscard]] PDE_ALWAYS_INLINE constexpr RealT Eno3Reconstruct(const RealT fm2, const RealT fm1, const RealT f0, const RealT fp1, const RealT fp2) noexcept
	{
		constexpr auto inv6 = RealT { 1.0 / 6.0 };

		// 1st-order differences around f0
		const auto d1m1 = f0 - fm1;
		const auto d10 = fp1 - f0;

		// central 2nd order difference
		const auto d2m1 = d10 - d1m1;

		// Extend the stencil left or right at each level by picking the smaller divided difference.
		if (std::abs(d1m1) <= std::abs(d10))
		{
			const auto d2m2 = d1m1 - (fm1 - fm2);
			if (std::abs(d2m2) <= std::abs(d2m1))
				return (2 * fm2 - 7 * fm1 + 11 * f0) * inv6;
			return (-fm1 + 5 * f0 + 2 * fp1) * inv6;
		}

		const auto d20 = (fp2 - fp1) - d10;
		if (std::abs(d2m1) <= std::abs(d20))
			return (-fm1 + 5 * f0 + 2 * fp1) * inv6;
		return (2 * f0 + 5 * fp1 - fp2) * inv6;
	}

	// ------------------------------------------------------------------------
	// ENO5 (r = 5, 5th order) interface reconstruction via Newton divided differences
	// ------------------------------------------------------------------------
	template<std::floating_point RealT>
	[[nodiscard]] PDE_ALWAYS_INLINE constexpr RealT Eno5Reconstruct(const RealT fm4, const RealT fm3, const RealT fm2, const RealT fm1, const RealT f0, const RealT fp1,
																	const RealT fp2, const RealT fp3, const RealT fp4) noexcept
	{
		constexpr auto inv60 = RealT { 1.0  / 60.0 };

		// array of divided differences
		std::array dd { fm4, fm3, fm2, fm1, f0, fp1, fp2, fp3, fp4 };

		// Start with the 1-point stencil at f0 (index 4) and greedily grow to 5 points.
		std::size_t left = 4;
		for (std::size_t level = 1; level < 5; ++level)
		{
			// Compute next-level Newton divided differences (constant 1/(k! h^k) factor omitted).
			for (std::size_t j = 0; j < 9 - level; ++j)
				dd[j] = dd[j + 1] - dd[j];

			// Shift the stencil left if extending left has a smaller jump than extending right.
			if (std::abs(dd[left - 1]) <= std::abs(dd[left]))
				--left;
		}

		// Evaluate the 5th-order interface polynomial on the selected 5-point sub-stencil.
		switch (left)
		{
			case 0: return (12 * fm4 - 63 * fm3 + 137 * fm2 - 163 * fm1 + 137 * f0) * inv60;
			case 1: return (-3 * fm3 + 17 * fm2 - 43 * fm1 + 77 * f0 + 12 * fp1) * inv60;
			case 2: return (2 * fm2 - 13 * fm1 + 47 * f0 + 27 * fp1 - 3 * fp2) * inv60;
			case 3: return (-3 * fm1 + 27 * f0 + 47 * fp1 - 13 * fp2 + 2 * fp3) * inv60;
			default: return (12 * f0 + 77 * fp1 - 43 * fp2 + 17 * fp3 - 3 * fp4) * inv60;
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
		PDE_ASSUME(rhs != nullptr && uPadded != nullptr && n >= 2 && h > 0);
		constexpr auto ghost = OrderT;
		constexpr auto totalGhost = 2 * ghost;

		const auto invH = 1 / h;

		const auto alpha = [&]
		{
			auto absV = std::abs(velocity);
			if constexpr (FluxTypeT == AdvectionFluxType::Burgers)
			{
				RealT maxAbsU = 0;
				for (std::size_t i = 0; i < n + totalGhost; ++i)
					maxAbsU = std::max(maxAbsU, std::abs(uPadded[i]));
				return static_cast<RealT>(1.1) * absV * maxAbsU;
			}
			else
				return absV;
		}();

		const auto fPlus = [&](const std::size_t idx) PDE_NOEXCEPT_ALWAYS_INLINE -> RealT
		{
			const auto ui = uPadded[idx];
			if constexpr (FluxTypeT == AdvectionFluxType::Linear)
				return velocity * ui;
			else
				return RealT { 0.5 } * (EvalFlux<RealT, FluxTypeT>(ui, velocity) + alpha * ui);
		};

		const auto fMinus = [&](const std::size_t idx) PDE_NOEXCEPT_ALWAYS_INLINE -> RealT
		{
			const auto ui = uPadded[idx];
			if constexpr (FluxTypeT == AdvectionFluxType::Linear)
				return velocity * ui;
			else
				return RealT { 0.5 } * (EvalFlux<RealT, FluxTypeT>(ui, velocity) - alpha * ui);
		};

		// Reconstruct positive (left-biased) and negative (mirrored right-biased) interface fluxes at interface iface (0..n).
		const auto reconstructPlus = [&](const std::size_t iface) PDE_NOEXCEPT_ALWAYS_INLINE -> RealT
		{
			const auto center = iface + ghost - 1;
			if constexpr (OrderT == 2)
				return Eno2Reconstruct<RealT>(fPlus(center - 1), fPlus(center), fPlus(center + 1));
			else if constexpr (OrderT == 3)
				return Eno3Reconstruct<RealT>(fPlus(center - 2), fPlus(center - 1), fPlus(center), fPlus(center + 1), fPlus(center + 2));
			else
				return Eno5Reconstruct<RealT>(fPlus(center - 4), fPlus(center - 3), fPlus(center - 2), fPlus(center - 1), fPlus(center), fPlus(center + 1), fPlus(center + 2),
											  fPlus(center + 3), fPlus(center + 4));
		};

		const auto reconstructMinus = [&](const std::size_t iface) PDE_NOEXCEPT_ALWAYS_INLINE -> RealT
		{
			const auto center = iface + ghost - 1;
			if constexpr (OrderT == 2)
				return Eno2Reconstruct<RealT>(fMinus(center + 2), fMinus(center + 1), fMinus(center));
			else if constexpr (OrderT == 3)
				return Eno3Reconstruct<RealT>(fMinus(center + 3), fMinus(center + 2), fMinus(center + 1), fMinus(center), fMinus(center - 1));
			else
				return Eno5Reconstruct<RealT>(fMinus(center + 5), fMinus(center + 4), fMinus(center + 3), fMinus(center + 2), fMinus(center + 1), fMinus(center), fMinus(center - 1),
											  fMinus(center - 2), fMinus(center - 3));
		};

		// Numerical flux at the cell interface iface (0..n) between uPadded[iface + ghost - 1] and uPadded[iface + ghost].
		const auto interfaceFlux = [&](const std::size_t iface) PDE_NOEXCEPT_ALWAYS_INLINE -> RealT
		{
			if constexpr (FluxTypeT == AdvectionFluxType::Linear)
				return (velocity >= 0) ? reconstructPlus(iface) : reconstructMinus(iface);
			else
				return reconstructPlus(iface) + reconstructMinus(iface);
		};

		RealT fLeft = interfaceFlux(0);
		for (std::size_t i = 0; i < n; ++i)
		{
			const auto fRight = interfaceFlux(i + 1);
			const auto val = -(fRight - fLeft) * invH;
			if constexpr (AccumulateT)
				rhs[i * strideOut] += val;
			else
				rhs[i * strideOut] = val;
			fLeft = fRight;
		}
	}
}	 // namespace pde::host::kernel

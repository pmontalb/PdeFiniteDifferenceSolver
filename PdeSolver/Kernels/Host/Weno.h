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
#include <vector>

namespace pde::host::kernel
{
	// ------------------------------------------------------------------------
	// WENO3 (r = 2, 3rd order) interface reconstruction: Jiang-Shu & Borges-Z
	// ------------------------------------------------------------------------
	template<std::floating_point RealT, WenoWeighting WeightingT>
	[[nodiscard]] LA_ALWAYS_INLINE constexpr RealT Weno3Reconstruct(const RealT fm1, const RealT f0, const RealT fp1) noexcept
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
			const RealT tau3 = std::abs(b0 - b1);
			const RealT r0 = tau3 / (eps + b0);
			const RealT r1 = tau3 / (eps + b1);
			a0 = d0 * (RealT { 1 } + r0 * r0);
			a1 = d1 * (RealT { 1 } + r1 * r1);
		}

		return (a0 * q0 + a1 * q1) / (a0 + a1);
	}

	// ------------------------------------------------------------------------
	// WENO5 (r = 3, 5th order) interface reconstruction: Jiang-Shu & Borges-Z
	// ------------------------------------------------------------------------
	template<std::floating_point RealT, WenoWeighting WeightingT>
	[[nodiscard]] LA_ALWAYS_INLINE constexpr RealT Weno5Reconstruct(const RealT fm2, const RealT fm1, const RealT f0, const RealT fp1, const RealT fp2) noexcept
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
			const RealT tau5 = std::abs(b0 - b2);
			const RealT r0 = tau5 / (eps + b0);
			const RealT r1 = tau5 / (eps + b1);
			const RealT r2 = tau5 / (eps + b2);
			a0 = d0 * (RealT { 1 } + r0 * r0);
			a1 = d1 * (RealT { 1 } + r1 * r1);
			a2 = d2 * (RealT { 1 } + r2 * r2);
		}

		return (a0 * q0 + a1 * q1 + a2 * q2) / (a0 + a1 + a2);
	}

	// ------------------------------------------------------------------------
	// WENO9 (r = 5, 9th order, Balsara & Shu 2000): Jiang-Shu & Z weighting
	// ------------------------------------------------------------------------
	template<std::floating_point RealT>
	[[nodiscard]] LA_ALWAYS_INLINE constexpr RealT Weno9SmoothnessFromDerivs(const RealT c1, const RealT c2, const RealT c3, const RealT c4) noexcept
	{
		constexpr RealT w2 = RealT { 13 } / RealT { 12 };
		constexpr RealT w3 = RealT { 1043 } / RealT { 960 };
		constexpr RealT w4 = RealT { 87617 } / RealT { 80640 };
		constexpr RealT w13 = RealT { 1 } / RealT { 12 };
		constexpr RealT w24 = RealT { 7 } / RealT { 80 };
		return c1 * c1 + w2 * c2 * c2 + w3 * c3 * c3 + w4 * c4 * c4 + w13 * c1 * c3 + w24 * c2 * c4;
	}

	template<std::floating_point RealT, WenoWeighting WeightingT>
	[[nodiscard]] LA_ALWAYS_INLINE constexpr RealT Weno9Reconstruct(const RealT fm4, const RealT fm3, const RealT fm2, const RealT fm1, const RealT f0, const RealT fp1,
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

		// 5 candidate 5-point reconstructions at i + 1/2
		const RealT q0 = (RealT { 12 } * fm4 - RealT { 63 } * fm3 + RealT { 137 } * fm2 - RealT { 163 } * fm1 + RealT { 137 } * f0) * inv60;
		const RealT q1 = (-RealT { 3 } * fm3 + RealT { 17 } * fm2 - RealT { 43 } * fm1 + RealT { 77 } * f0 + RealT { 12 } * fp1) * inv60;
		const RealT q2 = (RealT { 2 } * fm2 - RealT { 13 } * fm1 + RealT { 47 } * f0 + RealT { 27 } * fp1 - RealT { 3 } * fp2) * inv60;
		const RealT q3 = (-RealT { 3 } * fm1 + RealT { 27 } * f0 + RealT { 47 } * fp1 - RealT { 13 } * fp2 + RealT { 2 } * fp3) * inv60;
		const RealT q4 = (RealT { 12 } * f0 + RealT { 77 } * fp1 - RealT { 43 } * fp2 + RealT { 17 } * fp3 - RealT { 3 } * fp4) * inv60;

		// Exact 1st..4th derivatives at xi = 0 for each 5-point substencil (Balsara & Shu 2000)
		// Stencil 0: {fm4, fm3, fm2, fm1, f0}
		const RealT b0 = Weno9SmoothnessFromDerivs(
			(RealT { 3 } * fm4 - RealT { 16 } * fm3 + RealT { 36 } * fm2 - RealT { 48 } * fm1 + RealT { 25 } * f0) * inv12,
			(RealT { 11 } * fm4 - RealT { 56 } * fm3 + RealT { 114 } * fm2 - RealT { 104 } * fm1 + RealT { 35 } * f0) * inv12,
			(RealT { 3 } * fm4 - RealT { 14 } * fm3 + RealT { 24 } * fm2 - RealT { 18 } * fm1 + RealT { 5 } * f0) * half,
			fm4 - RealT { 4 } * fm3 + RealT { 6 } * fm2 - RealT { 4 } * fm1 + f0);

		// Stencil 1: {fm3, fm2, fm1, f0, fp1}
		const RealT b1 = Weno9SmoothnessFromDerivs(
			(-fm3 + RealT { 6 } * fm2 - RealT { 18 } * fm1 + RealT { 10 } * f0 + RealT { 3 } * fp1) * inv12,
			(-fm3 + RealT { 4 } * fm2 + RealT { 6 } * fm1 - RealT { 20 } * f0 + RealT { 11 } * fp1) * inv12,
			(fm3 - RealT { 6 } * fm2 + RealT { 12 } * fm1 - RealT { 10 } * f0 + RealT { 3 } * fp1) * half,
			fm3 - RealT { 4 } * fm2 + RealT { 6 } * fm1 - RealT { 4 } * f0 + fp1);

		// Stencil 2: {fm2, fm1, f0, fp1, fp2}
		const RealT b2 = Weno9SmoothnessFromDerivs(
			(fm2 - RealT { 8 } * fm1 + RealT { 8 } * fp1 - fp2) * inv12,
			(-fm2 + RealT { 16 } * fm1 - RealT { 30 } * f0 + RealT { 16 } * fp1 - fp2) * inv12,
			(-fm2 + RealT { 2 } * fm1 - RealT { 2 } * fp1 + fp2) * half,
			fm2 - RealT { 4 } * fm1 + RealT { 6 } * f0 - RealT { 4 } * fp1 + fp2);

		// Stencil 3: {fm1, f0, fp1, fp2, fp3}
		const RealT b3 = Weno9SmoothnessFromDerivs(
			(-RealT { 3 } * fm1 - RealT { 10 } * f0 + RealT { 18 } * fp1 - RealT { 6 } * fp2 + fp3) * inv12,
			(RealT { 11 } * fm1 - RealT { 20 } * f0 + RealT { 6 } * fp1 + RealT { 4 } * fp2 - fp3) * inv12,
			(-RealT { 3 } * fm1 + RealT { 10 } * f0 - RealT { 12 } * fp1 + RealT { 6 } * fp2 - fp3) * half,
			fm1 - RealT { 4 } * f0 + RealT { 6 } * fp1 - RealT { 4 } * fp2 + fp3);

		// Stencil 4: {f0, fp1, fp2, fp3, fp4}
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
			const RealT tau9 = std::abs(b0 - b4);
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

	// Unified 1D WENO3 / WENO5 / WENO9 conservative flux derivative RHS: rhs_i = -(f_{i+1/2} - f_{i-1/2}) / h.
	// Uses Lax-Friedrichs flux splitting for Burgers and exact upwind flux for Linear advection.
	// uPadded has ghost = (OrderT + 1) / 2 cells per side (2 for WENO3, 3 for WENO5, 5 for WENO9).
	template<std::floating_point RealT, std::size_t OrderT, WenoWeighting WeightingT = WenoWeighting::Z, AdvectionFluxType FluxTypeT = AdvectionFluxType::Linear,
			 bool AccumulateT = false>
		requires (OrderT == 3 || OrderT == 5 || OrderT == 9)
	inline void WenoFluxDerivative1D(RealT* const __restrict rhs, const std::size_t strideOut, const RealT* const __restrict uPadded, const std::size_t n, const RealT h,
									 const RealT velocity) noexcept
	{
		LA_ASSUME(rhs != nullptr && uPadded != nullptr && n >= 2 && h > RealT { 0 });
		constexpr std::size_t ghost = (OrderT + 1) / 2;
		const RealT* const __restrict u = uPadded + ghost;
		const RealT invH = RealT { 1 } / h;

		// Max wave speed alpha for Lax-Friedrichs splitting in nonlinear Burgers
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
			if constexpr (OrderT == 3)
				return Weno3Reconstruct<RealT, WeightingT>(fPlus(i - 1), fPlus(i), fPlus(i + 1));
			else if constexpr (OrderT == 5)
				return Weno5Reconstruct<RealT, WeightingT>(fPlus(i - 2), fPlus(i - 1), fPlus(i), fPlus(i + 1), fPlus(i + 2));
			else
				return Weno9Reconstruct<RealT, WeightingT>(fPlus(i - 4), fPlus(i - 3), fPlus(i - 2), fPlus(i - 1), fPlus(i), fPlus(i + 1), fPlus(i + 2), fPlus(i + 3),
														   fPlus(i + 4));
		};

		const auto reconstructMinus = [&](const std::ptrdiff_t i) LA_NOEXCEPT_ALWAYS_INLINE -> RealT
		{
			if constexpr (OrderT == 3)
				return Weno3Reconstruct<RealT, WeightingT>(fMinus(i + 2), fMinus(i + 1), fMinus(i));
			else if constexpr (OrderT == 5)
				return Weno5Reconstruct<RealT, WeightingT>(fMinus(i + 3), fMinus(i + 2), fMinus(i + 1), fMinus(i), fMinus(i - 1));
			else
				return Weno9Reconstruct<RealT, WeightingT>(fMinus(i + 5), fMinus(i + 4), fMinus(i + 3), fMinus(i + 2), fMinus(i + 1), fMinus(i), fMinus(i - 1), fMinus(i - 2),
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

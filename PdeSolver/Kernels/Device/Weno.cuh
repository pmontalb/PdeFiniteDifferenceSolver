#pragma once

#include "../../Space/AdvectionSchemes.h"

namespace pde::device::kernel
{
	namespace detail
	{
		template<typename RealT>
		__device__ __forceinline__ RealT WenoDeviceAbs(const RealT x) noexcept
		{
			return (x >= 0) ? x : -x;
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
	}	 // namespace detail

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
			const auto tau3 = detail::WenoDeviceAbs(b0 - b1);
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
			const auto tau5 = detail::WenoDeviceAbs(b0 - b2);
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

		const auto b0 = detail::Weno9SmoothnessFromDerivs(
			(3 * fm4 - 16 * fm3 + 36 * fm2 - 48 * fm1 + 25 * f0) * inv12,
			(11 * fm4 - 56 * fm3 + 114 * fm2 - 104 * fm1 + 35 * f0) * inv12,
			(3 * fm4 - 14 * fm3 + 24 * fm2 - 18 * fm1 + 5 * f0) * half,
			fm4 - 4 * fm3 + 6 * fm2 - 4 * fm1 + f0);

		const auto b1 = detail::Weno9SmoothnessFromDerivs(
			(-fm3 + 6 * fm2 - 18 * fm1 + 10 * f0 + 3 * fp1) * inv12,
			(-fm3 + 4 * fm2 + 6 * fm1 - 20 * f0 + 11 * fp1) * inv12,
			(fm3 - 6 * fm2 + 12 * fm1 - 10 * f0 + 3 * fp1) * half,
			fm3 - 4 * fm2 + 6 * fm1 - 4 * f0 + fp1);

		const auto b2 = detail::Weno9SmoothnessFromDerivs(
			(fm2 - 8 * fm1 + 8 * fp1 - fp2) * inv12,
			(-fm2 + 16 * fm1 - 30 * f0 + 16 * fp1 - fp2) * inv12,
			(-fm2 + 2 * fm1 - 2 * fp1 + fp2) * half,
			fm2 - 4 * fm1 + 6 * f0 - 4 * fp1 + fp2);

		const auto b3 = detail::Weno9SmoothnessFromDerivs(
			(-3 * fm1 - 10 * f0 + 18 * fp1 - 6 * fp2 + fp3) * inv12,
			(11 * fm1 - 20 * f0 + 6 * fp1 + 4 * fp2 - fp3) * inv12,
			(-3 * fm1 + 10 * f0 - 12 * fp1 + 6 * fp2 - fp3) * half,
			fm1 - 4 * f0 + 6 * fp1 - 4 * fp2 + fp3);

		const auto b4 = detail::Weno9SmoothnessFromDerivs(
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
			// WENO-Z uses global smoothness tau9 to preserve accuracy at extrema while detecting centered shocks.
			const auto tau9 = detail::WenoDeviceAbs(b0 - b4) + detail::WenoDeviceAbs(b1 - b3) + detail::WenoDeviceAbs(b0 - 2 * b2 + b4);
			constexpr auto maxRatio = std::is_same_v<RealT, float> ? RealT { 1e12f } : RealT { 1e100 };
			const auto r0 = (tau9 / (eps + b0) < maxRatio) ? (tau9 / (eps + b0)) : maxRatio;
			const auto r1 = (tau9 / (eps + b1) < maxRatio) ? (tau9 / (eps + b1)) : maxRatio;
			const auto r2 = (tau9 / (eps + b2) < maxRatio) ? (tau9 / (eps + b2)) : maxRatio;
			const auto r3 = (tau9 / (eps + b3) < maxRatio) ? (tau9 / (eps + b3)) : maxRatio;
			const auto r4 = (tau9 / (eps + b4) < maxRatio) ? (tau9 / (eps + b4)) : maxRatio;
			a0 = d0 * (1 + r0 * r0);
			a1 = d1 * (1 + r1 * r1);
			a2 = d2 * (1 + r2 * r2);
			a3 = d3 * (1 + r3 * r3);
			a4 = d4 * (1 + r4 * r4);
		}
		// Normalized convex combination of the candidate reconstructions.
		return (a0 * q0 + a1 * q1 + a2 * q2 + a3 * q3 + a4 * q4) / (a0 + a1 + a2 + a3 + a4);
	}
}	 // namespace pde::device::kernel

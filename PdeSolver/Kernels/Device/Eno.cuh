#pragma once

#include <cstddef>

namespace pde::device::kernel
{
	namespace detail
	{
		template<typename RealT>
		__device__ __forceinline__ RealT EnoDeviceAbs(const RealT x) noexcept
		{
			return (x >= 0) ? x : -x;
		}
	}	 // namespace detail

	template<typename RealT>
	__device__ __forceinline__ RealT Eno2Reconstruct(const RealT fm1, const RealT f0, const RealT fp1) noexcept
	{
		// Pick the 2-point stencil with the smaller 1st divided difference around f0.
		if (detail::EnoDeviceAbs(f0 - fm1) <= detail::EnoDeviceAbs(fp1 - f0))
			return RealT { 1.5 } * f0 - RealT { 0.5 } * fm1;
		return RealT { 0.5 } * (f0 + fp1);
	}

	template<typename RealT>
	__device__ __forceinline__ RealT Eno3Reconstruct(const RealT fm2, const RealT fm1, const RealT f0, const RealT fp1, const RealT fp2) noexcept
	{
		constexpr auto inv6 = RealT { 1.0 / 6.0 };

		// 1st-order differences around f0 and the central 2nd-order difference.
		const auto d1m1 = f0 - fm1;
		const auto d10 = fp1 - f0;

		// 2nd order central difference
		const auto d2m1 = d10 - d1m1;

		// Extend the stencil left or right at each level by picking the smaller divided difference.
		if (detail::EnoDeviceAbs(d1m1) <= detail::EnoDeviceAbs(d10))
		{
			const auto d2m2 = d1m1 - (fm1 - fm2);
			if (detail::EnoDeviceAbs(d2m2) <= detail::EnoDeviceAbs(d2m1))
				return (2 * fm2 - 7 * fm1 + 11 * f0) * inv6;
			return (-fm1 + 5 * f0 + 2 * fp1) * inv6;
		}

		const auto d20 = (fp2 - fp1) - d10;
		if (detail::EnoDeviceAbs(d2m1) <= detail::EnoDeviceAbs(d20))
			return (-fm1 + 5 * f0 + 2 * fp1) * inv6;
		return (2 * f0 + 5 * fp1 - fp2) * inv6;
	}

	template<typename RealT>
	__device__ __forceinline__ RealT Eno5Reconstruct(const RealT fm4, const RealT fm3, const RealT fm2, const RealT fm1, const RealT f0, const RealT fp1,
													 const RealT fp2, const RealT fp3, const RealT fp4) noexcept
	{
		constexpr auto inv60 = RealT { 1 } / RealT { 60 };
		// Start with the 1-point stencil at f0 (index 4) and greedily grow to 5 points.
		RealT dd[9] { fm4, fm3, fm2, fm1, f0, fp1, fp2, fp3, fp4 };
		std::size_t left = 4;

		for (std::size_t level = 1; level < 5; ++level)
		{
			// Compute next-level Newton divided differences (constant 1/(k! h^k) factor omitted).
			for (std::size_t j = 0; j < 9 - level; ++j)
				dd[j] = dd[j + 1] - dd[j];
			// Shift the stencil left if extending left has a smaller jump than extending right.
			if (detail::EnoDeviceAbs(dd[left - 1]) <= detail::EnoDeviceAbs(dd[left]))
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
}	 // namespace pde::device::kernel

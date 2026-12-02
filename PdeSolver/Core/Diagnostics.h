#pragma once

#include "FieldTypes.h"
#include "Grid.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <concepts>
#include <cstddef>

namespace pde
{
	template<std::size_t DimT, std::floating_point RealT>
	[[nodiscard]] RealT CflNumber(const Grid<DimT, RealT>& grid, const std::array<RealT, DimT>& velocity, const RealT dt) noexcept
	{
		assert(dt >= RealT { 0 });
		RealT cfl = RealT { 0 };
		for (std::size_t axis = 0; axis < DimT; ++axis)
			cfl += std::abs(velocity[axis]) * dt / grid.MinSpacing(axis);
		return cfl;
	}

	template<std::size_t DimT, std::floating_point RealT>
	[[nodiscard]] RealT WaveCflNumber(const Grid<DimT, RealT>& grid, const RealT waveSpeed, const RealT dt) noexcept
	{
		assert(dt >= RealT { 0 });
		RealT invH2Sum = RealT { 0 };
		for (std::size_t axis = 0; axis < DimT; ++axis)
		{
			const RealT h = grid.MinSpacing(axis);
			invH2Sum += RealT { 1 } / (h * h);
		}
		return std::abs(waveSpeed) * dt * std::sqrt(invH2Sum);
	}

	template<std::size_t DimT, std::floating_point RealT>
	[[nodiscard]] RealT DiffusionNumber(const Grid<DimT, RealT>& grid, const RealT diffusion, const RealT dt) noexcept
	{
		assert(dt >= RealT { 0 });
		assert(diffusion >= RealT { 0 });
		RealT r = RealT { 0 };
		for (std::size_t axis = 0; axis < DimT; ++axis)
		{
			const RealT h = grid.MinSpacing(axis);
			r += diffusion * dt / (h * h);
		}
		return r;
	}

	template<std::size_t DimT, std::floating_point RealT>
	[[nodiscard]] RealT PecletNumber(const Grid<DimT, RealT>& grid, const std::array<RealT, DimT>& velocity, const RealT diffusion) noexcept
	{
		assert(diffusion > RealT { 0 });
		RealT maxPe = RealT { 0 };
		for (std::size_t axis = 0; axis < DimT; ++axis)
			maxPe = std::max(maxPe, std::abs(velocity[axis]) * grid.MaxSpacing(axis) / diffusion);
		return maxPe;
	}

	template<la::IsVector CompVecT, la::IsVector RefVecT>
	[[nodiscard]] auto LInfError(const CompVecT& computed, const RefVecT& reference) noexcept
	{
		using RealT = typename std::remove_cvref_t<CompVecT>::ScalarType;
		constexpr auto provider = std::remove_cvref_t<CompVecT>::ProviderValue;
		static_assert(std::is_same_v<RealT, typename std::remove_cvref_t<RefVecT>::ScalarType>);
		static_assert(provider == std::remove_cvref_t<RefVecT>::ProviderValue);
		assert(computed.Size() == reference.Size());

		if constexpr (la::OnHost<provider>())
		{
			RealT maxErr = RealT { 0 };
			for (std::size_t i = 0; i < computed.Size(); ++i)
				maxErr = std::max(maxErr, std::abs(computed[i] - reference[i]));
			return maxErr;
		}
		else
		{
			const la::Vector<RealT, la::host::defaultHostProvider> hostComp(computed);
			const la::Vector<RealT, la::host::defaultHostProvider> hostRef(reference);
			return LInfError(hostComp, hostRef);
		}
	}

	template<la::IsVector CompVecT, la::IsVector RefVecT, std::floating_point RealT>
	[[nodiscard]] RealT L2Error(const CompVecT& computed, const RefVecT& reference, const Grid1D<RealT>& grid) noexcept
	{
		constexpr auto provider = std::remove_cvref_t<CompVecT>::ProviderValue;
		static_assert(std::is_same_v<RealT, typename std::remove_cvref_t<CompVecT>::ScalarType>);
		static_assert(std::is_same_v<RealT, typename std::remove_cvref_t<RefVecT>::ScalarType>);
		static_assert(provider == std::remove_cvref_t<RefVecT>::ProviderValue);
		assert(computed.Size() == reference.Size());
		assert(computed.Size() == grid.Count(0));

		if constexpr (la::OnHost<provider>())
		{
			const auto& spacings = grid.Spacings(0);
			const std::size_t n = computed.Size();
			RealT sumSq = RealT { 0 };
			for (std::size_t i = 0; i < n; ++i)
			{
				const RealT weight = (i == 0) ? (RealT { 0.5 } * spacings[0])
											  : ((i + 1 == n) ? (RealT { 0.5 } * spacings[n - 2]) : (RealT { 0.5 } * (spacings[i - 1] + spacings[i])));
				const RealT diff = computed[i] - reference[i];
				sumSq += weight * diff * diff;
			}
			return std::sqrt(sumSq);
		}
		else
		{
			const la::Vector<RealT, la::host::defaultHostProvider> hostComp(computed);
			const la::Vector<RealT, la::host::defaultHostProvider> hostRef(reference);
			return L2Error(hostComp, hostRef, grid);
		}
	}

	template<la::IsVector CompVecT, la::IsVector RefVecT, std::floating_point RealT>
	[[nodiscard]] RealT L1Error(const CompVecT& computed, const RefVecT& reference, const Grid1D<RealT>& grid) noexcept
	{
		constexpr auto provider = std::remove_cvref_t<CompVecT>::ProviderValue;
		static_assert(std::is_same_v<RealT, typename std::remove_cvref_t<CompVecT>::ScalarType>);
		static_assert(std::is_same_v<RealT, typename std::remove_cvref_t<RefVecT>::ScalarType>);
		static_assert(provider == std::remove_cvref_t<RefVecT>::ProviderValue);
		assert(computed.Size() == reference.Size());
		assert(computed.Size() == grid.Count(0));

		if constexpr (la::OnHost<provider>())
		{
			const auto& spacings = grid.Spacings(0);
			const std::size_t n = computed.Size();
			RealT sumAbs = RealT { 0 };
			for (std::size_t i = 0; i < n; ++i)
			{
				const RealT weight = (i == 0) ? (RealT { 0.5 } * spacings[0])
											  : ((i + 1 == n) ? (RealT { 0.5 } * spacings[n - 2]) : (RealT { 0.5 } * (spacings[i - 1] + spacings[i])));
				sumAbs += weight * std::abs(computed[i] - reference[i]);
			}
			return sumAbs;
		}
		else
		{
			const la::Vector<RealT, la::host::defaultHostProvider> hostComp(computed);
			const la::Vector<RealT, la::host::defaultHostProvider> hostRef(reference);
			return L1Error(hostComp, hostRef, grid);
		}
	}
}	 // namespace pde

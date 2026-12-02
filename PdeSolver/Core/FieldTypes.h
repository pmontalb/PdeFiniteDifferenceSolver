#pragma once

#include "Grid.h"

#include <LinearAlgebra.h>

#include <cassert>
#include <concepts>
#include <cstddef>
#include <utility>
#include <vector>

namespace pde
{
	template<std::size_t DimT, std::floating_point RealT, la::Provider ProviderT>
	struct FieldTraits;

	template<std::floating_point RealT, la::Provider ProviderT>
	struct FieldTraits<1, RealT, ProviderT>
	{
		using StorageType = la::Vector<RealT, ProviderT>;
		using MutableViewType = decltype(std::declval<StorageType&>().View());
		using ConstViewType = decltype(std::declval<const StorageType&>().View());
	};

	template<std::floating_point RealT, la::Provider ProviderT>
	struct FieldTraits<2, RealT, ProviderT>
	{
		using StorageType = la::Matrix<RealT, ProviderT>;
		using MutableViewType = decltype(std::declval<StorageType&>().View());
		using ConstViewType = decltype(std::declval<const StorageType&>().View());
	};

	template<std::floating_point RealT, la::Provider ProviderT>
	struct FieldTraits<3, RealT, ProviderT>
	{
		using StorageType = la::Tensor<RealT, ProviderT, la::TensorLayout::RowColSlice>;
		using MutableViewType = decltype(std::declval<StorageType&>().View());
		using ConstViewType = decltype(std::declval<const StorageType&>().View());
	};

	template<std::size_t DimT, std::floating_point RealT, la::Provider ProviderT = la::defaultProvider>
	using FieldStorageT = typename FieldTraits<DimT, RealT, ProviderT>::StorageType;

	template<std::size_t DimT, std::floating_point RealT, la::Provider ProviderT = la::defaultProvider>
	using MutableFieldViewT = typename FieldTraits<DimT, RealT, ProviderT>::MutableViewType;

	template<std::size_t DimT, std::floating_point RealT, la::Provider ProviderT = la::defaultProvider>
	using ConstFieldViewT = typename FieldTraits<DimT, RealT, ProviderT>::ConstViewType;

	template<la::Provider ProviderT = la::defaultProvider, std::floating_point RealT>
	[[nodiscard]] FieldStorageT<1, RealT, ProviderT> MakeZeroField(const Grid1D<RealT>& grid) noexcept
	{
		return FieldStorageT<1, RealT, ProviderT>(grid.Count(0), RealT { 0 });
	}

	template<la::Provider ProviderT = la::defaultProvider, std::floating_point RealT>
	[[nodiscard]] FieldStorageT<2, RealT, ProviderT> MakeZeroField(const Grid2D<RealT>& grid) noexcept
	{
		return FieldStorageT<2, RealT, ProviderT>(grid.Count(0), grid.Count(1), RealT { 0 });
	}

	template<la::Provider ProviderT = la::defaultProvider, std::floating_point RealT>
	[[nodiscard]] FieldStorageT<3, RealT, ProviderT> MakeZeroField(const Grid3D<RealT>& grid) noexcept
	{
		return FieldStorageT<3, RealT, ProviderT>(grid.Count(0), grid.Count(1), grid.Count(2), RealT { 0 });
	}

	template<la::Provider ProviderT = la::defaultProvider, std::floating_point RealT, typename FuncT>
		requires std::invocable<FuncT, RealT>
	void FillField(MutableFieldViewT<1, RealT, ProviderT> field, const Grid1D<RealT>& grid, FuncT&& func) noexcept
	{
		const auto& xs = grid.Coordinates(0);
		assert(field.Size() == xs.size());

		if constexpr (la::OnHost<ProviderT>())
		{
			for (std::size_t i = 0; i < xs.size(); ++i)
				field[i] = static_cast<RealT>(func(xs[i]));
		}
		else
		{
			la::Vector<RealT, la::host::defaultHostProvider> hostBuf(xs.size());
			for (std::size_t i = 0; i < xs.size(); ++i)
				hostBuf[i] = static_cast<RealT>(func(xs[i]));
			field.CopyFrom(hostBuf);
		}
	}

	template<la::Provider ProviderT = la::defaultProvider, std::floating_point RealT, typename FuncT>
		requires std::invocable<FuncT, RealT, RealT>
	void FillField(MutableFieldViewT<2, RealT, ProviderT> field, const Grid2D<RealT>& grid, FuncT&& func) noexcept
	{
		const auto& xs = grid.Coordinates(0);
		const auto& ys = grid.Coordinates(1);
		assert(field.Rows() == xs.size() && field.Cols() == ys.size());

		if constexpr (la::OnHost<ProviderT>())
		{
			for (std::size_t j = 0; j < ys.size(); ++j)
				for (std::size_t i = 0; i < xs.size(); ++i)
					field(i, j) = static_cast<RealT>(func(xs[i], ys[j]));
		}
		else
		{
			la::Matrix<RealT, la::host::defaultHostProvider> hostBuf(xs.size(), ys.size());
			for (std::size_t j = 0; j < ys.size(); ++j)
				for (std::size_t i = 0; i < xs.size(); ++i)
					hostBuf(i, j) = static_cast<RealT>(func(xs[i], ys[j]));
			field.CopyFrom(hostBuf);
		}
	}

	template<la::Provider ProviderT = la::defaultProvider, std::floating_point RealT, typename FuncT>
		requires std::invocable<FuncT, RealT, RealT, RealT>
	void FillField(MutableFieldViewT<3, RealT, ProviderT> field, const Grid3D<RealT>& grid, FuncT&& func) noexcept
	{
		const auto& xs = grid.Coordinates(0);
		const auto& ys = grid.Coordinates(1);
		const auto& zs = grid.Coordinates(2);
		assert(field.Rows() == xs.size() && field.Cols() == ys.size() && field.Slices() == zs.size());

		if constexpr (la::OnHost<ProviderT>())
		{
			for (std::size_t k = 0; k < zs.size(); ++k)
				for (std::size_t j = 0; j < ys.size(); ++j)
					for (std::size_t i = 0; i < xs.size(); ++i)
						field(i, j, k) = static_cast<RealT>(func(xs[i], ys[j], zs[k]));
		}
		else
		{
			la::Tensor<RealT, la::host::defaultHostProvider, la::TensorLayout::RowColSlice> hostBuf(xs.size(), ys.size(), zs.size());
			for (std::size_t k = 0; k < zs.size(); ++k)
				for (std::size_t j = 0; j < ys.size(); ++j)
					for (std::size_t i = 0; i < xs.size(); ++i)
						hostBuf(i, j, k) = static_cast<RealT>(func(xs[i], ys[j], zs[k]));
			field.CopyFrom(hostBuf);
		}
	}

	template<la::Provider ProviderT = la::defaultProvider, std::size_t DimT, std::floating_point RealT, typename FuncT>
	[[nodiscard]] FieldStorageT<DimT, RealT, ProviderT> MakeField(const Grid<DimT, RealT>& grid, FuncT&& func) noexcept
	{
		auto field = MakeZeroField<ProviderT>(grid);
		FillField<ProviderT>(field.View(), grid, std::forward<FuncT>(func));
		return field;
	}
}	 // namespace pde

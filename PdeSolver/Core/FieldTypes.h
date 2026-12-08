#pragma once

#include "Grid.h"

#include <LinearAlgebra.h>

#ifdef PDE_USE_CUDA
	#include <cuda_runtime.h>
#endif

#include <cassert>
#include <concepts>
#include <cstddef>
#include <utility>
#include <vector>

namespace pde
{
	template<std::size_t DimT, std::floating_point RealT, la::MemoryDomain ProviderT>
	struct FieldTraits;

	template<std::floating_point RealT, la::MemoryDomain ProviderT>
	struct FieldTraits<1, RealT, ProviderT>
	{
		using StorageType = la::Vector<RealT, ProviderT>;
		using MutableViewType = decltype(std::declval<StorageType&>().View());
		using ConstViewType = decltype(std::declval<const StorageType&>().View());
	};

	template<std::floating_point RealT, la::MemoryDomain ProviderT>
	struct FieldTraits<2, RealT, ProviderT>
	{
		using StorageType = la::Matrix<RealT, ProviderT>;
		using MutableViewType = decltype(std::declval<StorageType&>().View());
		using ConstViewType = decltype(std::declval<const StorageType&>().View());
	};

	template<std::floating_point RealT, la::MemoryDomain ProviderT>
	struct FieldTraits<3, RealT, ProviderT>
	{
		using StorageType = la::Tensor<RealT, ProviderT, la::TensorLayout::RowColSlice>;
		using MutableViewType = decltype(std::declval<StorageType&>().View());
		using ConstViewType = decltype(std::declval<const StorageType&>().View());
	};

	template<std::size_t DimT, std::floating_point RealT, la::MemoryDomain ProviderT = la::defaultMemoryDomain>
	using FieldStorageT = typename FieldTraits<DimT, RealT, ProviderT>::StorageType;

	template<std::size_t DimT, std::floating_point RealT, la::MemoryDomain ProviderT = la::defaultMemoryDomain>
	using MutableFieldViewT = typename FieldTraits<DimT, RealT, ProviderT>::MutableViewType;

	template<std::size_t DimT, std::floating_point RealT, la::MemoryDomain ProviderT = la::defaultMemoryDomain>
	using ConstFieldViewT = typename FieldTraits<DimT, RealT, ProviderT>::ConstViewType;

	template<la::MemoryDomain ProviderT = la::defaultMemoryDomain, std::floating_point RealT>
	[[nodiscard]] FieldStorageT<1, RealT, ProviderT> MakeZeroField(const Grid1D<RealT>& grid) noexcept
	{
		return FieldStorageT<1, RealT, ProviderT>(grid.Count(0), RealT { 0 });
	}

	template<la::MemoryDomain ProviderT = la::defaultMemoryDomain, std::floating_point RealT>
	[[nodiscard]] FieldStorageT<2, RealT, ProviderT> MakeZeroField(const Grid2D<RealT>& grid) noexcept
	{
		return FieldStorageT<2, RealT, ProviderT>(grid.Count(0), grid.Count(1), RealT { 0 });
	}

	template<la::MemoryDomain ProviderT = la::defaultMemoryDomain, std::floating_point RealT>
	[[nodiscard]] FieldStorageT<3, RealT, ProviderT> MakeZeroField(const Grid3D<RealT>& grid) noexcept
	{
		return FieldStorageT<3, RealT, ProviderT>(grid.Count(0), grid.Count(1), grid.Count(2), RealT { 0 });
	}

	template<la::MemoryDomain ProviderT = la::defaultMemoryDomain, std::floating_point RealT, typename FuncT>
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
#ifdef PDE_USE_CUDA
			la::Vector<RealT, la::host::defaultHostDomain> hostBuf(xs.size());
			for (std::size_t i = 0; i < xs.size(); ++i)
				hostBuf[i] = static_cast<RealT>(func(xs[i]));
			(void)cudaMemcpy(field.Data(), hostBuf.Data(), xs.size() * sizeof(RealT), cudaMemcpyHostToDevice);
#endif
		}
	}

	template<la::MemoryDomain ProviderT = la::defaultMemoryDomain, std::floating_point RealT, typename FuncT>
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
#ifdef PDE_USE_CUDA
			la::Matrix<RealT, la::host::defaultHostDomain> hostBuf(xs.size(), ys.size());
			for (std::size_t j = 0; j < ys.size(); ++j)
				for (std::size_t i = 0; i < xs.size(); ++i)
					hostBuf(i, j) = static_cast<RealT>(func(xs[i], ys[j]));
			(void)cudaMemcpy2D(field.Data(), field.LeadingDimension() * sizeof(RealT), hostBuf.Data(), hostBuf.LeadingDimension() * sizeof(RealT),
							   xs.size() * sizeof(RealT), ys.size(), cudaMemcpyHostToDevice);
#endif
		}
	}

	template<la::MemoryDomain ProviderT = la::defaultMemoryDomain, std::floating_point RealT, typename FuncT>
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
#ifdef PDE_USE_CUDA
			la::Tensor<RealT, la::host::defaultHostDomain, la::TensorLayout::RowColSlice> hostBuf(xs.size(), ys.size(), zs.size());
			for (std::size_t k = 0; k < zs.size(); ++k)
				for (std::size_t j = 0; j < ys.size(); ++j)
					for (std::size_t i = 0; i < xs.size(); ++i)
						hostBuf(i, j, k) = static_cast<RealT>(func(xs[i], ys[j], zs[k]));
			for (std::size_t k = 0; k < zs.size(); ++k)
			{
				auto dSlice = field.Slice(k);
				const auto hSlice = hostBuf.Slice(k);
				(void)cudaMemcpy2D(dSlice.Data(), dSlice.LeadingDimension() * sizeof(RealT), hSlice.Data(), hSlice.LeadingDimension() * sizeof(RealT),
								   xs.size() * sizeof(RealT), ys.size(), cudaMemcpyHostToDevice);
			}
#endif
		}
	}

	template<la::MemoryDomain ProviderT = la::defaultMemoryDomain, std::size_t DimT, std::floating_point RealT, typename FuncT>
	[[nodiscard]] FieldStorageT<DimT, RealT, ProviderT> MakeField(const Grid<DimT, RealT>& grid, FuncT&& func) noexcept
	{
		auto field = MakeZeroField<ProviderT>(grid);
		FillField<ProviderT>(field.View(), grid, std::forward<FuncT>(func));
		return field;
	}

	template<std::size_t DimT, std::floating_point RealT, la::MemoryDomain ProviderT, typename FieldT>
	[[nodiscard]] constexpr MutableFieldViewT<DimT, RealT, ProviderT> AsMutableView(FieldT& field) noexcept
	{
		if constexpr (std::is_same_v<std::remove_cvref_t<FieldT>, MutableFieldViewT<DimT, RealT, ProviderT>>)
			return field;
		else
			return field.View();
	}

	template<std::size_t DimT, std::floating_point RealT, la::MemoryDomain ProviderT, typename FieldT>
	[[nodiscard]] constexpr ConstFieldViewT<DimT, RealT, ProviderT> AsConstView(const FieldT& field) noexcept
	{
		if constexpr (std::is_same_v<std::remove_cvref_t<FieldT>, ConstFieldViewT<DimT, RealT, ProviderT>>)
			return field;
		else if constexpr (std::is_same_v<std::remove_cvref_t<FieldT>, MutableFieldViewT<DimT, RealT, ProviderT>>)
			return ConstFieldViewT<DimT, RealT, ProviderT>(field);
		else
			return field.View();
	}

	template<std::size_t DimT>
	[[nodiscard]] constexpr bool IsContiguousField(const auto& field) noexcept
	{
		if constexpr (DimT == 1)
			return field.Stride() == 1;
		else if constexpr (DimT == 2)
			return field.LeadingDimension() == field.Rows();
		else
			return field.StrideCol() == field.Rows() && field.StrideSlice() == field.Rows() * field.Cols();
	}

	template<std::size_t DimT, std::floating_point RealT, la::MemoryDomain ProviderT>
	[[nodiscard]] constexpr la::VectorView<RealT, ProviderT, la::Dynamic, 1> AsFlatVectorView(auto&& field) noexcept
	{
		assert(IsContiguousField<DimT>(field));
		if constexpr (DimT == 1)
			return la::VectorView<RealT, ProviderT, la::Dynamic, 1>(field.Data(), field.Size(), 1);
		else if constexpr (DimT == 2)
			return la::VectorView<RealT, ProviderT, la::Dynamic, 1>(field.Data(), field.Rows() * field.Cols(), 1);
		else
			return la::VectorView<RealT, ProviderT, la::Dynamic, 1>(field.Data(), field.Rows() * field.Cols() * field.Slices(), 1);
	}

	template<std::size_t DimT, std::floating_point RealT, la::MemoryDomain ProviderT>
	[[nodiscard]] constexpr la::VectorView<const RealT, ProviderT, la::Dynamic, 1> AsConstFlatVectorView(const auto& field) noexcept
	{
		assert(IsContiguousField<DimT>(field));
		if constexpr (DimT == 1)
			return la::VectorView<const RealT, ProviderT, la::Dynamic, 1>(field.Data(), field.Size(), 1);
		else if constexpr (DimT == 2)
			return la::VectorView<const RealT, ProviderT, la::Dynamic, 1>(field.Data(), field.Rows() * field.Cols(), 1);
		else
			return la::VectorView<const RealT, ProviderT, la::Dynamic, 1>(field.Data(), field.Rows() * field.Cols() * field.Slices(), 1);
	}

	template<std::size_t DimT, typename DstT, typename SrcT>
	inline void AddEqualField(DstT&& dst, const SrcT& src, const typename std::remove_cvref_t<DstT>::ScalarType alpha,
							  const typename std::remove_cvref_t<DstT>::ScalarType beta = typename std::remove_cvref_t<DstT>::ScalarType { 1 }) noexcept
	{
		using RealT = typename std::remove_cvref_t<DstT>::ScalarType;
		if constexpr (DimT == 2)
			dst.AddEqual(src, la::MatrixOperation::None, la::MatrixOperation::None, beta, alpha);
		else
		{
			if (!la::IsEqual(beta, RealT { 1 }))
				dst.Scale(beta);
			dst.AddEqual(src, alpha);
		}
	}

	template<std::size_t DimT>
	[[nodiscard]] constexpr std::size_t FieldElementCount(const auto& field) noexcept
	{
		if constexpr (DimT == 1)
			return field.Size();
		else if constexpr (DimT == 2)
			return field.Rows() * field.Cols();
		else
			return field.Rows() * field.Cols() * field.Slices();
	}

	template<std::size_t DimT, std::floating_point RealT, la::MemoryDomain DomainT>
	inline void PackFieldToVector(la::VectorView<RealT, DomainT, la::Dynamic, 1> dst, const auto& src) noexcept
	{
		if (IsContiguousField<DimT>(src))
		{
			la::Copy(dst, AsConstFlatVectorView<DimT, RealT, DomainT>(src));
			return;
		}
		if constexpr (DimT == 2)
		{
			const std::size_t rows = src.Rows();
			const std::size_t cols = src.Cols();
			const std::size_t ldSrc = src.LeadingDimension();
			for (std::size_t j = 0; j < cols; ++j)
			{
				la::VectorView<RealT, DomainT, la::Dynamic, 1> dstCol(dst.Data() + j * rows, rows, 1);
				const la::VectorView<const RealT, DomainT, la::Dynamic, 1> srcCol(src.Data() + j * ldSrc, rows, 1);
				la::Copy(dstCol, srcCol);
			}
		}
		else if constexpr (DimT == 3)
		{
			const std::size_t rows = src.Rows();
			const std::size_t cols = src.Cols();
			const std::size_t slices = src.Slices();
			const std::size_t sColSrc = src.StrideCol();
			const std::size_t sSliceSrc = src.StrideSlice();
			for (std::size_t k = 0; k < slices; ++k)
			{
				for (std::size_t j = 0; j < cols; ++j)
				{
					la::VectorView<RealT, DomainT, la::Dynamic, 1> dstCol(dst.Data() + (j + k * cols) * rows, rows, 1);
					const la::VectorView<const RealT, DomainT, la::Dynamic, 1> srcCol(src.Data() + j * sColSrc + k * sSliceSrc, rows, 1);
					la::Copy(dstCol, srcCol);
				}
			}
		}
	}

	template<std::size_t DimT, std::floating_point RealT, la::MemoryDomain DomainT>
	inline void UnpackVectorToField(auto&& dst, const la::VectorView<const RealT, DomainT, la::Dynamic, 1> src) noexcept
	{
		if (IsContiguousField<DimT>(dst))
		{
			la::Copy(AsFlatVectorView<DimT, RealT, DomainT>(dst), src);
			return;
		}
		if constexpr (DimT == 2)
		{
			const std::size_t rows = dst.Rows();
			const std::size_t cols = dst.Cols();
			const std::size_t ldDst = dst.LeadingDimension();
			for (std::size_t j = 0; j < cols; ++j)
			{
				la::VectorView<RealT, DomainT, la::Dynamic, 1> dstCol(dst.Data() + j * ldDst, rows, 1);
				const la::VectorView<const RealT, DomainT, la::Dynamic, 1> srcCol(src.Data() + j * rows, rows, 1);
				la::Copy(dstCol, srcCol);
			}
		}
		else if constexpr (DimT == 3)
		{
			const std::size_t rows = dst.Rows();
			const std::size_t cols = dst.Cols();
			const std::size_t slices = dst.Slices();
			const std::size_t sColDst = dst.StrideCol();
			const std::size_t sSliceDst = dst.StrideSlice();
			for (std::size_t k = 0; k < slices; ++k)
			{
				for (std::size_t j = 0; j < cols; ++j)
				{
					la::VectorView<RealT, DomainT, la::Dynamic, 1> dstCol(dst.Data() + j * sColDst + k * sSliceDst, rows, 1);
					const la::VectorView<const RealT, DomainT, la::Dynamic, 1> srcCol(src.Data() + (j + k * cols) * rows, rows, 1);
					la::Copy(dstCol, srcCol);
				}
			}
		}
	}
}	 // namespace pde

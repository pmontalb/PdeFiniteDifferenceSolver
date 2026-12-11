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
	template<std::size_t DimT, std::floating_point RealT, la::MemoryDomain DomainT>
	struct FieldTraits;

	template<std::floating_point RealT, la::MemoryDomain DomainT>
	struct FieldTraits<1, RealT, DomainT>
	{
		using StorageType = la::Vector<RealT, DomainT>;
		using MutableViewType = decltype(std::declval<StorageType&>().View());
		using ConstViewType = decltype(std::declval<const StorageType&>().View());
	};

	template<std::floating_point RealT, la::MemoryDomain DomainT>
	struct FieldTraits<2, RealT, DomainT>
	{
		using StorageType = la::Matrix<RealT, DomainT>;
		using MutableViewType = decltype(std::declval<StorageType&>().View());
		using ConstViewType = decltype(std::declval<const StorageType&>().View());
	};

	template<std::floating_point RealT, la::MemoryDomain DomainT>
	struct FieldTraits<3, RealT, DomainT>
	{
		using StorageType = la::Tensor<RealT, DomainT, la::TensorLayout::RowColSlice>;
		using MutableViewType = decltype(std::declval<StorageType&>().View());
		using ConstViewType = decltype(std::declval<const StorageType&>().View());
	};

	template<std::size_t DimT, std::floating_point RealT, la::MemoryDomain DomainT = la::defaultMemoryDomain>
	using FieldStorageT = typename FieldTraits<DimT, RealT, DomainT>::StorageType;

	template<std::size_t DimT, std::floating_point RealT, la::MemoryDomain DomainT = la::defaultMemoryDomain>
	using MutableFieldViewT = typename FieldTraits<DimT, RealT, DomainT>::MutableViewType;

	template<std::size_t DimT, std::floating_point RealT, la::MemoryDomain DomainT = la::defaultMemoryDomain>
	using ConstFieldViewT = typename FieldTraits<DimT, RealT, DomainT>::ConstViewType;

	template<la::MemoryDomain DomainT = la::defaultMemoryDomain, std::floating_point RealT>
	[[nodiscard]] FieldStorageT<1, RealT, DomainT> MakeZeroField(const Grid1D<RealT>& grid) noexcept
	{
		return FieldStorageT<1, RealT, DomainT>(grid.Count(0), 0);
	}

	template<la::MemoryDomain DomainT = la::defaultMemoryDomain, std::floating_point RealT>
	[[nodiscard]] FieldStorageT<2, RealT, DomainT> MakeZeroField(const Grid2D<RealT>& grid) noexcept
	{
		return FieldStorageT<2, RealT, DomainT>(grid.Count(0), grid.Count(1), 0);
	}

	template<la::MemoryDomain DomainT = la::defaultMemoryDomain, std::floating_point RealT>
	[[nodiscard]] FieldStorageT<3, RealT, DomainT> MakeZeroField(const Grid3D<RealT>& grid) noexcept
	{
		return FieldStorageT<3, RealT, DomainT>(grid.Count(0), grid.Count(1), grid.Count(2), 0);
	}

	template<la::MemoryDomain DomainT = la::defaultMemoryDomain, std::floating_point RealT, typename FuncT>
		requires std::invocable<FuncT, RealT>
	void FillField(MutableFieldViewT<1, RealT, DomainT> field, const Grid1D<RealT>& grid, FuncT&& func) noexcept
	{
		const auto& xs = grid.Coordinates(0);
		assert(field.Size() == xs.size());

		if constexpr (la::OnHost<DomainT>())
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

	template<la::MemoryDomain DomainT = la::defaultMemoryDomain, std::floating_point RealT, typename FuncT>
		requires std::invocable<FuncT, RealT, RealT>
	void FillField(MutableFieldViewT<2, RealT, DomainT> field, const Grid2D<RealT>& grid, FuncT&& func) noexcept
	{
		const auto& xs = grid.Coordinates(0);
		const auto& ys = grid.Coordinates(1);
		assert(field.Rows() == xs.size() && field.Cols() == ys.size());

		if constexpr (la::OnHost<DomainT>())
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

	template<la::MemoryDomain DomainT = la::defaultMemoryDomain, std::floating_point RealT, typename FuncT>
		requires std::invocable<FuncT, RealT, RealT, RealT>
	void FillField(MutableFieldViewT<3, RealT, DomainT> field, const Grid3D<RealT>& grid, FuncT&& func) noexcept
	{
		const auto& xs = grid.Coordinates(0);
		const auto& ys = grid.Coordinates(1);
		const auto& zs = grid.Coordinates(2);
		assert(field.Rows() == xs.size() && field.Cols() == ys.size() && field.Slices() == zs.size());

		if constexpr (la::OnHost<DomainT>())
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

	template<la::MemoryDomain DomainT = la::defaultMemoryDomain, std::size_t DimT, std::floating_point RealT, typename FuncT>
	[[nodiscard]] FieldStorageT<DimT, RealT, DomainT> MakeField(const Grid<DimT, RealT>& grid, FuncT&& func) noexcept
	{
		auto field = MakeZeroField<DomainT>(grid);
		FillField<DomainT>(field.View(), grid, std::forward<FuncT>(func));
		return field;
	}

	template<std::size_t DimT, std::floating_point RealT, la::MemoryDomain DomainT, typename FieldT>
	[[nodiscard]] constexpr MutableFieldViewT<DimT, RealT, DomainT> AsMutableView(FieldT& field) noexcept
	{
		if constexpr (std::is_same_v<std::remove_cvref_t<FieldT>, MutableFieldViewT<DimT, RealT, DomainT>>)
			return field;
		else
			return field.View();
	}

	template<std::size_t DimT, std::floating_point RealT, la::MemoryDomain DomainT, typename FieldT>
	[[nodiscard]] constexpr ConstFieldViewT<DimT, RealT, DomainT> AsConstView(const FieldT& field) noexcept
	{
		if constexpr (std::is_same_v<std::remove_cvref_t<FieldT>, ConstFieldViewT<DimT, RealT, DomainT>>)
			return field;
		else if constexpr (std::is_same_v<std::remove_cvref_t<FieldT>, MutableFieldViewT<DimT, RealT, DomainT>>)
			return ConstFieldViewT<DimT, RealT, DomainT>(field);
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

	template<std::size_t DimT, std::floating_point RealT, la::MemoryDomain DomainT>
	[[nodiscard]] constexpr la::VectorView<RealT, DomainT, la::Dynamic, 1> AsFlatVectorView(auto&& field) noexcept
	{
		assert(IsContiguousField<DimT>(field));
		if constexpr (DimT == 1)
			return la::VectorView<RealT, DomainT, la::Dynamic, 1>(field.Data(), field.Size(), 1);
		else if constexpr (DimT == 2)
			return la::VectorView<RealT, DomainT, la::Dynamic, 1>(field.Data(), field.Rows() * field.Cols(), 1);
		else
			return la::VectorView<RealT, DomainT, la::Dynamic, 1>(field.Data(), field.Rows() * field.Cols() * field.Slices(), 1);
	}

	template<std::size_t DimT, std::floating_point RealT, la::MemoryDomain DomainT>
	[[nodiscard]] constexpr la::VectorView<const RealT, DomainT, la::Dynamic, 1> AsConstFlatVectorView(const auto& field) noexcept
	{
		assert(IsContiguousField<DimT>(field));
		if constexpr (DimT == 1)
			return la::VectorView<const RealT, DomainT, la::Dynamic, 1>(field.Data(), field.Size(), 1);
		else if constexpr (DimT == 2)
			return la::VectorView<const RealT, DomainT, la::Dynamic, 1>(field.Data(), field.Rows() * field.Cols(), 1);
		else
			return la::VectorView<const RealT, DomainT, la::Dynamic, 1>(field.Data(), field.Rows() * field.Cols() * field.Slices(), 1);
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
			const auto rows = src.Rows();
			const auto cols = src.Cols();
			const auto ldSrc = src.LeadingDimension();
			for (std::size_t j = 0; j < cols; ++j)
			{
				la::VectorView<RealT, DomainT, la::Dynamic, 1> dstCol(dst.Data() + j * rows, rows, 1);
				const la::VectorView<const RealT, DomainT, la::Dynamic, 1> srcCol(src.Data() + j * ldSrc, rows, 1);
				la::Copy(dstCol, srcCol);
			}
		}
		else if constexpr (DimT == 3)
		{
			const auto rows = src.Rows();
			const auto cols = src.Cols();
			const auto slices = src.Slices();
			const auto sColSrc = src.StrideCol();
			const auto sSliceSrc = src.StrideSlice();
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
			const auto rows = dst.Rows();
			const auto cols = dst.Cols();
			const auto ldDst = dst.LeadingDimension();
			for (std::size_t j = 0; j < cols; ++j)
			{
				la::VectorView<RealT, DomainT, la::Dynamic, 1> dstCol(dst.Data() + j * ldDst, rows, 1);
				const la::VectorView<const RealT, DomainT, la::Dynamic, 1> srcCol(src.Data() + j * rows, rows, 1);
				la::Copy(dstCol, srcCol);
			}
		}
		else if constexpr (DimT == 3)
		{
			const auto rows = dst.Rows();
			const auto cols = dst.Cols();
			const auto slices = dst.Slices();
			const auto sColDst = dst.StrideCol();
			const auto sSliceDst = dst.StrideSlice();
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

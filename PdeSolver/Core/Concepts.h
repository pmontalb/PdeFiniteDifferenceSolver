#pragma once

#include "FieldTypes.h"

#include <concepts>
#include <cstddef>
#include <type_traits>

namespace pde
{
	template<typename FieldT, std::size_t DimT, typename RealT, la::MemoryDomain ProviderT>
	concept IsFieldFor =
		std::floating_point<RealT> &&
		(std::convertible_to<const std::remove_cvref_t<FieldT>&, ConstFieldViewT<DimT, RealT, ProviderT>> ||
		 requires(const std::remove_cvref_t<FieldT>& field) {
			 { field.View() } -> std::convertible_to<ConstFieldViewT<DimT, RealT, ProviderT>>;
		 });

	template<typename FieldT, std::size_t DimT, typename RealT, la::MemoryDomain ProviderT>
	concept IsMutableFieldFor =
		std::floating_point<RealT> &&
		(std::convertible_to<std::remove_cvref_t<FieldT>&, MutableFieldViewT<DimT, RealT, ProviderT>> ||
		 requires(std::remove_cvref_t<FieldT>& field) {
			 { field.View() } -> std::convertible_to<MutableFieldViewT<DimT, RealT, ProviderT>>;
		 });

	template<typename ProblemT>
	concept IsPdeProblem = requires {
		typename std::remove_cvref_t<ProblemT>::RealType;
		{ std::remove_cvref_t<ProblemT>::dimensions } -> std::convertible_to<std::size_t>;
		{ std::remove_cvref_t<ProblemT>::provider } -> std::convertible_to<la::MemoryDomain>;
		{ std::remove_cvref_t<ProblemT>::timeOrder } -> std::convertible_to<std::size_t>;
	};

	template<typename ProblemT>
	concept IsSecondOrderInTime = IsPdeProblem<ProblemT> && (std::remove_cvref_t<ProblemT>::timeOrder == 2);

	template<typename ProblemT>
	concept IsFirstOrderInTime = IsPdeProblem<ProblemT> && (std::remove_cvref_t<ProblemT>::timeOrder == 1);
}	 // namespace pde

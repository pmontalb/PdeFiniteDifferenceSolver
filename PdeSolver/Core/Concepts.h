#pragma once

#include "FieldTypes.h"

#include <concepts>
#include <cstddef>
#include <type_traits>

namespace pde
{
	template<typename FieldT, std::size_t DimT, typename RealT, la::MemoryDomain DomainT>
	concept IsFieldFor =
		std::floating_point<RealT> &&
		(std::convertible_to<const std::remove_cvref_t<FieldT>&, ConstFieldViewT<DimT, RealT, DomainT>> ||
		 requires(const std::remove_cvref_t<FieldT>& field) {
			 { field.View() } -> std::convertible_to<ConstFieldViewT<DimT, RealT, DomainT>>;
		 });

	template<typename FieldT, std::size_t DimT, typename RealT, la::MemoryDomain DomainT>
	concept IsMutableFieldFor =
		std::floating_point<RealT> &&
		(std::convertible_to<std::remove_cvref_t<FieldT>&, MutableFieldViewT<DimT, RealT, DomainT>> ||
		 requires(std::remove_cvref_t<FieldT>& field) {
			 { field.View() } -> std::convertible_to<MutableFieldViewT<DimT, RealT, DomainT>>;
		 });

	template<typename ProblemT>
	concept IsPdeProblem = requires {
		typename std::remove_cvref_t<ProblemT>::RealType;
		{ std::remove_cvref_t<ProblemT>::dimensions } -> std::convertible_to<std::size_t>;
		{ std::remove_cvref_t<ProblemT>::domain } -> std::convertible_to<la::MemoryDomain>;
		{ std::remove_cvref_t<ProblemT>::timeOrder } -> std::convertible_to<std::size_t>;
	};

	template<typename ProblemT>
	concept IsSecondOrderInTime = IsPdeProblem<ProblemT> && (std::remove_cvref_t<ProblemT>::timeOrder == 2);

	template<typename ProblemT>
	concept IsFirstOrderInTime = IsPdeProblem<ProblemT> && (std::remove_cvref_t<ProblemT>::timeOrder == 1);
}	 // namespace pde

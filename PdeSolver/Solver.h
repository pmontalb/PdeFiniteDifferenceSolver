#pragma once

#include "PdeSolver/Core/Concepts.h"
#include "PdeSolver/Core/FieldTypes.h"
#include "PdeSolver/Core/TimeGrid.h"
#include "PdeSolver/Time/AdiIntegrators.h"
#include "PdeSolver/Time/ExplicitRungeKutta.h"
#include "PdeSolver/Time/ImexIntegrators.h"
#include "PdeSolver/Time/ImplicitIntegrators.h"
#include "PdeSolver/Time/MultistepIntegrators.h"
#include "PdeSolver/Time/SpaceTimeSchemes.h"
#include "PdeSolver/Time/WaveIntegrators.h"

#include <cstddef>
#include <type_traits>
#include <utility>

namespace pde
{
	template<typename TimeSchemeT, std::size_t DimT, std::floating_point RealT, la::MemoryDomain DomainT>
	struct WorkspaceFor
	{
		using Type = std::conditional_t<
			isExplicitRkScheme<TimeSchemeT>, ExplicitRkWorkspace<DimT, RealT, DomainT>,
			std::conditional_t<
				isMultistepExplicitScheme<TimeSchemeT>, MultistepWorkspace<DimT, RealT, DomainT>,
				std::conditional_t<
					isSpaceTimeScheme<TimeSchemeT>, SpaceTimeWorkspace<DimT, RealT, DomainT>,
					std::conditional_t<
						isWaveTimeScheme<TimeSchemeT>, WaveWorkspace<DimT, RealT, DomainT>,
						std::conditional_t<isImplicitTimeScheme<TimeSchemeT>, ImplicitWorkspace<DimT, RealT, DomainT>,
										   std::conditional_t<isAdiTimeScheme<TimeSchemeT>, AdiWorkspace<DimT, RealT, DomainT>,
															  ImexWorkspace<DimT, RealT, DomainT>>>>>>>;
	};

	// Non-owning PDE solver facade: never owns the solution field(s); operates directly on caller-provided
	// LinearAlgebra vectors/matrices/tensors or non-owning views (e.g. ImVis zero-copy ping-pong buffers).
	template<IsPdeProblem ProblemT, typename SpaceSchemeT, typename TimeSchemeT>
	class Solver
	{
	public:
		using ProblemType = std::remove_cvref_t<ProblemT>;
		using SpaceSchemeType = SpaceSchemeT;
		using TimeSchemeType = TimeSchemeT;
		using RealType = typename ProblemType::RealType;
		static constexpr std::size_t dimensions = ProblemType::dimensions;
		static constexpr la::MemoryDomain domain = ProblemType::domain;
		static constexpr std::size_t timeOrder = ProblemType::timeOrder;

		using MutableView = MutableFieldViewT<dimensions, RealType, domain>;
		using ConstView = ConstFieldViewT<dimensions, RealType, domain>;
		using WorkspaceType = typename WorkspaceFor<TimeSchemeT, dimensions, RealType, domain>::Type;

		explicit Solver(ProblemType problem) noexcept : _problem(std::move(problem)) {}

		[[nodiscard]] const ProblemType& Problem() const noexcept { return _problem; }

		void Reset() noexcept
		{
			if constexpr (requires { _workspace.ResetHistory(); })
				_workspace.ResetHistory();
		}

		// ---- 1st-order-in-time PDEs (Parabolic, Advection, AdvectionDiffusion) ----

		template<typename OutFieldT, typename InFieldT>
			requires (IsFirstOrderInTime<ProblemT> && IsMutableFieldFor<OutFieldT, dimensions, RealType, domain>
					  && IsFieldFor<InFieldT, dimensions, RealType, domain>)
		void Step(OutFieldT& uNext, const InFieldT& uCurr, const RealType dt) noexcept
		{
			if constexpr (isExplicitRkScheme<TimeSchemeT>)
				StepExplicitRk<TimeSchemeT, SpaceSchemeT>(uNext, uCurr, dt, _problem, _workspace);
			else if constexpr (isMultistepExplicitScheme<TimeSchemeT>)
				StepMultistepExplicit<TimeSchemeT, SpaceSchemeT>(uNext, uCurr, dt, _problem, _workspace);
			else if constexpr (isSpaceTimeScheme<TimeSchemeT>)
				StepSpaceTime<TimeSchemeT>(uNext, uCurr, dt, _problem, _workspace);
			else if constexpr (isImplicitTimeScheme<TimeSchemeT>)
				StepImplicit<TimeSchemeT, SpaceSchemeT>(uNext, uCurr, dt, _problem, _workspace);
			else if constexpr (isAdiTimeScheme<TimeSchemeT>)
				StepAdi<TimeSchemeT, SpaceSchemeT>(uNext, uCurr, dt, _problem, _workspace);
			else if constexpr (isImexTimeScheme<TimeSchemeT>)
				StepImex<TimeSchemeT, SpaceSchemeT>(uNext, uCurr, dt, _problem, _workspace);
			else
				static_assert(!std::is_same_v<TimeSchemeT, TimeSchemeT>, "Unsupported time integrator for 1st-order PDE");
		}

		template<typename FieldT>
			requires (IsFirstOrderInTime<ProblemT> && IsMutableFieldFor<FieldT, dimensions, RealType, domain>)
		void Step(FieldT& u, const RealType dt) noexcept
		{
			Step(u, u, dt);
		}

		template<typename FieldT>
			requires (IsFirstOrderInTime<ProblemT> && IsMutableFieldFor<FieldT, dimensions, RealType, domain>)
		void Advance(FieldT& u, const TimeGrid<RealType>& timeGrid) noexcept
		{
			const auto nSteps = timeGrid.NumSteps();
			for (std::size_t stepIdx = 0; stepIdx < nSteps; ++stepIdx)
				Step(u, timeGrid.StepSize(stepIdx));
		}

		template<typename FieldT, typename ObserverT>
			requires (IsFirstOrderInTime<ProblemT> && IsMutableFieldFor<FieldT, dimensions, RealType, domain>
					  && std::invocable<ObserverT, std::size_t, RealType, ConstView>)
		void Advance(FieldT& u, const TimeGrid<RealType>& timeGrid, ObserverT&& observer) noexcept
		{
			observer(std::size_t { 0 }, timeGrid.TimeAt(0), AsConstView<dimensions, RealType, domain>(u));
			const auto nSteps = timeGrid.NumSteps();
			for (std::size_t stepIdx = 0; stepIdx < nSteps; ++stepIdx)
			{
				Step(u, timeGrid.StepSize(stepIdx));
				observer(stepIdx + 1, timeGrid.TimeAt(stepIdx + 1), AsConstView<dimensions, RealType, domain>(u));
			}
		}

		// ---- 2nd-order-in-time PDEs (WavePde: u_tt = c^2 * laplacian(u)) ----

		template<typename OutU, typename OutV, typename InU, typename InV>
			requires (IsSecondOrderInTime<ProblemT> && IsMutableFieldFor<OutU, dimensions, RealType, domain>
					  && IsMutableFieldFor<OutV, dimensions, RealType, domain> && IsFieldFor<InU, dimensions, RealType, domain>
					  && IsFieldFor<InV, dimensions, RealType, domain>)
		void Step(OutU& uNext, OutV& vNext, const InU& uCurr, const InV& vCurr, const RealType dt) noexcept
		{
			static_assert(isWaveTimeScheme<TimeSchemeT>, "WavePde requires a wave time integrator (ExplicitEulerWave, VelocityVerlet, or NewmarkBeta)");
			StepWave<TimeSchemeT, SpaceSchemeT>(uNext, vNext, uCurr, vCurr, dt, _problem, _workspace);
		}

		template<typename FieldU, typename FieldV>
			requires (IsSecondOrderInTime<ProblemT> && IsMutableFieldFor<FieldU, dimensions, RealType, domain>
					  && IsMutableFieldFor<FieldV, dimensions, RealType, domain>)
		void Step(FieldU& u, FieldV& v, const RealType dt) noexcept
		{
			Step(u, v, u, v, dt);
		}

		template<typename FieldU, typename FieldV>
			requires (IsSecondOrderInTime<ProblemT> && IsMutableFieldFor<FieldU, dimensions, RealType, domain>
					  && IsMutableFieldFor<FieldV, dimensions, RealType, domain>)
		void Advance(FieldU& u, FieldV& v, const TimeGrid<RealType>& timeGrid) noexcept
		{
			const auto nSteps = timeGrid.NumSteps();
			for (std::size_t stepIdx = 0; stepIdx < nSteps; ++stepIdx)
				Step(u, v, timeGrid.StepSize(stepIdx));
		}

		template<typename FieldU, typename FieldV, typename ObserverT>
			requires (IsSecondOrderInTime<ProblemT> && IsMutableFieldFor<FieldU, dimensions, RealType, domain>
					  && IsMutableFieldFor<FieldV, dimensions, RealType, domain> && std::invocable<ObserverT, std::size_t, RealType, ConstView, ConstView>)
		void Advance(FieldU& u, FieldV& v, const TimeGrid<RealType>& timeGrid, ObserverT&& observer) noexcept
		{
			observer(std::size_t { 0 }, timeGrid.TimeAt(0), AsConstView<dimensions, RealType, domain>(u), AsConstView<dimensions, RealType, domain>(v));
			const auto nSteps = timeGrid.NumSteps();
			for (std::size_t stepIdx = 0; stepIdx < nSteps; ++stepIdx)
			{
				Step(u, v, timeGrid.StepSize(stepIdx));
				observer(stepIdx + 1, timeGrid.TimeAt(stepIdx + 1), AsConstView<dimensions, RealType, domain>(u), AsConstView<dimensions, RealType, domain>(v));
			}
		}

	private:
		ProblemType _problem;
		WorkspaceType _workspace {};
	};
}	 // namespace pde

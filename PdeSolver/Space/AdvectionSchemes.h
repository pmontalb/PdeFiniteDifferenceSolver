#pragma once

#include <concepts>
#include <cstddef>
#include <type_traits>

namespace pde
{
	enum class AdvectionFluxType
	{
		// f(u) = v * u
		Linear,

		// f(u) 1/2 * v * u^2
		Burgers
	};

	struct Upwind1
	{
		static constexpr std::size_t order = 1;
		static constexpr std::size_t ghostCells = 1;
	};

	// Slope limiter scaling the MUSCL reconstruction to keep the scheme TVD (Total Variation Diminishing) near sharp gradients.
	// All of those are function of the slope ratio:
	// r = (u_{i} - u_{i - 1})) / (u_{i + 1} - u_{i})
	// or
	// r = (u_{i + 2} - u_{i + 1})) / (u_{i + 1} - u_{i})
	enum class FluxLimiter
	{
		// f(r) = min(1, r)
		Minmod,

		// f(r) = (2 * r) / (1 + r)
		VanLeer,

		// f(r) = max[min(2 * r, 1), min(r, 2)];
		Superbee,

		// f(r) = min(2 * r, 1/2 * (1 + r), 2);
		Mc
	};

	// 2nd-order MUSCL-TVD (Monotonic Upstream-centered Scheme for Conservation Laws, Total Variation Diminishing) scheme.
	template<FluxLimiter LimiterT = FluxLimiter::VanLeer>
	struct MusclTvd
	{
		static constexpr std::size_t order = 2;
		static constexpr std::size_t ghostCells = 2;
		static constexpr FluxLimiter limiter = LimiterT;
	};

	using MusclMinmod = MusclTvd<FluxLimiter::Minmod>;
	using MusclVanLeer = MusclTvd<FluxLimiter::VanLeer>;
	using MusclSuperbee = MusclTvd<FluxLimiter::Superbee>;
	using MusclMc = MusclTvd<FluxLimiter::Mc>;

	// WENO nonlinear weight schemes: omega_k = alpha_k / sum_j(alpha_j) blends candidate reconstructions q_k as
	// f_hat = sum_k(omega_k * q_k) using ideal weights d_k and smoothness indicators beta_k.
	enum class WenoWeighting
	{
		// alpha_k = d_k / (eps + beta_k)^2 (may lose order at smooth critical points).
		JiangShu,

		// alpha_k = d_k * (1 + (tau / (eps + beta_k))^2), with tau = |beta_0 - beta_{r-1}| (preserves optimal order at critical points).
		Z
	};

	template<std::floating_point RealT, WenoWeighting WeightingT>
	[[nodiscard]] consteval RealT DefaultWenoEpsilon() noexcept
	{
		if constexpr (WeightingT == WenoWeighting::Z)
		{
			if constexpr (std::is_same_v<RealT, float>)
				return 1e-12f;
			else
				return static_cast<RealT>(1e-40);
		}
		else
			return static_cast<RealT>(1e-6);
	}

	template<std::size_t OrderT, WenoWeighting WeightingT = WenoWeighting::Z>
		requires (OrderT == 3 || OrderT == 5 || OrderT == 9)
	struct WenoScheme
	{
		static constexpr std::size_t order = OrderT;
		// Sub-stencil width r = (OrderT + 1) / 2 equals the stencil reach past each boundary for OrderT = 2r - 1.
		static constexpr std::size_t ghostCells = (OrderT + 1) / 2;
		static constexpr WenoWeighting weighting = WeightingT;

		template<std::floating_point RealT>
		[[nodiscard]] static consteval RealT Epsilon() noexcept
		{
			return DefaultWenoEpsilon<RealT, WeightingT>();
		}
	};

	using Weno3Js = WenoScheme<3, WenoWeighting::JiangShu>;
	using Weno3Z = WenoScheme<3, WenoWeighting::Z>;
	using Weno5Js = WenoScheme<5, WenoWeighting::JiangShu>;
	using Weno5Z = WenoScheme<5, WenoWeighting::Z>;
	using Weno9Js = WenoScheme<9, WenoWeighting::JiangShu>;
	using Weno9Z = WenoScheme<9, WenoWeighting::Z>;

	template<std::size_t OrderT>
		requires (OrderT == 2 || OrderT == 3 || OrderT == 5)
	struct EnoScheme
	{
		static constexpr std::size_t order = OrderT;
		static constexpr std::size_t ghostCells = OrderT;
	};

	using Eno2 = EnoScheme<2>;
	using Eno3 = EnoScheme<3>;
	using Eno5 = EnoScheme<5>;

	// Pairs an advection discretization with a diffusion discretization (e.g. Weno5Z + Central2 for IMEX).
	template<typename AdvectionSchemeT, typename DiffusionSchemeT>
	struct SplitSpaceScheme
	{
		using AdvectionScheme = AdvectionSchemeT;
		using DiffusionScheme = DiffusionSchemeT;
	};

	template<typename SchemeT>
	struct SpaceSchemeTraits
	{
		using AdvectionScheme = SchemeT;
		using DiffusionScheme = SchemeT;
	};

	template<typename AdvT, typename DiffT>
	struct SpaceSchemeTraits<SplitSpaceScheme<AdvT, DiffT>>
	{
		using AdvectionScheme = AdvT;
		using DiffusionScheme = DiffT;
	};

	template<typename SchemeT>
	inline constexpr bool isWenoScheme = false;

	template<std::size_t OrderT, WenoWeighting WeightingT>
	inline constexpr bool isWenoScheme<WenoScheme<OrderT, WeightingT>> = true;

	template<typename SchemeT>
	inline constexpr bool isMusclScheme = false;

	template<FluxLimiter LimiterT>
	inline constexpr bool isMusclScheme<MusclTvd<LimiterT>> = true;

	template<typename SchemeT>
	inline constexpr bool isEnoScheme = false;

	template<std::size_t OrderT>
	inline constexpr bool isEnoScheme<EnoScheme<OrderT>> = true;
}	 // namespace pde

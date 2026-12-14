#pragma once

#include "Advection.h"
#include "Boundary.h"
#include "PdeSolver/Core/Grid.h"
#include "PdeSolver/Core/Macros.h"
#include "PdeSolver/Problems/AdvectionPde.h"
#include "PdeSolver/Space/AdvectionSchemes.h"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <vector>

namespace pde::host::kernel
{
    // ------------------------------------------------------------------------
    // WENO3 (r = 2, 3rd order) interface reconstruction: Jiang-Shu & Borges-Z
    // ------------------------------------------------------------------------
    template <std::floating_point RealT, WenoWeighting WeightingT>
    [[nodiscard]] PDE_ALWAYS_INLINE constexpr RealT Weno3Reconstruct(const RealT fm1, const RealT f0,
                                                                     const RealT fp1) noexcept
    {
        constexpr auto eps = DefaultWenoEpsilon<RealT, WeightingT>();

        // Ideal linear weights that yield 3rd-order accuracy on smooth solutions.
        constexpr auto d0 = RealT{1.0 / 3.0};
        constexpr auto d1 = RealT{2.0 / 3.0};

        // Candidate 2-point reconstructions at x_{i + 1/2}.
        const auto q0 = RealT{1.5} * f0 - RealT{0.5} * fm1;
        const auto q1 = RealT{0.5} * f0 + RealT{0.5} * fp1;

        // Smoothness indicators measuring variation on each 2-point sub-stencil.
        const auto b0 = (f0 - fm1) * (f0 - fm1);
        const auto b1 = (fp1 - f0) * (fp1 - f0);

        // Compute unnormalized nonlinear weights favoring smoother sub-stencils.
        const auto [a0, a1] = [&]()
        {
            if constexpr (WeightingT == WenoWeighting::JiangShu)
            {
                const auto inv0 = 1 / (eps + b0);
                const auto inv1 = 1 / (eps + b1);
                return std::make_pair(d0 * inv0 * inv0, d1 * inv1 * inv1);
            }
            else
            {
                // Borges WENO-Z uses global smoothness tau3 = |b0 - b1| to preserve accuracy at extrema.
                const auto tau3 = std::abs(b0 - b1);
                const auto r0 = tau3 / (eps + b0);
                const auto r1 = tau3 / (eps + b1);
                return std::make_pair(d0 * (1 + r0 * r0), d1 * (1 + r1 * r1));
            }
        }();

        // Normalized convex combination of the candidate reconstructions.
        return (a0 * q0 + a1 * q1) / (a0 + a1);
    }

    // ------------------------------------------------------------------------
    // WENO5 (r = 3, 5th order) interface reconstruction: Jiang-Shu & Borges-Z
    // ------------------------------------------------------------------------
    template <std::floating_point RealT, WenoWeighting WeightingT>
    [[nodiscard]] PDE_ALWAYS_INLINE constexpr RealT Weno5Reconstruct(const RealT fm2, const RealT fm1, const RealT f0,
                                                                     const RealT fp1, const RealT fp2) noexcept
    {
        constexpr auto eps = DefaultWenoEpsilon<RealT, WeightingT>();
        constexpr auto thirteenOverTwelve = RealT{13.0 / 12.0};
        constexpr auto oneOverFour = RealT{1.0 / 4.0};
        constexpr auto oneOverSix = RealT{1.0 / 6.0};

        // Ideal linear weights that yield 5th-order accuracy on smooth solutions.
        constexpr auto d0 = RealT{0.1};
        constexpr auto d1 = RealT{0.6};
        constexpr auto d2 = RealT{0.3};

        // Candidate 3-point reconstructions at x_{i + 1/2}.
        const auto q0 = (2 * fm2 - 7 * fm1 + 11 * f0) * oneOverSix;
        const auto q1 = (-fm1 + 5 * f0 + 2 * fp1) * oneOverSix;
        const auto q2 = (2 * f0 + 5 * fp1 - fp2) * oneOverSix;

        // Jiang-Shu smoothness indicators combining 1st and 2nd divided differences.
        const auto t0a = fm2 - 2 * fm1 + f0;
        const auto t0b = fm2 - 4 * fm1 + 3 * f0;
        const auto b0 = thirteenOverTwelve * t0a * t0a + oneOverFour * t0b * t0b;

        const auto t1a = fm1 - 2 * f0 + fp1;
        const auto t1b = fm1 - fp1;
        const auto b1 = thirteenOverTwelve * t1a * t1a + oneOverFour * t1b * t1b;

        const auto t2a = f0 - 2 * fp1 + fp2;
        const auto t2b = 3 * f0 - 4 * fp1 + fp2;
        const auto b2 = thirteenOverTwelve * t2a * t2a + oneOverFour * t2b * t2b;

        // Compute unnormalized nonlinear weights favoring smoother sub-stencils.
        const auto [a0, a1, a2] = [&]()
        {
            if constexpr (WeightingT == WenoWeighting::JiangShu)
            {
                const auto inv0 = 1 / (eps + b0);
                const auto inv1 = 1 / (eps + b1);
                const auto inv2 = 1 / (eps + b2);
                return std::make_tuple(d0 * inv0 * inv0, d1 * inv1 * inv1, d2 * inv2 * inv2);
            }
            else
            {
                // Borges WENO-Z uses global smoothness tau5 = |b0 - b2| to preserve accuracy at extrema.
                const auto tau5 = std::abs(b0 - b2);
                const auto r0 = tau5 / (eps + b0);
                const auto r1 = tau5 / (eps + b1);
                const auto r2 = tau5 / (eps + b2);
                return std::make_tuple(d0 * (1 + r0 * r0), d1 * (1 + r1 * r1), d2 * (1 + r2 * r2));
            }
        }();

        // Normalized convex combination of the candidate reconstructions.
        return (a0 * q0 + a1 * q1 + a2 * q2) / (a0 + a1 + a2);
    }

    namespace detail
    {
        template <std::floating_point RealT>
        [[nodiscard]] PDE_ALWAYS_INLINE constexpr RealT Weno9SmoothnessFromDerivs(
            const RealT c1, const RealT c2, const RealT c3, const RealT c4) noexcept
        {
            // Evaluate Balsara & Shu (2000) smoothness indicator from scaled 1st..4th derivatives c1..c4 (h^m f^(m) at xi = 0).
            constexpr auto w2 = RealT{13.0 / 12.0};
            constexpr auto w3 = RealT{1043.0 / 960.0};
            constexpr auto w4 = RealT{87617.0 / 80640.0};
            constexpr auto w13 = RealT{1.0 / 12.0};
            constexpr auto w24 = RealT{7.0 / 80.0};
            return c1 * c1 + w2 * c2 * c2 + w3 * c3 * c3 + w4 * c4 * c4 + w13 * c1 * c3 + w24 * c2 * c4;
        }
    }

    // ------------------------------------------------------------------------
    // WENO9 (r = 5, 9th order, Balsara & Shu 2000): Jiang-Shu & Z weighting
    // ------------------------------------------------------------------------
    template <std::floating_point RealT, WenoWeighting WeightingT>
    [[nodiscard]] PDE_ALWAYS_INLINE constexpr RealT Weno9Reconstruct(const RealT fm4, const RealT fm3, const RealT fm2,
                                                                     const RealT fm1, const RealT f0, const RealT fp1,
                                                                     const RealT fp2, const RealT fp3,
                                                                     const RealT fp4) noexcept
    {
        constexpr auto eps = DefaultWenoEpsilon<RealT, WeightingT>();
        constexpr auto inv60 = RealT{1.0 / 60.0};
        constexpr auto inv12 = RealT{1.0 / 12.0};
        constexpr auto half = RealT{0.5};

        // Ideal linear weights that yield 9th-order accuracy on smooth solutions.
        constexpr auto d0 = RealT{1.0 / 126.0};
        constexpr auto d1 = RealT{20 / 126.0};
        constexpr auto d2 = RealT{60 / 126.0};
        constexpr auto d3 = RealT{40 / 126.0};
        constexpr auto d4 = RealT{5 / 126.0};

        // 5 candidate 5-point reconstructions at i + 1/2
        const auto q0 = (12 * fm4 - 63 * fm3 + 137 * fm2 - 163 * fm1 + 137 * f0) * inv60;
        const auto q1 = (-3 * fm3 + 17 * fm2 - 43 * fm1 + 77 * f0 + 12 * fp1) * inv60;
        const auto q2 = (2 * fm2 - 13 * fm1 + 47 * f0 + 27 * fp1 - 3 * fp2) * inv60;
        const auto q3 = (-3 * fm1 + 27 * f0 + 47 * fp1 - 13 * fp2 + 2 * fp3) * inv60;
        const auto q4 = (12 * f0 + 77 * fp1 - 43 * fp2 + 17 * fp3 - 3 * fp4) * inv60;

        // Exact 1st..4th derivatives at xi = 0 for each 5-point substencil (Balsara & Shu 2000)
        // Stencil 0: {fm4, fm3, fm2, fm1, f0}
        const auto b0 = detail::Weno9SmoothnessFromDerivs(
            (3 * fm4 - 16 * fm3 + 36 * fm2 - 48 * fm1 + 25 * f0) * inv12,
            (11 * fm4 - 56 * fm3 + 114 * fm2 - 104 * fm1 + 35 * f0) * inv12,
            (3 * fm4 - 14 * fm3 + 24 * fm2 - 18 * fm1 + 5 * f0) * half,
            fm4 - 4 * fm3 + 6 * fm2 - 4 * fm1 + f0);

        // Stencil 1: {fm3, fm2, fm1, f0, fp1}
        const auto b1 = detail::Weno9SmoothnessFromDerivs(
            (-fm3 + 6 * fm2 - 18 * fm1 + 10 * f0 + 3 * fp1) * inv12,
            (-fm3 + 4 * fm2 + 6 * fm1 - 20 * f0 + 11 * fp1) * inv12,
            (fm3 - 6 * fm2 + 12 * fm1 - 10 * f0 + 3 * fp1) * half,
            fm3 - 4 * fm2 + 6 * fm1 - 4 * f0 + fp1);

        // Stencil 2: {fm2, fm1, f0, fp1, fp2}
        const auto b2 = detail::Weno9SmoothnessFromDerivs(
            (fm2 - 8 * fm1 + 8 * fp1 - fp2) * inv12,
            (-fm2 + 16 * fm1 - 30 * f0 + 16 * fp1 - fp2) * inv12,
            (-fm2 + 2 * fm1 - 2 * fp1 + fp2) * half,
            fm2 - 4 * fm1 + 6 * f0 - 4 * fp1 + fp2);

        // Stencil 3: {fm1, f0, fp1, fp2, fp3}
        const auto b3 = detail::Weno9SmoothnessFromDerivs(
            (-3 * fm1 - 10 * f0 + 18 * fp1 - 6 * fp2 + fp3) * inv12,
            (11 * fm1 - 20 * f0 + 6 * fp1 + 4 * fp2 - fp3) * inv12,
            (-3 * fm1 + 10 * f0 - 12 * fp1 + 6 * fp2 - fp3) * half,
            fm1 - 4 * f0 + 6 * fp1 - 4 * fp2 + fp3);

        // Stencil 4: {f0, fp1, fp2, fp3, fp4}
        const auto b4 = detail::Weno9SmoothnessFromDerivs(
            (-25 * f0 + 48 * fp1 - 36 * fp2 + 16 * fp3 - 3 * fp4) * inv12,
            (35 * f0 - 104 * fp1 + 114 * fp2 - 56 * fp3 + 11 * fp4) * inv12,
            (-5 * f0 + 18 * fp1 - 24 * fp2 + 14 * fp3 - 3 * fp4) * half,
            f0 - 4 * fp1 + 6 * fp2 - 4 * fp3 + fp4);

        // Compute unnormalized nonlinear weights favoring smoother sub-stencils.
        const auto [a0, a1, a2, a3, a4] = [&]()
        {
            if constexpr (WeightingT == WenoWeighting::JiangShu)
            {
                const auto invB0 = 1 / (eps + b0);
                const auto invB1 = 1 / (eps + b1);
                const auto invB2 = 1 / (eps + b2);
                const auto invB3 = 1 / (eps + b3);
                const auto invB4 = 1 / (eps + b4);
                return std::make_tuple(d0 * invB0 * invB0,
                                       d1 * invB1 * invB1,
                                       d2 * invB2 * invB2,
                                       d3 * invB3 * invB3,
                                       d4 * invB4 * invB4);
            }
            else
            {
                // WENO-Z uses global smoothness tau9 to preserve accuracy at extrema while detecting centered shocks.
                const auto tau9 = std::abs(b0 - b4) + std::abs(b1 - b3) + std::abs(b0 - 2 * b2 + b4);
                constexpr auto maxRatio = std::is_same_v<RealT, float> ? RealT { 1e12f } : RealT { 1e100 };
                const auto r0 = std::min(tau9 / (eps + b0), maxRatio);
                const auto r1 = std::min(tau9 / (eps + b1), maxRatio);
                const auto r2 = std::min(tau9 / (eps + b2), maxRatio);
                const auto r3 = std::min(tau9 / (eps + b3), maxRatio);
                const auto r4 = std::min(tau9 / (eps + b4), maxRatio);
                return std::make_tuple(d0 * (1 + r0 * r0),
                                       d1 * (1 + r1 * r1),
                                       d2 * (1 + r2 * r2),
                                       d3 * (1 + r3 * r3),
                                       d4 * (1 + r4 * r4));
            }
        }();

        // Normalized convex combination of the candidate reconstructions.
        return (a0 * q0 + a1 * q1 + a2 * q2 + a3 * q3 + a4 * q4) / (a0 + a1 + a2 + a3 + a4);
    }

    // Unified 1D WENO3 / WENO5 / WENO9 conservative flux derivative RHS: rhs_i = -(f_{i+1/2} - f_{i-1/2}) / h.
    // Uses Lax-Friedrichs flux splitting for Burgers and exact upwind flux for Linear advection.
    // uPadded has ghost = (OrderT + 1) / 2 cells per side (2 for WENO3, 3 for WENO5, 5 for WENO9).
    template <std::floating_point RealT, std::size_t OrderT, WenoWeighting WeightingT = WenoWeighting::Z,
                                         AdvectionFluxType FluxTypeT = AdvectionFluxType::Linear,
                                         bool AccumulateT = false>
        requires (OrderT == 3 || OrderT == 5 || OrderT == 9)
    inline void WenoFluxDerivative1D(RealT* const __restrict rhs, const std::size_t strideOut,
                                     const RealT* const __restrict uPadded, const std::size_t n, const RealT h,
                                     const RealT velocity) noexcept
    {
        PDE_ASSUME(rhs != nullptr && uPadded != nullptr && n >= 2 && h > 0);
        // Sub-stencil width r = (OrderT + 1) / 2 equals the stencil reach past each boundary (f_{-r} and f_{n-1+r}).
        constexpr auto ghost = (OrderT + 1) / 2;
        constexpr auto totalGhost = 2 * ghost;

        const auto invH = 1 / h;

        // Max wave speed alpha for Lax-Friedrichs splitting in nonlinear Burgers
        RealT alpha = std::abs(velocity);
        if constexpr (FluxTypeT == AdvectionFluxType::Burgers)
        {
            RealT maxAbsU = 0;
            for (std::size_t i = 0; i < n + totalGhost; ++i)
                maxAbsU = std::max(maxAbsU, std::abs(uPadded[i]));
            alpha = static_cast<RealT>(1.1) * std::abs(velocity) * maxAbsU;
        }

        const auto fPlus = [&](const std::size_t idx) PDE_NOEXCEPT_ALWAYS_INLINE -> RealT
        {
            const auto ui = uPadded[idx];
            if constexpr (FluxTypeT == AdvectionFluxType::Linear)
                return velocity * ui;
            else
                return RealT{0.5} * (EvalFlux<RealT, FluxTypeT>(ui, velocity) + alpha * ui);
        };

        const auto fMinus = [&](const std::size_t idx) PDE_NOEXCEPT_ALWAYS_INLINE -> RealT
        {
            const auto ui = uPadded[idx];
            if constexpr (FluxTypeT == AdvectionFluxType::Linear)
                return velocity * ui;
            else
                return RealT{0.5} * (EvalFlux<RealT, FluxTypeT>(ui, velocity) - alpha * ui);
        };

        // Reconstruct positive (left-biased) and negative (mirrored right-biased) interface fluxes at interface i (0..n).
        const auto reconstructPlus = [&](const std::size_t i) PDE_NOEXCEPT_ALWAYS_INLINE -> RealT
        {
            const auto center = i + ghost - 1;
            if constexpr (OrderT == 3)
                return Weno3Reconstruct<RealT, WeightingT>(fPlus(center - 1), fPlus(center), fPlus(center + 1));
            else if constexpr (OrderT == 5)
                return Weno5Reconstruct<RealT, WeightingT>(fPlus(center - 2), fPlus(center - 1), fPlus(center), fPlus(center + 1),
                                                           fPlus(center + 2));
            else
                return Weno9Reconstruct<RealT, WeightingT>(fPlus(center - 4), fPlus(center - 3), fPlus(center - 2), fPlus(center - 1),
                                                           fPlus(center), fPlus(center + 1), fPlus(center + 2), fPlus(center + 3),
                                                           fPlus(center + 4));
        };

        const auto reconstructMinus = [&](const std::size_t i) PDE_NOEXCEPT_ALWAYS_INLINE -> RealT
        {
            const auto center = i + ghost - 1;
            if constexpr (OrderT == 3)
                return Weno3Reconstruct<RealT, WeightingT>(fMinus(center + 2), fMinus(center + 1), fMinus(center));
            else if constexpr (OrderT == 5)
                return Weno5Reconstruct<RealT, WeightingT>(fMinus(center + 3), fMinus(center + 2), fMinus(center + 1), fMinus(center),
                                                           fMinus(center - 1));
            else
                return Weno9Reconstruct<RealT, WeightingT>(fMinus(center + 5), fMinus(center + 4), fMinus(center + 3), fMinus(center + 2),
                                                           fMinus(center + 1), fMinus(center), fMinus(center - 1), fMinus(center - 2),
                                                           fMinus(center - 3));
        };

        // Numerical flux at the cell interface i (0..n) between uPadded[i + ghost - 1] and uPadded[i + ghost].
        const auto interfaceFlux = [&](const std::size_t i) PDE_NOEXCEPT_ALWAYS_INLINE -> RealT
        {
            if constexpr (FluxTypeT == AdvectionFluxType::Linear)
                return (velocity >= 0) ? reconstructPlus(i) : reconstructMinus(i);
            else
                return reconstructPlus(i) + reconstructMinus(i);
        };

        RealT fLeft = interfaceFlux(0);
        for (std::size_t i = 0; i < n; ++i)
        {
            const auto fRight = interfaceFlux(i + 1);
            const auto val = -(fRight - fLeft) * invH;
            if constexpr (AccumulateT)
                rhs[i * strideOut] += val;
            else
                rhs[i * strideOut] = val;
            fLeft = fRight;
        }
    }
} // namespace pde::host::kernel

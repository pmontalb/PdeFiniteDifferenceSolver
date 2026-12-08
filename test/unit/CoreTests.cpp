#include <PdeSolver/PdeSolver.h>

#include <gtest/gtest.h>

#include <cmath>
#include <vector>

namespace
{
	template<std::floating_point RealT>
	[[nodiscard]] consteval RealT TestTol() noexcept
	{
		if constexpr (std::is_same_v<RealT, float>)
			return 1e-4f;
		else
			return 1e-12;
	}

	template<typename RealT>
	class CoreTypedTests: public ::testing::Test
	{
	};

	using FloatingPointTypes = ::testing::Types<float, double>;
	TYPED_TEST_SUITE(CoreTypedTests, FloatingPointTypes);

	TYPED_TEST(CoreTypedTests, GridUniform1D2D3D)
	{
		using Real = TypeParam;
		constexpr Real tol = TestTol<Real>();

		const auto g1 = pde::Grid1D<Real>::Uniform({ .min = Real { -2 }, .max = Real { 2 }, .count = 5 });
		EXPECT_EQ(g1.Count(0), 5U);
		EXPECT_EQ(g1.TotalPoints(), 5U);
		EXPECT_NEAR(g1.MinSpacing(), Real { 1 }, tol);
		EXPECT_NEAR(g1.Coordinates(0).front(), Real { -2 }, tol);
		EXPECT_NEAR(g1.Coordinates(0).back(), Real { 2 }, tol);

		const auto g2 = pde::Grid2D<Real>::Uniform({ .min = Real { 0 }, .max = Real { 1 }, .count = 11 }, { .min = Real { -1 }, .max = Real { 1 }, .count = 21 });
		EXPECT_EQ(g2.Count(0), 11U);
		EXPECT_EQ(g2.Count(1), 21U);
		EXPECT_EQ(g2.TotalPoints(), 231U);
		EXPECT_NEAR(g2.MinSpacing(), static_cast<Real>(0.1), tol);

		const auto g3 = pde::Grid3D<Real>::Uniform({ .min = Real { 0 }, .max = Real { 1 }, .count = 3 }, { .min = Real { 0 }, .max = Real { 2 }, .count = 5 },
												   { .min = Real { 0 }, .max = Real { 4 }, .count = 9 });
		EXPECT_EQ(g3.TotalPoints(), 135U);
		EXPECT_NEAR(g3.MinSpacing(), static_cast<Real>(0.5), tol);
	}

	TYPED_TEST(CoreTypedTests, GridNonUniform)
	{
		using Real = TypeParam;
		constexpr Real tol = TestTol<Real>();

		const auto grid = pde::Grid1D<Real>::FromCoordinates({ std::vector<Real> { Real { 0 }, static_cast<Real>(0.1), static_cast<Real>(0.4), Real { 1 } } });
		EXPECT_EQ(grid.Count(0), 4U);
		EXPECT_NEAR(grid.MinSpacing(0), static_cast<Real>(0.1), tol);
		EXPECT_NEAR(grid.MaxSpacing(0), static_cast<Real>(0.6), tol);
		ASSERT_EQ(grid.Spacings(0).size(), 3U);
		EXPECT_NEAR(grid.Spacings(0)[1], static_cast<Real>(0.3), tol);
	}

	TYPED_TEST(CoreTypedTests, TimeGridUniformAndNonUniform)
	{
		using Real = TypeParam;
		constexpr Real tol = TestTol<Real>();

		const auto uniform = pde::TimeGrid<Real>::Uniform(Real { 0 }, Real { 1 }, 4);
		EXPECT_EQ(uniform.NumSteps(), 4U);
		EXPECT_EQ(uniform.NumPoints(), 5U);
		EXPECT_NEAR(uniform.StepSize(0), static_cast<Real>(0.25), tol);
		EXPECT_NEAR(uniform.EndTime(), Real { 1 }, tol);

		const auto nonUniform = pde::TimeGrid<Real>::FromTimes({ Real { 0 }, static_cast<Real>(0.05), static_cast<Real>(0.2), Real { 1 } });
		EXPECT_EQ(nonUniform.NumSteps(), 3U);
		EXPECT_NEAR(nonUniform.StepSize(0), static_cast<Real>(0.05), tol);
		EXPECT_NEAR(nonUniform.StepSize(1), static_cast<Real>(0.15), tol);
		EXPECT_NEAR(nonUniform.StepSize(2), static_cast<Real>(0.80), tol);
	}

	TYPED_TEST(CoreTypedTests, BoundarySet)
	{
		using Real = TypeParam;
		const auto periodic2d = pde::BoundarySet2D<Real>::Periodic();
		EXPECT_TRUE(periodic2d.IsAxisPeriodic(0));
		EXPECT_TRUE(periodic2d.IsAxisPeriodic(1));

		const auto dirichlet3d = pde::BoundarySet3D<Real>::All(pde::BoundaryCondition<Real>::Dirichlet(static_cast<Real>(2.5)));
		EXPECT_FALSE(dirichlet3d.IsAxisPeriodic(0));
		EXPECT_EQ(dirichlet3d.High(2).type, pde::BoundaryType::Dirichlet);
		EXPECT_EQ(dirichlet3d.Low(1).value, static_cast<Real>(2.5));

		Real fluxVal = static_cast<Real>(1.5);
		const auto neumann = pde::BoundaryCondition<Real>::Neumann(fluxVal);
		EXPECT_EQ(neumann.type, pde::BoundaryType::Neumann);
		EXPECT_EQ(neumann.value, fluxVal);

		Real robinA = static_cast<Real>(2);
		const auto robin = pde::BoundaryCondition<Real>::Robin(robinA, static_cast<Real>(3), static_cast<Real>(4));
		EXPECT_EQ(robin.type, pde::BoundaryType::Robin);
		EXPECT_EQ(robin.alpha, robinA);
		EXPECT_EQ(robin.beta, static_cast<Real>(3));
		EXPECT_EQ(robin.value, static_cast<Real>(4));

		auto outflow = pde::BoundaryCondition<Real>::Outflow();
		EXPECT_EQ(outflow.type, pde::BoundaryType::Outflow);

		const auto periodic = pde::BoundaryCondition<Real>::Periodic();
		EXPECT_EQ(periodic.type, pde::BoundaryType::Periodic);
	}

	TYPED_TEST(CoreTypedTests, FieldFactoriesAndDiagnostics)
	{
		using Real = TypeParam;
		constexpr auto provider = la::host::defaultHostDomain;
		constexpr Real tol = TestTol<Real>();

		const auto g1 = pde::Grid1D<Real>::Uniform({ .min = Real { 0 }, .max = Real { 1 }, .count = 11 });
		const auto u1 = pde::MakeField<provider>(g1, [](const Real x) { return x * x; });
		const auto z1 = pde::MakeZeroField<provider>(g1);
		EXPECT_EQ(u1.Size(), 11U);
		EXPECT_NEAR(u1[5], static_cast<Real>(0.25), tol);
		EXPECT_NEAR(pde::LInfError(u1.View(), z1.View()), Real { 1 }, tol);
		EXPECT_GT(pde::L2Error(u1.View(), z1.View(), g1), Real { 0 });
		EXPECT_GT(pde::L1Error(u1.View(), z1.View(), g1), Real { 0 });

		const auto g2 = pde::Grid2D<Real>::Uniform({ .min = Real { 0 }, .max = Real { 1 }, .count = 5 }, { .min = Real { 0 }, .max = Real { 1 }, .count = 5 });
		const auto u2 = pde::MakeField<provider>(g2, [](const Real x, const Real y) { return x + y; });
		EXPECT_NEAR(u2(4, 4), Real { 2 }, tol);

		const auto g3 = pde::Grid3D<Real>::Uniform({ .min = Real { 0 }, .max = Real { 1 }, .count = 3 }, { .min = Real { 0 }, .max = Real { 1 }, .count = 3 },
												   { .min = Real { 0 }, .max = Real { 1 }, .count = 3 });
		const auto u3 = pde::MakeField<provider>(g3, [](const Real x, const Real y, const Real z) { return x + y + z; });
		EXPECT_NEAR(u3(2, 2, 2), Real { 3 }, tol);

		EXPECT_NEAR(pde::CflNumber(g1, std::array<Real, 1> { Real { 2 } }, static_cast<Real>(0.05)), Real { 1 }, tol);
		EXPECT_NEAR(pde::DiffusionNumber(g1, static_cast<Real>(0.1), static_cast<Real>(0.01)), static_cast<Real>(0.1), tol);
		EXPECT_NEAR(pde::PecletNumber(g1, std::array<Real, 1> { Real { 2 } }, static_cast<Real>(0.5)), static_cast<Real>(0.4), tol);

		// Contiguous 2D/3D PackFieldToVector & UnpackVectorToField
		const auto g2c = pde::Grid2D<Real>::Uniform({ .min = Real { 0 }, .max = Real { 1 }, .count = 8 }, { .min = Real { 0 }, .max = Real { 1 }, .count = 4 });
		const auto u2c = pde::MakeField<provider>(g2c, [](const Real x, const Real y) { return x + Real { 2 } * y; });
		la::Vector<Real, provider> packed2(32);
		pde::PackFieldToVector<2, Real, provider>(packed2.View(), u2c);
		auto u2cOut = pde::MakeZeroField<provider>(g2c);
		pde::UnpackVectorToField<2, Real, provider>(u2cOut, packed2.View());
		EXPECT_LT(pde::LInfError(u2cOut, u2c), tol);
	}
}	 // namespace

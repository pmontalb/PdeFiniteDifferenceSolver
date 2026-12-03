#include "DispatchHelpers.h"

namespace viewer
{
	std::function<void(double)> BuildStepper2D(const StepperParams2D& params, la::Matrix<double, hostProvider>& u, la::Matrix<double, hostProvider>& v)
	{
		if (params.pdeKind == PdeKind::Heat)
		{
			if (params.spaceKind == SpaceKind::Central4)
			{
				const pde::ParabolicPde2D<double, hostProvider> prob { .grid = params.grid, .diffusion = params.diffusion, .bc = params.bc };
				return DispatchExplicitTime<decltype(prob), pde::Central4>(params.timeKind, prob, u, v);
			}
			const pde::AdvectionDiffusionPde2D<double, hostProvider> prob {
				.grid = params.grid,
				.velocity = { 0.0, 0.0 },
				.diffusion = params.diffusion,
				.bc = params.bc
			};
			return DispatchImplicitOrAdiTime<decltype(prob), pde::Central2>(params.timeKind, prob, u, v);
		}
		if (params.pdeKind == PdeKind::LinearAdvection)
		{
			const pde::AdvectionPde2D<double, hostProvider, pde::AdvectionFluxType::Linear> prob {
				.grid = params.grid,
				.velocity = { params.velX, params.velY },
				.bc = params.bc
			};
			return DispatchAdvectionSpace(params.spaceKind, params.timeKind, prob, u, v);
		}
		if (params.pdeKind == PdeKind::Burgers)
		{
			const pde::AdvectionPde2D<double, hostProvider, pde::AdvectionFluxType::Burgers> prob {
				.grid = params.grid,
				.velocity = { params.velX, params.velY },
				.bc = params.bc
			};
			return DispatchAdvectionSpace(params.spaceKind, params.timeKind, prob, u, v);
		}
		if (params.pdeKind == PdeKind::Wave)
		{
			const pde::WavePde2D<double, hostProvider> prob { .grid = params.grid, .waveSpeed = params.waveSpeed, .bc = params.bc };
			return DispatchWave(params.spaceKind, params.timeKind, prob, u, v);
		}
		const pde::AdvectionDiffusionPde2D<double, hostProvider> prob {
			.grid = params.grid,
			.velocity = { params.velX, params.velY },
			.diffusion = params.diffusion,
			.bc = params.bc
		};
		return DispatchAdvDiff(params.spaceKind, params.timeKind, prob, u, v);
	}
}	 // namespace viewer

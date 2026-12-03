#include "DispatchHelpers.h"

namespace viewer
{
	std::function<void(double)> BuildStepper3D(const StepperParams3D& params, la::Tensor<double, hostProvider, la::TensorLayout::RowColSlice>& u,
											   la::Tensor<double, hostProvider, la::TensorLayout::RowColSlice>& dummyV)
	{
		const pde::ParabolicPde3D<double, hostProvider> prob { .grid = params.grid, .diffusion = params.diffusion, .bc = params.bc };
		if (params.timeKind == TimeKind::DouglasRachfordAdi)
			return MakeStepper<decltype(prob), pde::Central2, pde::DouglasRachfordAdi>(prob, u, dummyV);
		if (params.timeKind == TimeKind::HundsdorferVerwerAdi)
			return MakeStepper<decltype(prob), pde::Central2, pde::HundsdorferVerwerAdi>(prob, u, dummyV);
		return MakeStepper<decltype(prob), pde::Central2, pde::Rk4>(prob, u, dummyV);
	}
}	 // namespace viewer

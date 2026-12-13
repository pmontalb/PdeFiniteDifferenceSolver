add_library(PdeSolver INTERFACE)
add_library(PdeSolver::PdeSolver ALIAS PdeSolver)

target_include_directories(PdeSolver INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/..")
target_link_libraries(PdeSolver INTERFACE LinearAlgebra)

if (PDE_USE_CUDA)
	add_library(PdeSolverCudaKernels STATIC
			Kernels/Device/Adi.cu
			Kernels/Device/Diffusion.cu
			Kernels/Device/Advection.cu
			Kernels/Device/Eno.cu
			Kernels/Device/Weno.cu
			Kernels/Device/SpaceTime.cu
	)
	target_include_directories(PdeSolverCudaKernels PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/..")
	target_link_libraries(PdeSolverCudaKernels PUBLIC LinearAlgebra)
	target_compile_definitions(PdeSolverCudaKernels PUBLIC PDE_USE_CUDA)
	target_compile_definitions(PdeSolverCudaKernels PRIVATE
			$<$<CONFIG:Debug>:_GLIBCXX_DEBUG _GLIBCXX_DEBUG_PEDANTIC>
	)
	set_target_properties(PdeSolverCudaKernels PROPERTIES
			CUDA_STANDARD 20
			CUDA_STANDARD_REQUIRED ON
			CUDA_SEPARABLE_COMPILATION OFF
	)
	target_link_libraries(PdeSolver INTERFACE PdeSolverCudaKernels)
	target_compile_definitions(PdeSolver INTERFACE PDE_USE_CUDA)
endif ()

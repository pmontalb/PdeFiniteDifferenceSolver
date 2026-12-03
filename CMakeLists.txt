include_guard()

cmake_minimum_required(VERSION 3.28)
project(PdeFiniteDifferenceSolver VERSION 2.0.0 LANGUAGES C CXX)

if (LANGUAGES_USE_CUDA)
	set(_pde_default_cuda ON)
else ()
	set(_pde_default_cuda OFF)
endif ()

option(PDE_USE_CUDA "Enable CUDA kernels and cuBLAS/cuSPARSE backend" ${_pde_default_cuda})
option(PDE_USE_IMVIS "Enable ImVis interactive visualization integration" ON)
option(PDE_BUILD_APPS "Build PdeViewer and PdeCli applications" ON)

if (PDE_USE_CUDA)
	set(LANGUAGES_USE_CUDA ON)
	set(LA_USE_CUDA ON CACHE BOOL "" FORCE)
	set(IMVIS_USE_CUDA ON CACHE BOOL "" FORCE)
else ()
	set(LA_USE_CUDA OFF CACHE BOOL "" FORCE)
	set(IMVIS_USE_CUDA OFF CACHE BOOL "" FORCE)
endif ()

include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/All.cmake)

add_subdirectory(submodules/LinearAlgebra EXCLUDE_FROM_ALL)

set(_pde_has_imvis OFF)
if (PDE_USE_IMVIS)
	set(IMVIS_USE_LINEAR_ALGEBRA ON CACHE BOOL "" FORCE)
	set(IMVIS_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
	add_subdirectory(submodules/imvis EXCLUDE_FROM_ALL)
	set(_pde_has_imvis ON)
endif ()

add_subdirectory(PdeSolver)

if (PROJECT_IS_TOP_LEVEL)
	if (PDE_BUILD_APPS)
		add_subdirectory(apps)
	endif ()
	if (CMAKE_TESTING_ENABLED)
		add_subdirectory(test/unit)
	endif ()
endif ()

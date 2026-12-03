find_package(Threads REQUIRED)
find_package(GTest QUIET)

if (NOT TARGET GTest::gtest_main)
	set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
	set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
	add_subdirectory("${CMAKE_SOURCE_DIR}/submodules/imvis/submodules/googletest" "${CMAKE_BINARY_DIR}/googletest" EXCLUDE_FROM_ALL)
endif ()

create_test(
		NAME CoreTests
		SOURCES CoreTests.cpp
		DEPENDENCIES PdeSolver
		SYSTEM_DEPENDENCIES GTest::gtest_main
)

create_test(
		NAME SpaceKernelTests
		SOURCES SpaceKernelTests.cpp
		DEPENDENCIES PdeSolver
		SYSTEM_DEPENDENCIES GTest::gtest_main
)

create_test(
		NAME SolverTests
		SOURCES SolverTests.cpp
		DEPENDENCIES PdeSolver
		SYSTEM_DEPENDENCIES GTest::gtest_main
)

if (PDE_USE_CUDA)
	create_test(
			NAME CudaParityTests
			SOURCES CudaParityTests.cpp
			DEPENDENCIES PdeSolver
			SYSTEM_DEPENDENCIES GTest::gtest_main
	)
endif ()

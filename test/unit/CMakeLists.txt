find_package(Threads REQUIRED)
find_package(GTest QUIET)

if (NOT TARGET GTest::gtest_main)
	if (EXISTS "${CMAKE_SOURCE_DIR}/submodules/googletest/CMakeLists.txt")
		set(_pde_gtest_dir "${CMAKE_SOURCE_DIR}/submodules/googletest")
	elseif (_pde_imvis_dir AND EXISTS "${_pde_imvis_dir}/submodules/googletest/CMakeLists.txt")
		set(_pde_gtest_dir "${_pde_imvis_dir}/submodules/googletest")
	endif ()

	if (_pde_gtest_dir)
		set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
		set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
		add_subdirectory("${_pde_gtest_dir}" "${CMAKE_BINARY_DIR}/googletest" EXCLUDE_FROM_ALL)
	else ()
		find_gtest()
	endif ()
endif ()

create_test(
		NAME CoreTests
		SOURCES CoreTests.cpp
		DEPENDENCIES PdeSolver
		SYSTEM_DEPENDENCIES GTest::gtest_main
)

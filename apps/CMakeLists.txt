create_executable(
	NAME PdeCli
	SOURCES
		PdeCli/Main.cpp
	DEPENDENCIES
		PRIVATE PdeSolver
)

if (PDE_USE_IMVIS AND TARGET ImVis)
	create_executable(
		NAME PdeViewer
		SOURCES
			PdeViewer/Main.cpp
			PdeViewer/Dispatch1D.cpp
			PdeViewer/Dispatch2D.cpp
			PdeViewer/Dispatch3D.cpp
			PdeViewer/ConvergenceStudy.cpp
		DEPENDENCIES
			PRIVATE PdeSolver ImVis
	)
endif ()

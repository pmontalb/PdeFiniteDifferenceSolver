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
		DEPENDENCIES
			PRIVATE PdeSolver ImVis
	)
endif ()

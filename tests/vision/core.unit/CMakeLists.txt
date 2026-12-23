include_guard(GLOBAL)

set(targetName visionCore.unit)

add_executable(${targetName}
  "${CMAKE_CURRENT_LIST_DIR}/syntheticBoard.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/boardFinder.gtest.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/boardLattice.gtest.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/gridFinder.gtest.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/stoneClassifier.gtest.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/stoneFinder.gtest.cpp"
)

# The board lattice is private to the vision core library.
target_include_directories(${targetName}
    PRIVATE
        "${CMAKE_SOURCE_DIR}/src/vision/core/src"
)

target_link_libraries(${targetName}
    PRIVATE
        tengen::vision::core
        GTest::gtest_main
)
set_target_properties(${targetName}
    PROPERTIES
        FOLDER "${IDE_FOLDER_TESTS}/vision"
)

# Setup project settings
set_target_configuration(${targetName} Config::Default)
set_output_directory(${targetName})
tengen_copy_runtime_dlls(${targetName})

# Add tests
include(GoogleTest)
gtest_discover_tests(${targetName})

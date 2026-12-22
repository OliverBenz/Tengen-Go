include_guard(GLOBAL)

set(targetName gameEngine.unit)

add_executable(${targetName}
    "${CMAKE_CURRENT_LIST_DIR}/gnuGo.gtest.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/kataGo.gtest.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/gtp.gtest.cpp"
)

# The GTP parsers are private to the engine library.
target_include_directories(${targetName}
    PRIVATE
        "${CMAKE_SOURCE_DIR}/src/game/engine/src"
)

# Link to required libraries
target_link_libraries(${targetName}
    PRIVATE
        tengen::game::engine
        GTest::gtest_main
)

set_target_properties(${targetName}
     PROPERTIES
         FOLDER "${IDE_FOLDER_TESTS}/game"
)

# Setup project settings
set_target_configuration(${targetName} Config::Default)
set_output_directory(${targetName})

# Add tests
include(GoogleTest)
gtest_discover_tests(${targetName})

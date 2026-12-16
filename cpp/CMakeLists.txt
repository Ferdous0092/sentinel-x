# SENTINEL-X C++ core (v0.3). Build from the repository root:
#   cmake -S cpp -B build/cpp -G Ninja -DCMAKE_BUILD_TYPE=Release
#   cmake --build build/cpp
#   ctest --test-dir build/cpp --output-on-failure
cmake_minimum_required(VERSION 3.22)
project(sentinel_cpp VERSION 0.3.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)  # for editors (clangd, VS Code)

find_package(Eigen3 REQUIRED NO_MODULE)  # 3.4 on Ubuntu 24.04; newer on 26.04

# The library: everything the tracker needs, no I/O, no main().
add_library(sentinel
  src/ekf.cpp
)
target_include_directories(sentinel PUBLIC include)
target_link_libraries(sentinel PUBLIC Eigen3::Eigen)
target_compile_options(sentinel PRIVATE -Wall -Wextra -Wpedantic -Werror)

# Tests (GoogleTest, the C++ counterpart of pytest).
enable_testing()
find_package(GTest REQUIRED)
add_executable(sentinel_tests
  tests/test_ekf.cpp
)
target_link_libraries(sentinel_tests PRIVATE sentinel GTest::gtest_main)
target_compile_options(sentinel_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
include(GoogleTest)
gtest_discover_tests(sentinel_tests)

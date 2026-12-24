# C++17 port of the step-7 tracking loop (steps/08_realtime_cpp).
# Build (quote the paths: they may contain spaces):
#   cmake -S "<repo>/cpp" -B "<repo>/cpp/build" && cmake --build "<repo>/cpp/build" -j
cmake_minimum_required(VERSION 3.16)
project(rt_tracking CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Threads REQUIRED)

# Header-only core + vendored Eigen 3.4.0 (third_party/eigen/SOURCE.txt).
add_library(rt_core INTERFACE)
target_include_directories(rt_core INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_include_directories(rt_core SYSTEM INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/third_party/eigen")
# -ffp-contract=off: no fused multiply-add, so the arithmetic is the plain IEEE one NumPy does
# (the replay test compares with the Python to 1e-9; FMA would only add 1e-16-level noise, but
# keeping it off makes any difference a real one).
target_compile_options(rt_core INTERFACE -Wall -Wextra -ffp-contract=off)
target_link_libraries(rt_core INTERFACE Threads::Threads)

add_library(rt_alloc_counter STATIC src/alloc_counter.cpp)
target_link_libraries(rt_alloc_counter PUBLIC rt_core)

add_executable(rt_tests tests/rt_tests.cpp)
target_link_libraries(rt_tests PRIVATE rt_core rt_alloc_counter)
target_compile_options(rt_tests PRIVATE -UNDEBUG)                     # assert() and eigen_assert stay on
target_compile_definitions(rt_tests PRIVATE EIGEN_RUNTIME_NO_MALLOC)  # Eigen asserts on any heap use

add_executable(rt_replay src/rt_replay.cpp)
target_link_libraries(rt_replay PRIVATE rt_core rt_alloc_counter)

add_executable(rt_loop src/rt_loop.cpp)
target_link_libraries(rt_loop PRIVATE rt_core rt_alloc_counter)

# Optional: ThreadSanitizer on the SPSC ring. Not in "all", so a toolchain without TSan
# never breaks the main build; build it with --target spsc_tsan.
add_executable(spsc_tsan EXCLUDE_FROM_ALL tests/spsc_stress.cpp)
target_include_directories(spsc_tsan PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_options(spsc_tsan PRIVATE -fsanitize=thread -O1 -g)
target_link_options(spsc_tsan PRIVATE -fsanitize=thread)
target_link_libraries(spsc_tsan PRIVATE Threads::Threads)

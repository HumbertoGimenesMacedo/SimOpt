cmake_minimum_required(VERSION 3.20)
project(SimOpt VERSION 2.0.0 LANGUAGES CXX
        DESCRIPTION "Inexact first-order methods for PDE/ODE-constrained optimization (ARTEA + IGDM-D)")

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

option(SIMOPT_BUILD_TESTS "Build the test suite" ON)
option(SIMOPT_BUILD_APP "Build the simopt command-line program (needs nlohmann_json)" ON)
option(SIMOPT_BUILD_BENCH "Build the solver micro-benchmark" ON)
option(SIMOPT_NATIVE "Optimize for the build machine (-march=native); never for distributed binaries" OFF)
set(SIMOPT_ARCH "" CACHE STRING
    "Target ISA for binaries run on other machines, e.g. x86-64-v3 (AVX2 + FMA); empty = compiler default")
option(SIMOPT_LTO "Link-time optimization" ON)
option(SIMOPT_SANITIZE "AddressSanitizer + UBSan (debug builds)" OFF)

# ---- dependencies: header-only, found on the system or fetched ----
include(FetchContent)
if(SIMOPT_BUILD_APP)
  find_package(nlohmann_json 3.10 QUIET)
  if(NOT nlohmann_json_FOUND)
    FetchContent_Declare(json URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz)
    FetchContent_MakeAvailable(json)
  endif()
endif()

# ---- version / build information recorded in every run.json ----
find_package(Git QUIET)
set(SIMOPT_GIT_COMMIT "unknown")
if(GIT_FOUND)
  execute_process(COMMAND ${GIT_EXECUTABLE} rev-parse --short=12 HEAD
                  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
                  OUTPUT_VARIABLE SIMOPT_GIT_COMMIT OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
  execute_process(COMMAND ${GIT_EXECUTABLE} diff --quiet HEAD -- src include apps
                  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR} RESULT_VARIABLE _dirty ERROR_QUIET)
  if(_dirty)
    set(SIMOPT_GIT_COMMIT "${SIMOPT_GIT_COMMIT}-dirty")
  endif()
endif()
string(TOUPPER "${CMAKE_BUILD_TYPE}" _bt)
set(SIMOPT_CXX_FLAGS_ALL "${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_${_bt}}")
configure_file(cmake/version.hpp.in ${CMAKE_CURRENT_BINARY_DIR}/generated/simopt/version.hpp @ONLY)

# ---- common flags ----
add_library(simopt_options INTERFACE)
target_compile_features(simopt_options INTERFACE cxx_std_23)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(simopt_options INTERFACE -Wall -Wextra -Wpedantic -Wshadow -fno-math-errno)
  # never -ffast-math: it breaks NaN/Inf handling and bitwise reproducibility
  if(SIMOPT_NATIVE)
    target_compile_options(simopt_options INTERFACE -march=native)
  elseif(SIMOPT_ARCH)
    target_compile_options(simopt_options INTERFACE -march=${SIMOPT_ARCH})
  endif()
  if(SIMOPT_SANITIZE)
    target_compile_options(simopt_options INTERFACE -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(simopt_options INTERFACE -fsanitize=address,undefined)
  endif()
elseif(MSVC)
  target_compile_options(simopt_options INTERFACE /W4 /permissive- /fp:precise)
endif()
if(WIN32)
  target_compile_definitions(simopt_options INTERFACE _USE_MATH_DEFINES NOMINMAX)
endif()

# std::print: some libstdc++ builds (MinGW-w64) keep its terminal support in libstdc++exp
include(CheckCXXSourceCompiles)
set(_print_src "#include <print>\nint main() { std::println(\"{}\", 1); }")
set(CMAKE_REQUIRED_FLAGS "${CMAKE_CXX${CMAKE_CXX_STANDARD}_STANDARD_COMPILE_OPTION}")
check_cxx_source_compiles("${_print_src}" SIMOPT_PRINT_LINKS)
if(NOT SIMOPT_PRINT_LINKS)
  set(CMAKE_REQUIRED_LIBRARIES stdc++exp)
  check_cxx_source_compiles("${_print_src}" SIMOPT_PRINT_NEEDS_STDCXXEXP)
  unset(CMAKE_REQUIRED_LIBRARIES)
  if(SIMOPT_PRINT_NEEDS_STDCXXEXP)
    target_link_libraries(simopt_options INTERFACE stdc++exp)
  else()
    message(FATAL_ERROR "SimOpt needs a C++23 standard library with std::print (GCC >= 14, Clang >= 18, MSVC >= 19.37)")
  endif()
endif()
unset(CMAKE_REQUIRED_FLAGS)

if(SIMOPT_LTO)
  include(CheckIPOSupported)
  check_ipo_supported(RESULT _ipo OUTPUT _ipo_msg LANGUAGES CXX)
  if(_ipo)
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION ON)
  endif()
endif()

# ---- numerical core: no third-party dependency ----
add_library(simopt_core
  src/core/clock.cpp
  src/linalg/thomas.cpp
  src/linalg/sor.cpp
  src/problems/second_order_ode.cpp
  src/problems/laplace2d.cpp
  src/oracle/artea.cpp
  src/oracle/calibrated_gamma.cpp
  src/oracle/certified_gamma.cpp
  src/oracle/curvature.cpp
  src/optim/direction.cpp
  src/optim/igdmd.cpp
  src/api/minimize.cpp)
add_library(SimOpt::core ALIAS simopt_core)
target_include_directories(simopt_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/generated>)
target_link_libraries(simopt_core PUBLIC simopt_options)

# ---- application layer: JSON configuration, presets, output ----
if(SIMOPT_BUILD_APP)
  add_library(simopt_app src/app/presets.cpp src/app/config.cpp src/app/builder.cpp src/app/runner.cpp)
  add_library(SimOpt::app ALIAS simopt_app)
  target_link_libraries(simopt_app PUBLIC simopt_core nlohmann_json::nlohmann_json)
  add_executable(simopt apps/simopt/main.cpp)
  target_link_libraries(simopt PRIVATE simopt_app)
  install(TARGETS simopt RUNTIME DESTINATION bin)
endif()

if(SIMOPT_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

if(SIMOPT_BUILD_BENCH)
  add_executable(simopt_bench bench/bench_solvers.cpp)
  target_link_libraries(simopt_bench PRIVATE simopt_core)
  add_executable(simopt_omega_check bench/omega_check.cpp)
  target_link_libraries(simopt_omega_check PRIVATE simopt_core)
endif()

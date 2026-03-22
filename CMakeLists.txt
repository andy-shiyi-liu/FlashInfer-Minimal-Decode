cmake_minimum_required(VERSION 3.24)
project(minimal_flashinfer_decode LANGUAGES CXX CUDA)
include(CTest)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(MINIMAL_DECODE_BUILD_DEMO "Build the decode demo executable" ON)
option(MINIMAL_DECODE_BUILD_TESTS "Build minimal-decode test executable" ON)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR
   CMAKE_CUDA_ARCHITECTURES STREQUAL "" OR
   CMAKE_CUDA_ARCHITECTURES STREQUAL "52")
  # The minimal decode subset uses CUDA synchronization primitives that require
  # sm_70+, and the tested/default path targets Ampere tensor cores.
  set(CMAKE_CUDA_ARCHITECTURES 80 CACHE STRING "CUDA architectures" FORCE)
endif()

set(MINIMAL_DECODE_INTERNAL_FLASHINFER_INCLUDE
    ${CMAKE_CURRENT_SOURCE_DIR}/internal/flashinfer_subset/include)

add_library(minimal_flashinfer_decode STATIC
  src/flashinfer_decode.cu
)

target_include_directories(minimal_flashinfer_decode
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
  PRIVATE
    ${MINIMAL_DECODE_INTERNAL_FLASHINFER_INCLUDE}
)

target_compile_options(minimal_flashinfer_decode
  PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
)

if(MINIMAL_DECODE_BUILD_DEMO)
  add_executable(minimal_decode_demo
    examples/decode_demo.cu
  )
  target_link_libraries(minimal_decode_demo PRIVATE minimal_flashinfer_decode)
  target_include_directories(minimal_decode_demo
    PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
  )
endif()

if(MINIMAL_DECODE_BUILD_TESTS)
  add_executable(minimal_decode_test
    tests/minimal_decode_test.cu
  )
  target_link_libraries(minimal_decode_test PRIVATE minimal_flashinfer_decode)
  target_include_directories(minimal_decode_test
    PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
  )
  add_test(NAME minimal_decode_test COMMAND minimal_decode_test)
endif()

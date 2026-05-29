cmake_minimum_required(VERSION 3.18)
project(tszcuda LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES native)
endif()

find_package(CUDAToolkit REQUIRED)

add_library(tszcuda SHARED
  src/gnfw.cu
  src/fftlog_hankel.cu
  src/tsz_cl.cu
  src/tszcuda_api.cu
)

target_include_directories(tszcuda PUBLIC include)
target_link_libraries(tszcuda PRIVATE CUDA::cudart CUDA::cufft)

set_target_properties(tszcuda PROPERTIES
  CUDA_SEPARABLE_COMPILATION ON
  OUTPUT_NAME tszcuda
)

install(TARGETS tszcuda LIBRARY DESTINATION lib)
install(FILES include/tszcuda.h DESTINATION include)

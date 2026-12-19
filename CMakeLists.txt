cmake_minimum_required(VERSION 3.24)
project(nemochonk-engine LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Built for one machine: RTX 4070 SUPER (sm_89) and a Zen 5 CPU (AVX-512 required).
set(NC_CUDA_ARCH "89" CACHE STRING "CUDA architecture")
set(NC_MARCH "native" CACHE STRING "-march for the CPU kernels")
set(CMAKE_CUDA_ARCHITECTURES ${NC_CUDA_ARCH})

add_library(nc-core STATIC src/gguf.cpp src/cpu_expert.cpp src/tokenizer.cpp src/chat.cpp src/image.cpp src/engine.cu)
target_include_directories(nc-core PUBLIC src third_party)
target_compile_options(nc-core PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-O3 -march=${NC_MARCH} -Wall -Wextra>
  $<$<COMPILE_LANGUAGE:CUDA>:-O3>)
find_package(Threads REQUIRED)
find_package(CUDAToolkit REQUIRED)
# cuBLAS for the large matrix products of prefill, linked statically like the CUDA runtime
target_link_libraries(nc-core PUBLIC Threads::Threads CUDA::cublas_static)

add_executable(nc-run src/main.cpp)
target_link_libraries(nc-run PRIVATE nc-core)

add_executable(nc-tokenize tools/nc_tokenize.cpp)
target_link_libraries(nc-tokenize PRIVATE nc-core)

add_library(nc-httplib STATIC third_party/cpp-httplib/httplib.cpp)
target_include_directories(nc-httplib PUBLIC third_party/cpp-httplib)
target_link_libraries(nc-httplib PUBLIC Threads::Threads)

add_executable(nc-server src/server.cpp)
target_link_libraries(nc-server PRIVATE nc-core nc-httplib)

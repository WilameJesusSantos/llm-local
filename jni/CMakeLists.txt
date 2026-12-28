cmake_minimum_required(VERSION 3.22)
project(llmlocal C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# llama.cpp como biblioteca estatica, so o motor (sem exemplos/testes/ferramentas)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_APP OFF CACHE BOOL "" FORCE)
set(LLAMA_OPENSSL OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
# Snapdragon 845 (Note 9, Kryo 385 = Cortex-A75/A55) NAO tem dotprod nem
# FP16 vetorial: a v1.0 compilada com armv8.2-a+fp16+dotprod crashava (SIGILL,
# instrucoes sdot) ao carregar o modelo. Build conservadora armv8-a generica.
set(GGML_CPU_ARM_ARCH "armv8-a" CACHE STRING "" FORCE)
set(GGML_CPU_REPACK OFF CACHE BOOL "" FORCE)
set(GGML_CPU_KLEIDIAI OFF CACHE BOOL "" FORCE)

add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../llama.cpp llama-build)

add_library(llmlocal SHARED llama_jni.cpp)
target_include_directories(llmlocal PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../llama.cpp/include)
target_link_libraries(llmlocal PRIVATE llama log android)
target_compile_options(llmlocal PRIVATE -O3)

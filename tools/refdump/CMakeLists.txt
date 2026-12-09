# refdump: dumps the reference llama.cpp's logits and intermediate tensors for a prompt, the oracle FlashQwen's
# `validate` compares against. It links an existing llama.cpp build (Qwen4 needs ggml-org/llama.cpp#33626 or later):
#   cmake -S tools/refdump -B reference/refdump -DLLAMA_CPP_DIR=<path to a llama.cpp checkout>
#   cmake --build reference/refdump --config Release
# and runs with that build's bin/Release (llama.dll, ggml*.dll) on PATH.
cmake_minimum_required(VERSION 3.21)
project(refdump CXX)

set(LLAMA_CPP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../reference/llama.cpp" CACHE PATH "llama.cpp source tree")
set(LLAMA_CPP_BUILD "${LLAMA_CPP_DIR}/build" CACHE PATH "llama.cpp build tree (built with -DGGML_CUDA=ON)")

find_library(LLAMA_LIB llama PATHS "${LLAMA_CPP_BUILD}/src" PATH_SUFFIXES Release RelWithDebInfo NO_DEFAULT_PATH REQUIRED)
find_library(GGML_LIB ggml PATHS "${LLAMA_CPP_BUILD}/ggml/src" PATH_SUFFIXES Release RelWithDebInfo NO_DEFAULT_PATH REQUIRED)
find_library(GGML_BASE_LIB ggml-base PATHS "${LLAMA_CPP_BUILD}/ggml/src" PATH_SUFFIXES Release RelWithDebInfo NO_DEFAULT_PATH REQUIRED)
find_library(MTMD_LIB mtmd PATHS "${LLAMA_CPP_BUILD}/tools/mtmd" PATH_SUFFIXES Release RelWithDebInfo NO_DEFAULT_PATH REQUIRED)
find_library(GGML_CPU_LIB ggml-cpu PATHS "${LLAMA_CPP_BUILD}/ggml/src" PATH_SUFFIXES Release RelWithDebInfo NO_DEFAULT_PATH REQUIRED)

add_executable(refdump refdump.cpp)
target_include_directories(refdump PRIVATE "${LLAMA_CPP_DIR}/include" "${LLAMA_CPP_DIR}/ggml/include" "${LLAMA_CPP_DIR}/tools/mtmd")
target_link_libraries(refdump PRIVATE ${LLAMA_LIB} ${MTMD_LIB} ${GGML_LIB} ${GGML_BASE_LIB} ${GGML_CPU_LIB})
target_compile_features(refdump PRIVATE cxx_std_17)

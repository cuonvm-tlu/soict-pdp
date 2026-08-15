cmake_minimum_required(VERSION 3.22)

# Determine the project root directory
get_filename_component(PROJ_ROOT_DIR "${CMAKE_CURRENT_SOURCE_DIR}" ABSOLUTE)

# Initialize project with CXX first to avoid fatal error when CUDA is absent
project(mnist_cuda LANGUAGES CXX)

# Search for CUDA Toolkit quietly
find_package(CUDAToolkit QUIET)

# Enable CUDA language if CUDA Toolkit and compiler are found
if(CUDAToolkit_FOUND)
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        message(STATUS "CUDA Toolkit & Compiler found: ${CMAKE_CUDA_COMPILER}")
        set(CUDA_ENABLED TRUE)
    else()
        message(STATUS "CUDA compiler (nvcc) not available. CUDA targets disabled.")
        set(CUDA_ENABLED FALSE)
    endif()
else()
    message(STATUS "CUDA Toolkit not found. Building sequential CPU targets only.")
    set(CUDA_ENABLED FALSE)
endif()

# Multithreaded compilation flags
include(ProcessorCount)
ProcessorCount(total_cores)
if(NOT DEFINED total_cores OR total_cores EQUAL 0)
    set(total_cores 1)
    set(used_cores 1)
elseif(total_cores GREATER 1)
    math(EXPR used_cores "${total_cores} - 2")
endif()
set(ENV{MAKEFLAGS} "-j${used_cores}")
message(STATUS "Building with ${used_cores} out of ${total_cores} available cores")

# Define path to libtorch (optional)
set(LIBTORCH_DIR "${PROJ_ROOT_DIR}/external/libtorch")
if(EXISTS "${LIBTORCH_DIR}")
    list(APPEND CMAKE_PREFIX_PATH "${LIBTORCH_DIR}")
else()
    # Try finding PyTorch installed in python environment (e.g. Google Colab)
    execute_process(
        COMMAND python3 -c "import torch; print(torch.utils.cmake_prefix_path)"
        OUTPUT_VARIABLE PYTORCH_CMAKE_PREFIX
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
    if(PYTORCH_CMAKE_PREFIX)
        list(APPEND CMAKE_PREFIX_PATH "${PYTORCH_CMAKE_PREFIX}")
        message(STATUS "Detected PyTorch CMake prefix from Python: ${PYTORCH_CMAKE_PREFIX}")
    endif()
endif()

# Check for PyTorch / LibTorch (QUIET so build never fails if missing)
find_package(Torch QUIET)
if(Torch_FOUND)
    message(STATUS "LibTorch / PyTorch found: ${Torch_DIR}")
    add_compile_definitions(HAS_TORCH=1)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")
    include_directories(${TORCH_INCLUDE_DIRS})
else()
    message(STATUS "LibTorch / PyTorch not found. PyTorch speedtest baseline will be disabled.")
endif()

# Set CUDA Compute Architectures (Colab: V100=70, T4=75, A100=80, L4=89)
if(CUDA_ENABLED)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
        set(CMAKE_CUDA_ARCHITECTURES "70;75;80;86;89")
    endif()
    message(STATUS "Configured CUDA Architectures: ${CMAKE_CUDA_ARCHITECTURES}")
endif()

find_package(TBB QUIET)

# Common headers
set(CPU_HEADERS
    includes/load_mnist.hpp
    includes/cpu/layer_cpu.hpp
    includes/cpu/linear_layer_cpu.hpp
    includes/cpu/activation_cpu.hpp
    includes/cpu/loss_cpu.hpp
    includes/cpu/validation_cpu.hpp
    includes/cpu/neural_network_cpu.hpp
    includes/cpu/mlp_mnist_cpu.hpp
)

set(CPU_SOURCES
    src/load_mnist.cpp
    src/cpu/linear_layer_cpu.cpp
    src/cpu/activation_cpu.cpp
    src/cpu/loss_cpu.cpp
    src/cpu/validation_cpu.cpp
    src/cpu/mlp_mnist_cpu.cpp
)

set(CUDA_HEADERS
    includes/error_checking.cuh
    includes/load_mnist.cuh
    includes/mlp.cuh
    includes/stb_image_write.h
    includes/linear_layer.cuh
    includes/neural_network.cuh
    includes/layer.cuh
    includes/activation.cuh
    includes/loss.cuh
    includes/validation.cuh
    includes/mlp_mnist.cuh
)

set(CUDA_SOURCES
    src/linear_layer.cu
    src/activation.cu
    src/loss.cu
    src/validation.cu
)

# -----------------------------------------------------------------------------
# Target 1: mnist_cpu (Pure C++ Sequential Implementation)
# -----------------------------------------------------------------------------
add_executable(mnist_cpu src/cpu_main.cpp ${CPU_SOURCES} ${CPU_HEADERS})
target_include_directories(mnist_cpu PRIVATE ${PROJECT_SOURCE_DIR}/includes)
set_target_properties(mnist_cpu PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    LINKER_LANGUAGE CXX
)
if (CMAKE_BUILD_TYPE STREQUAL "Release")
    target_compile_options(mnist_cpu PRIVATE -O3)
endif()

# -----------------------------------------------------------------------------
# Target 2 & 3: CUDA & Benchmark Executables (Only if CUDA is enabled)
# -----------------------------------------------------------------------------
if(CUDA_ENABLED)
    # Target 2: mnist_cuda (Parallel CUDA Executable)
    add_executable(mnist_cuda src/main.cu ${CUDA_SOURCES} src/load_mnist.cpp ${CUDA_HEADERS})
    target_include_directories(mnist_cuda PRIVATE ${PROJECT_SOURCE_DIR}/includes ${TORCH_INCLUDE_DIRS} external/cutlass/include)
    set_target_properties(mnist_cuda PROPERTIES
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED ON
        CXX_STANDARD 17
        CXX_STANDARD_REQUIRED ON
        LINKER_LANGUAGE CUDA
    )
    if (CMAKE_BUILD_TYPE STREQUAL "Release")
        target_compile_options(mnist_cuda PRIVATE -O3)
    endif()
    target_link_libraries(mnist_cuda PRIVATE CUDA::cudart CUDA::curand)
    if(Torch_FOUND)
        target_link_libraries(mnist_cuda PRIVATE ${TORCH_LIBRARIES})
    endif()

    # Target 3: mnist_benchmark (Combined CPU vs CUDA Benchmarking Suite)
    add_executable(mnist_benchmark src/benchmark.cu ${CUDA_SOURCES} ${CPU_SOURCES} ${CUDA_HEADERS} ${CPU_HEADERS})
    target_include_directories(mnist_benchmark PRIVATE ${PROJECT_SOURCE_DIR}/includes ${TORCH_INCLUDE_DIRS} external/cutlass/include)
    set_target_properties(mnist_benchmark PROPERTIES
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED ON
        CXX_STANDARD 17
        CXX_STANDARD_REQUIRED ON
        LINKER_LANGUAGE CUDA
    )
    if (CMAKE_BUILD_TYPE STREQUAL "Release")
        target_compile_options(mnist_benchmark PRIVATE -O3)
    endif()
    target_link_libraries(mnist_benchmark PRIVATE CUDA::cudart CUDA::curand)
    if(Torch_FOUND)
        target_link_libraries(mnist_benchmark PRIVATE ${TORCH_LIBRARIES})
    endif()

    # Optional: cuda_speedtest target
    add_executable(cuda_speedtest src/cuda_speedtest.cu ${CUDA_SOURCES} src/load_mnist.cpp ${CUDA_HEADERS})
    target_include_directories(cuda_speedtest PRIVATE ${PROJECT_SOURCE_DIR}/includes ${TORCH_INCLUDE_DIRS} external/cutlass/include)
    set_target_properties(cuda_speedtest PROPERTIES
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED ON
        CXX_STANDARD 17
        CXX_STANDARD_REQUIRED ON
        LINKER_LANGUAGE CUDA
    )
    if (CMAKE_BUILD_TYPE STREQUAL "Release")
        target_compile_options(cuda_speedtest PRIVATE -O3)
    endif()
    target_link_libraries(cuda_speedtest PRIVATE CUDA::cudart CUDA::curand)
    if(Torch_FOUND)
        target_link_libraries(cuda_speedtest PRIVATE ${TORCH_LIBRARIES})
    endif()

    # Optional: PyTorch baseline target & GTest suite (If Torch is available)
    if(Torch_FOUND)
        add_executable(torch_speedtest src/torch_speedtest.cu ${CUDA_HEADERS})
        target_include_directories(torch_speedtest PRIVATE ${PROJECT_SOURCE_DIR}/includes ${TORCH_INCLUDE_DIRS})
        set_target_properties(torch_speedtest PROPERTIES
            CUDA_STANDARD 17
            CUDA_STANDARD_REQUIRED ON
            CXX_STANDARD 17
            CXX_STANDARD_REQUIRED ON
            LINKER_LANGUAGE CUDA
        )
        target_link_libraries(torch_speedtest PRIVATE ${TORCH_LIBRARIES})

        include(FetchContent)
        FetchContent_Declare(
          googletest
          GIT_REPOSITORY https://github.com/google/googletest.git
          GIT_TAG        release-1.10.0
        )
        FetchContent_GetProperties(googletest)
        if(NOT googletest_POPULATED)
          FetchContent_Populate(googletest)
          add_subdirectory(${googletest_SOURCE_DIR} ${googletest_BINARY_DIR} EXCLUDE_FROM_ALL)
        endif()
        set_target_properties(gtest gtest_main PROPERTIES COMPILE_OPTIONS "-Wno-error")

        enable_testing()
        add_executable(cuda_kernel_tests ${CUDA_SOURCES} tests/cuda_kernel_tests.cu)
        target_include_directories(cuda_kernel_tests PRIVATE ${PROJECT_SOURCE_DIR}/includes ${TORCH_INCLUDE_DIRS} external/cutlass/include)
        set_target_properties(cuda_kernel_tests PROPERTIES
            CUDA_STANDARD 17
            CUDA_STANDARD_REQUIRED ON
            CXX_STANDARD 17
            CXX_STANDARD_REQUIRED ON
            LINKER_LANGUAGE CUDA
        )
        target_link_libraries(cuda_kernel_tests PRIVATE CUDA::cudart CUDA::curand gtest gtest_main ${TORCH_LIBRARIES})
        add_test(NAME CUDA_Kernel_Tests COMMAND cuda_kernel_tests)
    endif()
endif()

cmake_minimum_required(VERSION 3.24)

# GPU-Architektur der lokalen Karte automatisch erkennen,
# falls nicht per -DCMAKE_CUDA_ARCHITECTURES=... vorgegeben.
# Muss vor project() stehen, sonst setzt CMake einen eigenen Default.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
endif()

project(thermal_gpu_pipeline LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

# Stellt CUDA::cudart_static bereit. Darüber finden auch die vom MSVC übersetzten
# .cpp-Dateien die CUDA-Header (cuda_runtime.h).
find_package(CUDAToolkit REQUIRED)

# --- Bilder: PGM lesen/schreiben, Testbild erzeugen (reines C++) ---
add_library(image_io STATIC
    src/image_io.cpp
    src/test_image.cpp
)
target_include_directories(image_io PUBLIC src)

# --- CPU-Referenz (reines C++) ---
add_library(cpu_reference STATIC
    src/cpu_reference.cpp
)
target_link_libraries(cpu_reference PUBLIC image_io)

# --- GPU-Kernel ---
add_library(gpu_kernels STATIC
    src/kernels_naive.cu
    src/kernels_optimized.cu
)
target_include_directories(gpu_kernels PUBLIC src)
# Statische CUDA-Laufzeit, passend zu CMakes Standard (CUDA_RUNTIME_LIBRARY=Static).
target_link_libraries(gpu_kernels PUBLIC CUDA::cudart_static)
# -lineinfo: Zeilennummern im GPU-Code, damit Nsight Compute Messwerte den Quellzeilen
# zuordnen kann. Kostet keine Laufzeit. Bewusst kein --use_fast_math: Das würde
# sqrtf und Divisionen ungenauer machen und den Vergleich mit der CPU verfälschen.
target_compile_options(gpu_kernels PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

# --- Hello-Kernel ---
add_executable(hello
    src/hello.cu
)

# --- Pipeline ---
add_executable(thermal_pipeline
    src/main.cpp
    src/verify.cpp
    src/gpu_pipeline.cpp
    src/benchmark.cpp
)
target_link_libraries(thermal_pipeline PRIVATE image_io cpu_reference gpu_kernels)

# --- Tests: "CMake: Run Tests" in VS Code bzw. ctest --preset ... ---
enable_testing()
add_test(NAME verify COMMAND thermal_pipeline verify)

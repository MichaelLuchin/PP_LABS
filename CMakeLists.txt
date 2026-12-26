cmake_minimum_required(VERSION 3.21)

# An IDE opened before Toolkit installation may not have inherited CUDA_PATH.
if(CMAKE_HOST_WIN32 AND CMAKE_VERSION VERSION_GREATER_EQUAL 3.24
   AND NOT CMAKE_CUDA_COMPILER AND NOT CUDAToolkit_ROOT
   AND "$ENV{CUDACXX}" STREQUAL "" AND "$ENV{CUDAToolkit_ROOT}" STREQUAL ""
   AND "$ENV{CUDA_PATH}" STREQUAL "")
    cmake_host_system_information(
        RESULT registered_cuda_path
        QUERY WINDOWS_REGISTRY "HKLM/SYSTEM/CurrentControlSet/Control/Session Manager/Environment"
        VALUE "CUDA_PATH"
    )
    file(TO_CMAKE_PATH "${registered_cuda_path}" registered_cuda_path)
    if(registered_cuda_path AND EXISTS "${registered_cuda_path}/bin/nvcc.exe")
        set(CMAKE_CUDA_COMPILER "${registered_cuda_path}/bin/nvcc.exe")
    endif()
endif()

project(PP_LABS_6 LANGUAGES CUDA)

add_executable(lab6_saxpy main.cu)
if(CMAKE_HOST_WIN32)
    target_compile_options(lab6_saxpy PRIVATE -Xcompiler=/openmp)
else()
    target_compile_options(lab6_saxpy PRIVATE -Xcompiler=-fopenmp)
    target_link_libraries(lab6_saxpy PRIVATE -fopenmp)
endif()

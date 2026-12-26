NVCC ?= nvcc
NVCCFLAGS ?= -O2

ifeq ($(OS),Windows_NT)
    OMP_FLAGS = -Xcompiler=/openmp
else
    OMP_FLAGS = -std=c++11 -Xcompiler=-fopenmp
endif

.DELETE_ON_ERROR:

lab6_saxpy: main.cu
	$(NVCC) $(NVCCFLAGS) $(OMP_FLAGS) $< -o $@

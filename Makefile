NVCC ?= nvcc
NVCCFLAGS ?= -O2

ifeq ($(OS),Windows_NT)
    host_object := main_cuda.obj
else
    host_object := main_cuda.o
    host_c_flags := -Xcompiler=-std=c99
    timer_libs := -lrt
endif

.DELETE_ON_ERROR:
.INTERMEDIATE: $(host_object)

lab4_cuda: $(host_object) kernel_cuda.cu kernel_cuda.h
	$(NVCC) $(NVCCFLAGS) $(host_object) kernel_cuda.cu -o $@ $(timer_libs)

$(host_object): main_cuda.c kernel_cuda.h
	$(NVCC) $(NVCCFLAGS) $(host_c_flags) -c $< -o $@

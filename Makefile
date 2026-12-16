NVCC ?= nvcc
NVCCFLAGS ?= -g -G -O0

ifneq ($(OS),Windows_NT)
    LDLIBS += -lrt
endif

.DELETE_ON_ERROR:

lab4_cuda: kernel_cuda.cu main_cuda.h
	$(NVCC) $(NVCCFLAGS) kernel_cuda.cu -o $@ $(LDLIBS)

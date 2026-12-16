NVCC ?= nvcc
NVCCFLAGS ?= -g -G -O0

ifneq ($(OS),Windows_NT)
    NVCCFLAGS += -std=c++11
endif

.DELETE_ON_ERROR:

lab5_cuda: main.cu
	$(NVCC) $(NVCCFLAGS) main.cu -o $@ -lcublas -lcurand

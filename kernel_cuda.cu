#ifndef _WIN32
#define _POSIX_C_SOURCE 200809L
#endif

#include <cuda_runtime.h>

__global__ void sum_vectors(const int *v1, const int *v2, const int *v3,
                            const int *v4, const int *v5, int *result, int length)
{
    const int start = blockIdx.x * blockDim.x + threadIdx.x;
    const int step = gridDim.x * blockDim.x;

    for (int i = start; i < length; i += step)
        result[i] = v1[i] + v2[i] + v3[i] + v4[i] + v5[i];
}

#include "main_cuda.h"

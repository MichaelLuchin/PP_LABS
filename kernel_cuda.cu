#include <cuda_runtime.h>
#include "kernel_cuda.h"

__global__ void sum_vectors(const int *v1, const int *v2, const int *v3,
                            const int *v4, const int *v5, int *result, int length)
{
    const int start = blockIdx.x * blockDim.x + threadIdx.x;
    const int step = gridDim.x * blockDim.x;

    for (int i = start; i < length; i += step)
        result[i] = v1[i] + v2[i] + v3[i] + v4[i] + v5[i];
}

cudaError_t launch_vector_sum(const int *v1, const int *v2, const int *v3,
                              const int *v4, const int *v5, int *result, int length,
                              int blocks, int threads_per_block)
{
    sum_vectors<<<blocks, threads_per_block>>>(v1, v2, v3, v4, v5, result, length);
    return cudaGetLastError();
}

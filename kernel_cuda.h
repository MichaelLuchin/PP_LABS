#ifndef KERNEL_CUDA_H
#define KERNEL_CUDA_H

#include <cuda_runtime_api.h>

enum { VECTOR_COUNT = 5 };

#ifdef __cplusplus
extern "C" {
#endif

cudaError_t launch_vector_sum(const int *v1, const int *v2, const int *v3,
                              const int *v4, const int *v5, int *result, int length,
                              int blocks, int threads_per_block);

#ifdef __cplusplus
}
#endif

#endif

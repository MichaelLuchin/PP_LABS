#ifndef MAIN_CUDA_H
#define MAIN_CUDA_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
#else
#include <time.h>
#endif

enum { VECTOR_COUNT = 5, VECTOR_LENGTH = 8400000, RUNS = 20 };
static const int lengths[] = {VECTOR_LENGTH, VECTOR_LENGTH / 2, VECTOR_LENGTH / 4};

typedef struct
{
    int blocks;
    int threads_per_block;
} LaunchConfig;

static const LaunchConfig configs[] = {
    {32, 64}, {32, 128}, {32, 256},
    {64, 64}, {64, 128}, {64, 256},
    {128, 64}, {128, 128}, {128, 256}
};

typedef struct
{
    int *v1;
    int *v2;
    int *v3;
    int *v4;
    int *v5;
    int *cpu_result;
    int *gpu_result;
    int *device_v1;
    int *device_v2;
    int *device_v3;
    int *device_v4;
    int *device_v5;
    int *device_result;
    cudaEvent_t start;
    cudaEvent_t stop;
} Buffers;

static int check_cuda(cudaError_t status, const char *operation)
{
    if (status == cudaSuccess)
        return 1;

    fprintf(stderr, "%s failed: %s\n", operation, cudaGetErrorString(status));
    return 0;
}

#define CUDA_OK(call) check_cuda((call), #call)

static double now_ms(void)
{
#ifdef _WIN32
    LARGE_INTEGER frequency, counter;
    QueryPerformanceFrequency(&frequency);
    QueryPerformanceCounter(&counter);
    return 1000.0 * (double)counter.QuadPart / (double)frequency.QuadPart;
#else
    struct timespec time;
    clock_gettime(CLOCK_MONOTONIC, &time);
    return 1000.0 * time.tv_sec + time.tv_nsec / 1000000.0;
#endif
}

static void fill_vector(int *vector)
{
    for (int i = 0; i < VECTOR_LENGTH; ++i)
        vector[i] = rand() % 201 - 100;
}

static void sum_sequential(const int *v1, const int *v2, const int *v3,
                           const int *v4, const int *v5, int *result, int length)
{
    for (int i = 0; i < length; ++i)
        result[i] = v1[i] + v2[i] + v3[i] + v4[i] + v5[i];
}

static int benchmark(LaunchConfig config, const Buffers *buffers, int length,
                     double *mean_kernel_ms)
{
    const size_t vector_bytes = length * sizeof(int);
    double t_s = 0.0, t_tr = 0.0, t_cu = 0.0;

    for (int run = 1; run <= RUNS; ++run)
    {
        double start = now_ms();
        sum_sequential(buffers->v1, buffers->v2, buffers->v3,
                       buffers->v4, buffers->v5, buffers->cpu_result, length);
        const double cpu_ms = now_ms() - start;

        start = now_ms();
        if (!CUDA_OK(cudaMemcpy(buffers->device_v1, buffers->v1, vector_bytes,
                                cudaMemcpyHostToDevice)) ||
            !CUDA_OK(cudaMemcpy(buffers->device_v2, buffers->v2, vector_bytes,
                                cudaMemcpyHostToDevice)) ||
            !CUDA_OK(cudaMemcpy(buffers->device_v3, buffers->v3, vector_bytes,
                                cudaMemcpyHostToDevice)) ||
            !CUDA_OK(cudaMemcpy(buffers->device_v4, buffers->v4, vector_bytes,
                                cudaMemcpyHostToDevice)) ||
            !CUDA_OK(cudaMemcpy(buffers->device_v5, buffers->v5, vector_bytes,
                                cudaMemcpyHostToDevice)) ||
            !CUDA_OK(cudaDeviceSynchronize()))
            return 0;
        const double to_device_ms = now_ms() - start;

        float kernel_ms = 0.0f;
        if (!CUDA_OK(cudaEventRecord(buffers->start, 0)))
            return 0;

        sum_vectors<<<config.blocks, config.threads_per_block>>>(
            buffers->device_v1, buffers->device_v2, buffers->device_v3,
            buffers->device_v4, buffers->device_v5, buffers->device_result, length);

        if (!CUDA_OK(cudaGetLastError()) ||
            !CUDA_OK(cudaEventRecord(buffers->stop, 0)) ||
            !CUDA_OK(cudaEventSynchronize(buffers->stop)) ||
            !CUDA_OK(cudaEventElapsedTime(&kernel_ms, buffers->start, buffers->stop)))
            return 0;

        start = now_ms();
        if (!CUDA_OK(cudaMemcpy(buffers->gpu_result, buffers->device_result, vector_bytes,
                                cudaMemcpyDeviceToHost)))
            return 0;
        const double from_device_ms = now_ms() - start;

        if (memcmp(buffers->cpu_result, buffers->gpu_result, vector_bytes) != 0)
        {
            fprintf(stderr, "CPU and GPU results differ for N = %d, (%d, %d), run %d\n",
                    length, config.blocks, config.threads_per_block, run);
            return 0;
        }

        t_s += cpu_ms;
        t_tr += to_device_ms + from_device_ms;
        t_cu += kernel_ms;
    }

    t_s /= RUNS;
    t_tr /= RUNS;
    t_cu /= RUNS;
    *mean_kernel_ms = t_cu;
    printf("%6d %17d %8d %12.6f %12.6f %12.6f %10.4f %10.4f %6s\n",
           config.blocks, config.threads_per_block, config.blocks * config.threads_per_block,
           t_s, t_tr, t_cu, t_s / (t_cu + t_tr), t_s / t_cu, "OK");
    fflush(stdout);
    return 1;
}

int main(void)
{
    int device;
    struct cudaDeviceProp property;
    if (!CUDA_OK(cudaGetDevice(&device)) ||
        !CUDA_OK(cudaGetDeviceProperties(&property, device)))
        return EXIT_FAILURE;

    printf("Lab 4: CUDA vector sum\nGPU: %s\nType: int, K = %d, runs = %d\n",
           property.name, VECTOR_COUNT, RUNS);

    int status = EXIT_FAILURE;
    const size_t vector_bytes = VECTOR_LENGTH * sizeof(int);
    Buffers buffers = {0};
    buffers.v1 = (int *)malloc(vector_bytes);
    buffers.v2 = (int *)malloc(vector_bytes);
    buffers.v3 = (int *)malloc(vector_bytes);
    buffers.v4 = (int *)malloc(vector_bytes);
    buffers.v5 = (int *)malloc(vector_bytes);
    buffers.cpu_result = (int *)malloc(vector_bytes);
    buffers.gpu_result = (int *)malloc(vector_bytes);
    if (!buffers.v1 || !buffers.v2 || !buffers.v3 || !buffers.v4 || !buffers.v5 ||
        !buffers.cpu_result || !buffers.gpu_result)
    {
        fprintf(stderr, "Cannot allocate host vectors\n");
        goto cleanup;
    }

    if (!CUDA_OK(cudaMalloc((void **)&buffers.device_v1, vector_bytes)) ||
        !CUDA_OK(cudaMalloc((void **)&buffers.device_v2, vector_bytes)) ||
        !CUDA_OK(cudaMalloc((void **)&buffers.device_v3, vector_bytes)) ||
        !CUDA_OK(cudaMalloc((void **)&buffers.device_v4, vector_bytes)) ||
        !CUDA_OK(cudaMalloc((void **)&buffers.device_v5, vector_bytes)) ||
        !CUDA_OK(cudaMalloc((void **)&buffers.device_result, vector_bytes)) ||
        !CUDA_OK(cudaEventCreate(&buffers.start)) ||
        !CUDA_OK(cudaEventCreate(&buffers.stop)))
        goto cleanup;

    srand(42);
    fill_vector(buffers.v1);
    fill_vector(buffers.v2);
    fill_vector(buffers.v3);
    fill_vector(buffers.v4);
    fill_vector(buffers.v5);

    for (size_t n = 0; n < sizeof(lengths) / sizeof(lengths[0]); ++n)
    {
        const int length = lengths[n];
        printf("\nN = %d\n", length);
        printf("%6s %17s %8s %12s %12s %12s %10s %10s %6s\n",
               "blocks", "threads_per_block", "threads", "t_s_ms", "t_tr_ms", "t_cu_ms",
               "a_cutr", "a_cu", "match");
        fflush(stdout);

        size_t best = 0;
        double best_ms = 0.0;
        for (size_t i = 0; i < sizeof(configs) / sizeof(configs[0]); ++i)
        {
            double kernel_ms;
            if (!benchmark(configs[i], &buffers, length, &kernel_ms))
                goto cleanup;
            if (i == 0 || kernel_ms < best_ms)
            {
                best = i;
                best_ms = kernel_ms;
            }
        }
        printf("Best (blocks, threads per block) by t_cu_ms: (%d, %d), %.6f ms\n",
               configs[best].blocks, configs[best].threads_per_block, best_ms);
    }

    status = EXIT_SUCCESS;

cleanup:
    if (buffers.stop)
        cudaEventDestroy(buffers.stop);
    if (buffers.start)
        cudaEventDestroy(buffers.start);
    if (buffers.device_result)
        cudaFree(buffers.device_result);
    if (buffers.device_v5)
        cudaFree(buffers.device_v5);
    if (buffers.device_v4)
        cudaFree(buffers.device_v4);
    if (buffers.device_v3)
        cudaFree(buffers.device_v3);
    if (buffers.device_v2)
        cudaFree(buffers.device_v2);
    if (buffers.device_v1)
        cudaFree(buffers.device_v1);
    free(buffers.gpu_result);
    free(buffers.cpu_result);
    free(buffers.v5);
    free(buffers.v4);
    free(buffers.v3);
    free(buffers.v2);
    free(buffers.v1);
    return status;
}

#endif

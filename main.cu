#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <curand.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

const int RUNS = 20;
const int sizes[] = {50, 250, 1250};
using Clock = std::chrono::steady_clock;

// У CUDA, cuBLAS и cuRAND код успешного вызова равен нулю.
static void check(int status, const char *operation)
{
    if (status != 0) {
        fprintf(stderr, "%s failed (code %d)\n", operation, status);
        exit(EXIT_FAILURE);
    }
}

#define CHECK(call) check((call), #call)

static double cpu_seconds(Clock::time_point start)
{
    return std::chrono::duration<double>(Clock::now() - start).count();
}

static double gpu_seconds(cudaEvent_t start, cudaEvent_t stop)
{
    float ms;
    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));
    CHECK(cudaEventElapsedTime(&ms, start, stop));
    return ms / 1000.0;
}

static void multiply_cpu(const float *a, const float *b, float *c, int n)
{
    // Как и в cuBLAS, элемент строки i и столбца j хранится по индексу i + j*n.
    std::fill(c, c + n * n, 0.0f);
    for (int j = 0; j < n; ++j) {
        for (int k = 0; k < n; ++k) {
            const float b_kj = b[k + j * n];
            for (int i = 0; i < n; ++i)
                c[i + j * n] += a[i + k * n] * b_kj;
        }
    }
}

struct Measurements {
    double ts = 0, tcu = 0, ttrhost = 0;
    float max_error = 0;
    bool match = true;
};

static bool benchmark(int n, cublasHandle_t handle, curandGenerator_t generator)
{
    const int count = n * n;
    const size_t bytes = count * sizeof(float);
    std::vector<float> a(count), b(count), cpu_c(count), gpu_c(count);
    float *d_a, *d_b, *d_c;
    CHECK(cudaMalloc(&d_a, bytes));
    CHECK(cudaMalloc(&d_b, bytes));
    CHECK(cudaMalloc(&d_c, bytes));

    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));

    const float alpha = 1.0f, beta = 0.0f;
    double tMh = 0, tMd = 0, ttrdev = 0;
    enum { CPU_GEN, GPU_GEN };
    Measurements results[2];

    for (int run = 0; run < RUNS; ++run) {
        for (int source = 0; source < 2; ++source) {
            Measurements &m = results[source];
            if (source == CPU_GEN) {
                // Генерация на CPU и передача двух матриц на GPU.
                auto begin = Clock::now();
                for (int i = 0; i < count; ++i) {
                    a[i] = (rand() + 1.0f) / (RAND_MAX + 1.0f);
                    b[i] = (rand() + 1.0f) / (RAND_MAX + 1.0f);
                }
                tMh += cpu_seconds(begin);

                begin = Clock::now();
                CHECK(cudaMemcpy(d_a, a.data(), bytes, cudaMemcpyHostToDevice));
                CHECK(cudaMemcpy(d_b, b.data(), bytes, cudaMemcpyHostToDevice));
                CHECK(cudaDeviceSynchronize());
                ttrdev += cpu_seconds(begin);
            } else {
                // Генерация сразу на GPU.
                CHECK(cudaEventRecord(start));
                CHECK(curandGenerateUniform(generator, d_a, count));
                CHECK(curandGenerateUniform(generator, d_b, count));
                tMd += gpu_seconds(start, stop);

                // Эти копии нужны только для сверки на тех же входных данных.
                CHECK(cudaMemcpy(a.data(), d_a, bytes, cudaMemcpyDeviceToHost));
                CHECK(cudaMemcpy(b.data(), d_b, bytes, cudaMemcpyDeviceToHost));
            }

            auto begin = Clock::now();
            multiply_cpu(a.data(), b.data(), cpu_c.data(), n);
            m.ts += cpu_seconds(begin);

            CHECK(cudaEventRecord(start));
            CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n,
                              &alpha, d_a, n, d_b, n, &beta, d_c, n));
            m.tcu += gpu_seconds(start, stop);

            begin = Clock::now();
            CHECK(cudaMemcpy(gpu_c.data(), d_c, bytes, cudaMemcpyDeviceToHost));
            m.ttrhost += cpu_seconds(begin);

            for (int i = 0; i < count; ++i) {
                const float error = fabsf(cpu_c[i] - gpu_c[i]);
                if (error > m.max_error)
                    m.max_error = error;
                if (!(error <= 1e-4f * std::max(1.0f, fabsf(cpu_c[i]))))
                    m.match = false;
            }
        }
    }

    tMh /= RUNS;
    tMd /= RUNS;
    ttrdev /= RUNS;
    for (Measurements &m : results) {
        m.ts /= RUNS;
        m.tcu /= RUNS;
        m.ttrhost /= RUNS;
    }

    const Measurements &host = results[CPU_GEN];
    const Measurements &device = results[GPU_GEN];
    const double tMhcu = tMh + ttrdev + host.tcu + host.ttrhost;
    const double tMdcu = tMd + device.tcu + device.ttrhost;
    // В последовательном варианте генерация всегда на CPU, а ts берём для тех же входов.
    const double aMhcu = (tMh + host.ts) / tMhcu;
    const double aMdcu = (tMh + device.ts) / tMdcu;

    printf("\nN = %d\n", n);
    printf("tMh = %.9f  tMd = %.9f  aMgen = %.4f\n", tMh, tMd, tMh / tMd);
    printf("ttrdev (CPU generation only) = %.9f\n", ttrdev);
    for (int source = 0; source < 2; ++source) {
        const Measurements &m = results[source];
        printf("%s generation: C check = %s, max abs error = %.8g\n",
               source == CPU_GEN ? "CPU" : "GPU (cuRAND)", m.match ? "OK" : "FAIL", m.max_error);
        printf("  ts = %.9f  tcu = %.9f  acu = %.4f  ttrhost = %.9f\n",
               m.ts, m.tcu, m.ts / m.tcu, m.ttrhost);
    }
    printf("tMhcu = %.9f  tMdcu = %.9f  aMhcu = %.4f  aMdcu = %.4f\n",
           tMhcu, tMdcu, aMhcu, aMdcu);
    fflush(stdout);

    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    CHECK(cudaFree(d_a));
    CHECK(cudaFree(d_b));
    CHECK(cudaFree(d_c));
    return host.match && device.match;
}

int main()
{
    cudaDeviceProp gpu;
    CHECK(cudaGetDeviceProperties(&gpu, 0));
    printf("Lab 5. GPU: %s\n", gpu.name);
    printf("C = A * B, float, transA = N, transB = N, square matrices\n");
    printf("Runs per size and generator (CPU, cuRAND): %d. Mean times in seconds.\n", RUNS);

    cublasHandle_t handle;
    curandGenerator_t generator;
    CHECK(cublasCreate(&handle));
    CHECK(curandCreateGenerator(&generator, CURAND_RNG_PSEUDO_DEFAULT));
    CHECK(curandSetPseudoRandomGeneratorSeed(generator, 42ULL));
    srand(42);

    bool ok = true;
    for (int n : sizes) {
        if (!benchmark(n, handle, generator))
            ok = false;
    }

    CHECK(curandDestroyGenerator(generator));
    CHECK(cublasDestroy(handle));
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}

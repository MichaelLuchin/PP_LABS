#include <cuda_runtime.h>
#include <omp.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <vector>

const float ALPHA = 2.5f;
const int RUNS = 10;
const int SIZES[] = {1000000, 2000000, 4000000, 8000000, 12000000};
const int THREADS[] = {1, 2, 4, 8, 12};
const int GRIDS[] = {32, 64, 128, 256, 384};
const int BLOCK_SIZE = 256;
const int HYBRID_BLOCKS = 128;
const int STREAMS_PER_GPU = 4;

static void check(cudaError_t status, const char *call)
{
    if (status != cudaSuccess) {
        fprintf(stderr, "%s: %s\n", call, cudaGetErrorString(status));
        exit(EXIT_FAILURE);
    }
}

#define CHECK(call) check((call), #call)

void saxpy_cpu(const float *x, float *y, int n)
{
    for (int i = 0; i < n; ++i)
        y[i] = ALPHA * x[i] + y[i];
}

void saxpy_omp(const float *x, float *y, int n, int p)
{
    #pragma omp parallel for num_threads(p) schedule(static)
    for (int i = 0; i < n; ++i)
        y[i] = ALPHA * x[i] + y[i];
}

__global__ void saxpy_kernel(const float *x, float *y, float alpha, int n)
{
    int start = blockIdx.x * blockDim.x + threadIdx.x;
    int step = gridDim.x * blockDim.x;
    for (int i = start; i < n; i += step)
        y[i] = alpha * x[i] + y[i];
}

struct GPU {
    float *x, *y;
    cudaEvent_t start, stop;
    cudaStream_t streams[STREAMS_PER_GPU];
};

struct Times {
    double h2d, kernel, d2h;
};

void saxpy_gpu(int id, GPU &gpu, const float *x, float *y, int n, int blocks, Times &t)
{
    CHECK(cudaSetDevice(id));
    const size_t bytes = n * sizeof(float);

    double begin = omp_get_wtime();
    CHECK(cudaMemcpy(gpu.x, x, bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(gpu.y, y, bytes, cudaMemcpyHostToDevice));
    CHECK(cudaDeviceSynchronize());
    t.h2d = (omp_get_wtime() - begin) * 1000;

    CHECK(cudaEventRecord(gpu.start));
    saxpy_kernel<<<blocks, BLOCK_SIZE>>>(gpu.x, gpu.y, ALPHA, n); // Изучить аргументы kernel
    CHECK(cudaGetLastError());
    CHECK(cudaEventRecord(gpu.stop));
    CHECK(cudaEventSynchronize(gpu.stop));
    float ms;
    CHECK(cudaEventElapsedTime(&ms, gpu.start, gpu.stop));
    t.kernel = ms;

    begin = omp_get_wtime();
    CHECK(cudaMemcpy(y, gpu.y, bytes, cudaMemcpyDeviceToHost));
    t.d2h = (omp_get_wtime() - begin) * 1000;
}

void saxpy_hybrid(GPU *gpus, const float *x, float *y, int n, int p, int blocks, Times *times)
{
    #pragma omp parallel num_threads(p)
    {
        int id = omp_get_thread_num();
        int begin = n * id / p;
        int end = n * (id + 1) / p;
        saxpy_gpu(id, gpus[id], x + begin, y + begin, end - begin, blocks, times[id]);
    }
}

// Проверяем размер команды до замеров, в том числе для запусков с 4 и 8 потоками.
void check_threads(int p)
{
    int actual = 0;
    #pragma omp parallel num_threads(p)
    {
        #pragma omp master
        { actual = omp_get_num_threads(); }
    }
    if (actual != p) {
        fprintf(stderr, "OpenMP: requested %d threads, got %d\n", p, actual);
        exit(EXIT_FAILURE);
    }
}

// Один поток OpenMP ставит все операции своего участка в отдельный CUDA stream.
void saxpy_streams(GPU *gpus, const float *x, float *y, int n, int devices, int threads)
{
    const int per_gpu = threads / devices;
    #pragma omp parallel num_threads(threads)
    {
        int id = omp_get_thread_num();
        int device = id / per_gpu;
        CHECK(cudaSetDevice(device));
        GPU &gpu = gpus[device];
        cudaStream_t stream = gpu.streams[id % per_gpu];

        int begin = n * id / threads;
        int end = n * (id + 1) / threads;
        int offset = begin - n * device / devices; // Смещение внутри буферов этой карты.
        size_t bytes = (end - begin) * sizeof(float);
        float *dx = gpu.x + offset;
        float *dy = gpu.y + offset;

        CHECK(cudaMemcpyAsync(dx, x + begin, bytes, cudaMemcpyHostToDevice, stream));
        CHECK(cudaMemcpyAsync(dy, y + begin, bytes, cudaMemcpyHostToDevice, stream));
        saxpy_kernel<<<HYBRID_BLOCKS, BLOCK_SIZE, 0, stream>>>(dx, dy, ALPHA, end - begin);
        CHECK(cudaGetLastError());
        CHECK(cudaMemcpyAsync(y + begin, dy, bytes, cudaMemcpyDeviceToHost, stream));
        CHECK(cudaStreamSynchronize(stream)); // Ждём только свою очередь, включая возврат Y.
    } // Барьер OpenMP: все части Y на CPU.
}

// На одних и тех же закреплённых буферах сравниваем два способа копирования.
void compare_streams(GPU *gpus, int devices, const std::vector<float> &x,
                     const std::vector<float> &initial_y, const std::vector<float> &reference,
                     double original_ms)
{
    int n = (int)x.size();
    size_t bytes = n * sizeof(float);
    float *px, *py;
    CHECK(cudaHostAlloc((void **)&px, bytes, cudaHostAllocPortable));
    CHECK(cudaHostAlloc((void **)&py, bytes, cudaHostAllocPortable));
    std::copy(x.begin(), x.end(), px);

    double pinned_ms = 0;
    printf("  Streams: N=%d GPUs=%d original_ms=%.6f blocks/kernel=%d\n",
           n, devices, original_ms, HYBRID_BLOCKS);
    // На двух GPU: 2 потока для контроля, затем 4 и 8. На одной: 1 и 4.
    const int cases[] = {devices, 4, 8};
    for (int threads : cases) {
        if (threads > devices * STREAMS_PER_GPU) continue;
        check_threads(threads);
        const bool sync = (threads == devices);
        double total = 0;
        for (int run = 0; run <= RUNS; ++run) {
            std::copy(initial_y.begin(), initial_y.end(), py);
            Times times[2] = {};
            double begin = omp_get_wtime();
            if (sync)
                saxpy_hybrid(gpus, px, py, n, devices, HYBRID_BLOCKS, times);
            else
                saxpy_streams(gpus, px, py, n, devices, threads);
            double elapsed = (omp_get_wtime() - begin) * 1000;
            if (!std::equal(reference.begin(), reference.end(), py)) {
                fprintf(stderr, "FAIL: pinned N=%d threads=%d run=%d\n", n, threads, run);
                exit(EXIT_FAILURE);
            }
            if (run > 0) total += elapsed;
        }
        double ms = total / RUNS;
        if (sync) pinned_ms = ms;
        printf("    %s threads=%d streams/GPU=%d total_ms=%.6f S_original=%.4f S_pinned=%.4f OK\n",
               sync ? "PinnedSync" : "Async", threads, threads / devices,
               ms, original_ms / ms, pinned_ms / ms);
    }
    CHECK(cudaFreeHost(px));
    CHECK(cudaFreeHost(py));
    fflush(stdout);
}

enum Mode { SEQ, OPENMP, CUDA_ONLY, HYBRID };
const char *const NAMES[] = {"CPU", "OpenMP", "CUDA", "OMP+CUDA"};

struct Result {
    double total;
    Times gpu[2];
};

Result benchmark(Mode mode, int p, int blocks, GPU *gpus, const std::vector<float> &x,
                 const std::vector<float> &initial_y, const std::vector<float> &reference)
{
    int n = (int)x.size();
    std::vector<float> y(n);
    Result result = {};

    if (mode == OPENMP || mode == HYBRID) check_threads(p);

    for (int run = 0; run <= RUNS; ++run) {
        y = initial_y;
        Times times[2] = {};
        double begin = omp_get_wtime();
        switch (mode) {
            case SEQ:       saxpy_cpu(x.data(), y.data(), n); break;
            case OPENMP:    saxpy_omp(x.data(), y.data(), n, p); break;
            case CUDA_ONLY: saxpy_gpu(0, gpus[0], x.data(), y.data(), n, blocks, times[0]); break;
            case HYBRID:    saxpy_hybrid(gpus, x.data(), y.data(), n, p, blocks, times); break;
        }
        double elapsed = (omp_get_wtime() - begin) * 1000;

        if (y != reference) {
            fprintf(stderr, "FAIL: %s N=%d p=%d blocks=%d run=%d\n", NAMES[mode], n, p, blocks, run);
            exit(EXIT_FAILURE);
        }
        if (run == 0) continue; // Прогрев не входит в среднее.

        result.total += elapsed;
        for (int id = 0; id < 2; ++id) {
            result.gpu[id].h2d += times[id].h2d;
            result.gpu[id].kernel += times[id].kernel;
            result.gpu[id].d2h += times[id].d2h;
        }
    }

    result.total /= RUNS;
    for (Times &t : result.gpu) {
        t.h2d /= RUNS;
        t.kernel /= RUNS;
        t.d2h /= RUNS;
    }
    return result;
}

void print_result(Mode mode, int n, int p, int blocks, const Result &r, double seq, double t1)
{
    printf("%-9s %9d %3d %6d %12.6f %9.4f", NAMES[mode], n, p, blocks, r.total, seq / r.total);
    if (mode == OPENMP || mode == HYBRID) {
        double speedup = t1 / r.total;
        printf(" %9.4f %9.4f  OK\n", speedup, speedup / p);
    } else {
        printf("         -         -  OK\n");
    }
    if (mode == CUDA_ONLY || mode == HYBRID) {
        for (int id = 0; id < p; ++id) {
            const Times &t = r.gpu[id];
            double copy = t.h2d + t.d2h;
            int count = n * (id + 1) / p - n * id / p;
            printf("  GPU %d: N=%d H2D=%.6f kernel=%.6f D2H=%.6f copy=%.6f copy_share=%.2f%%\n",
                   id, count, t.h2d, t.kernel, t.d2h, copy, 100 * copy / (copy + t.kernel));
        }
    }
    fflush(stdout);
}

int main()
{
    omp_set_dynamic(0);
    int available;
    CHECK(cudaGetDeviceCount(&available));
    if (available == 0) {
        fprintf(stderr, "No CUDA device found\n");
        return EXIT_FAILURE;
    }
    const int gpu_count = std::min(available, 2);
    const int max_n = *std::max_element(std::begin(SIZES), std::end(SIZES));
    GPU gpus[2];
    printf("Lab 6, variant 32: Y = %.1f * X + Y, float, warmup=1, runs=%d, mean times in ms\n",
           ALPHA, RUNS);
    printf("OpenMP processors=%d, GPUs visible=%d, GPUs used=%d, threads/block=%d\n",
           omp_get_num_procs(), available, gpu_count, BLOCK_SIZE);
    for (int id = 0; id < gpu_count; ++id) {
        cudaDeviceProp info;
        CHECK(cudaGetDeviceProperties(&info, id));
        printf("GPU %d: %s, PCI bus %d\n", id, info.name, info.pciBusID);
        CHECK(cudaSetDevice(id));
        CHECK(cudaMalloc(&gpus[id].x, max_n * sizeof(float)));
        CHECK(cudaMalloc(&gpus[id].y, max_n * sizeof(float)));
        CHECK(cudaEventCreate(&gpus[id].start));
        CHECK(cudaEventCreate(&gpus[id].stop));
        for (cudaStream_t &stream : gpus[id].streams)
            CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        printf("  GPU %d: asyncEngineCount=%d\n", id, info.asyncEngineCount);
    }
    if (gpu_count == 1) printf("Only one GPU visible: skipping the two-GPU test.\n");

    printf("p = CPU threads for OpenMP, GPUs for CUDA and OMP+CUDA. Blocks per GPU.\n");
    printf("S_seq = T_cpu/T, S_p = T_same_mode(1)/T, E_p = S_p/p. Copy share per GPU.\n");

    double weak_omp1 = 0, weak_hybrid1 = 0;
    srand(42);
    for (int n : SIZES) {
        std::vector<float> x(n), y(n);
        for (int i = 0; i < n; ++i) {
            x[i] = float(rand() % 2001 - 1000);
            y[i] = float(rand() % 2001 - 1000);
        }
        std::vector<float> reference = y;
        saxpy_cpu(x.data(), reference.data(), n);

        printf("\nMode              N   p blocks     total_ms     S_seq       S_p       E_p  check\n");
        Result seq = benchmark(SEQ, 1, 0, gpus, x, y, reference);
        print_result(SEQ, n, 1, 0, seq, seq.total, seq.total);

        double omp1 = 0, hybrid1 = 0;
        for (int p : THREADS) {
            Result r = benchmark(OPENMP, p, 0, gpus, x, y, reference);
            if (p == 1) omp1 = r.total;
            print_result(OPENMP, n, p, 0, r, seq.total, omp1);
            if (n == 1000000 * p) {
                if (p == 1) weak_omp1 = r.total;
                printf("  Weak OpenMP: N/p=1000000, T(1000000,1)/T(N,p)=%.4f\n", weak_omp1 / r.total);
            }
        }
        for (int blocks : GRIDS) {
            Result r = benchmark(CUDA_ONLY, 1, blocks, gpus, x, y, reference);
            print_result(CUDA_ONLY, n, 1, blocks, r, seq.total, r.total);
        }
        double original_ms = 0;
        for (int p = 1; p <= gpu_count; ++p) {
            Result r = benchmark(HYBRID, p, HYBRID_BLOCKS, gpus, x, y, reference);
            if (p == 1) hybrid1 = r.total;
            if (p == gpu_count) original_ms = r.total;
            print_result(HYBRID, n, p, HYBRID_BLOCKS, r, seq.total, hybrid1);
            if (n == 4000000 * p) {
                if (p == 1) weak_hybrid1 = r.total;
                printf("  Weak OMP+CUDA: N/p=4000000, T(4000000,1)/T(N,p)=%.4f\n", weak_hybrid1 / r.total);
            }
        }
        compare_streams(gpus, gpu_count, x, y, reference, original_ms);
    }

    for (int id = 0; id < gpu_count; ++id) {
        CHECK(cudaSetDevice(id));
        for (cudaStream_t stream : gpus[id].streams)
            CHECK(cudaStreamDestroy(stream));
        CHECK(cudaEventDestroy(gpus[id].start));
        CHECK(cudaEventDestroy(gpus[id].stop));
        CHECK(cudaFree(gpus[id].x));
        CHECK(cudaFree(gpus[id].y));
    }
    return EXIT_SUCCESS;
}

// Upstream transpose_102 (src/pufferl.cu at PufferAI/PufferLib 5.0) past 2^31
// elements, against two candidate fixes. upstream_transpose.h is extracted
// verbatim from the upstream file by overflow_repro_job.sh (grid_size and the
// precision_t transpose_102), so this tests upstream's code, not a copy.
// Build: nvcc -O2 -arch=sm_80 -I<dir with upstream_transpose.h> this.cu
// Run:   ./transpose_overflow_check
#include <cstdio>
#include <cstdlib>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
typedef __nv_bfloat16 precision_t;
#define BLOCK_SIZE 256
#include "upstream_transpose.h"

// Fix A: 64-bit index math in the same 1D kernel.
__global__ void transpose_long(precision_t* dst, const precision_t* src, int A, int B, int C) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)A * B * C;
    if (idx >= total) {
        return;
    }
    long a = idx / ((long)B * C);
    long rem = idx % ((long)B * C);
    long b = rem / C;
    long c = rem % C;
    dst[b * A * C + a * C + c] = src[idx];
}
int grid_size_long(long N) {
    return (N + BLOCK_SIZE - 1) / BLOCK_SIZE;
}

// Fix B: a = blockIdx.y, 32-bit math within a row, 64-bit only for the offsets.
__global__ void transpose_2d(precision_t* dst, const precision_t* src, int A, int B, int C) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * C) {
        return;
    }
    long a = blockIdx.y;
    int b = idx / C;
    int c = idx % C;
    dst[(b * A + a) * C + c] = src[a * B * C + idx];
}

__device__ precision_t pattern(long i) {
    return __float2bfloat16((float)(i % 251));  // exact in bf16
}
__global__ void fill(precision_t* p, long n) {
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long)gridDim.x * blockDim.x) {
        p[i] = pattern(i);
    }
}
// Counts dst elements that differ from the transposed pattern (dst is (B, A, C)).
__global__ void count_bad(const precision_t* dst, int A, int B, int C, unsigned long long* bad) {
    long n = (long)A * B * C;
    unsigned long long local = 0;
    for (long j = (long)blockIdx.x * blockDim.x + threadIdx.x; j < n; j += (long)gridDim.x * blockDim.x) {
        long b = j / ((long)A * C), r = j % ((long)A * C), a = r / C, c = r % C;
        float want = __bfloat162float(pattern(a * B * C + b * C + c));
        if (__bfloat162float(dst[j]) != want) local++;
    }
    atomicAdd(bad, local);
}

static precision_t *src, *dst;
static unsigned long long* d_bad;

static unsigned long long check(int A, int B, int C) {
    cudaMemset(d_bad, 0, sizeof(*d_bad));
    count_bad<<<4096, 256>>>(dst, A, B, C, d_bad);
    unsigned long long bad;
    cudaMemcpy(&bad, d_bad, sizeof(bad), cudaMemcpyDeviceToHost);
    return bad;
}

static int launch(int which, int A, int B, int C, cudaStream_t s) {
    if (which == 0) {
        transpose_102<<<grid_size(A * B * C), BLOCK_SIZE, 0, s>>>(dst, src, A, B, C);
    } else if (which == 1) {
        transpose_long<<<grid_size_long((long)A * B * C), BLOCK_SIZE, 0, s>>>(dst, src, A, B, C);
    } else {
        transpose_2d<<<dim3(grid_size(B * C), A), BLOCK_SIZE, 0, s>>>(dst, src, A, B, C);
    }
    return cudaGetLastError();
}

static const char* names[3] = {"upstream", "fix_long", "fix_2d"};

static void run_case(int A, int B, int C) {
    long n = (long)A * B * C;
    fill<<<4096, 256>>>(src, n);
    cudaDeviceSynchronize();
    printf("case A=%d B=%d C=%d elements=%ld (%s 2^31-1)\n", A, B, C, n, n > 2147483647L ? ">" : "<=");
    for (int w = 0; w < 3; w++) {
        cudaMemset(dst, 0, n * sizeof(precision_t));
        int err = launch(w, A, B, C, 0);
        cudaError_t sync = cudaDeviceSynchronize();
        unsigned long long bad = check(A, B, C);
        float ms = 0;
        if (err == cudaSuccess) {
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0);
            cudaEventCreate(&e1);
            cudaEventRecord(e0);
            for (int r = 0; r < 20; r++) {
                launch(w, A, B, C, 0);
            }
            cudaEventRecord(e1);
            cudaEventSynchronize(e1);
            cudaEventElapsedTime(&ms, e0, e1);
            ms /= 20;
        }
        printf("  %-9s launch=%s sync=%s wrong=%llu/%ld time=%.3f ms\n", names[w],
            cudaGetErrorString((cudaError_t)err), cudaGetErrorString(sync), bad, n, ms);
    }
}

// Upstream captures train_epoch_gpu (which launches transpose_102) into a CUDA
// graph on the first epoch. What does the overflowing launch do under capture?
static void capture_case(int A, int B, int C) {
    long n = (long)A * B * C;
    fill<<<4096, 256>>>(src, n);
    cudaMemset(dst, 0, n * sizeof(precision_t));
    cudaDeviceSynchronize();
    cudaStream_t s;
    cudaStreamCreate(&s);
    cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
    int err = launch(0, A, B, C, s);
    cudaGraph_t g;
    cudaError_t end = cudaStreamEndCapture(s, &g);
    printf("capture A=%d B=%d C=%d: launch=%s end_capture=%s", A, B, C,
        cudaGetErrorString((cudaError_t)err), cudaGetErrorString(end));
    if (end == cudaSuccess) {
        cudaGraphExec_t ge;
        cudaError_t inst = cudaGraphInstantiate(&ge, g, 0);
        cudaError_t run = inst == cudaSuccess ? cudaGraphLaunch(ge, s) : inst;
        cudaStreamSynchronize(s);
        size_t nodes = 0;
        cudaGraphGetNodes(g, NULL, &nodes);
        printf(" instantiate=%s graph_launch=%s nodes=%zu wrong=%llu/%ld\n", cudaGetErrorString(inst),
            cudaGetErrorString(run), nodes, check(A, B, C), n);
    } else {
        printf("\n");
    }
    cudaGetLastError();
}

int main() {
    long max_n = 256L * 8192 * 1345;  // craftax_classic: 8192 agents (its config), horizon 256
    if (cudaMalloc(&src, max_n * sizeof(precision_t)) || cudaMalloc(&dst, max_n * sizeof(precision_t))) {
        printf("cudaMalloc failed\n");
        return 1;
    }
    cudaMalloc(&d_bad, sizeof(*d_bad));
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    printf("gpu: %s\n", prop.name);
    // Shipped configs (below the limit): breakout, nmmo3, drive, craftax_classic at horizon 128.
    run_case(64, 4096, 118);
    run_case(32, 4096, 1707);
    run_case(128, 8192, 973);
    run_case(128, 8192, 1345);
    // Default sweep ranges reach these (agents <= 16384, horizon <= 512).
    run_case(256, 8192, 1345);
    run_case(512, 4096, 1345);
    capture_case(128, 8192, 1345);
    capture_case(256, 8192, 1345);
    return 0;
}

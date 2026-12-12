// SPDX-License-Identifier: Apache-2.0
// Compare every partial score and ID to the pinned eight-row upstream kernel.
// Synthetic NVFP4 operands only. This test needs no checkpoint.
#include <cstdio>
#include <cstdint>
#include <algorithm>
#include <stdexcept>
#include <vector>
#include "model_format.hpp"
#include "kernels_gemm.cuh"
#include "kernels_ops.cuh"
#include "kernels_dflash2.cuh"
#include "kernels_tc.cuh"

using namespace q4;
#include "ish_head.cuh"

static void checked(cudaError_t code) {
    if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}

template<class T> struct Buffer {
    T* data = nullptr;
    explicit Buffer(size_t n) { checked(cudaMalloc(&data, sizeof(T)*n)); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { cudaFree(data); }
};

__device__ unsigned mix(unsigned x) {
    x = (x ^ (x>>16))*0x7feb352dU;
    x = (x ^ (x>>15))*0x846ca68bU;
    return x ^ (x>>16);
}

__global__ void fill(uint8_t* bytes, uint8_t* scales, float* gains, int rows, unsigned seed) {
    int r = blockIdx.x, t = threadIdx.x;
    if (r >= rows) return;
    unsigned n = r*128+t+seed;
    reinterpret_cast<uint2*>(bytes)[r*128+t] = make_uint2(mix(n), mix(~n));
    scales[r*128+t] = 0x28 + mix(n+seed)%32;
    if (!t) gains[r] = 0.25f + float(mix(r+seed)%1000)/1000;
}

constexpr int parts = 510;
constexpr int max_rows = 4096;

struct Matrix {
    Buffer<uint8_t> bytes, scales;
    Buffer<float> gains;
    Matrix(int rows, unsigned seed): bytes(rows*1024), scales(rows*128), gains(rows) {
        fill<<<rows,128>>>(bytes.data, scales.data, gains.data, rows, seed);
        checked(cudaGetLastError());
    }
};

struct Result {
    Buffer<int> keys{parts*max_rows};
    Buffer<float> scores{parts*max_rows};
};

template<class T> static void compare(Buffer<T>& ref, Buffer<T>& fast, int n) {
    std::vector<T> a(n), b(n);
    checked(cudaMemcpy(a.data(), ref.data, n*sizeof(T), cudaMemcpyDeviceToHost));
    checked(cudaMemcpy(b.data(), fast.data, n*sizeof(T), cudaMemcpyDeviceToHost));
    if (a != b) throw std::runtime_error("Partial maximum or winning ID differs");
}

static void run(int n, Matrix& x, Matrix& w, Result& ref, Result& fast) {
    for (int i=0; i<n; i+=8) {
        k_tc_lmhead_argmax_stage1_nvfp4_ldg128<<<parts,128>>>(
            x.bytes.data+i*1024, x.scales.data+i*128, w.bytes.data, w.scales.data, w.gains.data,
            ref.scores.data+i*parts, ref.keys.data+i*parts, std::min(8,n-i));
    }
    ish_head<8><<<dim3(parts,(n+63)/64),128>>>(
        (const uint4*)x.bytes.data, (const uint4*)x.scales.data,
        (const uint4*)w.bytes.data, (const uint4*)w.scales.data,
        w.gains.data, fast.scores.data, fast.keys.data, n);
    checked(cudaGetLastError());
    checked(cudaDeviceSynchronize());
    compare(ref.scores, fast.scores, n*parts);
    compare(ref.keys, fast.keys, n*parts);
}

int main() {
    try {
        Matrix x(max_rows,37), w(VOCAB_SIZE,417);
        Result ref, fast;
        for (int n: {1,7,8,9,31,32,63,64,65,127,257,2048,4096}) run(n,x,w,ref,fast);
        checked(cudaMemset(x.bytes.data,0,65*1024));
        run(65,x,w,ref,fast);  // Tied scores exercise the reduction order.
        std::puts("All partitions matched at every tested width, including ties.");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}

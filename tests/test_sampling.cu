// SPDX-License-Identifier: Apache-2.0
// Synthetic weights only. Reuse the actual decoder's projection and sampler.
#define main ish_decoder_entry
#include "engine.cu"
#undef main
#include <cassert>

constexpr int rows = 257;
constexpr int width = q4_sample::SAMPLE_TOPK;

__global__ void synthetic(__nv_bfloat16* out, int n, unsigned seed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned x = static_cast<unsigned>(i) + seed;
    x = (x ^ (x >> 16)) * 0x7feb352dU;
    x = (x ^ (x >> 15)) * 0x846ca68bU;
    out[i] = __float2bfloat16((float(x >> 8) / 16777216.0f - .5f) * .4f);
}

struct Weights {
    __nv_bfloat16* data = nullptr;
    Weights() {
        CUDA_CHECK(cudaMalloc(&data, size_t(VOCAB_SIZE)*HIDDEN_SIZE*sizeof(*data)));
        synthetic<<<VOCAB_SIZE*HIDDEN_SIZE/256,256>>>(data,VOCAB_SIZE*HIDDEN_SIZE,177);
    }
    ~Weights() { cudaFree(data); }
    Weights(const Weights&) = delete;
    Weights& operator=(const Weights&) = delete;
};

struct Choices {
    std::vector<float> score;
    std::vector<int> ids;
    Choices(): score(rows*width), ids(rows*width) {}
};

static void buffers(Qwen4Engine& e) {
    e.pf_max_c = 4096;
    e.sample_cfg.temp = 0.6f;
    e.enable_sampling = true;
    e.stop_ids.clear();
    e.use_jmeans_sample = false;
    CUBLAS_CHECK(cublasLtCreate(&e.cublas_lt));
    CUDA_CHECK(cudaMalloc(&e.d_cublas_ws, e.cublas_ws_bytes));
    CUDA_CHECK(cudaMalloc(&e.d_pf_moe_part8, size_t(e.pf_max_c)*TOP_K*HIDDEN_SIZE*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&e.d_pf_x_in, rows*HIDDEN_SIZE*sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&e.d_sample_logits, 8*VOCAB_SIZE*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&e.d_topk_v, 8*width*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&e.d_topk_i, 8*width*sizeof(int)));
    CUDA_CHECK(cudaMalloc(&e.d_topk_part_v, 8*width*width*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&e.d_topk_part_i, 8*width*width*sizeof(int)));
    synthetic<<<rows*HIDDEN_SIZE/256,256>>>(e.d_pf_x_in,rows*HIDDEN_SIZE,313);
}

static Choices reference(Qwen4Engine& e) {
    Choices out;
    for (int i=0; i<rows; i+=8) {
        int n = std::min(rows-i,8);
        e.d_x_in = e.d_pf_x_in + i*HIDDEN_SIZE;
        e.dispatch_sampled_lmhead(n);
        CUDA_CHECK(cudaMemcpy(out.score.data()+i*width, e.d_topk_v, n*width*sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(out.ids.data()+i*width, e.d_topk_i, n*width*sizeof(int), cudaMemcpyDeviceToHost));
    }
    e.d_x_in = nullptr;
    return out;
}

static Choices projected(Qwen4Engine& e) {
    Choices out;
    std::mt19937_64 rng(42);
    std::vector<int64_t> pred(rows, -1), offer(rows, -1);
    e.ish_sample(offer, pred.data(), rng);
    auto* data = e.d_pf_moe_part8;
    CUDA_CHECK(cudaMemcpy(out.score.data(),data,rows*width*sizeof(float),cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(out.ids.data(),data+rows*width,rows*width*sizeof(int),cudaMemcpyDeviceToHost));
    return out;
}

static void verify_rng(Qwen4Engine& e, const Choices& wide, int end, bool stop) {
    std::mt19937_64 expected(617), actual(617);
    std::vector<int64_t> draft(rows,-1), pred(rows,-1), target(rows,-1);
    for (int i=0; i<end; i++) {
        auto dist = q4_sample::build_sample_dist(wide.score.data()+i*width,wide.ids.data()+i*width,e.sample_cfg);
        target[i] = q4_sample::sample_from_dist(dist,expected);
        if (i+1<end || (i+1<rows && stop)) draft[i+1] = target[i];
    }
    e.stop_ids.clear();
    if (stop) e.stop_ids.insert(target[end-1]);
    e.ish_sample(draft, pred.data(), actual);
    if (pred != target || actual != expected) {
        fprintf(stderr, "Unexpected sampling state after %d rows, stop=%d\n",end,int(stop));
        std::exit(1);
    }
}

int main() {
    Weights w;
    Qwen4Engine e;
    e.lm_head = w.data;
    buffers(e);
    Choices ref = reference(e), wide = projected(e);
    int diff=0;
    float error=0;
    for (int j=0; j<rows*width; ++j) {
        diff += ref.ids[j] != wide.ids[j];
        error = std::max(error, std::abs(ref.score[j]-wide.score[j]));
    }
    printf("top64 id differences %d of %d, max score error %.9g\n",diff,rows*width,double(error));
    for(int n : {1,7,8,9,63,64,65,127,128,129,255,256,257}) verify_rng(e,wide,n,false);
    verify_rng(e,wide,19,true);
    e.sample_cfg.top_k = 1;
    verify_rng(e,wide,37,false);
    puts("All rejection, stop and sampling-state tests passed.");
    return diff || error > 0.0001f;
}

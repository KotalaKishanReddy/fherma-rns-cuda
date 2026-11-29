#include "fherma.h"
#include "warp-encode.cuh"
#include "warp-alpha.cuh"
#include "warp-stages.cuh"
#include "warp-tables.hpp"
#include <algorithm>
#include <cstring>
#include <memory>

namespace {
void check(cudaError_t err) {
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
}

template<class T> struct Buffer {
    T* ptr = nullptr;
    void allocate(size_t n) { check(cudaMalloc(&ptr,n*sizeof(T))); }
    void upload(const std::vector<T>& v) {
        allocate(v.size());
        check(cudaMemcpy(ptr,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice));
    }
    ~Buffer() { cudaFree(ptr); }
};

struct Plan {
    unsigned batch,n,l,gap;
    size_t words,chunk;
    Buffer<uint32_t> coefficients,encoded,spectrum,weighted,primes,q,forward,inverse;
    Buffer<uint8_t> encode_matrix,crt_matrix;
    Buffer<uint64_t> mu;
    Buffer<float> invp;
    Buffer<bytecrt::warp_ntt::Mod> mods;
    Buffer<bytecrt::warp_ntt::Twiddle> roots;
    uint32_t* staging = nullptr;
    cudaStream_t stream = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t executable = nullptr;
    ~Plan() {
        if (executable) cudaGraphExecDestroy(executable);
        if (graph) cudaGraphDestroy(graph);
        if (stream) cudaStreamDestroy(stream);
        if (staging) cudaFreeHost(staging);
    }
};

template<unsigned N,unsigned P,unsigned Kpad>
void record(Plan& s) {
    for (unsigned j=0;j<s.batch;++j) {
        auto* coefficients=s.coefficients.ptr+size_t(j)*N*s.l;
        bytecrt::launch_encode_mma32_warp_transposed(N,s.l,P,coefficients,
            s.encode_matrix.ptr,s.primes.ptr,s.mu.ptr,s.encoded.ptr,s.stream,s.words);
        bytecrt::warp_ntt::forward<N,P><<<dim3(32,2*P),256,0,s.stream>>>(
            s.encoded.ptr,s.spectrum.ptr,s.forward.ptr,s.roots.ptr,s.mods.ptr);
        // The middle kernel no longer needs the encoder's output.
        bytecrt::warp_ntt::middle<N,P><<<dim3(N/2048,P),256,0,s.stream>>>(
            s.spectrum.ptr,s.encoded.ptr,s.inverse.ptr,s.roots.ptr,s.mods.ptr);
        bytecrt::warp_ntt::inverse<N,P,Kpad><<<dim3(256,(P+7)/8),256,0,s.stream>>>(
            s.encoded.ptr,s.weighted.ptr,s.roots.ptr,s.mods.ptr);
        // Reuse this product's first operand only after it was fully encoded.
        bytecrt::launch_g1_crt32_warp_alpha_transposed(s.l==55?1747:868,N,
            reinterpret_cast<const uint8_t*>(s.weighted.ptr),s.crt_matrix.ptr,
            s.invp.ptr,s.q.ptr,s.gap,coefficients,s.stream);
        check(cudaGetLastError());
    }
}
}

void* fherma_init(const fherma::Point& p) {
    if (!p.B || p.B>128 || !((p.N==65536 && p.W==1747 && p.L==55) ||
                             (p.N==32768 && p.W==868 && p.L==28)) || p.q.data.size()!=p.L)
        throw std::runtime_error("unsupported RNS point");
    const auto plan=bytecrt::make_rns_plan(p.N,p.W,p.q.data);
    using namespace bytecrt::rns_detail;
    Words product{1},qm1=p.q.data;
    for (auto prime:plan.primes) mul_small(product,prime);
    subtract(qm1,Words{1});
    auto bound=multiply(qm1,qm1);
    mul_small(bound,4*p.N);
    if (compare(product,bound)<=0) throw std::runtime_error("insufficient CRT range");
    auto s=std::make_unique<Plan>();
    s->batch=p.B; s->n=p.N; s->l=p.L; s->gap=plan.gap;
    s->words=size_t(p.B)*p.N*p.L;
    s->chunk=std::min(s->words,size_t(16)<<20);
    check(cudaMallocHost(&s->staging,s->chunk*sizeof(uint32_t)));
    s->coefficients.allocate(2*s->words);
    size_t planes=size_t(p.N)*plan.pcount;
    s->encoded.allocate(2*planes);
    s->spectrum.allocate(2*planes);
    s->weighted.allocate(size_t(p.N)*plan.kpad/4);
    check(cudaMemset(s->weighted.ptr,0,size_t(p.N)*plan.kpad));
    s->encode_matrix.upload(bytecrt::make_encode_b(p.L,plan.pcount,plan.primes));
    s->crt_matrix.upload(plan.b_byte_matrix);
    s->primes.upload(plan.primes);
    s->q.upload(p.q.data);
    std::vector<uint64_t> mu;
    for (auto prime:plan.primes) mu.push_back(UINT64_MAX/prime);
    s->mu.upload(mu);
    s->invp.upload(std::vector<float>(plan.invp.begin(),plan.invp.end()));
    const auto tables=bytecrt::warp_ntt::make_tables(plan);
    s->roots.upload(tables.roots); s->mods.upload(tables.mods);
    s->forward.upload(tables.forward_phase); s->inverse.upload(tables.inverse_phase);
    check(cudaStreamCreateWithFlags(&s->stream,cudaStreamNonBlocking));
    check(cudaStreamBeginCapture(s->stream,cudaStreamCaptureModeThreadLocal));
    if (p.N==65536) record<65536,114,480>(*s);
    else record<32768,57,256>(*s);
    check(cudaStreamEndCapture(s->stream,&s->graph));
    check(cudaGraphInstantiate(&s->executable,s->graph,nullptr,nullptr,0));
    return s.release();
}

void fherma_h2d(void* ptr,const fherma::Inputs& in) {
    auto& s=*static_cast<Plan*>(ptr);
    auto* dst=s.coefficients.ptr;
    for (const auto* tensor:{&in.a,&in.b}) {
        if (tensor->data.size()!=s.words) throw std::runtime_error("input size");
        for (size_t at=0;at<s.words;at+=s.chunk) {
            size_t bytes=std::min(s.chunk,s.words-at)*sizeof(uint32_t);
            std::memcpy(s.staging,tensor->data.data()+at,bytes);
            check(cudaMemcpy(dst+at,s.staging,bytes,cudaMemcpyHostToDevice));
        }
        dst+=s.words;
    }
}
fherma::Outputs fherma_run(void* ptr,const fherma::Inputs&) {
    auto& s=*static_cast<Plan*>(ptr);
    check(cudaGraphLaunch(s.executable,s.stream));
    check(cudaStreamSynchronize(s.stream));
    return {};
}
fherma::Outputs fherma_d2h(void* ptr,fherma::Outputs out) {
    auto& s=*static_cast<Plan*>(ptr);
    out.c.shape={s.batch,s.n,s.l};
    out.c.data.reserve(s.words);
    for (size_t at=0;at<s.words;at+=s.chunk) {
        size_t n=std::min(s.chunk,s.words-at);
        check(cudaMemcpy(s.staging,s.coefficients.ptr+at,n*sizeof(uint32_t),cudaMemcpyDeviceToHost));
        out.c.data.insert(out.c.data.end(),s.staging,s.staging+n);
    }
    return out;
}
void fherma_free(void* ptr) { delete static_cast<Plan*>(ptr); }

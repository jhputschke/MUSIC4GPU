// CUDA implementation of StringSourceGPU (see StringSourceGPU.h): the same
// algorithm as the Metal kernel string_source_fill in music_kernels.metal.
// The library is built with --use_fast_math (expf, coshf, sinhf become the
// fast intrinsics, ~1e-6 relative: below what the float source buffer holds);
// divisions that set the grid's geometry keep round-to-nearest (__fdiv_rn).

#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include "StringSourceGPU.h"
#include "CUDAPipelines.h"

namespace {

__global__ void string_source_fill(const float* __restrict__ st,
                                   const float* __restrict__ rm,
                                   float* __restrict__ out,
                                   StringSourceParams p) {
    const int N = p.nx * p.ny * p.neta;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= N) return;
    const int ix   = c % p.nx;
    const int iy   = (c / p.nx) % p.ny;
    const int ieta = c / (p.nx * p.ny);
    const float x   = p.x0 + (float)ix * p.dx;
    const float y   = p.y0 + (float)iy * p.dy;
    const float eta = p.eta0 + (float)ieta * p.deta;
    const float rs2 = 0.70710678118654752f;
    float j0 = 0.f, j3 = 0.f;
    for (int k = 0; k < p.n_strings; ++k) {
        const float* f = st + k * p.string_fields;
        const float el = f[0], er = f[1], sx = f[6], se = f[7];
        const float skx = f[9], ske = f[10];
        if (eta < el - ske || eta > er + ske) continue;
        const float frac = fminf(fmaxf(__fdiv_rn(eta - el, fmaxf(p.small_eps, er - el)), 0.f), 1.f);
        const float xT = 0.5f * (f[2] + f[3]) + p.shift_frac * (0.5f - frac) * 0.5f * (f[2] - f[3]);
        const float xd = x - xT;
        if (fabsf(xd) > skx) continue;
        const float yT = 0.5f * (f[4] + f[5]) + p.shift_frac * (0.5f - frac) * 0.5f * (f[4] - f[5]);
        const float yd = y - yT;
        if (fabsf(yd) > skx) continue;
        const float L = f[11], R = f[12], Ln = f[13], Rn = f[14];
        float ex = 0.f;
        const float is = __fdiv_rn(rs2, se);
        if (f[15] != 0.f && eta > Ln - ske && eta < L + ske)
            ex += 0.5f * (erfcf((Ln - eta) * is) - erfcf((L - eta) * is));
        if (f[16] != 0.f && eta > R - ske && eta < Rn + ske)
            ex += 0.5f * (erfcf((R - eta) * is) - erfcf((Rn - eta) * is));
        if (ex == 0.f) continue;
        const float exy = expf(__fdiv_rn(-(xd * xd + yd * yd), 2.f * sx * sx));
        const float e_local = p.inv_tau * exy * ex * f[8];
        const float de = er - el;
        const float den = copysignf(fmaxf(p.small_eps, fabsf(de)), de);
        const float ys = f[17] + __fdiv_rn(f[18] - f[17], den) * (eta - el);
        j0 += e_local * coshf(ys - eta);
        j3 += e_local * sinhf(ys - eta);
    }
    for (int k = 0; k < p.n_remnants; ++k) {
        const float* f = rm + k * p.remnant_fields;
        const float xd = x - f[2];
        const float skx = f[6], ske = f[7];
        if (fabsf(xd) > skx) continue;
        const float yd = y - f[3];
        if (fabsf(yd) > skx) continue;
        const float se = f[5];
        float eL = 0.f, eR = 0.f;
        if (f[0] != 0.f) {
            const float d = fabsf(eta - f[9]);
            if (d < ske) eL = expf(__fdiv_rn(-d * d, 2.f * se * se));
        }
        if (f[1] != 0.f) {
            const float d = fabsf(eta - f[10]);
            if (d < ske) eR = expf(__fdiv_rn(-d * d, 2.f * se * se));
        }
        const float cl = p.inv_tau * (eL * f[11] * coshf(f[13] - eta)
                                      + eR * f[12] * coshf(f[14] - eta));
        if (!(cl > 0.f)) continue;
        const float sl = p.inv_tau * (eL * f[11] * sinhf(f[13] - eta)
                                      + eR * f[12] * sinhf(f[14] - eta));
        const float sx = f[4];
        const float exy = f[8] * expf(__fdiv_rn(-(xd * xd + yd * yd), 2.f * sx * sx));
        j0 += exy * cl;
        j3 += exy * sl;
    }
    out[0 * N + c] = j0 * p.scale;
    out[1 * N + c] = 0.f;
    out[2 * N + c] = 0.f;
    out[3 * N + c] = j3 * p.scale;
}

bool ss_check(cudaError_t err, const char* what) {
    if (err == cudaSuccess) return true;
    fprintf(stderr, "[MUSIC-GPU] StringSourceGPU %s: %s\n", what, cudaGetErrorString(err));
    return false;
}

// a device buffer of at least `bytes` (kept when large enough)
bool ensure(float*& b, size_t& have, size_t bytes) {
    if (b && have >= bytes) return true;
    if (b) cudaFree(b);
    b = nullptr;
    have = 0;
    const size_t n = bytes + bytes / 4 + 256;
    if (!ss_check(cudaMalloc(&b, n), "cudaMalloc")) return false;
    have = n;
    return true;
}

}  // namespace

struct StringSourceGPU::Impl {
    float *st = nullptr, *rm = nullptr, *out = nullptr;
    size_t st_bytes = 0, rm_bytes = 0, out_bytes = 0;
    ~Impl() {
        for (float* b : {st, rm, out})
            if (b) cudaFree(b);
    }
};

StringSourceGPU::StringSourceGPU() : impl_(new Impl) {}
StringSourceGPU::~StringSourceGPU() { delete impl_; }

bool StringSourceGPU::available() {
    // MUSIC's device set-up (device 0, MUSIC_CUDA_SYNC) before any other CUDA call
    return CUDAPipelines::instance().initialize();
}

bool StringSourceGPU::fill(const StringSourceParams& p, const float* strings,
                           const float* remnants, float* out) {
    if (!available()) return false;
    Impl& m = *impl_;
    const size_t N = (size_t)p.nx * p.ny * p.neta;
    const size_t sb = sizeof(float) * (size_t)p.n_strings * p.string_fields;
    const size_t rb = sizeof(float) * (size_t)p.n_remnants * p.remnant_fields;
    if (!ensure(m.st, m.st_bytes, sb) || !ensure(m.rm, m.rm_bytes, rb) ||
        !ensure(m.out, m.out_bytes, 4 * N * sizeof(float)))
        return false;
    if (sb && !ss_check(cudaMemcpy(m.st, strings, sb, cudaMemcpyHostToDevice), "cudaMemcpy"))
        return false;
    if (rb && !ss_check(cudaMemcpy(m.rm, remnants, rb, cudaMemcpyHostToDevice), "cudaMemcpy"))
        return false;
    const int block = 256;
    const int grid = (int)((N + block - 1) / block);
    string_source_fill<<<grid, block>>>(m.st, m.rm, m.out, p);
    if (!ss_check(cudaGetLastError(), "string_source_fill launch")) return false;
    return ss_check(cudaMemcpy(out, m.out, 4 * N * sizeof(float), cudaMemcpyDeviceToHost),
                    "string_source_fill result");
}

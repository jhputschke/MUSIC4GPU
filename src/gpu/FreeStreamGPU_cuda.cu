// CUDA implementation of FreeStreamGPU (see FreeStreamGPU.h): the same
// algorithm as the Metal kernel fs_stream_tensor_2d in music_kernels.metal.
// The device is set up by CUDAPipelines::initialize() first, so that its
// device flags (MUSIC_CUDA_SYNC) are applied before any CUDA context exists.

#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include "FreeStreamGPU.h"
#include "CUDAPipelines.h"
#include "gpu_types.h"

namespace {

__device__ __forceinline__ float fs_h00(float t) { return (2.f * t - 3.f) * t * t + 1.f; }
__device__ __forceinline__ float fs_h10(float t) { return ((t - 2.f) * t + 1.f) * t; }
__device__ __forceinline__ float fs_h01(float t) { return (3.f - 2.f * t) * t * t; }
__device__ __forceinline__ float fs_h11(float t) { return (t - 1.f) * t * t; }

// One thread per cell; see the Metal kernel for the description.  The grid
// index arithmetic uses round-to-nearest division (__fdiv_rn), as the CPU does,
// although the library is built with --use_fast_math.
__global__ void fs_stream_tensor_2d(const float* __restrict__ z,
                                    const float* __restrict__ zx,
                                    const float* __restrict__ zy,
                                    const float* __restrict__ zxy,
                                    float* __restrict__ shifted,
                                    float* __restrict__ out,
                                    FSStream2DParams p,
                                    const float* __restrict__ cos_phi,
                                    const float* __restrict__ sin_phi) {
    const int N = p.nx * p.ny;
    const int is = blockIdx.x * blockDim.x + threadIdx.x;
    if (is >= N) return;
    const int ix = is / p.ny;
    const int iy = is - p.ny * ix;
    const float x = (float)ix * p.dx + p.xmin;
    const float y = (float)iy * p.dy + p.ymin;
    const float xmax_n = (float)(p.nx - 1) * p.dx + p.xmin;
    const float ymax_n = (float)(p.ny - 1) * p.dy + p.ymin;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a4 = 0.f, a5 = 0.f, a7 = 0.f;
    float* sh = shifted + (size_t)is * (size_t)p.nphi;
    for (int k = 0; k < p.nphi; ++k) {
        const float c = cos_phi[k];
        const float s = sin_phi[k];
        const float x_new = x - c * p.dtau;
        const float y_new = y - s * p.dtau;
        const float fx = __fdiv_rn(x_new - p.xmin, p.dx);
        const float fy = __fdiv_rn(y_new - p.ymin, p.dy);
        const float fxf = floorf(fx);
        const float fyf = floorf(fy);
        if (fxf >= 1.f && fxf < (float)(p.nx - 1) && fyf >= 1.f && fyf < (float)(p.ny - 1)) {
            const int i = (int)fxf;
            const int j = (int)fyf;
            const float t = fx - fxf;
            const float u = fy - fyf;
            const int c00 = p.ny * i + j;
            const int c10 = c00 + p.ny;
            const int c01 = c00 + 1;
            const int c11 = c10 + 1;
            const float lin = (1.f - t) * (1.f - u) * z[c00] + t * (1.f - u) * z[c10]
                            + (1.f - t) * u * z[c01] + t * u * z[c11];
            float cub = 0.f;
            if (p.xmin < x_new && x_new < xmax_n && p.ymin < y_new && y_new < ymax_n) {
                const float ht0 = fs_h00(t), ht1 = fs_h01(t);
                const float gt0 = fs_h10(t) * p.dx, gt1 = fs_h11(t) * p.dx;
                const float hu0 = fs_h00(u), hu1 = fs_h01(u);
                const float gu0 = fs_h10(u) * p.dy, gu1 = fs_h11(u) * p.dy;
                cub = z[c00] * ht0 * hu0 + z[c10] * ht1 * hu0
                    + z[c01] * ht0 * hu1 + z[c11] * ht1 * hu1
                    + zx[c00] * gt0 * hu0 + zx[c10] * gt1 * hu0
                    + zx[c01] * gt0 * hu1 + zx[c11] * gt1 * hu1
                    + zy[c00] * ht0 * gu0 + zy[c10] * ht1 * gu0
                    + zy[c01] * ht0 * gu1 + zy[c11] * ht1 * gu1
                    + zxy[c00] * gt0 * gu0 + zxy[c10] * gt1 * gu0
                    + zxy[c01] * gt0 * gu1 + zxy[c11] * gt1 * gu1;
            }
            sh[k] = (cub > 0.f) ? cub : lin;
        }
        const float v = sh[k];
        a0 += v;
        a1 += v * c;
        a2 += v * s;
        a4 += v * (c * c);
        a5 += v * (c * s);
        a7 += v * (s * s);
    }
    const float f = __fdiv_rn(p.dphip, p.tau);
    out[0 * N + is] = a0 * f;
    out[1 * N + is] = a1 * f;
    out[2 * N + is] = a2 * f;
    out[3 * N + is] = 0.f;
    out[4 * N + is] = a4 * f;
    out[5 * N + is] = a5 * f;
    out[6 * N + is] = 0.f;
    out[7 * N + is] = a7 * f;
    out[8 * N + is] = 0.f;
    out[9 * N + is] = 0.f;
}

bool fs_check(cudaError_t err, const char* what) {
    if (err == cudaSuccess) return true;
    fprintf(stderr, "[MUSIC-GPU] FreeStreamGPU %s: %s\n", what, cudaGetErrorString(err));
    return false;
}

}  // namespace

struct FreeStreamGPU::Impl {
    float *z = nullptr, *zx = nullptr, *zy = nullptr, *zxy = nullptr;
    float *shifted = nullptr, *out = nullptr, *cs = nullptr, *sn = nullptr;
    FSStream2DParams p{};
    int n = 0;

    void release() {
        for (float** b : {&z, &zx, &zy, &zxy, &shifted, &out, &cs, &sn}) {
            if (*b) cudaFree(*b);
            *b = nullptr;
        }
    }
    ~Impl() { release(); }
};

FreeStreamGPU::FreeStreamGPU() : impl_(new Impl) {}
FreeStreamGPU::~FreeStreamGPU() { delete impl_; }

bool FreeStreamGPU::available() {
    // MUSIC's device set-up (device 0, MUSIC_CUDA_SYNC) before any other CUDA call
    return CUDAPipelines::instance().initialize();
}

const char* FreeStreamGPU::backend() {
    static std::string name;
    if (name.empty()) {
        int dev = 0;
        cudaDeviceProp prop;
        name = "CUDA";
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaGetDeviceProperties(&prop, dev) == cudaSuccess)
            name += std::string(" (") + prop.name + ")";
    }
    return name.c_str();
}

bool FreeStreamGPU::setup(int nx, int ny, int nphi, float dx, float dy,
                          float xmin, float ymin, const float* z,
                          const float* zx, const float* zy, const float* zxy,
                          const float* cos_phi, const float* sin_phi) {
    Impl& m = *impl_;
    if (!available() || nx < 4 || ny < 4 || nphi < 1) return false;
    m.release();
    m.n = nx * ny;
    const size_t cells = sizeof(float) * (size_t)m.n;
    const size_t dirs = sizeof(float) * (size_t)nphi;
    bool ok = fs_check(cudaMalloc(&m.z, cells), "cudaMalloc") &&
              fs_check(cudaMalloc(&m.zx, cells), "cudaMalloc") &&
              fs_check(cudaMalloc(&m.zy, cells), "cudaMalloc") &&
              fs_check(cudaMalloc(&m.zxy, cells), "cudaMalloc") &&
              fs_check(cudaMalloc(&m.cs, dirs), "cudaMalloc") &&
              fs_check(cudaMalloc(&m.sn, dirs), "cudaMalloc") &&
              fs_check(cudaMalloc(&m.shifted, cells * (size_t)nphi), "cudaMalloc") &&
              fs_check(cudaMalloc(&m.out, cells * 10), "cudaMalloc");
    ok = ok && fs_check(cudaMemcpy(m.z, z, cells, cudaMemcpyHostToDevice), "cudaMemcpy") &&
         fs_check(cudaMemcpy(m.zx, zx, cells, cudaMemcpyHostToDevice), "cudaMemcpy") &&
         fs_check(cudaMemcpy(m.zy, zy, cells, cudaMemcpyHostToDevice), "cudaMemcpy") &&
         fs_check(cudaMemcpy(m.zxy, zxy, cells, cudaMemcpyHostToDevice), "cudaMemcpy") &&
         fs_check(cudaMemcpy(m.cs, cos_phi, dirs, cudaMemcpyHostToDevice), "cudaMemcpy") &&
         fs_check(cudaMemcpy(m.sn, sin_phi, dirs, cudaMemcpyHostToDevice), "cudaMemcpy") &&
         fs_check(cudaMemset(m.shifted, 0, cells * (size_t)nphi), "cudaMemset");
    if (!ok) {
        m.release();
        return false;
    }
    m.p.nx = nx;
    m.p.ny = ny;
    m.p.nphi = nphi;
    m.p.dx = dx;
    m.p.dy = dy;
    m.p.xmin = xmin;
    m.p.ymin = ymin;
    m.p.dphip = (float)(2.0 * 3.14159265358979323846 / (double)nphi);
    return true;
}

bool FreeStreamGPU::stress_tensor(float tau, float dtau, float* out) {
    Impl& m = *impl_;
    if (!m.out) return false;
    m.p.tau = tau;
    m.p.dtau = dtau;
    const int block = 256;
    const int grid = (m.n + block - 1) / block;
    fs_stream_tensor_2d<<<grid, block>>>(m.z, m.zx, m.zy, m.zxy, m.shifted,
                                         m.out, m.p, m.cs, m.sn);
    if (!fs_check(cudaGetLastError(), "fs_stream_tensor_2d launch")) return false;
    return fs_check(cudaMemcpy(out, m.out, sizeof(float) * (size_t)m.n * 10,
                               cudaMemcpyDeviceToHost),
                    "fs_stream_tensor_2d result");
}

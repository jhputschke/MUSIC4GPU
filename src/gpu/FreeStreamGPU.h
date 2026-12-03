// Free streaming in 2+1D on the GPU (Metal: FreeStreamGPU.mm, CUDA:
// FreeStreamGPU_cuda.cu): freestream-milne's
// freeStream + calculateStressTensor for one time step, done by the kernel
// fs_stream_tensor_2d (music_kernels.metal, FreeStreamGPU_cuda.cu).  X-SCAPE's FreestreamMilneWrapper
// uses it when <Preequilibrium><FreestreamMilne><gpu> is 1; freestream-milne
// keeps the Landau matching on the CPU.  Plain C++ interface (no Metal types).
#pragma once

class FreeStreamGPU {
public:
    FreeStreamGPU();
    ~FreeStreamGPU();
    FreeStreamGPU(const FreeStreamGPU&) = delete;
    FreeStreamGPU& operator=(const FreeStreamGPU&) = delete;

    // A GPU back-end is compiled in, and its device, MUSIC's shader library and
    // the fs_stream_tensor_2d kernel are there.
    static bool available();
    // What runs it, e.g. "Metal (Apple M3 Max)" or "CUDA (NVIDIA GB10)".
    static const char* backend();

    // The grid (nx x ny cells, index is = ny * ix + iy, node coordinates
    // xmin + ix * dx and ymin + iy * dy), nphi directions with their cos and
    // sin, the density at the nodes and its bicubic spline's node derivatives
    // dz/dx, dz/dy, d2z/dxdy (nx * ny values each).  The per-direction buffer
    // starts at 0, as freestream-milne's shiftedDensity.
    bool setup(int nx, int ny, int nphi, float dx, float dy, float xmin,
               float ymin, const float* z, const float* zx, const float* zy,
               const float* zxy, const float* cos_phi, const float* sin_phi);

    // The ten components of T^{mu nu} at tau into out[ivar * nx * ny + is];
    // dtau = tau - tau0.  Blocks until the GPU is done.
    bool stress_tensor(float tau, float dtau, float* out);

private:
    struct Impl;
    Impl* impl_;
};

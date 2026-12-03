// Metal implementation of FreeStreamGPU (see FreeStreamGPU.h).  Uses the device,
// command queue and shader library that MetalPipelines loads for MUSIC.

#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include "FreeStreamGPU.h"
#include "MetalPipelines.h"
#include "gpu_types.h"

// The library is built without ARC: an object from new... is ours until
// released (with ARC, dropping the reference is enough).
inline void mtl_release(id<MTLBuffer>& b) {
#if !__has_feature(objc_arc)
    if (b) [b release];
#endif
    b = nil;
}

struct FreeStreamGPU::Impl {
    id<MTLComputePipelineState> pso = nil;
    id<MTLCommandQueue> queue = nil;      // MetalPipelines' (not ours)
    id<MTLBuffer> z = nil, zx = nil, zy = nil, zxy = nil;
    id<MTLBuffer> shifted = nil, out = nil, cs = nil, sn = nil;
    FSStream2DParams p{};
    int n = 0;

    // the buffers of the last setup (one set per event)
    void release() {
        for (id<MTLBuffer>* b : {&z, &zx, &zy, &zxy, &shifted, &out, &cs, &sn})
            mtl_release(*b);
    }
    ~Impl() { release(); }
};

namespace {
// The kernel's pipeline, made once (nil: no Metal, no library, or a metallib
// without fs_stream_tensor_2d).
id<MTLComputePipelineState> fs_pipeline() {
    static bool tried = false;
    static id<MTLComputePipelineState> pso = nil;
    if (tried) return pso;
    tried = true;
    MetalPipelines& mp = MetalPipelines::instance();
    if (!mp.ready() && !mp.initialize()) return nil;
    id<MTLDevice> dev = (__bridge id<MTLDevice>)mp.metal_device();
    id<MTLLibrary> lib = (__bridge id<MTLLibrary>)mp.metal_library();
    if (!dev || !lib) return nil;
    id<MTLFunction> fn = [lib newFunctionWithName:@"fs_stream_tensor_2d"];
    if (!fn) {
        fprintf(stderr, "[MUSIC-GPU] fs_stream_tensor_2d is not in %s: free "
                        "streaming stays on the CPU (rebuild MUSIC)\n",
                mp.library_path().c_str());
        return nil;
    }
    NSError* err = nil;
    pso = [dev newComputePipelineStateWithFunction:fn error:&err];
#if !__has_feature(objc_arc)
    [fn release];                         // the pipeline keeps what it needs
#endif
    if (!pso) {
        fprintf(stderr, "[MUSIC-GPU] fs_stream_tensor_2d: %s\n",
                err ? [[err localizedDescription] UTF8String] : "no pipeline");
    }
    return pso;
}

id<MTLBuffer> shared_buffer(size_t bytes, const void* src = nullptr) {
    MetalPipelines& mp = MetalPipelines::instance();
    id<MTLDevice> dev = (__bridge id<MTLDevice>)mp.metal_device();
    id<MTLBuffer> b = src
        ? [dev newBufferWithBytes:src length:bytes options:MTLResourceStorageModeShared]
        : [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (b && !src) std::memset([b contents], 0, bytes);
    return b;
}
}  // namespace

FreeStreamGPU::FreeStreamGPU() : impl_(new Impl) {}
FreeStreamGPU::~FreeStreamGPU() { delete impl_; }

bool FreeStreamGPU::available() { return fs_pipeline() != nil; }

const char* FreeStreamGPU::backend() {
    static std::string name;
    if (name.empty()) {
        MetalPipelines& mp = MetalPipelines::instance();
        id<MTLDevice> dev = (__bridge id<MTLDevice>)mp.metal_device();
        name = std::string("Metal") +
               (dev ? std::string(" (") + [[dev name] UTF8String] + ")" : "");
    }
    return name.c_str();
}

bool FreeStreamGPU::setup(int nx, int ny, int nphi, float dx, float dy,
                          float xmin, float ymin, const float* z,
                          const float* zx, const float* zy, const float* zxy,
                          const float* cos_phi, const float* sin_phi) {
    @autoreleasepool {
        Impl& m = *impl_;
        m.pso = fs_pipeline();
        if (!m.pso || nx < 4 || ny < 4 || nphi < 1) return false;
        m.queue = (__bridge id<MTLCommandQueue>)MetalPipelines::instance().metal_queue();
        m.release();                      // the last event's buffers
        m.n = nx * ny;
        const size_t cells = sizeof(float) * (size_t)m.n;
        m.z   = shared_buffer(cells, z);
        m.zx  = shared_buffer(cells, zx);
        m.zy  = shared_buffer(cells, zy);
        m.zxy = shared_buffer(cells, zxy);
        m.cs  = shared_buffer(sizeof(float) * (size_t)nphi, cos_phi);
        m.sn  = shared_buffer(sizeof(float) * (size_t)nphi, sin_phi);
        m.shifted = shared_buffer(cells * (size_t)nphi);
        m.out = shared_buffer(cells * 10);
        if (!m.queue || !m.z || !m.zx || !m.zy || !m.zxy || !m.cs || !m.sn ||
            !m.shifted || !m.out)
            return false;
        m.p.nx = nx;
        m.p.ny = ny;
        m.p.nphi = nphi;
        m.p.dx = dx;
        m.p.dy = dy;
        m.p.xmin = xmin;
        m.p.ymin = ymin;
        m.p.dphip = (float)(2.0 * M_PI / (double)nphi);
        return true;
    }
}

bool FreeStreamGPU::stress_tensor(float tau, float dtau, float* out) {
    @autoreleasepool {
        Impl& m = *impl_;
        if (!m.pso || !m.out) return false;
        m.p.tau = tau;
        m.p.dtau = dtau;
        id<MTLCommandBuffer> cb = [m.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:m.pso];
        [enc setBuffer:m.z offset:0 atIndex:0];
        [enc setBuffer:m.zx offset:0 atIndex:1];
        [enc setBuffer:m.zy offset:0 atIndex:2];
        [enc setBuffer:m.zxy offset:0 atIndex:3];
        [enc setBuffer:m.shifted offset:0 atIndex:4];
        [enc setBuffer:m.out offset:0 atIndex:5];
        [enc setBytes:&m.p length:sizeof(m.p) atIndex:6];
        [enc setBuffer:m.cs offset:0 atIndex:7];
        [enc setBuffer:m.sn offset:0 atIndex:8];
        const NSUInteger tg = std::min<NSUInteger>(256, [m.pso maxTotalThreadsPerThreadgroup]);
        [enc dispatchThreads:MTLSizeMake((NSUInteger)m.n, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusCompleted) {
            fprintf(stderr, "[MUSIC-GPU] fs_stream_tensor_2d failed: %s\n",
                    [cb error] ? [[[cb error] localizedDescription] UTF8String] : "?");
            return false;
        }
        std::memcpy(out, [m.out contents], sizeof(float) * (size_t)m.n * 10);
        return true;
    }
}

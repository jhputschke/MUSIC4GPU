// Metal implementation of StringSourceGPU (see StringSourceGPU.h).  Uses the
// device, command queue and shader library that MetalPipelines loads for MUSIC.

#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include "StringSourceGPU.h"
#include "MetalPipelines.h"

// The library is built without ARC: an object from new... is ours until
// released (with ARC, dropping the reference is enough).
inline void mtl_release(id<MTLBuffer>& b) {
#if !__has_feature(objc_arc)
    if (b) [b release];
#endif
    b = nil;
}

struct StringSourceGPU::Impl {
    id<MTLBuffer> st = nil, rm = nil, out = nil;
    size_t st_bytes = 0, rm_bytes = 0, out_bytes = 0;
    ~Impl() {
        mtl_release(st);
        mtl_release(rm);
        mtl_release(out);
    }
};

namespace {
id<MTLComputePipelineState> ss_pipeline() {
    static bool tried = false;
    static id<MTLComputePipelineState> pso = nil;
    if (tried) return pso;
    tried = true;
    MetalPipelines& mp = MetalPipelines::instance();
    if (!mp.ready() && !mp.initialize()) return nil;
    id<MTLDevice> dev = (__bridge id<MTLDevice>)mp.metal_device();
    id<MTLLibrary> lib = (__bridge id<MTLLibrary>)mp.metal_library();
    if (!dev || !lib) return nil;
    id<MTLFunction> fn = [lib newFunctionWithName:@"string_source_fill"];
    if (!fn) {
        fprintf(stderr, "[MUSIC-GPU] string_source_fill is not in %s: the "
                        "string source stays on the CPU (rebuild MUSIC)\n",
                mp.library_path().c_str());
        return nil;
    }
    NSError* err = nil;
    pso = [dev newComputePipelineStateWithFunction:fn error:&err];
#if !__has_feature(objc_arc)
    [fn release];                         // the pipeline keeps what it needs
#endif
    if (!pso) {
        fprintf(stderr, "[MUSIC-GPU] string_source_fill: %s\n",
                err ? [[err localizedDescription] UTF8String] : "no pipeline");
    }
    return pso;
}

// a shared buffer of at least `bytes` (kept when large enough)
bool ensure(id<MTLBuffer>& b, size_t& have, size_t bytes) {
    if (b && have >= bytes) return true;
    MetalPipelines& mp = MetalPipelines::instance();
    id<MTLDevice> dev = (__bridge id<MTLDevice>)mp.metal_device();
    const size_t n = std::max<size_t>(bytes + bytes / 4, 256);
    mtl_release(b);                       // too small: replaced
    b = [dev newBufferWithLength:n options:MTLResourceStorageModeShared];
    have = b ? n : 0;
    return b != nil;
}
}  // namespace

StringSourceGPU::StringSourceGPU() : impl_(new Impl) {}
StringSourceGPU::~StringSourceGPU() { delete impl_; }

bool StringSourceGPU::available() { return ss_pipeline() != nil; }

bool StringSourceGPU::fill(const StringSourceParams& p, const float* strings,
                           const float* remnants, float* out) {
    @autoreleasepool {
        id<MTLComputePipelineState> pso = ss_pipeline();
        if (!pso) return false;
        Impl& m = *impl_;
        const size_t N = (size_t)p.nx * p.ny * p.neta;
        const size_t sb = sizeof(float) * (size_t)p.n_strings * p.string_fields;
        const size_t rb = sizeof(float) * (size_t)p.n_remnants * p.remnant_fields;
        if (!ensure(m.st, m.st_bytes, sb) || !ensure(m.rm, m.rm_bytes, rb) ||
            !ensure(m.out, m.out_bytes, 4 * N * sizeof(float)))
            return false;
        if (sb) std::memcpy([m.st contents], strings, sb);
        if (rb) std::memcpy([m.rm contents], remnants, rb);
        id<MTLCommandQueue> q =
            (__bridge id<MTLCommandQueue>)MetalPipelines::instance().metal_queue();
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:m.st offset:0 atIndex:0];
        [enc setBuffer:m.rm offset:0 atIndex:1];
        [enc setBuffer:m.out offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        const NSUInteger tg = std::min<NSUInteger>(256, [pso maxTotalThreadsPerThreadgroup]);
        [enc dispatchThreads:MTLSizeMake((NSUInteger)N, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusCompleted) {
            fprintf(stderr, "[MUSIC-GPU] string_source_fill failed: %s\n",
                    [cb error] ? [[[cb error] localizedDescription] UTF8String] : "?");
            return false;
        }
        std::memcpy(out, [m.out contents], 4 * N * sizeof(float));
        return true;
    }
}

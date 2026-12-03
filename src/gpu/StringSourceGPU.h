// The strings' energy-momentum source on the GPU (Metal: StringSourceGPU.mm,
// CUDA: StringSourceGPU_cuda.cu): HydroSourceStrings::get_hydro_energy_source
// at every cell of MUSIC's grid in one kernel (string_source_fill), instead of
// the CPU pre-pass's loop over all cells.  Opt-in: string_source_gpu 1 (X-SCAPE:
// <Hydro><MUSIC><string_source_gpu>).  Energy-momentum only (no baryon or charge
// source, no transverse pre-flow); Advance falls back to the CPU otherwise.
// Plain C++ interface (no Metal or CUDA types).
#pragma once

#include "gpu_types.h"

class StringSourceGPU {
public:
    StringSourceGPU();
    ~StringSourceGPU();
    StringSourceGPU(const StringSourceGPU&) = delete;
    StringSourceGPU& operator=(const StringSourceGPU&) = delete;

    // A GPU back-end is compiled in, and its device and the
    // string_source_fill kernel are there.
    static bool available();

    // out[alpha * N + cell] for alpha 0..3, N = p.nx * p.ny * p.neta (every
    // entry written): p.scale * j^alpha of the p.n_strings strings
    // (p.string_fields floats each) and p.n_remnants remnants
    // (p.remnant_fields each), packed by HydroSourceStrings::pack_for_gpu.
    // Blocks until the GPU is done.  false: nothing usable was written.
    bool fill(const StringSourceParams& p, const float* strings,
              const float* remnants, float* out);

private:
    struct Impl;
    Impl* impl_;
};

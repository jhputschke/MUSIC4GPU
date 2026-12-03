// Shared type definitions usable from both C++ and Metal Shading Language.
// Keep this header free of any C++ STL or Metal-specific includes.
//
// Memory layout convention (SoA, component-major):
//   field[comp * Ncells + cell]  where cell = Nx*(Ny*ieta + iy) + ix
//
// Wmunu index map (mirrors Util::map_2d_idx_to_1d):
//   (alpha,dir)  ->  1D index
//   (0,0)->0  (0,1)->1  (0,2)->2  (0,3)->3
//   (1,1)->4  (1,2)->5  (1,3)->6
//   (2,2)->7  (2,3)->8
//   (3,3)->9
//   (4,0)->10 (4,1)->11 (4,2)->12 (4,3)->13
//   off-diagonal entries are symmetric.

#ifndef MUSIC_GPU_TYPES_H
#define MUSIC_GPU_TYPES_H

struct MUSICGridParams {
    int   Nx;
    int   Ny;
    int   Neta;
    int   Ncells;         // Nx * Ny * Neta
    float delta_x;
    float delta_y;
    float delta_eta;
    float delta_tau;
    float tau;            // current tau (rk-corrected) = tau_orig + rk_flag*delta_tau
    int   boost_invariant;
    int   turn_on_bulk;
    int   turn_on_diff;   // baryon diffusion flag
    float cosh_deta;      // precomputed geometric factor
    float sinh_deta;      // precomputed geometric factor
    float minmod_theta;   // flux limiter parameter (used by gpu_make_delta_qi)
    int   rk_flag;        // RK sub-step index (0 or 1); used by gpu_finalize_ideal
    float tau_orig;       // tau at the start of this RK step (un-shifted)

    // Transport / config inputs for gpu_first_rk_step_w_full (Tier 3c Phase 2).
    // Supports zero net baryon (muB_dependent_shear_to_s == 0), no bulk,
    // no vorticity, no second-order, no baryon diffusion.  T-dependent
    // shear viscosity (T_dependent_shear_to_s ∈ {0, 1, 2, 3, 11}) is
    // honored on the GPU via the eos_T(e) log-spaced table and inline
    // profile evaluation; other modes fall back to CPU.
    float shear_to_s;              // DATA.shear_to_s (constant or T-profile baseline)
    float shear_relax_time_factor; // DATA.shear_relax_time_factor
    int   turn_on_shear;           // DATA.turn_on_shear flag
    int   T_dep_shear_mode;        // DATA.T_dependent_shear_to_s
    // Duke profile (mode 2) coefficients
    float shear_duke_min;          // DATA.shear_2_min
    float shear_duke_slope;        // DATA.shear_2_slope
    float shear_duke_curv;         // DATA.shear_2_curv
    // Sims profile (mode 3) coefficients
    float shear_sims_T_kink_GeV;   // DATA.shear_3_T_kink_in_GeV
    float shear_sims_low_slope;    // DATA.shear_3_low_T_slope_in_GeV
    float shear_sims_high_slope;   // DATA.shear_3_high_T_slope_in_GeV
    float shear_sims_at_kink;      // DATA.shear_3_at_kink

    // Bulk-viscosity inputs (Tier 3c Phase 3).  turn_on_bulk lives in the
    // top section of this struct.  Honored for all T-dependent bulk profiles
    // (0, 1, 2, 3, 7, 8, 9, 10) — mode 7 (bigbroadP) is now ported too.
    int   T_dep_bulk_mode;         // DATA.T_dependent_bulk_to_s
    int   bulk_relaxation_type;    // DATA.bulk_relaxation_type
    float bulk_relax_time_factor;  // DATA.bulk_relax_time_factor
    // Duke (mode 2) — Cauchy
    float bulk_duke_norm;          // DATA.bulk_2_normalisation
    float bulk_duke_width_GeV;     // DATA.bulk_2_width_in_GeV
    float bulk_duke_peak_GeV;      // DATA.bulk_2_peak_in_GeV
    // Sims (mode 3) — skewed Cauchy
    float bulk_sims_max;           // DATA.bulk_3_max
    float bulk_sims_width_GeV;     // DATA.bulk_3_width_in_GeV
    float bulk_sims_T_peak_GeV;    // DATA.bulk_3_T_peak_in_GeV
    float bulk_sims_lambda;        // DATA.bulk_3_lambda_asymm
    // Custom AsymGaussian (mode 10) — DATA-controlled
    float bulk_asym10_max;         // DATA.bulk_10_max
    float bulk_asym10_width_low;   // DATA.bulk_10_width_low   (GeV)
    float bulk_asym10_width_high;  // DATA.bulk_10_width_high  (GeV)
    float bulk_asym10_Tpeak;       // DATA.bulk_10_Tpeak       (GeV)

    // Hydro source-term path (Tier 3c Phase 4).  When non-zero,
    // gpu_finalize_ideal adds tau_rk * j^alpha * delta_tau to qi[alpha];
    // the per-cell source is pre-computed on the CPU and uploaded into
    // GPUGrid::qi_source_buf before the dispatch.  Source models stay on
    // the CPU (strings / AMPT / TATB).
    int   has_hydro_source;        // 1 if the CPU pre-filled qi_source_buf
    int   has_rhob_source;         // 1 if qi_source_buf[4] is populated too

    // QuestRevert regulator (Tier 3c Phase 5).  Active only when the host
    // sets do_quest_revert == 1, matching the CPU rule
    // `Initial_profile != 0 && Initial_profile != 1`.
    int   do_quest_revert;
    float quest_revert_strength;   // DATA.quest_revert_strength

    // Second-order transport terms (Tier 3c Phase 6).
    //
    //   In gpu_uW_source:
    //     - Wsigma_term, WW_term activate when both flags are 1 (matching
    //       CPU `include_second_order_terms == 1 && Initial_profile != 0`).
    //     - Coupling_to_Bulk activates whenever second_order == 1.
    //   In gpu_uPi_source:
    //     - Coupling_to_Shear activates whenever second_order == 1.
    //       (BB_term is unconditionally zero in CPU MUSIC because
    //        tau_bulkPibulkPi_coeff == 0, so it's omitted on the GPU side.)
    int include_second_order_terms;
    int init_profile_zero;         // 1 if DATA.Initial_profile == 0
};

// EOS table sampled on a uniform grid: P(e) and dP/de(e) at rhob=0.
// Covers the majority of use cases (zero net baryon density).
// For finite-muB EOS the CPU fallback is used.
#define GPU_EOS_N 8192

struct GPUEosParams {
    float e_min;    // lower bound (0)
    float e_max;    // upper bound (eos.get_eps_max())
    float delta_e;  // spacing = (e_max - e_min) / (n_pts - 1)
    int   n_pts;    // number of sample points (GPU_EOS_N)

    // Entropy s(e) is sampled in log-e because s ~ e^(3/4) varies over many
    // decades — a linear table at the same e_max would lose most resolution
    // in the dilute regime where the bulk of hydro evolution lives.
    // s_table[i] = s(exp(log_e_min + i * log_delta_e)).
    float log_e_min;     // log(s_e_min)
    float log_e_max;     // log(s_e_max) == log(e_max)
    float log_delta_e;   // (log_e_max - log_e_min) / (n_pts - 1)
};

// Parameters for gpu_pack_evolution_ideal: pack the ideal-hydro output fields
// (eta, s, e, p, T, ux, uy, ueta) for the down-sampled evolution grid into a
// compact AoS buffer laid out exactly like host fluidCell_ideal (8 floats per
// cell, in that field order).  e/p/T are scaled by hbarc to match the host
// memory-output path; entropy is stored unscaled.
struct GPUPackParams {
    int   Nx;
    int   Ny;
    int   Neta;
    int   Ncells;          // Nx * Ny * Neta (device snapshot stride)
    int   skip_x;          // output_evolution_every_N_x
    int   skip_y;          // output_evolution_every_N_y
    int   skip_eta;        // output_evolution_every_N_eta
    int   nx_out;          // (Nx-1)/skip_x + 1   (down-sampled dims)
    int   ny_out;
    int   neta_out;
    int   boost_invariant; // 1 -> eta forced to 0
    float delta_eta;
    float eta_size;
    float hbarc;           // Util::hbarc (GeV*fm), applied to e/p/T
};

// C3, the active region (Metal): the parameters of gpu_active_mark and
// gpu_active_freeze (the CUDA kernels take them as arguments).  Blocks of
// bx x by x bz cells, gx x gy blocks per eta layer.  gpu_active_mark flags the
// blocks within `halo` cells of a cell with e > eps_act (use_eps) or with a
// non-zero source component (use_src).
struct GPUActiveParams {
    float eps_act;
    int   halo;
    int   use_eps;
    int   use_src;
    int   Nx;
    int   Ny;
    int   Neta;
    int   bx;
    int   by;
    int   bz;
    int   gx;
    int   gy;
};

// Wmunu 2D->1D index table (same as Util::map_2d_idx_to_1d)
// Use as: WMUNU_IDX[alpha][direction]  for alpha in [0,4], direction in [0,3]
#ifdef __METAL_VERSION__
constant int WMUNU_IDX[5][4] = {
#elif defined(__CUDACC__)
// CUDA: place in per-TU constant memory.  `static` gives internal linkage so
// the header can be included by several .cu translation units without a
// duplicate-symbol link error; device code reads it as a broadcast constant.
static __constant__ int WMUNU_IDX[5][4] = {
#else
static const int WMUNU_IDX[5][4] = {
#endif
    { 0,  1,  2,  3},   // alpha=0 (tau)
    { 1,  4,  5,  6},   // alpha=1 (x)
    { 2,  5,  7,  8},   // alpha=2 (y)
    { 3,  6,  8,  9},   // alpha=3 (eta)
    {10, 11, 12, 13}    // alpha=4 (baryon q^mu)
};

// Metric g^{mu nu} = diag(-1,+1,+1,+1)
#ifdef __METAL_VERSION__
constant float GMUNU_DIAG[4] = {-1.f, 1.f, 1.f, 1.f};
#elif defined(__CUDACC__)
static __constant__ float GMUNU_DIAG[4] = {-1.f, 1.f, 1.f, 1.f};
#else
static const float GMUNU_DIAG[4] = {-1.f, 1.f, 1.f, 1.f};
#endif

// Free streaming in 2+1D on the GPU (FreeStreamGPU, kernel fs_stream_tensor_2d):
// the grid of freestream-milne (index is = ny * ix + iy, node coordinates
// xmin + ix * dx, ymin + iy * dy) and the time step.
struct FSStream2DParams {
    int   nx;
    int   ny;
    int   nphi;     // directions phi_p of the angular integral
    int   pad0;
    float dx;
    float dy;
    float xmin;
    float ymin;
    float dtau;     // tau - tau0: how far each direction has streamed
    float tau;
    float dphip;    // 2 pi / nphi
    float pad1;
};

// The strings' energy-momentum source on the GPU (StringSourceGPU, kernel
// string_source_fill; opt-in string_source_gpu 1): MUSIC's grid (cell =
// ix + nx * (iy + ny * ieta)), the packed strings and remnants
// (StringSourcePack), the query time, and scale = tau_rk-factor /
// (delta_tau hbarc), so that out[alpha * N + cell] is what the CPU's fill
// writes into qi_source_buf.
struct StringSourceParams {
    int   nx;
    int   ny;
    int   neta;
    int   n_strings;
    int   n_remnants;
    int   string_fields;    // StringSourcePack::STRING_FIELDS
    int   remnant_fields;   // StringSourcePack::REMNANT_FIELDS
    int   pad0;
    float x0;
    float dx;
    float y0;
    float dy;
    float eta0;
    float deta;
    float inv_tau;
    float scale;
    float shift_frac;
    float small_eps;
    float pad1;
    float pad2;
};

#endif // MUSIC_GPU_TYPES_H

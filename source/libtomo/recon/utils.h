// Copyright (c) 2015, UChicago Argonne, LLC. All rights reserved.

// Copyright 2015. UChicago Argonne, LLC. This software was produced
// under U.S. Government contract DE-AC02-06CH11357 for Argonne National
// Laboratory (ANL), which is operated by UChicago Argonne, LLC for the
// U.S. Department of Energy. The U.S. Government has rights to use,
// reproduce, and distribute this software.  NEITHER THE GOVERNMENT NOR
// UChicago Argonne, LLC MAKES ANY WARRANTY, EXPRESS OR IMPLIED, OR
// ASSUMES ANY LIABILITY FOR THE USE OF THIS SOFTWARE.  If software is
// modified to produce derivative works, such modified software should
// be clearly marked, so as not to confuse it with the version available
// from ANL.

// Additionally, redistribution and use in source and binary forms, with
// or without modification, are permitted provided that the following
// conditions are met:

//     * Redistributions of source code must retain the above copyright
//       notice, this list of conditions and the following disclaimer.

//     * Redistributions in binary form must reproduce the above copyright
//       notice, this list of conditions and the following disclaimer in
//       the documentation and/or other materials provided with the
//       distribution.

//     * Neither the name of UChicago Argonne, LLC, Argonne National
//       Laboratory, ANL, the U.S. Government, nor the names of its
//       contributors may be used to endorse or promote products derived
//       from this software without specific prior written permission.

// THIS SOFTWARE IS PROVIDED BY UChicago Argonne, LLC AND CONTRIBUTORS
// "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
// LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS
// FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL UChicago
// Argonne, LLC OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
// INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
// BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
// LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
// CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
// LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN
// ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.

#pragma once

#include <assert.h>
#include <math.h>
#include <stddef.h>
#include <stdlib.h>

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 199901L
#    define TOMO_RESTRICT restrict
#elif defined(_MSC_VER)
#    define TOMO_RESTRICT __restrict
#elif defined(__GNUC__) || defined(__clang__)
#    define TOMO_RESTRICT __restrict__
#else
#    define TOMO_RESTRICT
#endif

#define _USE_MATH_DEFINES
#ifndef M_PI
#    define M_PI 3.14159265358979323846264338327
#endif

#ifdef WIN32
#    define DLL __declspec(dllexport)
#else
#    define DLL
#endif

void DLL
     preprocessing(int ngridx, int ngridy, int dz, float center, float* mov, float* gridx,
                   float* gridy);

int DLL
    calc_quadrant(float theta_p);

void DLL
     calc_coords(int ngridx, int ngridy, float xi, float yi, float sin_p, float cos_p,
                 const float* gridx, const float* gridy, float* coordx, float* coordy);

void DLL
     trim_coords(int ngridx, int ngridy, const float* coordx, const float* coordy,
                 const float* gridx, const float* gridy, int* asize, float* ax, float* ay,
                 int* bsize, float* bx, float* by);

void DLL
     sort_intersections(int ind_condition, int asize, const float* ax, const float* ay,
                        int bsize, const float* bx, const float* by, int* csize, float* coorx,
                        float* coory);

void DLL
     calc_dist(int ngridx, int ngridy, int csize, const float* coorx, const float* coory,
               int* indi, float* dist);

void DLL
     calc_dist2(int ngridx, int ngridy, int csize, const float* coorx, const float* coory,
                int* indx, int* indy, float* dist);

void DLL
     calc_simdata(int s, int p, int d, int ngridx, int ngridy, int dt, int dx, int csize,
                  const int* indi, const float* dist, const float* model, float* simdata);

void DLL
     calc_simdata2(int s, int p, int d, int ngridx, int ngridy, int dt, int dx, int csize,
                   const int* indx, const int* indy, const float* dist, float vx, float vy,
                   const float* modelx, const float* modely, float* simdata);

void DLL
     calc_simdata3(int s, int p, int d, int ngridx, int ngridy, int dt, int dx, int csize,
                   const int* indx, const int* indy, const float* dist, float vx, float vy,
                   const float* modelx, const float* modely, const float* modelz, int axis,
                   float* simdata);

/*
 * Internal exact closed-form Siddon forward-projection and L1-tiled
 * backprojection helpers. All tile buffers (32x128 = 16 KiB) are heap-allocated
 * once per call so every entry point keeps its thread stack frame well below 4 KiB.
 *
 * Note on use_double_fmod / use_double_yi: upstream project() reduces theta and
 * computes yi in double precision, whereas fbp()/art()/bart()/osem() and the
 * regularized iterative routines use float32 fmodf/yi. Both variants are retained
 * so each routine matches its upstream angle/detector conventions.
 */

#define TOMO_TILE_H 32
#define TOMO_TILE_W 128
#define TOMO_TILE_ELEMS (TOMO_TILE_H * TOMO_TILE_W)

typedef struct
{
    void*   storage;
    double* sin_d;
    double* cos_d;
    float*  h;
    float*  h_over_a;
    float*  inv_a;
    float*  inv_b;
    float*  inv_ab;
    int*    is_cos_major;
    int     has_sin_major;
} tomo_angle_table;

int
tomo_angle_table_init(tomo_angle_table* tbl, const float* theta, int dt,
                      int use_double_fmod);

void
tomo_angle_table_free(tomo_angle_table* tbl);

double
tomo_compute_yi0(int dx, float center, int use_double_yi);

void
tomo_compute_u0(double* TOMO_RESTRICT u0, const tomo_angle_table* tbl, int ngridx,
                int ngridy, int dt, int dx, float center, int use_double_yi);

void
tomo_transpose_blocked32(const float* TOMO_RESTRICT src, float* TOMO_RESTRICT dst, int ox,
                         int oz);

/*
 * Row-streaming major-axis exact Siddon forward projection for one 2D slice.
 * For angle index q in [subset_start, subset_end), p = (ind_block ? ind_block[q] : q):
 *   if sim_indexed_by_q != 0, writes to sim_out[(q - subset_start) * dx + d]
 *   else accumulates (+=) into sim_out[p * dx + d].
 * If sd2_out != NULL, writes sum(w^2) to sd2_out[(q - subset_start) * dx + d]
 * (or sd2_out[p * dx + d] when sim_indexed_by_q == 0).
 */
void
tomo_forward_slice_exact(const float* TOMO_RESTRICT img, float* TOMO_RESTRICT img_t,
                         int ngridx, int ngridy, int dx, int subset_start, int subset_end,
                         const int* ind_block, const tomo_angle_table* tbl,
                         const double* u0, int sim_indexed_by_q,
                         float* TOMO_RESTRICT sim_out, float* TOMO_RESTRICT sd2_out);

/*
 * Pixel-driven L1-tiled (32x128) exact closed-form Siddon backprojection:
 *   recon[ix, iy] += sum_{q in [subset_start, subset_end)} w * sino_q[d]
 * Caller supplies heap-allocated tile_buf of at least TOMO_TILE_ELEMS floats.
 */
void
tomo_backproj_add_slice_exact(const float* TOMO_RESTRICT sino, int sino_indexed_by_q,
                              int dx, int subset_start, int subset_end,
                              const int* ind_block, const tomo_angle_table* tbl,
                              const double* u0, float* TOMO_RESTRICT recon, int ngridx,
                              int ngridy, float* TOMO_RESTRICT tile_buf);

/*
 * Equal-center multi-slice L1-tiled exact closed-form Siddon backprojection
 * reusing the same TOMO_TILE_ELEMS (16 KiB) tile_buf across 2 (16x128 each)
 * or 4 (8x128 each) consecutive equal-center slices.
 */
void
tomo_backproj_add_slices2_exact(const float* TOMO_RESTRICT sino, size_t sino_plane,
                                int dx, int dt, const tomo_angle_table* tbl,
                                const double* u0, float* TOMO_RESTRICT recon,
                                size_t plane_len, int ngridx, int ngridy,
                                float* TOMO_RESTRICT tile_buf);

void
tomo_backproj_add_slices4_exact(const float* TOMO_RESTRICT sino, size_t sino_plane,
                                int dx, int dt, const tomo_angle_table* tbl,
                                const double* u0, float* TOMO_RESTRICT recon,
                                size_t plane_len, int ngridx, int ngridy,
                                float* TOMO_RESTRICT tile_buf);

/*
 * Pixel-driven L1-tiled (32x128, 32 KiB) exact closed-form Siddon backprojection
 * computing both tile_upd and tile_sum in L1 (zero full-plane sum_dist/update):
 *   mode == 0 (BART/SIRT): recon[k] += tile_upd[k] / tile_sum[k] (if tile_sum != 0)
 *   mode == 1 (OSEM/MLEM): recon[k] *= tile_upd[k] / tile_sum[k] (if tile_sum != 0)
 */
void
tomo_backproj_norm_slice_exact(const float* TOMO_RESTRICT sino, int sino_indexed_by_q,
                               int dx, int subset_start, int subset_end,
                               const int* ind_block, const tomo_angle_table* tbl,
                               const double* u0, float* TOMO_RESTRICT recon, int ngridx,
                               int ngridy, int mode, float* TOMO_RESTRICT tile_upd,
                               float* TOMO_RESTRICT tile_sum);

/*
 * Pixel-driven L1-tiled (32x128) exact closed-form Siddon backprojection
 * writing both backprojection (out_bp) and weight sum (out_sum) for OSPML.
 */
void
tomo_backproj_pair_slice_exact(const float* TOMO_RESTRICT sino, int sino_indexed_by_q,
                               int dx, int subset_start, int subset_end,
                               const int* ind_block, const tomo_angle_table* tbl,
                               const double* u0, float* TOMO_RESTRICT out_bp,
                               float* TOMO_RESTRICT out_sum, int ngridx, int ngridy,
                               float* TOMO_RESTRICT tile_upd,
                               float* TOMO_RESTRICT tile_sum);


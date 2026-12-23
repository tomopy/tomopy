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

#define _USE_MATH_DEFINES
#ifndef M_PI
#    define M_PI 3.14159265358979323846264338327
#endif

#ifdef WIN32
#    define DLL __declspec(dllexport)
#else
#    define DLL
#endif

// 2D cache tile dimension (256x256 floats = 256 KiB, 64 4KB TLB pages, L2-resident).
#define RECON_TILE_DIM 256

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

void
calc_and_trim_coords_sub(int ngridx, int ngridy, int m_lo, int m_hi, int n_lo, int n_hi,
                         float xi, float yi, float sin_p, float cos_p, const float* gridx,
                         const float* gridy, int* asize, float* ax, float* ay, int* bsize,
                         float* bx, float* by);

void
calc_and_trim_coords(int ngridx, int ngridy, float xi, float yi, float sin_p, float cos_p,
                     const float* gridx, const float* gridy, int* asize, float* ax,
                     float* ay, int* bsize, float* bx, float* by);

void
calc_and_trim_coords_sub_fast(int ngridx, int ngridy, int m_lo, int m_hi, int n_lo,
                              int n_hi, float xi, float yi, float sin_p, float cos_p,
                              const float* gridx, const float* gridy, int* asize,
                              float* ax, float* ay_buf, const float** ay_out, int* bsize,
                              float* bx_buf, const float** bx_out, float* by);

void
calc_and_trim_coords_fast(int ngridx, int ngridy, float xi, float yi, float sin_p,
                          float cos_p, const float* gridx, const float* gridy, int* asize,
                          float* ax, float* ay_buf, const float** ay_out, int* bsize,
                          float* bx_buf, const float** bx_out, float* by);

void DLL
     sort_intersections(int ind_condition, int asize, const float* ax, const float* ay,
                        int bsize, const float* bx, const float* by, int* csize,
                        float* coorx, float* coory);

void DLL
     calc_dist(int ngridx, int ngridy, int csize, const float* coorx, const float* coory,
               int* indi, float* dist);

void
calc_dist_blk32(int ngridx, int ngridy, int nby, int csize, const float* coorx,
                const float* coory, int* indi, float* dist);

int
calc_dist_tile(int ngridx, int ngridy, int tx, int tx_end, int ty, int ty_end, int csize,
               const float* coorx, const float* coory, int* indi, float* dist);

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
                   const float* modelx, const float* modely, const float* modelz,
                   int axis, float* simdata);

typedef struct
{
    void*  storage;
    float* gridx;
    float* gridy;
    float* ax;
    float* ay;
    float* bx;
    float* by;
    float* coorx;
    float* coory;
    // After sorting, dist reuses ax/bx and indi reuses ay/by.
    float* dist;
    int*   indi;
    float* sin_p;
    float* cos_p;
    int*   quadrant;
    float* yi;
} recon_scratch;

int
recon_scratch_init(recon_scratch* sc, int ry, int rz, int dt, int dx);

void
recon_scratch_free(recon_scratch* sc);

// Precompute angle tables. `use_double_fmod` is load-bearing for 0 ULP parity:
// project/project2/project3 use `(float)fmod(theta[p], 2*M_PI)` (1), while all
// reconstruction routines use `fmodf(theta[p], 2.0f*(float)M_PI)` (0).
void
recon_precompute_angles(const float* theta, int dt, int use_double_fmod, int* quadrant,
                        float* sin_p, float* cos_p);

// Precompute detector coordinates. `use_double_yi` is load-bearing for 0 ULP parity:
// project/project2/project3 use `(float)((1 - dx) / 2.0 + d + mov)` (1), while all
// reconstruction routines use `0.5f * (1 - dx) + d + mov` (0).
void
recon_precompute_yi(int dx, float center, int use_double_yi, float* yi);

// 32x32 4KB-page-blocked layout pack/unpack helpers (16x fewer TLB pages per ray).
void
recon_pack_blk32(const float* src, float* dst, int ox, int oz);

void
recon_unpack_blk32(const float* src, float* dst, int ox, int oz);

// Compute exact tile sub-axis bounds and O(1) detector range [d_lo, d_hi) for a 2D tile.
void
recon_tile_det_range(int ry, int rz, int tx, int tx_end, int ty, int ty_end, float sin_p,
                     float cos_p, const float* gridx, const float* gridy, float yi0,
                     int dx, int* out_m_lo, int* out_m_hi, int* out_n_lo, int* out_n_hi,
                     int* out_d_lo, int* out_d_hi);

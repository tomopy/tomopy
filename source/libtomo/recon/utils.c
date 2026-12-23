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

#include <float.h>
#include <stdint.h>
#include <string.h>

#include "utils.h"

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 199901L
#    define TOMO_RESTRICT restrict
#elif defined(_MSC_VER)
#    define TOMO_RESTRICT __restrict
#else
#    define TOMO_RESTRICT
#endif

// for windows build
#ifdef WIN32
#    ifdef PY3K
void
PyInit_libtomo(void)
{
}
#    else
void
initlibtomo(void)
{
}
#    endif
#endif

//======================================================================================//

void
preprocessing(int ry, int rz, int num_pixels, float center, float* mov, float* gridx,
              float* gridy)
{
    for(int i = 0; i <= ry; ++i)
    {
        gridx[i] = -ry * 0.5f + i;
    }

    for(int i = 0; i <= rz; ++i)
    {
        gridy[i] = -rz * 0.5f + i;
    }

    *mov = ((float) num_pixels - 1) * 0.5f - center;
    if(*mov - floor(*mov) < 0.01f)
    {
        *mov += 0.01f;
    }
    *mov += 0.5;
}

//======================================================================================//

int
calc_quadrant(float theta_p)
{
    // here we cast the float to an integer and rescale the integer to
    // near INT_MAX to retain the precision. This method was tested
    // on 1M random random floating points between -2*pi and 2*pi and
    // was found to produce a speed up of:
    //
    //  - 14.5x (Intel i7 MacBook)
    //  - 2.2x  (NERSC KNL)
    //  - 1.5x  (NERSC Edison)
    //  - 1.7x  (NERSC Haswell)
    //
    // with a 0.0% incorrect quadrant determination rate
    //
    const int32_t ipi_c   = 340870420;
    int32_t       theta_i = (int32_t)(theta_p * ipi_c);
    theta_i += (theta_i < 0) ? (2.0f * M_PI * ipi_c) : 0;

    return ((theta_i >= 0 && theta_i < 0.5f * M_PI * ipi_c) ||
            (theta_i >= 1.0f * M_PI * ipi_c && theta_i < 1.5f * M_PI * ipi_c))
               ? 1
               : 0;
}

//======================================================================================//

void
calc_coords(int ry, int rz, float xi, float yi, float sin_p, float cos_p,
            const float* gridx, const float* gridy, float* coordx, float* coordy)
{
    float srcx   = xi * cos_p - yi * sin_p;
    float srcy   = xi * sin_p + yi * cos_p;
    float detx   = -xi * cos_p - yi * sin_p;
    float dety   = -xi * sin_p + yi * cos_p;
    float slope  = (srcy - dety) / (srcx - detx);
    float islope = (srcx - detx) / (srcy - dety);

#pragma omp simd
    for(int n = 0; n <= rz; ++n)
    {
        coordx[n] = islope * (gridy[n] - srcy) + srcx;
    }
#pragma omp simd
    for(int n = 0; n <= ry; ++n)
    {
        coordy[n] = slope * (gridx[n] - srcx) + srcy;
    }
}

//======================================================================================//

void
trim_coords(int ry, int rz, const float* coordx, const float* coordy, const float* gridx,
            const float* gridy, int* asize, float* ax, float* ay, int* bsize, float* bx,
            float* by)
{
    *asize         = 0;
    *bsize         = 0;
    float gridx_gt = gridx[0] + 0.01f;
    float gridx_le = gridx[ry] - 0.01f;

    for(int n = 0; n <= rz; ++n)
    {
        if(coordx[n] >= gridx_gt && coordx[n] <= gridx_le)
        {
            ax[*asize] = coordx[n];
            ay[*asize] = gridy[n];
            ++(*asize);
        }
    }

    float gridy_gt = gridy[0] + 0.01f;
    float gridy_le = gridy[rz] - 0.01f;

    for(int n = 0; n <= ry; ++n)
    {
        if(coordy[n] >= gridy_gt && coordy[n] <= gridy_le)
        {
            bx[*bsize] = gridx[n];
            by[*bsize] = coordy[n];
            ++(*bsize);
        }
    }
}

//======================================================================================//

static inline int
clamp_est_off(float est_f, int span)
{
    if(est_f >= 0.0f && est_f <= (float) span)
    {
        int ei = (int) est_f;
        if(ei < 0)
            return 0;
        if(ei > span)
            return span;
        return ei;
    }
    return (est_f > (float) span) ? span : 0;
}

static int
calc_and_trim_subaxis(int idx_lo, int idx_hi, const float* TOMO_RESTRICT grid,
                      float slope, float inv_slope, float src_in, float src_out,
                      float bound_lo, float bound_hi, float* TOMO_RESTRICT out_c,
                      float* TOMO_RESTRICT out_g, const float** out_g_ptr)
{
    if(out_g_ptr != NULL)
        *out_g_ptr = out_g;
    if(idx_lo > idx_hi || !(bound_lo <= bound_hi) || !isfinite(slope))
        return 0;

    const float c0 = slope * (grid[idx_lo] - src_in) + src_out;
    const float c1 = slope * (grid[idx_hi] - src_in) + src_out;
    if(!isfinite(c0) || !isfinite(c1))
    {
        int na = 0;
        for(int n = idx_lo; n <= idx_hi; ++n)
        {
            float g = grid[n];
            float c = slope * (g - src_in) + src_out;
            if(c >= bound_lo && c <= bound_hi)
            {
                out_c[na] = c;
                out_g[na] = g;
                ++na;
            }
        }
        return na;
    }

    const int span = idx_hi - idx_lo;
    int       lo   = idx_lo;
    int       hi   = idx_hi;

    if(slope > 0.0f)
    {
        if(c1 < bound_lo || c0 > bound_hi)
            return 0;
        if(c0 < bound_lo)
        {
            lo = idx_lo + clamp_est_off((bound_lo - c0) * inv_slope, span);
            if(slope * (grid[lo] - src_in) + src_out < bound_lo)
            {
                for(int st = 0; st < 4 && lo < idx_hi &&
                                slope * (grid[lo] - src_in) + src_out < bound_lo;
                    ++st)
                {
                    ++lo;
                }
                if(slope * (grid[lo] - src_in) + src_out < bound_lo)
                {
                    int l = lo, r = idx_hi;
                    while(l + 1 < r)
                    {
                        int m = l + ((r - l) >> 1);
                        if(slope * (grid[m] - src_in) + src_out < bound_lo)
                            l = m;
                        else
                            r = m;
                    }
                    lo = r;
                }
            }
            else
            {
                for(int st = 0; st < 4 && lo > idx_lo &&
                                slope * (grid[lo - 1] - src_in) + src_out >= bound_lo;
                    ++st)
                {
                    --lo;
                }
                if(lo > idx_lo && slope * (grid[lo - 1] - src_in) + src_out >= bound_lo)
                {
                    int l = idx_lo, r = lo;
                    while(l + 1 < r)
                    {
                        int m = l + ((r - l) >> 1);
                        if(slope * (grid[m] - src_in) + src_out < bound_lo)
                            l = m;
                        else
                            r = m;
                    }
                    lo = r;
                }
            }
        }
        if(c1 > bound_hi)
        {
            if(slope * (grid[lo] - src_in) + src_out > bound_hi)
                return 0;
            hi = idx_hi - clamp_est_off((c1 - bound_hi) * inv_slope, idx_hi - lo);
            if(slope * (grid[hi] - src_in) + src_out > bound_hi)
            {
                for(int st = 0; st < 4 && hi > lo &&
                                slope * (grid[hi] - src_in) + src_out > bound_hi;
                    ++st)
                {
                    --hi;
                }
                if(slope * (grid[hi] - src_in) + src_out > bound_hi)
                {
                    int l = lo, r = hi;
                    while(l + 1 < r)
                    {
                        int m = l + ((r - l) >> 1);
                        if(slope * (grid[m] - src_in) + src_out <= bound_hi)
                            l = m;
                        else
                            r = m;
                    }
                    hi = l;
                }
            }
            else
            {
                for(int st = 0; st < 4 && hi < idx_hi &&
                                slope * (grid[hi + 1] - src_in) + src_out <= bound_hi;
                    ++st)
                {
                    ++hi;
                }
                if(hi < idx_hi && slope * (grid[hi + 1] - src_in) + src_out <= bound_hi)
                {
                    int l = hi, r = idx_hi;
                    while(l + 1 < r)
                    {
                        int m = l + ((r - l) >> 1);
                        if(slope * (grid[m] - src_in) + src_out <= bound_hi)
                            l = m;
                        else
                            r = m;
                    }
                    hi = l;
                }
            }
        }
    }
    else if(slope < 0.0f)
    {
        if(c0 < bound_lo || c1 > bound_hi)
            return 0;
        if(c0 > bound_hi)
        {
            lo = idx_lo + clamp_est_off((bound_hi - c0) * inv_slope, span);
            if(slope * (grid[lo] - src_in) + src_out > bound_hi)
            {
                for(int st = 0; st < 4 && lo < idx_hi &&
                                slope * (grid[lo] - src_in) + src_out > bound_hi;
                    ++st)
                {
                    ++lo;
                }
                if(slope * (grid[lo] - src_in) + src_out > bound_hi)
                {
                    int l = lo, r = idx_hi;
                    while(l + 1 < r)
                    {
                        int m = l + ((r - l) >> 1);
                        if(slope * (grid[m] - src_in) + src_out > bound_hi)
                            l = m;
                        else
                            r = m;
                    }
                    lo = r;
                }
            }
            else
            {
                for(int st = 0; st < 4 && lo > idx_lo &&
                                slope * (grid[lo - 1] - src_in) + src_out <= bound_hi;
                    ++st)
                {
                    --lo;
                }
                if(lo > idx_lo && slope * (grid[lo - 1] - src_in) + src_out <= bound_hi)
                {
                    int l = idx_lo, r = lo;
                    while(l + 1 < r)
                    {
                        int m = l + ((r - l) >> 1);
                        if(slope * (grid[m] - src_in) + src_out > bound_hi)
                            l = m;
                        else
                            r = m;
                    }
                    lo = r;
                }
            }
        }
        if(c1 < bound_lo)
        {
            if(slope * (grid[lo] - src_in) + src_out < bound_lo)
                return 0;
            hi = idx_hi - clamp_est_off((c1 - bound_lo) * inv_slope, idx_hi - lo);
            if(slope * (grid[hi] - src_in) + src_out < bound_lo)
            {
                for(int st = 0; st < 4 && hi > lo &&
                                slope * (grid[hi] - src_in) + src_out < bound_lo;
                    ++st)
                {
                    --hi;
                }
                if(slope * (grid[hi] - src_in) + src_out < bound_lo)
                {
                    int l = lo, r = hi;
                    while(l + 1 < r)
                    {
                        int m = l + ((r - l) >> 1);
                        if(slope * (grid[m] - src_in) + src_out >= bound_lo)
                            l = m;
                        else
                            r = m;
                    }
                    hi = l;
                }
            }
            else
            {
                for(int st = 0; st < 4 && hi < idx_hi &&
                                slope * (grid[hi + 1] - src_in) + src_out >= bound_lo;
                    ++st)
                {
                    ++hi;
                }
                if(hi < idx_hi && slope * (grid[hi + 1] - src_in) + src_out >= bound_lo)
                {
                    int l = hi, r = idx_hi;
                    while(l + 1 < r)
                    {
                        int m = l + ((r - l) >> 1);
                        if(slope * (grid[m] - src_in) + src_out >= bound_lo)
                            l = m;
                        else
                            r = m;
                    }
                    hi = l;
                }
            }
        }
    }
    else
    {
        if(!(c0 >= bound_lo && c0 <= bound_hi))
            return 0;
    }

    if(lo > hi)
        return 0;

    const int                  len = hi - lo + 1;
    const float* TOMO_RESTRICT gp  = grid + lo;
    if(out_g_ptr != NULL)
    {
        *out_g_ptr = gp;
#pragma omp simd
        for(int k = 0; k < len; ++k)
        {
            out_c[k] = slope * (gp[k] - src_in) + src_out;
        }
    }
    else
    {
#pragma omp simd
        for(int k = 0; k < len; ++k)
        {
            float g  = gp[k];
            out_c[k] = slope * (g - src_in) + src_out;
            out_g[k] = g;
        }
    }
    return len;
}

void
calc_and_trim_coords_sub_fast(int ry, int rz, int m_lo, int m_hi, int n_lo, int n_hi,
                              float xi, float yi, float sin_p, float cos_p,
                              const float* gridx, const float* gridy, int* asize,
                              float* ax, float* ay_buf, const float** ay_out, int* bsize,
                              float* bx_buf, const float** bx_out, float* by)
{
    const float srcx   = xi * cos_p - yi * sin_p;
    const float srcy   = xi * sin_p + yi * cos_p;
    const float detx   = -xi * cos_p - yi * sin_p;
    const float dety   = -xi * sin_p + yi * cos_p;
    const float slope  = (srcy - dety) / (srcx - detx);
    const float islope = (srcx - detx) / (srcy - dety);

    const float gx_gt = gridx[0] + 0.01f;
    const float gx_le = gridx[ry] - 0.01f;
    const float gy_gt = gridy[0] + 0.01f;
    const float gy_le = gridy[rz] - 0.01f;

    const float bx_lo = (gridx[m_lo] > gx_gt) ? gridx[m_lo] : gx_gt;
    const float bx_hi = (gridx[m_hi] < gx_le) ? gridx[m_hi] : gx_le;
    const float by_lo = (gridy[n_lo] > gy_gt) ? gridy[n_lo] : gy_gt;
    const float by_hi = (gridy[n_hi] < gy_le) ? gridy[n_hi] : gy_le;

    *asize = calc_and_trim_subaxis(n_lo, n_hi, gridy, islope, slope, srcy, srcx, bx_lo,
                                   bx_hi, ax, ay_buf, ay_out);
    *bsize = calc_and_trim_subaxis(m_lo, m_hi, gridx, slope, islope, srcx, srcy, by_lo,
                                   by_hi, by, bx_buf, bx_out);
}

void
calc_and_trim_coords_fast(int ry, int rz, float xi, float yi, float sin_p, float cos_p,
                          const float* gridx, const float* gridy, int* asize, float* ax,
                          float* ay_buf, const float** ay_out, int* bsize, float* bx_buf,
                          const float** bx_out, float* by)
{
    calc_and_trim_coords_sub_fast(ry, rz, 0, ry, 0, rz, xi, yi, sin_p, cos_p, gridx,
                                  gridy, asize, ax, ay_buf, ay_out, bsize, bx_buf,
                                  bx_out, by);
}

void
calc_and_trim_coords_sub(int ry, int rz, int m_lo, int m_hi, int n_lo, int n_hi, float xi,
                         float yi, float sin_p, float cos_p, const float* gridx,
                         const float* gridy, int* asize, float* ax, float* ay, int* bsize,
                         float* bx, float* by)
{
    calc_and_trim_coords_sub_fast(ry, rz, m_lo, m_hi, n_lo, n_hi, xi, yi, sin_p, cos_p,
                                  gridx, gridy, asize, ax, ay, NULL, bsize, bx, NULL, by);
}

void
calc_and_trim_coords(int ry, int rz, float xi, float yi, float sin_p, float cos_p,
                     const float* gridx, const float* gridy, int* asize, float* ax,
                     float* ay, int* bsize, float* bx, float* by)
{
    calc_and_trim_coords_sub(ry, rz, 0, ry, 0, rz, xi, yi, sin_p, cos_p, gridx, gridy,
                             asize, ax, ay, bsize, bx, by);
}

//======================================================================================//

void
sort_intersections(int ind_condition, int asize, const float* TOMO_RESTRICT ax,
                   const float* TOMO_RESTRICT ay, int bsize,
                   const float* TOMO_RESTRICT bx, const float* TOMO_RESTRICT by,
                   int* csize, float* TOMO_RESTRICT coorx, float* TOMO_RESTRICT coory)
{
    int k = 0;
    if(ind_condition == 0)
    {
        int ai = asize - 1;
        int j  = 0;
        if(asize >= bsize)
        {
            while(j < bsize)
            {
                const float bxv = bx[j];
                while(ai >= 0 && ax[ai] < bxv)
                {
                    coorx[k] = ax[ai];
                    coory[k] = ay[ai];
                    --ai;
                    ++k;
                }
                coorx[k] = bxv;
                coory[k] = by[j];
                ++j;
                ++k;
            }
            while(ai >= 0)
            {
                coorx[k] = ax[ai];
                coory[k] = ay[ai];
                --ai;
                ++k;
            }
        }
        else
        {
            while(ai >= 0)
            {
                const float axv = ax[ai];
                while(j < bsize && bx[j] <= axv)
                {
                    coorx[k] = bx[j];
                    coory[k] = by[j];
                    ++j;
                    ++k;
                }
                coorx[k] = axv;
                coory[k] = ay[ai];
                --ai;
                ++k;
            }
            while(j < bsize)
            {
                coorx[k] = bx[j];
                coory[k] = by[j];
                ++j;
                ++k;
            }
        }
    }
    else
    {
        int i = 0;
        int j = 0;
        if(asize >= bsize)
        {
            while(j < bsize)
            {
                const float bxv = bx[j];
                while(i < asize && ax[i] < bxv)
                {
                    coorx[k] = ax[i];
                    coory[k] = ay[i];
                    ++i;
                    ++k;
                }
                coorx[k] = bxv;
                coory[k] = by[j];
                ++j;
                ++k;
            }
            while(i < asize)
            {
                coorx[k] = ax[i];
                coory[k] = ay[i];
                ++i;
                ++k;
            }
        }
        else
        {
            while(i < asize)
            {
                const float axv = ax[i];
                while(j < bsize && bx[j] <= axv)
                {
                    coorx[k] = bx[j];
                    coory[k] = by[j];
                    ++j;
                    ++k;
                }
                coorx[k] = axv;
                coory[k] = ay[i];
                ++i;
                ++k;
            }
            while(j < bsize)
            {
                coorx[k] = bx[j];
                coory[k] = by[j];
                ++j;
                ++k;
            }
        }
    }
    *csize = asize + bsize;
}

//======================================================================================//

void
calc_dist(int ry, int rz, int csize, const float* TOMO_RESTRICT coorx,
          const float* TOMO_RESTRICT coory, int* TOMO_RESTRICT indi,
          float* TOMO_RESTRICT dist)
{
    if(csize < 2)
        return;
    const int   _size   = csize - 1;
    const float half_ry = 0.5f * (float) ry;
    const float half_rz = 0.5f * (float) rz;

#pragma omp simd
    for(int n = 0; n < _size; ++n)
    {
        const float dx    = coorx[n + 1] - coorx[n];
        const float dy    = coory[n + 1] - coory[n];
        dist[n]           = sqrtf(dx * dx + dy * dy);
        const float _midx = 0.5f * (coorx[n + 1] + coorx[n]);
        const float _x1   = _midx + half_ry;
        const int   _i1   = (int) _x1;
        const int   _indx = _i1 - ((float) _i1 > _x1);
        const float _midy = 0.5f * (coory[n + 1] + coory[n]);
        const float _x2   = _midy + half_rz;
        const int   _i2   = (int) _x2;
        const int   _indy = _i2 - ((float) _i2 > _x2);
        indi[n]           = _indy + (_indx * rz);
    }
}

void
calc_dist_blk32(int ry, int rz, int nby, int csize, const float* TOMO_RESTRICT coorx,
                const float* TOMO_RESTRICT coory, int* TOMO_RESTRICT indi,
                float* TOMO_RESTRICT dist)
{
    if(csize < 2)
        return;
    const int      _size   = csize - 1;
    const float    half_ry = 0.5f * (float) ry;
    const float    half_rz = 0.5f * (float) rz;
    const unsigned unby    = (unsigned) nby;

#pragma omp simd
    for(int n = 0; n < _size; ++n)
    {
        const float    dx    = coorx[n + 1] - coorx[n];
        const float    dy    = coory[n + 1] - coory[n];
        dist[n]              = sqrtf(dx * dx + dy * dy);
        // Trimmed intersections satisfy coorx >= -half_ry, coory >= -half_rz, so
        // shifted midpoints are non-negative and truncation equals floor (0 ULP).
        const unsigned _indx =
            (unsigned) (int) (0.5f * (coorx[n + 1] + coorx[n]) + half_ry);
        const unsigned _indy =
            (unsigned) (int) (0.5f * (coory[n + 1] + coory[n]) + half_rz);
        indi[n]              = (int) ((((_indx >> 5) * unby + (_indy >> 5)) << 10) |
                         ((_indx & 31u) << 5) | (_indy & 31u));
    }
}

int
calc_dist_tile(int ry, int rz, int tx, int tx_end, int ty, int ty_end, int csize,
               const float* TOMO_RESTRICT coorx, const float* TOMO_RESTRICT coory,
               int* TOMO_RESTRICT indi, float* TOMO_RESTRICT dist)
{
    if(csize < 2)
        return 0;
    const int   _size   = csize - 1;
    const int   th      = tx_end - tx;
    const int   tw      = ty_end - ty;
    const float half_ry = 0.5f * (float) ry;
    const float half_rz = 0.5f * (float) rz;

    // Trim leading/trailing out-of-tile guard segments so SIMD sqrtf runs only on in-tile segments.
    int n0 = 0;
    while(n0 < _size)
    {
        const int indx = (int) (0.5f * (coorx[n0 + 1] + coorx[n0]) + half_ry);
        const int indy = (int) (0.5f * (coory[n0 + 1] + coory[n0]) + half_rz);
        if(indx >= tx && indx < tx_end && indy >= ty && indy < ty_end)
            break;
        ++n0;
    }
    if(n0 >= _size)
        return 0;

    int n1 = _size;
    while(n1 > n0)
    {
        const int m    = n1 - 1;
        const int indx = (int) (0.5f * (coorx[m + 1] + coorx[m]) + half_ry);
        const int indy = (int) (0.5f * (coory[m + 1] + coory[m]) + half_rz);
        if(indx >= tx && indx < tx_end && indy >= ty && indy < ty_end)
            break;
        --n1;
    }

    const int                  len     = n1 - n0;
    const float* TOMO_RESTRICT cx      = coorx + n0;
    const float* TOMO_RESTRICT cy      = coory + n0;
    int                        any_oob = 0;

#pragma omp simd reduction(| : any_oob)
    for(int n = 0; n < len; ++n)
    {
        const float dx    = cx[n + 1] - cx[n];
        const float dy    = cy[n + 1] - cy[n];
        dist[n]           = sqrtf(dx * dx + dy * dy);
        const int   _indx = (int) (0.5f * (cx[n + 1] + cx[n]) + half_ry);
        const int   _indy = (int) (0.5f * (cy[n + 1] + cy[n]) + half_rz);
        const int   lx    = _indx - tx;
        const int   ly    = _indy - ty;
        const int   oob =
            ((unsigned) lx >= (unsigned) th) | ((unsigned) ly >= (unsigned) tw);
        any_oob |= oob;
        indi[n] = oob ? -1 : (lx * tw + ly);
    }

    if(!any_oob)
        return len;

    int out = 0;
    for(int n = 0; n < len; ++n)
    {
        if(indi[n] >= 0)
        {
            indi[out] = indi[n];
            dist[out] = dist[n];
            ++out;
        }
    }
    return out;
}

//======================================================================================//

void
calc_dist2(int ry, int rz, int csize, const float* TOMO_RESTRICT coorx,
           const float* TOMO_RESTRICT coory, int* TOMO_RESTRICT indx,
           int* TOMO_RESTRICT indy, float* TOMO_RESTRICT dist)
{
    if(csize < 2)
        return;
    const int   _size   = csize - 1;
    const float half_ry = ry * 0.5f;
    const float half_rz = rz * 0.5f;

#pragma omp simd
    for(int n = 0; n < _size; ++n)
    {
        const float diffx = coorx[n + 1] - coorx[n];
        const float diffy = coory[n + 1] - coory[n];
        dist[n]           = (float) sqrt((double) (diffx * diffx + diffy * diffy));
        const float midx  = (coorx[n + 1] + coorx[n]) * 0.5f;
        const float midy  = (coory[n + 1] + coory[n]) * 0.5f;
        const float x1    = midx + half_ry;
        const float x2    = midy + half_rz;
        const int   i1    = (int) x1;
        const int   i2    = (int) x2;
        indx[n]           = i1 - (i1 > x1);
        indy[n]           = i2 - (i2 > x2);
    }
}

//======================================================================================//

void
calc_simdata(int s, int p, int d, int ry, int rz, int dt, int dx, int csize,
             const int* TOMO_RESTRICT indi, const float* TOMO_RESTRICT dist,
             const float* TOMO_RESTRICT model, float* TOMO_RESTRICT simdata)
{
    const size_t index_model = (size_t) s * (size_t) ry * (size_t) rz;
    const size_t index_data  = (size_t) d + (size_t) p * (size_t) dx +
                               (size_t) s * (size_t) dt * (size_t) dx;
    const float* TOMO_RESTRICT model_s = model + index_model;
    float                      acc     = simdata[index_data];
    const int                  segs    = csize - 1;
    for(int n = 0; n < segs; ++n)
    {
        acc += model_s[indi[n]] * dist[n];
    }
    simdata[index_data] = acc;
}

//======================================================================================//

void
calc_simdata2(int s, int p, int d, int ry, int rz, int dt, int dx, int csize,
              const int* TOMO_RESTRICT indx, const int* TOMO_RESTRICT indy,
              const float* TOMO_RESTRICT dist, float vx, float vy,
              const float* TOMO_RESTRICT modelx, const float* TOMO_RESTRICT modely,
              float* TOMO_RESTRICT simdata)
{
    const size_t base     = (size_t) s * (size_t) ry * (size_t) rz;
    const size_t dst_idx  = (size_t) d + (size_t) p * (size_t) dx +
                            (size_t) s * (size_t) dt * (size_t) dx;
    const float* TOMO_RESTRICT mx   = modelx + base;
    const float* TOMO_RESTRICT my   = modely + base;
    float                      acc  = simdata[dst_idx];
    const int                  segs = csize - 1;
    for(int n = 0; n < segs; ++n)
    {
        const int idx = indy[n] + indx[n] * rz;
        acc += (mx[idx] * vx + my[idx] * vy) * dist[n];
    }
    simdata[dst_idx] = acc;
}

//======================================================================================//

void
calc_simdata3(int s, int p, int d, int ry, int rz, int dt, int dx, int csize,
              const int* TOMO_RESTRICT indx, const int* TOMO_RESTRICT indy,
              const float* TOMO_RESTRICT dist, float vx, float vy,
              const float* TOMO_RESTRICT modelx, const float* TOMO_RESTRICT modely,
              const float* TOMO_RESTRICT modelz, int axis, float* TOMO_RESTRICT simdata)
{
    const size_t dst_idx = (size_t) d + (size_t) p * (size_t) dx +
                           (size_t) s * (size_t) dt * (size_t) dx;
    float     acc  = simdata[dst_idx];
    const int segs = csize - 1;

    if(axis == 0)
    {
        const size_t               base = (size_t) s * (size_t) ry * (size_t) rz;
        const float* TOMO_RESTRICT mx   = modelx + base;
        const float* TOMO_RESTRICT my   = modely + base;
        for(int n = 0; n < segs; ++n)
        {
            const int idx = indy[n] + indx[n] * rz;
            acc += (mx[idx] * vx + my[idx] * vy) * dist[n];
        }
    }
    else if(axis == 1)
    {
        const size_t plane = (size_t) ry * (size_t) rz;
        for(int n = 0; n < segs; ++n)
        {
            const size_t idx = (size_t) s + (size_t) indx[n] * (size_t) rz +
                               (size_t) indy[n] * plane;
            acc += (modely[idx] * vx + modelz[idx] * vy) * dist[n];
        }
    }
    else if(axis == 2)
    {
        const size_t plane = (size_t) ry * (size_t) rz;
        const size_t s_off = (size_t) s * (size_t) rz;
        for(int n = 0; n < segs; ++n)
        {
            const size_t idx = (size_t) indx[n] + s_off + (size_t) indy[n] * plane;
            acc += (modelx[idx] * vx + modelz[idx] * vy) * dist[n];
        }
    }
    simdata[dst_idx] = acc;
}

//======================================================================================//

static size_t
align_up_64(size_t n)
{
    return (n + 63u) & ~(size_t) 63u;
}

int
recon_scratch_init(recon_scratch* sc, int ry, int rz, int dt, int dx)
{
    const size_t cap      = (size_t) ry + (size_t) rz + 2u;
    const size_t fcap     = cap * sizeof(float);
    const size_t icap     = cap * sizeof(int);
    const size_t gx_bytes = ((size_t) ry + 1u) * sizeof(float);
    const size_t gy_bytes = ((size_t) rz + 1u) * sizeof(float);
    const size_t dt_f     = (size_t) dt * sizeof(float);
    const size_t dt_i     = (size_t) dt * sizeof(int);
    const size_t dx_f     = (size_t) dx * sizeof(float);

    const size_t off_gx = 0;
    const size_t off_gy = align_up_64(off_gx + gx_bytes);
    // A has at most rz + 1 points and B at most ry + 1. Once merged
    // into coorx/coory, their storage can hold the distances and indices.
    const size_t off_ax   = align_up_64(off_gy + gy_bytes);
    const size_t off_bx   = align_up_64(off_ax + gy_bytes);
    const size_t off_ay   = align_up_64(off_bx + gx_bytes);
    const size_t off_by   = align_up_64(off_ay + gy_bytes);
    const size_t end_xy   = off_by + gx_bytes;
    const size_t end_indi = off_ay + icap;
    const size_t off_cx   = align_up_64(end_xy > end_indi ? end_xy : end_indi);
    const size_t off_cy   = align_up_64(off_cx + fcap);
    const size_t off_sin  = align_up_64(off_cy + fcap);
    const size_t off_cos  = align_up_64(off_sin + dt_f);
    const size_t off_quad = align_up_64(off_cos + dt_f);
    const size_t off_yi   = align_up_64(off_quad + dt_i);
    const size_t total    = off_yi + dx_f;

    unsigned char* buf = (unsigned char*) malloc(total);
    if(buf == NULL)
    {
        sc->storage = NULL;
        return 0;
    }

    sc->storage  = buf;
    sc->gridx    = (float*) (buf + off_gx);
    sc->gridy    = (float*) (buf + off_gy);
    sc->ax       = (float*) (buf + off_ax);
    sc->ay       = (float*) (buf + off_ay);
    sc->bx       = (float*) (buf + off_bx);
    sc->by       = (float*) (buf + off_by);
    sc->coorx    = (float*) (buf + off_cx);
    sc->coory    = (float*) (buf + off_cy);
    sc->dist     = sc->ax;
    sc->indi     = (int*) (buf + off_ay);
    sc->sin_p    = (float*) (buf + off_sin);
    sc->cos_p    = (float*) (buf + off_cos);
    sc->quadrant = (int*) (buf + off_quad);
    sc->yi       = (float*) (buf + off_yi);

    for(int i = 0; i <= ry; ++i)
    {
        sc->gridx[i] = -ry * 0.5f + i;
    }
    for(int i = 0; i <= rz; ++i)
    {
        sc->gridy[i] = -rz * 0.5f + i;
    }

    return 1;
}

void
recon_scratch_free(recon_scratch* sc)
{
    free(sc->storage);
    sc->storage = NULL;
}

void
recon_precompute_angles(const float* theta, int dt, int use_double_fmod, int* quadrant,
                        float* sin_p, float* cos_p)
{
    if(use_double_fmod)
    {
        // Matches upstream project/project2/project3: (float)fmod(theta[p], 2*M_PI).
        for(int p = 0; p < dt; ++p)
        {
            float theta_p = (float) fmod(theta[p], 2 * M_PI);
            quadrant[p]   = calc_quadrant(theta_p);
            sin_p[p]      = sinf(theta_p);
            cos_p[p]      = cosf(theta_p);
        }
    }
    else
    {
        // Matches upstream fbp/art/bart/osem/grad/tikh/tv/ospml_*: float fmodf.
        for(int p = 0; p < dt; ++p)
        {
            float theta_p = fmodf(theta[p], 2.0f * (float) M_PI);
            quadrant[p]   = calc_quadrant(theta_p);
            sin_p[p]      = sinf(theta_p);
            cos_p[p]      = cosf(theta_p);
        }
    }
}

void
recon_precompute_yi(int dx, float center, int use_double_yi, float* yi)
{
    float mov = ((float) dx - 1) * 0.5f - center;
    if(mov - floor(mov) < 0.01f)
    {
        mov += 0.01f;
    }
    mov += 0.5;

    if(use_double_yi)
    {
        // Matches upstream project/project2/project3: (float)((1 - dx)/2.0 + d + mov).
        for(int d = 0; d < dx; ++d)
        {
            yi[d] = (float) ((1 - dx) / 2.0 + d + mov);
        }
    }
    else
    {
        // Matches upstream fbp/art/bart/osem/grad/tikh/tv/ospml_*: 0.5f*(1 - dx) + d + mov.
        for(int d = 0; d < dx; ++d)
        {
            yi[d] = 0.5f * (1 - dx) + d + mov;
        }
    }
}

//======================================================================================//

void
recon_pack_blk32(const float* TOMO_RESTRICT src, float* TOMO_RESTRICT dst, int ox, int oz)
{
    const int nby = (oz + 31) >> 5;
    for(int bx = 0; bx < ox; bx += 32)
    {
        const int    rows   = (ox - bx < 32) ? (ox - bx) : 32;
        const size_t bx_off = (size_t) (bx >> 5) * (size_t) nby;
        for(int lx = 0; lx < rows; ++lx)
        {
            const float* TOMO_RESTRICT srow = src + (size_t) (bx + lx) * (size_t) oz;
            const size_t               lo   = (size_t) lx << 5;
            for(int by = 0; by < nby; ++by)
            {
                const int            y0   = by << 5;
                const int            cols = (oz - y0 < 32) ? (oz - y0) : 32;
                float* TOMO_RESTRICT dblk = dst + (((bx_off + (size_t) by) << 10) | lo);
                memcpy(dblk, srow + y0, (size_t) cols * sizeof(float));
            }
        }
    }
}

void
recon_unpack_blk32(const float* TOMO_RESTRICT src, float* TOMO_RESTRICT dst, int ox,
                   int oz)
{
    const int nby = (oz + 31) >> 5;
    for(int bx = 0; bx < ox; bx += 32)
    {
        const int    rows   = (ox - bx < 32) ? (ox - bx) : 32;
        const size_t bx_off = (size_t) (bx >> 5) * (size_t) nby;
        for(int lx = 0; lx < rows; ++lx)
        {
            float* TOMO_RESTRICT drow = dst + (size_t) (bx + lx) * (size_t) oz;
            const size_t         lo   = (size_t) lx << 5;
            for(int by = 0; by < nby; ++by)
            {
                const int                  y0   = by << 5;
                const int                  cols = (oz - y0 < 32) ? (oz - y0) : 32;
                const float* TOMO_RESTRICT sblk = src + (((bx_off + (size_t) by) << 10) |
                                                         lo);
                memcpy(drow + y0, sblk, (size_t) cols * sizeof(float));
            }
        }
    }
}

void
recon_tile_det_range(int ry, int rz, int tx, int tx_end, int ty, int ty_end, float sin_p,
                     float cos_p, const float* gridx, const float* gridy, float yi0,
                     int dx, int* out_m_lo, int* out_m_hi, int* out_n_lo, int* out_n_hi,
                     int* out_d_lo, int* out_d_hi)
{
    const int g_m_lo    = (tx > 0) ? (tx - 1) : 0;
    const int g_m_hi    = (tx_end < ry) ? (tx_end + 1) : ry;
    const int g_n_lo    = (ty > 0) ? (ty - 1) : 0;
    const int g_n_hi    = (ty_end < rz) ? (ty_end + 1) : rz;
    const int is_border = (tx == 0) || (tx_end == ry) || (ty == 0) || (ty_end == rz);
    const int near_axis = (fabsf(sin_p) < 0.02f) || (fabsf(cos_p) < 0.02f);
    const int full_axis = is_border && near_axis;

    *out_m_lo = full_axis ? 0 : g_m_lo;
    *out_m_hi = full_axis ? ry : g_m_hi;
    *out_n_lo = full_axis ? 0 : g_n_lo;
    *out_n_hi = full_axis ? rz : g_n_hi;

    const float x0      = gridx[g_m_lo];
    const float x1      = gridx[g_m_hi];
    const float y0      = gridy[g_n_lo];
    const float y1      = gridy[g_n_hi];
    const float neg_sin = -sin_p;
    const float x_min   = (neg_sin >= 0.0f) ? x0 : x1;
    const float x_max   = (neg_sin >= 0.0f) ? x1 : x0;
    const float y_min   = (cos_p >= 0.0f) ? y0 : y1;
    const float y_max   = (cos_p >= 0.0f) ? y1 : y0;
    const float margin  = full_axis ? 4.0f : 2.0f;
    const float yi_min  = neg_sin * x_min + cos_p * y_min - margin;
    const float yi_max  = neg_sin * x_max + cos_p * y_max + margin;

    const float fl = floorf(yi_min - yi0);
    const float ce = ceilf(yi_max - yi0) + 1.0f;
    int         d_lo =
        (fl <= 0.0f) ? 0 : ((fl >= (float) dx) ? dx : (int) fl);
    int d_hi =
        (ce <= 0.0f) ? 0 : ((ce >= (float) dx) ? dx : (int) ce);
    if(d_lo > d_hi)
        d_lo = d_hi;

    *out_d_lo = d_lo;
    *out_d_hi = d_hi;
}

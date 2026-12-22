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

void
sort_intersections(int ind_condition, int asize, const float* ax, const float* ay,
                   int bsize, const float* bx, const float* by, int* csize, float* coorx,
                   float* coory)
{
    int i = 0, j = 0, k = 0;
    if(ind_condition == 0)
    {
        while(i < asize && j < bsize)
        {
            if(ax[asize - 1 - i] < bx[j])
            {
                coorx[k] = ax[asize - 1 - i];
                coory[k] = ay[asize - 1 - i];
                ++i;
            }
            else
            {
                coorx[k] = bx[j];
                coory[k] = by[j];
                ++j;
            }
            ++k;
        }

        while(i < asize)
        {
            coorx[k] = ax[asize - 1 - i];
            coory[k] = ay[asize - 1 - i];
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

        (*csize) = asize + bsize;
    }
    else
    {
        while(i < asize && j < bsize)
        {
            if(ax[i] < bx[j])
            {
                coorx[k] = ax[i];
                coory[k] = ay[i];
                ++i;
            }
            else
            {
                coorx[k] = bx[j];
                coory[k] = by[j];
                ++j;
            }
            ++k;
        }

        while(i < asize)
        {
            coorx[k] = ax[i];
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
        (*csize) = asize + bsize;
    }
}

//======================================================================================//

void
calc_dist(int ry, int rz, int csize, const float* coorx, const float* coory, int* indi,
          float* dist)
{
    if(csize < 2)
        return;
    const int _size = csize - 1;

    //------------------------------------------------------------------------//
    //              calculate dist
    //------------------------------------------------------------------------//
    {
        float* _diffx = malloc(_size * sizeof(float));
        float* _diffy = malloc(_size * sizeof(float));

#pragma omp simd
        for(int n = 0; n < _size; ++n)
        {
            _diffx[n] = (coorx[n + 1] - coorx[n]) * (coorx[n + 1] - coorx[n]);
        }

#pragma omp simd
        for(int n = 0; n < _size; ++n)
        {
            _diffy[n] = (coory[n + 1] - coory[n]) * (coory[n + 1] - coory[n]);
        }

#pragma omp simd
        for(int n = 0; n < _size; ++n)
        {
            dist[n] = sqrtf(_diffx[n] + _diffy[n]);
        }

        free(_diffx);
        free(_diffy);
    }

    //------------------------------------------------------------------------//
    //              calculate indi
    //------------------------------------------------------------------------//

    int* _indx = malloc(_size * sizeof(int));
    int* _indy = malloc(_size * sizeof(int));

#pragma omp simd
    for(int n = 0; n < _size; ++n)
    {
        float _midx = 0.5f * (coorx[n + 1] + coorx[n]);
        float _x1   = _midx + 0.5f * ry;
        float _i1   = (int) (_midx + 0.5f * ry);
        _indx[n]    = _i1 - (_i1 > _x1);
    }
#pragma omp simd
    for(int n = 0; n < _size; ++n)
    {
        float _midy = 0.5f * (coory[n + 1] + coory[n]);
        float _x2   = _midy + 0.5f * rz;
        float _i2   = (int) (_midy + 0.5f * rz);
        _indy[n]    = _i2 - (_i2 > _x2);
    }
#pragma omp simd
    for(int n = 0; n < _size; ++n)
    {
        indi[n] = _indy[n] + (_indx[n] * rz);
    }

    free(_indx);
    free(_indy);
}

//======================================================================================//

void
calc_dist2(int ry, int rz, int csize, const float* coorx, const float* coory, int* indx,
           int* indy, float* dist)
{
#pragma omp simd
    for(int n = 0; n < csize - 1; ++n)
    {
        float diffx = coorx[n + 1] - coorx[n];
        float diffy = coory[n + 1] - coory[n];
        dist[n]     = sqrt(diffx * diffx + diffy * diffy);
    }

#pragma omp simd
    for(int n = 0; n < csize - 1; ++n)
    {
        float midx = (coorx[n + 1] + coorx[n]) * 0.5f;
        float midy = (coory[n + 1] + coory[n]) * 0.5f;
        float x1   = midx + ry * 0.5f;
        float x2   = midy + rz * 0.5f;
        int   i1   = (int) (midx + ry * 0.5f);
        int   i2   = (int) (midy + rz * 0.5f);
        indx[n]    = i1 - (i1 > x1);
        indy[n]    = i2 - (i2 > x2);
    }
}

//======================================================================================//

void
calc_simdata(int s, int p, int d, int ry, int rz, int dt, int dx, int csize,
             const int* indi, const float* dist, const float* model, float* simdata)
{
    int index_model = s * ry * rz;
    int index_data  = d + p * dx + s * dt * dx;
    for(int n = 0; n < csize - 1; ++n)
    {
        simdata[index_data] += model[indi[n] + index_model] * dist[n];
    }
}

//======================================================================================//

void
calc_simdata2(int s, int p, int d, int ry, int rz, int dt, int dx, int csize,
              const int* indx, const int* indy, const float* dist, float vx, float vy,
              const float* modelx, const float* modely, float* simdata)
{
    int n;

    for(n = 0; n < csize - 1; n++)
    {
        simdata[d + p * dx + s * dt * dx] +=
            (modelx[indy[n] + indx[n] * rz + s * ry * rz] * vx +
             modely[indy[n] + indx[n] * rz + s * ry * rz] * vy) *
            dist[n];
    }
}

//======================================================================================//

void
calc_simdata3(int s, int p, int d, int ry, int rz, int dt, int dx, int csize,
              const int* indx, const int* indy, const float* dist, float vx, float vy,
              const float* modelx, const float* modely, const float* modelz, int axis,
              float* simdata)
{
    int n;

    if(axis == 0)
    {
        for(n = 0; n < csize - 1; n++)
        {
            simdata[d + p * dx + s * dt * dx] +=
                (modelx[indy[n] + indx[n] * rz + s * ry * rz] * vx +
                 modely[indy[n] + indx[n] * rz + s * ry * rz] * vy) *
                dist[n];
        }
    }
    else if(axis == 1)
    {
        for(n = 0; n < csize - 1; n++)
        {
            simdata[d + p * dx + s * dt * dx] +=
                (modely[s + indx[n] * rz + indy[n] * ry * rz] * vx +
                 modelz[s + indx[n] * rz + indy[n] * ry * rz] * vy) *
                dist[n];
        }
    }
    else if(axis == 2)
    {
        for(n = 0; n < csize - 1; n++)
        {
            simdata[d + p * dx + s * dt * dx] +=
                (modelx[indx[n] + s * rz + indy[n] * ry * rz] * vx +
                 modelz[indx[n] + s * rz + indy[n] * ry * rz] * vy) *
                dist[n];
        }
    }
}

//======================================================================================//
// Exact Closed-Form Siddon Forward Projection & L1-Tiled Backprojection
//======================================================================================//

static size_t
tomo_align_up(size_t n, size_t align)
{
    return (n + align - 1) & ~(align - 1);
}

int
tomo_angle_table_init(tomo_angle_table* tbl, const float* theta, int dt,
                      int use_double_fmod)
{
    if(dt <= 0)
    {
        tbl->storage = NULL;
        return 1;
    }

    size_t sz_dt_d = tomo_align_up((size_t) dt * sizeof(double), 64);
    size_t sz_dt_f = tomo_align_up((size_t) dt * sizeof(float), 64);
    size_t sz_dt_i = tomo_align_up((size_t) dt * sizeof(int), 64);
    size_t total   = 2 * sz_dt_d + 5 * sz_dt_f + sz_dt_i;

    unsigned char* raw = (unsigned char*) malloc(total);
    if(raw == NULL)
    {
        tbl->storage = NULL;
        return 0;
    }

    tbl->storage      = raw;
    tbl->sin_d        = (double*) raw;
    raw += sz_dt_d;
    tbl->cos_d        = (double*) raw;
    raw += sz_dt_d;
    tbl->h            = (float*) raw;
    raw += sz_dt_f;
    tbl->h_over_a     = (float*) raw;
    raw += sz_dt_f;
    tbl->inv_a        = (float*) raw;
    raw += sz_dt_f;
    tbl->inv_b        = (float*) raw;
    raw += sz_dt_f;
    tbl->inv_ab       = (float*) raw;
    raw += sz_dt_f;
    tbl->is_cos_major = (int*) raw;

    int has_sin = 0;
    for(int p = 0; p < dt; ++p)
    {
        double theta_p = use_double_fmod ? fmod((double) theta[p], 2.0 * M_PI)
                                         : (double) fmodf(theta[p], 2.0f * (float) M_PI);
        double s       = sin(theta_p);
        double c       = cos(theta_p);
        double abs_c   = fabs(c);
        double abs_s   = fabs(s);
        int    cos_maj = (abs_c >= abs_s) ? 1 : 0;
        double a       = cos_maj ? abs_c : abs_s;
        double b       = cos_maj ? abs_s : abs_c;
        double h       = 0.5 * (a + b);

        tbl->sin_d[p]        = s;
        tbl->cos_d[p]        = c;
        tbl->h[p]            = (float) h;
        tbl->h_over_a[p]     = (float) (h / a);
        tbl->inv_a[p]        = (float) (1.0 / a);
        tbl->inv_b[p]        = (b > 1e-7) ? (float) (1.0 / b) : 1.0e7f;
        tbl->inv_ab[p]       = (b > 1e-7) ? (float) (1.0 / (a * b)) : 1.0e7f;
        tbl->is_cos_major[p] = cos_maj;
        if(!cos_maj)
            has_sin = 1;
    }
    tbl->has_sin_major = has_sin;
    return 1;
}

void
tomo_angle_table_free(tomo_angle_table* tbl)
{
    free(tbl->storage);
    tbl->storage = NULL;
}

double
tomo_compute_yi0(int dx, float center, int use_double_yi)
{
    float mov = ((float) dx - 1.0f) * 0.5f - center;
    if(mov - (float) floor((double) mov) < 0.01f)
    {
        mov += 0.01f;
    }
    mov += 0.5f;
    if(use_double_yi)
    {
        return (1.0 - (double) dx) * 0.5 + (double) mov;
    }
    return (double) (0.5f * (float) (1 - dx) + mov);
}

void
tomo_compute_u0(double* TOMO_RESTRICT u0, const tomo_angle_table* tbl, int ngridx,
                int ngridy, int dt, int dx, float center, int use_double_yi)
{
    double yi0 = tomo_compute_yi0(dx, center, use_double_yi);
    double xc0 = 0.5 - 0.5 * (double) ngridx;
    double yc0 = 0.5 - 0.5 * (double) ngridy;

    for(int p = 0; p < dt; ++p)
    {
        double s     = tbl->sin_d[p];
        double c     = tbl->cos_d[p];
        double u0_p  = -xc0 * s + yc0 * c - yi0;
        double abs_c = fabs(c);
        double abs_s = fabs(s);
        double b     = (abs_c >= abs_s) ? abs_s : abs_c;
        if(b < 1e-7)
        {
            if(abs_c >= abs_s)
            {
                u0_p += (c >= 0.0) ? -1e-6 : 1e-6;
            }
            else
            {
                u0_p += (s >= 0.0) ? 1e-6 : -1e-6;
            }
        }
        u0[p] = u0_p;
    }
}

void
tomo_transpose_blocked32(const float* TOMO_RESTRICT src, float* TOMO_RESTRICT dst, int ox,
                         int oz)
{
    for(int i0 = 0; i0 < ox; i0 += 32)
    {
        int i1 = (i0 + 32 < ox) ? (i0 + 32) : ox;
        for(int j0 = 0; j0 < oz; j0 += 32)
        {
            int j1 = (j0 + 32 < oz) ? (j0 + 32) : oz;
            for(int ix = i0; ix < i1; ++ix)
            {
                const float* TOMO_RESTRICT srow = src + (size_t) ix * (size_t) oz;
                for(int iy = j0; iy < j1; ++iy)
                {
                    dst[(size_t) iy * (size_t) ox + (size_t) ix] = srow[iy];
                }
            }
        }
    }
}

static void
tomo_forward_one_row_angle(const float* TOMO_RESTRICT row, int r, int ncols, int dx,
                           double u0_p, double row_step_d, double col_step_d,
                           double inv_col_d, float h_over_a, float inv_a, float inv_b,
                           float* TOMO_RESTRICT sim_p, float* TOMO_RESTRICT sd2_p)
{
#if defined(__clang__)
#    pragma STDC FP_CONTRACT OFF
#endif
    const float  inv_col_f   = (float) inv_col_d;
    const float  h_over_a_m1 = h_over_a - 1.0f;
    const double ncols_d     = (double) ncols;
    const double ncols_m2_d  = (ncols >= 2) ? ((double) (ncols - 2) - 0.001) : -1.0;

    const double row_base = u0_p + (double) r * row_step_d;
    const double c0_d     = -row_base * inv_col_d;

    const double da  = row_base - col_step_d;
    const double db  = row_base + ncols_d * col_step_d;
    const double dlo = (da < db) ? da : db;
    const double dhi = (da > db) ? da : db;

    int d_beg = (int) floor(dlo);
    int d_end = (int) floor(dhi) + 2;
    if(d_beg < 0)
        d_beg = 0;
    if(d_end > dx)
        d_end = dx;
    if(d_beg >= d_end)
        return;

    int d_in_beg = d_end;
    int d_in_end = d_end;
    if(ncols >= 2)
    {
        const double dia  = row_base + 0.002 * col_step_d;
        const double dib  = row_base + ncols_m2_d * col_step_d;
        const double dilo = (dia < dib) ? dia : dib;
        const double dihi = (dia > dib) ? dia : dib;
        int          ib   = (int) floor(dilo) + 1;
        int          ie   = (int) floor(dihi);
        if(ib < d_beg)
            ib = d_beg;
        if(ie > d_end)
            ie = d_end;
        if(ib < ie)
        {
            d_in_beg = ib;
            d_in_end = ie;
        }
    }

    /* Left boundary detectors */
    for(int d = d_beg; d < d_in_beg; ++d)
    {
        float c_pos = (float) (c0_d + (double) d * inv_col_d);
        int   c0    = (int) floorf(c_pos);
        float g     = c_pos - (float) c0;
        float w0    = (h_over_a - g) * inv_b;
        w0          = (w0 > 0.0f) ? w0 : 0.0f;
        w0          = (w0 < inv_a) ? w0 : inv_a;
        float w1    = (h_over_a_m1 + g) * inv_b;
        w1          = (w1 > 0.0f) ? w1 : 0.0f;
        w1          = (w1 < inv_a) ? w1 : inv_a;

        float s_acc = 0.0f;
        float q_acc = 0.0f;
        if(c0 >= 0 && c0 < ncols)
        {
            s_acc += w0 * row[c0];
            q_acc += w0 * w0;
        }
        if(c0 + 1 >= 0 && c0 + 1 < ncols)
        {
            s_acc += w1 * row[c0 + 1];
            q_acc += w1 * w1;
        }
        sim_p[d] += s_acc;
        if(sd2_p != NULL)
            sd2_p[d] += q_acc;
    }

    /* Interior detectors: zero boundary checks, branchless maxss/minss, unit-stride store */
    if(d_in_beg < d_in_end)
    {
        const int            len    = d_in_end - d_in_beg;
        const float          c_base = (float) (c0_d + (double) d_in_beg * inv_col_d);
        float* TOMO_RESTRICT sp     = sim_p + d_in_beg;

        if(sd2_p == NULL)
        {
#if defined(__clang__)
#    pragma clang loop vectorize(enable)
#endif
            for(int k = 0; k < len; ++k)
            {
                float c_pos = c_base + (float) k * inv_col_f;
                int   c0    = (int) c_pos;
                float g     = c_pos - (float) c0;
                float w0    = (h_over_a - g) * inv_b;
                w0          = (w0 > 0.0f) ? w0 : 0.0f;
                w0          = (w0 < inv_a) ? w0 : inv_a;
                float w1    = (h_over_a_m1 + g) * inv_b;
                w1          = (w1 > 0.0f) ? w1 : 0.0f;
                w1          = (w1 < inv_a) ? w1 : inv_a;
                sp[k] += w0 * row[c0] + w1 * row[c0 + 1];
            }
        }
        else
        {
            float* TOMO_RESTRICT qp = sd2_p + d_in_beg;
#if defined(__clang__)
#    pragma clang loop vectorize(enable)
#endif
            for(int k = 0; k < len; ++k)
            {
                float c_pos = c_base + (float) k * inv_col_f;
                int   c0    = (int) c_pos;
                float g     = c_pos - (float) c0;
                float w0    = (h_over_a - g) * inv_b;
                w0          = (w0 > 0.0f) ? w0 : 0.0f;
                w0          = (w0 < inv_a) ? w0 : inv_a;
                float w1    = (h_over_a_m1 + g) * inv_b;
                w1          = (w1 > 0.0f) ? w1 : 0.0f;
                w1          = (w1 < inv_a) ? w1 : inv_a;
                sp[k] += w0 * row[c0] + w1 * row[c0 + 1];
                qp[k] += w0 * w0 + w1 * w1;
            }
        }
    }

    /* Right boundary detectors */
    for(int d = d_in_end; d < d_end; ++d)
    {
        float c_pos = (float) (c0_d + (double) d * inv_col_d);
        int   c0    = (int) floorf(c_pos);
        float g     = c_pos - (float) c0;
        float w0    = (h_over_a - g) * inv_b;
        w0          = (w0 > 0.0f) ? w0 : 0.0f;
        w0          = (w0 < inv_a) ? w0 : inv_a;
        float w1    = (h_over_a_m1 + g) * inv_b;
        w1          = (w1 > 0.0f) ? w1 : 0.0f;
        w1          = (w1 < inv_a) ? w1 : inv_a;

        float s_acc = 0.0f;
        float q_acc = 0.0f;
        if(c0 >= 0 && c0 < ncols)
        {
            s_acc += w0 * row[c0];
            q_acc += w0 * w0;
        }
        if(c0 + 1 >= 0 && c0 + 1 < ncols)
        {
            s_acc += w1 * row[c0 + 1];
            q_acc += w1 * w1;
        }
        sim_p[d] += s_acc;
        if(sd2_p != NULL)
            sd2_p[d] += q_acc;
    }
}

void
tomo_forward_slice_exact(const float* TOMO_RESTRICT img, float* TOMO_RESTRICT img_t,
                         int ngridx, int ngridy, int dx, int subset_start, int subset_end,
                         const int* ind_block, const tomo_angle_table* tbl,
                         const double* u0, int sim_indexed_by_q,
                         float* TOMO_RESTRICT sim_out, float* TOMO_RESTRICT sd2_out)
{
    /*
     * Strip-mine angle blocks of 32 so each contiguous image row (11.9 KiB at 2976)
     * stays pinned in L1D across up to 32 angles while the 32 sinogram rows (~380 KiB)
     * stay pinned in L2 — cutting DRAM reads of the 35.4 MB slice by >25x.
     */
    const int angle_blk = 32;
    int       need_t    = 0;

    for(int q = subset_start; q < subset_end; ++q)
    {
        const int p = (ind_block != NULL) ? ind_block[q] : q;
        if(!tbl->is_cos_major[p])
        {
            need_t = 1;
            break;
        }
    }

    /* Pass 1: |cos| >= |sin| directly on contiguous rows of img */
    for(int q0 = subset_start; q0 < subset_end; q0 += angle_blk)
    {
        const int q1 = (q0 + angle_blk < subset_end) ? (q0 + angle_blk) : subset_end;
        int       any_cos = 0;
        for(int q = q0; q < q1; ++q)
        {
            const int p = (ind_block != NULL) ? ind_block[q] : q;
            if(tbl->is_cos_major[p])
            {
                any_cos = 1;
                break;
            }
        }
        if(!any_cos)
            continue;

        for(int r = 0; r < ngridx; ++r)
        {
            const float* TOMO_RESTRICT row = img + (size_t) r * (size_t) ngridy;
            for(int q = q0; q < q1; ++q)
            {
                const int p = (ind_block != NULL) ? ind_block[q] : q;
                if(!tbl->is_cos_major[p])
                    continue;
                const size_t out_off =
                    (size_t) (sim_indexed_by_q ? (q - subset_start) : p) * (size_t) dx;
                const double cos_p = tbl->cos_d[p];
                const double sin_p = tbl->sin_d[p];
                tomo_forward_one_row_angle(row, r, ngridy, dx, u0[p], -sin_p, cos_p,
                                           1.0 / cos_p, tbl->h_over_a[p], tbl->inv_a[p],
                                           tbl->inv_b[p], sim_out + out_off,
                                           (sd2_out != NULL) ? (sd2_out + out_off) : NULL);
            }
        }
    }

    /* Pass 2: |sin| > |cos| on 32x32-transposed img_t */
    if(need_t && img_t != NULL)
    {
        tomo_transpose_blocked32(img, img_t, ngridx, ngridy);
        for(int q0 = subset_start; q0 < subset_end; q0 += angle_blk)
        {
            const int q1      = (q0 + angle_blk < subset_end) ? (q0 + angle_blk) : subset_end;
            int       any_sin = 0;
            for(int q = q0; q < q1; ++q)
            {
                const int p = (ind_block != NULL) ? ind_block[q] : q;
                if(!tbl->is_cos_major[p])
                {
                    any_sin = 1;
                    break;
                }
            }
            if(!any_sin)
                continue;

            for(int r = 0; r < ngridy; ++r)
            {
                const float* TOMO_RESTRICT row = img_t + (size_t) r * (size_t) ngridx;
                for(int q = q0; q < q1; ++q)
                {
                    const int p = (ind_block != NULL) ? ind_block[q] : q;
                    if(tbl->is_cos_major[p])
                        continue;
                    const size_t out_off =
                        (size_t) (sim_indexed_by_q ? (q - subset_start) : p) * (size_t) dx;
                    const double cos_p = tbl->cos_d[p];
                    const double sin_p = tbl->sin_d[p];
                    tomo_forward_one_row_angle(row, r, ngridx, dx, u0[p], cos_p, -sin_p,
                                               -1.0 / sin_p, tbl->h_over_a[p], tbl->inv_a[p],
                                               tbl->inv_b[p], sim_out + out_off,
                                               (sd2_out != NULL) ? (sd2_out + out_off) : NULL);
                }
            }
        }
    }
}

void
tomo_backproj_add_slice_exact(const float* TOMO_RESTRICT sino, int sino_indexed_by_q,
                              int dx, int subset_start, int subset_end,
                              const int* ind_block, const tomo_angle_table* tbl,
                              const double* u0, float* TOMO_RESTRICT recon, int ngridx,
                              int ngridy, float* TOMO_RESTRICT tile_buf)
{
#if defined(__clang__)
#    pragma STDC FP_CONTRACT OFF
#endif
    const double dx_d    = (double) dx;
    const double dx_m2_d = (dx >= 2) ? ((double) (dx - 2) - 0.001) : -1.0;

    for(int i0 = 0; i0 < ngridx; i0 += TOMO_TILE_H)
    {
        const int tile_h = (i0 + TOMO_TILE_H <= ngridx) ? TOMO_TILE_H : (ngridx - i0);
        for(int j0 = 0; j0 < ngridy; j0 += TOMO_TILE_W)
        {
            const int tile_w = (j0 + TOMO_TILE_W <= ngridy) ? TOMO_TILE_W : (ngridy - j0);

            /* Load recon tile into L1-resident tile_buf */
            for(int ti = 0; ti < tile_h; ++ti)
            {
                const float* TOMO_RESTRICT src =
                    recon + (size_t) (i0 + ti) * (size_t) ngridy + (size_t) j0;
                float* TOMO_RESTRICT dst = tile_buf + (size_t) ti * TOMO_TILE_W;
                for(int tj = 0; tj < tile_w; ++tj)
                {
                    dst[tj] = src[tj];
                }
            }

            /* Accumulate all angles in subset */
            for(int q = subset_start; q < subset_end; ++q)
            {
                const int    p       = (ind_block != NULL) ? ind_block[q] : q;
                const double sin_p_d = tbl->sin_d[p];
                const double cos_p_d = tbl->cos_d[p];
                const float  cos_p   = (float) cos_p_d;
                const float  h       = tbl->h[p];
                const float  hm1     = h - 1.0f;
                const float  inv_a   = tbl->inv_a[p];
                const float  inv_ab  = tbl->inv_ab[p];
                const double u0_p    = u0[p];
                const double j0_cos  = (double) j0 * cos_p_d;
                const double span_c  = (double) (tile_w - 1) * cos_p_d;
                const float* TOMO_RESTRICT sino_p =
                    sino +
                    (size_t) (sino_indexed_by_q ? (q - subset_start) : p) * (size_t) dx;

                for(int ti = 0; ti < tile_h; ++ti)
                {
                    const double row_base_d =
                        u0_p - (double) (i0 + ti) * sin_p_d + j0_cos;
                    const double u_end_d = row_base_d + span_c;
                    const double u_min   = (row_base_d < u_end_d) ? row_base_d : u_end_d;
                    const double u_max   = (row_base_d > u_end_d) ? row_base_d : u_end_d;
                    if(u_max < -1.0 || u_min > dx_d)
                        continue;

                    float* TOMO_RESTRICT trow       = tile_buf + (size_t) ti * TOMO_TILE_W;
                    const float          row_base_f = (float) row_base_d;

                    if(dx >= 2 && u_min >= 0.001 && u_max <= dx_m2_d)
                    {
#if defined(__clang__)
#    pragma clang loop vectorize(enable)
#endif
                        for(int tj = 0; tj < tile_w; ++tj)
                        {
                            float u  = row_base_f + (float) tj * cos_p;
                            int   d0 = (int) u;
                            float f  = u - (float) d0;
                            float w0 = (h - f) * inv_ab;
                            w0       = (w0 > 0.0f) ? w0 : 0.0f;
                            w0       = (w0 < inv_a) ? w0 : inv_a;
                            float w1 = (hm1 + f) * inv_ab;
                            w1       = (w1 > 0.0f) ? w1 : 0.0f;
                            w1       = (w1 < inv_a) ? w1 : inv_a;
                            trow[tj] += w0 * sino_p[d0] + w1 * sino_p[d0 + 1];
                        }
                    }
                    else
                    {
                        for(int tj = 0; tj < tile_w; ++tj)
                        {
                            float u  = row_base_f + (float) tj * cos_p;
                            int   d0 = (int) floorf(u);
                            float f  = u - (float) d0;
                            float w0 = (h - f) * inv_ab;
                            w0       = (w0 > 0.0f) ? w0 : 0.0f;
                            w0       = (w0 < inv_a) ? w0 : inv_a;
                            float w1 = (hm1 + f) * inv_ab;
                            w1       = (w1 > 0.0f) ? w1 : 0.0f;
                            w1       = (w1 < inv_a) ? w1 : inv_a;
                            float acc = trow[tj];
                            if(d0 >= 0 && d0 < dx)
                                acc += w0 * sino_p[d0];
                            if(d0 + 1 >= 0 && d0 + 1 < dx)
                                acc += w1 * sino_p[d0 + 1];
                            trow[tj] = acc;
                        }
                    }
                }
            }

            /* Store L1 tile_buf back to recon */
            for(int ti = 0; ti < tile_h; ++ti)
            {
                const float* TOMO_RESTRICT src = tile_buf + (size_t) ti * TOMO_TILE_W;
                float* TOMO_RESTRICT dst =
                    recon + (size_t) (i0 + ti) * (size_t) ngridy + (size_t) j0;
                for(int tj = 0; tj < tile_w; ++tj)
                {
                    dst[tj] = src[tj];
                }
            }
        }
    }
}

void
tomo_backproj_add_slices2_exact(const float* TOMO_RESTRICT sino, size_t sino_plane,
                                int dx, int dt, const tomo_angle_table* tbl,
                                const double* u0, float* TOMO_RESTRICT recon,
                                size_t plane_len, int ngridx, int ngridy,
                                float* TOMO_RESTRICT tile_buf)
{
#if defined(__clang__)
#    pragma STDC FP_CONTRACT OFF
#endif
    const int    th_max   = TOMO_TILE_H / 2;
    const size_t t_stride = (size_t) th_max * TOMO_TILE_W;
    const double dx_d     = (double) dx;
    const double dx_m2_d  = (dx >= 2) ? ((double) (dx - 2) - 0.001) : -1.0;

    const float* sino0 = sino;
    const float* sino1 = sino + sino_plane;
    float*       rec0  = recon;
    float*       rec1  = recon + plane_len;
    float*       tb0   = tile_buf;
    float*       tb1   = tile_buf + t_stride;

    for(int i0 = 0; i0 < ngridx; i0 += th_max)
    {
        const int tile_h = (i0 + th_max <= ngridx) ? th_max : (ngridx - i0);
        for(int j0 = 0; j0 < ngridy; j0 += TOMO_TILE_W)
        {
            const int tile_w = (j0 + TOMO_TILE_W <= ngridy) ? TOMO_TILE_W : (ngridy - j0);

            for(int ti = 0; ti < tile_h; ++ti)
            {
                const size_t roff = (size_t) (i0 + ti) * (size_t) ngridy + (size_t) j0;
                const size_t toff = (size_t) ti * TOMO_TILE_W;
                memcpy(tb0 + toff, rec0 + roff, (size_t) tile_w * sizeof(float));
                memcpy(tb1 + toff, rec1 + roff, (size_t) tile_w * sizeof(float));
            }

            for(int p = 0; p < dt; ++p)
            {
                const double sin_p_d = tbl->sin_d[p];
                const double cos_p_d = tbl->cos_d[p];
                const float  cos_p   = (float) cos_p_d;
                const float  h       = tbl->h[p];
                const float  hm1     = h - 1.0f;
                const float  inv_a   = tbl->inv_a[p];
                const float  inv_ab  = tbl->inv_ab[p];
                const double u0_p    = u0[p];
                const double j0_cos  = (double) j0 * cos_p_d;
                const double span_c  = (double) (tile_w - 1) * cos_p_d;
                const size_t p_off   = (size_t) p * (size_t) dx;
                const float* TOMO_RESTRICT sp0 = sino0 + p_off;
                const float* TOMO_RESTRICT sp1 = sino1 + p_off;

                for(int ti = 0; ti < tile_h; ++ti)
                {
                    const double row_base_d =
                        u0_p - (double) (i0 + ti) * sin_p_d + j0_cos;
                    const double u_end_d = row_base_d + span_c;
                    const double u_min   = (row_base_d < u_end_d) ? row_base_d : u_end_d;
                    const double u_max   = (row_base_d > u_end_d) ? row_base_d : u_end_d;
                    if(u_max < -1.0 || u_min > dx_d)
                        continue;

                    const size_t         toff       = (size_t) ti * TOMO_TILE_W;
                    float* TOMO_RESTRICT tr0        = tb0 + toff;
                    float* TOMO_RESTRICT tr1        = tb1 + toff;
                    const float          row_base_f = (float) row_base_d;

                    if(dx >= 2 && u_min >= 0.001 && u_max <= dx_m2_d)
                    {
#if defined(__clang__)
#    pragma clang loop vectorize(enable)
#endif
                        for(int tj = 0; tj < tile_w; ++tj)
                        {
                            float u  = row_base_f + (float) tj * cos_p;
                            int   d0 = (int) u;
                            float f  = u - (float) d0;
                            float w0 = (h - f) * inv_ab;
                            w0       = (w0 > 0.0f) ? w0 : 0.0f;
                            w0       = (w0 < inv_a) ? w0 : inv_a;
                            float w1 = (hm1 + f) * inv_ab;
                            w1       = (w1 > 0.0f) ? w1 : 0.0f;
                            w1       = (w1 < inv_a) ? w1 : inv_a;
                            tr0[tj] += w0 * sp0[d0] + w1 * sp0[d0 + 1];
                            tr1[tj] += w0 * sp1[d0] + w1 * sp1[d0 + 1];
                        }
                    }
                    else
                    {
                        for(int tj = 0; tj < tile_w; ++tj)
                        {
                            float u  = row_base_f + (float) tj * cos_p;
                            int   d0 = (int) floorf(u);
                            float f  = u - (float) d0;
                            float w0 = (h - f) * inv_ab;
                            w0       = (w0 > 0.0f) ? w0 : 0.0f;
                            w0       = (w0 < inv_a) ? w0 : inv_a;
                            float w1 = (hm1 + f) * inv_ab;
                            w1       = (w1 > 0.0f) ? w1 : 0.0f;
                            w1       = (w1 < inv_a) ? w1 : inv_a;
                            if(d0 >= 0 && d0 < dx)
                            {
                                tr0[tj] += w0 * sp0[d0];
                                tr1[tj] += w0 * sp1[d0];
                            }
                            if(d0 + 1 >= 0 && d0 + 1 < dx)
                            {
                                tr0[tj] += w1 * sp0[d0 + 1];
                                tr1[tj] += w1 * sp1[d0 + 1];
                            }
                        }
                    }
                }
            }

            for(int ti = 0; ti < tile_h; ++ti)
            {
                const size_t roff = (size_t) (i0 + ti) * (size_t) ngridy + (size_t) j0;
                const size_t toff = (size_t) ti * TOMO_TILE_W;
                memcpy(rec0 + roff, tb0 + toff, (size_t) tile_w * sizeof(float));
                memcpy(rec1 + roff, tb1 + toff, (size_t) tile_w * sizeof(float));
            }
        }
    }
}

void
tomo_backproj_add_slices4_exact(const float* TOMO_RESTRICT sino, size_t sino_plane,
                                int dx, int dt, const tomo_angle_table* tbl,
                                const double* u0, float* TOMO_RESTRICT recon,
                                size_t plane_len, int ngridx, int ngridy,
                                float* TOMO_RESTRICT tile_buf)
{
#if defined(__clang__)
#    pragma STDC FP_CONTRACT OFF
#endif
    const int    th_max   = TOMO_TILE_H / 4;
    const size_t t_stride = (size_t) th_max * TOMO_TILE_W;
    const double dx_d     = (double) dx;
    const double dx_m2_d  = (dx >= 2) ? ((double) (dx - 2) - 0.001) : -1.0;

    const float* sino0 = sino;
    const float* sino1 = sino + sino_plane;
    const float* sino2 = sino + 2 * sino_plane;
    const float* sino3 = sino + 3 * sino_plane;
    float*       rec0  = recon;
    float*       rec1  = recon + plane_len;
    float*       rec2  = recon + 2 * plane_len;
    float*       rec3  = recon + 3 * plane_len;
    float*       tb0   = tile_buf;
    float*       tb1   = tile_buf + t_stride;
    float*       tb2   = tile_buf + 2 * t_stride;
    float*       tb3   = tile_buf + 3 * t_stride;

    for(int i0 = 0; i0 < ngridx; i0 += th_max)
    {
        const int tile_h = (i0 + th_max <= ngridx) ? th_max : (ngridx - i0);
        for(int j0 = 0; j0 < ngridy; j0 += TOMO_TILE_W)
        {
            const int tile_w = (j0 + TOMO_TILE_W <= ngridy) ? TOMO_TILE_W : (ngridy - j0);

            for(int ti = 0; ti < tile_h; ++ti)
            {
                const size_t roff = (size_t) (i0 + ti) * (size_t) ngridy + (size_t) j0;
                const size_t toff = (size_t) ti * TOMO_TILE_W;
                memcpy(tb0 + toff, rec0 + roff, (size_t) tile_w * sizeof(float));
                memcpy(tb1 + toff, rec1 + roff, (size_t) tile_w * sizeof(float));
                memcpy(tb2 + toff, rec2 + roff, (size_t) tile_w * sizeof(float));
                memcpy(tb3 + toff, rec3 + roff, (size_t) tile_w * sizeof(float));
            }

            for(int p = 0; p < dt; ++p)
            {
                const double sin_p_d = tbl->sin_d[p];
                const double cos_p_d = tbl->cos_d[p];
                const float  cos_p   = (float) cos_p_d;
                const float  h       = tbl->h[p];
                const float  hm1     = h - 1.0f;
                const float  inv_a   = tbl->inv_a[p];
                const float  inv_ab  = tbl->inv_ab[p];
                const double u0_p    = u0[p];
                const double j0_cos  = (double) j0 * cos_p_d;
                const double span_c  = (double) (tile_w - 1) * cos_p_d;
                const size_t p_off   = (size_t) p * (size_t) dx;
                const float* TOMO_RESTRICT sp0 = sino0 + p_off;
                const float* TOMO_RESTRICT sp1 = sino1 + p_off;
                const float* TOMO_RESTRICT sp2 = sino2 + p_off;
                const float* TOMO_RESTRICT sp3 = sino3 + p_off;

                for(int ti = 0; ti < tile_h; ++ti)
                {
                    const double row_base_d =
                        u0_p - (double) (i0 + ti) * sin_p_d + j0_cos;
                    const double u_end_d = row_base_d + span_c;
                    const double u_min   = (row_base_d < u_end_d) ? row_base_d : u_end_d;
                    const double u_max   = (row_base_d > u_end_d) ? row_base_d : u_end_d;
                    if(u_max < -1.0 || u_min > dx_d)
                        continue;

                    const size_t         toff       = (size_t) ti * TOMO_TILE_W;
                    float* TOMO_RESTRICT tr0        = tb0 + toff;
                    float* TOMO_RESTRICT tr1        = tb1 + toff;
                    float* TOMO_RESTRICT tr2        = tb2 + toff;
                    float* TOMO_RESTRICT tr3        = tb3 + toff;
                    const float          row_base_f = (float) row_base_d;

                    if(dx >= 2 && u_min >= 0.001 && u_max <= dx_m2_d)
                    {
#if defined(__clang__)
#    pragma clang loop vectorize(enable)
#endif
                        for(int tj = 0; tj < tile_w; ++tj)
                        {
                            float u  = row_base_f + (float) tj * cos_p;
                            int   d0 = (int) u;
                            float f  = u - (float) d0;
                            float w0 = (h - f) * inv_ab;
                            w0       = (w0 > 0.0f) ? w0 : 0.0f;
                            w0       = (w0 < inv_a) ? w0 : inv_a;
                            float w1 = (hm1 + f) * inv_ab;
                            w1       = (w1 > 0.0f) ? w1 : 0.0f;
                            w1       = (w1 < inv_a) ? w1 : inv_a;
                            tr0[tj] += w0 * sp0[d0] + w1 * sp0[d0 + 1];
                            tr1[tj] += w0 * sp1[d0] + w1 * sp1[d0 + 1];
                            tr2[tj] += w0 * sp2[d0] + w1 * sp2[d0 + 1];
                            tr3[tj] += w0 * sp3[d0] + w1 * sp3[d0 + 1];
                        }
                    }
                    else
                    {
                        for(int tj = 0; tj < tile_w; ++tj)
                        {
                            float u  = row_base_f + (float) tj * cos_p;
                            int   d0 = (int) floorf(u);
                            float f  = u - (float) d0;
                            float w0 = (h - f) * inv_ab;
                            w0       = (w0 > 0.0f) ? w0 : 0.0f;
                            w0       = (w0 < inv_a) ? w0 : inv_a;
                            float w1 = (hm1 + f) * inv_ab;
                            w1       = (w1 > 0.0f) ? w1 : 0.0f;
                            w1       = (w1 < inv_a) ? w1 : inv_a;
                            if(d0 >= 0 && d0 < dx)
                            {
                                tr0[tj] += w0 * sp0[d0];
                                tr1[tj] += w0 * sp1[d0];
                                tr2[tj] += w0 * sp2[d0];
                                tr3[tj] += w0 * sp3[d0];
                            }
                            if(d0 + 1 >= 0 && d0 + 1 < dx)
                            {
                                tr0[tj] += w1 * sp0[d0 + 1];
                                tr1[tj] += w1 * sp1[d0 + 1];
                                tr2[tj] += w1 * sp2[d0 + 1];
                                tr3[tj] += w1 * sp3[d0 + 1];
                            }
                        }
                    }
                }
            }

            for(int ti = 0; ti < tile_h; ++ti)
            {
                const size_t roff = (size_t) (i0 + ti) * (size_t) ngridy + (size_t) j0;
                const size_t toff = (size_t) ti * TOMO_TILE_W;
                memcpy(rec0 + roff, tb0 + toff, (size_t) tile_w * sizeof(float));
                memcpy(rec1 + roff, tb1 + toff, (size_t) tile_w * sizeof(float));
                memcpy(rec2 + roff, tb2 + toff, (size_t) tile_w * sizeof(float));
                memcpy(rec3 + roff, tb3 + toff, (size_t) tile_w * sizeof(float));
            }
        }
    }
}

static void
tomo_accumulate_tile_pair(const float* TOMO_RESTRICT sino, int sino_indexed_by_q, int dx,
                          int subset_start, int subset_end, const int* ind_block,
                          const tomo_angle_table* tbl, const double* u0, int i0, int j0,
                          int tile_h, int tile_w, float* TOMO_RESTRICT tile_upd,
                          float* TOMO_RESTRICT tile_sum)
{
#if defined(__clang__)
#    pragma STDC FP_CONTRACT OFF
#endif
    const double dx_d    = (double) dx;
    const double dx_m2_d = (dx >= 2) ? ((double) (dx - 2) - 0.001) : -1.0;

    for(int ti = 0; ti < tile_h; ++ti)
    {
        float* TOMO_RESTRICT tu = tile_upd + (size_t) ti * TOMO_TILE_W;
        float* TOMO_RESTRICT ts = tile_sum + (size_t) ti * TOMO_TILE_W;
        for(int tj = 0; tj < tile_w; ++tj)
        {
            tu[tj] = 0.0f;
            ts[tj] = 0.0f;
        }
    }

    for(int q = subset_start; q < subset_end; ++q)
    {
        const int    p       = (ind_block != NULL) ? ind_block[q] : q;
        const double sin_p_d = tbl->sin_d[p];
        const double cos_p_d = tbl->cos_d[p];
        const float  cos_p   = (float) cos_p_d;
        const float  h       = tbl->h[p];
        const float  hm1     = h - 1.0f;
        const float  inv_a   = tbl->inv_a[p];
        const float  inv_ab  = tbl->inv_ab[p];
        const double u0_p    = u0[p];
        const double j0_cos  = (double) j0 * cos_p_d;
        const double span_c  = (double) (tile_w - 1) * cos_p_d;
        const float* TOMO_RESTRICT sino_p =
            sino + (size_t) (sino_indexed_by_q ? (q - subset_start) : p) * (size_t) dx;

        for(int ti = 0; ti < tile_h; ++ti)
        {
            const double row_base_d = u0_p - (double) (i0 + ti) * sin_p_d + j0_cos;
            const double u_end_d    = row_base_d + span_c;
            const double u_min      = (row_base_d < u_end_d) ? row_base_d : u_end_d;
            const double u_max      = (row_base_d > u_end_d) ? row_base_d : u_end_d;
            if(u_max < -1.0 || u_min > dx_d)
                continue;

            float* TOMO_RESTRICT tu         = tile_upd + (size_t) ti * TOMO_TILE_W;
            float* TOMO_RESTRICT ts         = tile_sum + (size_t) ti * TOMO_TILE_W;
            const float          row_base_f = (float) row_base_d;

            if(dx >= 2 && u_min >= 0.001 && u_max <= dx_m2_d)
            {
#if defined(__clang__)
#    pragma clang loop vectorize(enable)
#endif
                for(int tj = 0; tj < tile_w; ++tj)
                {
                    float u  = row_base_f + (float) tj * cos_p;
                    int   d0 = (int) u;
                    float f  = u - (float) d0;
                    float w0 = (h - f) * inv_ab;
                    w0       = (w0 > 0.0f) ? w0 : 0.0f;
                    w0       = (w0 < inv_a) ? w0 : inv_a;
                    float w1 = (hm1 + f) * inv_ab;
                    w1       = (w1 > 0.0f) ? w1 : 0.0f;
                    w1       = (w1 < inv_a) ? w1 : inv_a;
                    tu[tj] += w0 * sino_p[d0] + w1 * sino_p[d0 + 1];
                    ts[tj] += w0 + w1;
                }
            }
            else
            {
                for(int tj = 0; tj < tile_w; ++tj)
                {
                    float u  = row_base_f + (float) tj * cos_p;
                    int   d0 = (int) floorf(u);
                    float f  = u - (float) d0;
                    float w0 = (h - f) * inv_ab;
                    w0       = (w0 > 0.0f) ? w0 : 0.0f;
                    w0       = (w0 < inv_a) ? w0 : inv_a;
                    float w1 = (hm1 + f) * inv_ab;
                    w1       = (w1 > 0.0f) ? w1 : 0.0f;
                    w1       = (w1 < inv_a) ? w1 : inv_a;
                    float au = tu[tj];
                    float as = ts[tj];
                    if(d0 >= 0 && d0 < dx)
                    {
                        au += w0 * sino_p[d0];
                        as += w0;
                    }
                    if(d0 + 1 >= 0 && d0 + 1 < dx)
                    {
                        au += w1 * sino_p[d0 + 1];
                        as += w1;
                    }
                    tu[tj] = au;
                    ts[tj] = as;
                }
            }
        }
    }
}

void
tomo_backproj_norm_slice_exact(const float* TOMO_RESTRICT sino, int sino_indexed_by_q,
                               int dx, int subset_start, int subset_end,
                               const int* ind_block, const tomo_angle_table* tbl,
                               const double* u0, float* TOMO_RESTRICT recon, int ngridx,
                               int ngridy, int mode, float* TOMO_RESTRICT tile_upd,
                               float* TOMO_RESTRICT tile_sum)
{
    for(int i0 = 0; i0 < ngridx; i0 += TOMO_TILE_H)
    {
        const int tile_h = (i0 + TOMO_TILE_H <= ngridx) ? TOMO_TILE_H : (ngridx - i0);
        for(int j0 = 0; j0 < ngridy; j0 += TOMO_TILE_W)
        {
            const int tile_w = (j0 + TOMO_TILE_W <= ngridy) ? TOMO_TILE_W : (ngridy - j0);

            tomo_accumulate_tile_pair(sino, sino_indexed_by_q, dx, subset_start,
                                      subset_end, ind_block, tbl, u0, i0, j0, tile_h,
                                      tile_w, tile_upd, tile_sum);

            if(mode == 0)
            {
                /* BART / SIRT additive update */
                for(int ti = 0; ti < tile_h; ++ti)
                {
                    const float* TOMO_RESTRICT tu = tile_upd + (size_t) ti * TOMO_TILE_W;
                    const float* TOMO_RESTRICT ts = tile_sum + (size_t) ti * TOMO_TILE_W;
                    float* TOMO_RESTRICT dst =
                        recon + (size_t) (i0 + ti) * (size_t) ngridy + (size_t) j0;
                    for(int tj = 0; tj < tile_w; ++tj)
                    {
                        if(ts[tj] != 0.0f)
                        {
                            dst[tj] += tu[tj] / ts[tj];
                        }
                    }
                }
            }
            else
            {
                /* OSEM / MLEM multiplicative update */
                for(int ti = 0; ti < tile_h; ++ti)
                {
                    const float* TOMO_RESTRICT tu = tile_upd + (size_t) ti * TOMO_TILE_W;
                    const float* TOMO_RESTRICT ts = tile_sum + (size_t) ti * TOMO_TILE_W;
                    float* TOMO_RESTRICT dst =
                        recon + (size_t) (i0 + ti) * (size_t) ngridy + (size_t) j0;
                    for(int tj = 0; tj < tile_w; ++tj)
                    {
                        if(ts[tj] != 0.0f)
                        {
                            dst[tj] *= tu[tj] / ts[tj];
                        }
                    }
                }
            }
        }
    }
}

void
tomo_backproj_pair_slice_exact(const float* TOMO_RESTRICT sino, int sino_indexed_by_q,
                               int dx, int subset_start, int subset_end,
                               const int* ind_block, const tomo_angle_table* tbl,
                               const double* u0, float* TOMO_RESTRICT out_bp,
                               float* TOMO_RESTRICT out_sum, int ngridx, int ngridy,
                               float* TOMO_RESTRICT tile_upd,
                               float* TOMO_RESTRICT tile_sum)
{
    for(int i0 = 0; i0 < ngridx; i0 += TOMO_TILE_H)
    {
        const int tile_h = (i0 + TOMO_TILE_H <= ngridx) ? TOMO_TILE_H : (ngridx - i0);
        for(int j0 = 0; j0 < ngridy; j0 += TOMO_TILE_W)
        {
            const int tile_w = (j0 + TOMO_TILE_W <= ngridy) ? TOMO_TILE_W : (ngridy - j0);

            tomo_accumulate_tile_pair(sino, sino_indexed_by_q, dx, subset_start,
                                      subset_end, ind_block, tbl, u0, i0, j0, tile_h,
                                      tile_w, tile_upd, tile_sum);

            for(int ti = 0; ti < tile_h; ++ti)
            {
                const float* TOMO_RESTRICT tu = tile_upd + (size_t) ti * TOMO_TILE_W;
                const float* TOMO_RESTRICT ts = tile_sum + (size_t) ti * TOMO_TILE_W;
                const size_t               row_off =
                    (size_t) (i0 + ti) * (size_t) ngridy + (size_t) j0;
                float* TOMO_RESTRICT bp = out_bp + row_off;
                float* TOMO_RESTRICT sm = out_sum + row_off;
                for(int tj = 0; tj < tile_w; ++tj)
                {
                    bp[tj] = tu[tj];
                    sm[tj] = ts[tj];
                }
            }
        }
    }
}

//======================================================================================//

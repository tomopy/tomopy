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

#include <stdint.h>

#include "libtomo/profiler.h"
#include "libtomo/recon.h"
#include "utils.h"

static inline uint32_t
art_block32_index(int ix, int iy, uint32_t by_cnt)
{
    return ((((uint32_t) (ix >> 5) * by_cnt + (uint32_t) (iy >> 5)) << 10) +
            ((uint32_t) (ix & 31) << 5) + (uint32_t) (iy & 31));
}

void
art(const float* data, int dy, int dt, int dx, const float* center, const float* theta,
    float* recon, int ngridx, int ngridy, int num_iter)
{
#if defined(__clang__)
#    pragma STDC FP_CONTRACT OFF
#endif
    if(dy <= 0 || dt <= 0 || dx <= 0 || ngridx <= 0 || ngridy <= 0 || num_iter <= 0)
        return;

    tomo_angle_table tbl;
    int              ok = tomo_angle_table_init(&tbl, theta, dt, 0);
    double*          u0 = (double*) malloc((size_t) dt * sizeof(double));
    assert(ok && u0 != NULL);
    (void) ok;

    tomo_compute_u0(u0, &tbl, ngridx, ngridy, dt, dx, center[0], 0);

    const size_t   plane_len  = (size_t) ngridx * (size_t) ngridy;
    const size_t   sino_plane = (size_t) dt * (size_t) dx;
    const int      max_dim    = (ngridx > ngridy) ? ngridx : ngridy;
    const int      max_bnd    = 2 * max_dim;
    const uint32_t bx_cnt     = (uint32_t) ((ngridx + 31) >> 5);
    const uint32_t by_cnt     = (uint32_t) ((ngridy + 31) >> 5);
    const size_t   blk_plane  = (size_t) bx_cnt * (size_t) by_cnt * 1024u;
    const size_t   slice_byte = blk_plane * sizeof(float);

    assert(blk_plane <= (size_t) UINT32_MAX);

    int batch_cap = (int) (((size_t) 64u * 1024u * 1024u) / slice_byte);
    if(batch_cap < 1)
        batch_cap = 1;
    if(batch_cap > dy)
        batch_cap = dy;

    uint32_t* idx0_buf  = (uint32_t*) malloc((size_t) max_dim * sizeof(uint32_t));
    uint32_t* idx1_buf  = (uint32_t*) malloc((size_t) max_dim * sizeof(uint32_t));
    float*    w0_buf    = (float*) malloc((size_t) max_dim * sizeof(float));
    float*    w1_buf    = (float*) malloc((size_t) max_dim * sizeof(float));
    uint32_t* bnd_idx   = (uint32_t*) malloc((size_t) max_bnd * sizeof(uint32_t));
    float*    bnd_w     = (float*) malloc((size_t) max_bnd * sizeof(float));
    float*    recon_blk = (float*) malloc((size_t) batch_cap * slice_byte);

    assert(idx0_buf != NULL && idx1_buf != NULL && w0_buf != NULL && w1_buf != NULL &&
           bnd_idx != NULL && bnd_w != NULL && recon_blk != NULL);

    for(int s0 = 0; s0 < dy; s0 += batch_cap)
    {
        const int batch = (dy - s0 < batch_cap) ? (dy - s0) : batch_cap;

        /* Pack batch slices into 32x32 4KB-page blocks once */
        for(int ks = 0; ks < batch; ++ks)
        {
            const float* TOMO_RESTRICT src = recon + (size_t) (s0 + ks) * plane_len;
            float* TOMO_RESTRICT       dst = recon_blk + (size_t) ks * blk_plane;
            for(int ix = 0; ix < ngridx; ++ix)
            {
                const size_t   row_off = (size_t) ix * (size_t) ngridy;
                const uint32_t xb      = (uint32_t) (ix >> 5) * by_cnt;
                const uint32_t xl      = (uint32_t) (ix & 31) << 5;
                for(int iy = 0; iy < ngridy; ++iy)
                {
                    dst[((xb + (uint32_t) (iy >> 5)) << 10) + xl +
                        (uint32_t) (iy & 31)] = src[row_off + (size_t) iy];
                }
            }
        }

        for(int iter = 0; iter < num_iter; ++iter)
        {
            for(int p = 0; p < dt; ++p)
            {
                const int    cos_maj     = tbl.is_cos_major[p];
                const double sin_p       = tbl.sin_d[p];
                const double cos_p       = tbl.cos_d[p];
                const double u0_p        = u0[p];
                const float  h_over_a    = tbl.h_over_a[p];
                const float  h_over_a_m1 = h_over_a - 1.0f;
                const float  inv_a       = tbl.inv_a[p];
                const float  inv_b       = tbl.inv_b[p];
                const size_t p_off       = (size_t) p * (size_t) dx;

                const int    maj_n    = cos_maj ? ngridx : ngridy;
                const int    min_n    = cos_maj ? ngridy : ngridx;
                const double inv_maj  = cos_maj ? (1.0 / cos_p) : (1.0 / sin_p);
                const double slope_d  = cos_maj ? (sin_p * inv_maj) : (cos_p * inv_maj);
                const float  slope_f  = (float) slope_d;
                const double abs_slp  = fabs(slope_d);
                const double inv_slp  = (abs_slp > 1e-7) ? (1.0 / slope_d) : 0.0;
                const double min_m2_d = (min_n >= 2) ? ((double) (min_n - 2) - 0.001)
                                                     : -1.0;

                float* TOMO_RESTRICT blk0 = recon_blk;

                for(int d = 0; d < dx; ++d)
                {
                    const double base_d = cos_maj ? (((double) d - u0_p) * inv_maj)
                                                  : ((u0_p - (double) d) * inv_maj);
                    int r_beg    = 0;
                    int r_end    = maj_n;
                    int r_in_beg = maj_n;
                    int r_in_end = maj_n;

                    if(abs_slp <= 1e-7)
                    {
                        const double p_end = base_d + (double) (maj_n - 1) * slope_d;
                        const double plo   = (base_d < p_end) ? base_d : p_end;
                        const double phi   = (base_d > p_end) ? base_d : p_end;
                        if(phi < -1.0 || plo > (double) min_n)
                            continue;
                        if(min_n >= 2 && plo >= 0.001 && phi <= min_m2_d)
                        {
                            r_in_beg = 0;
                            r_in_end = maj_n;
                        }
                    }
                    else
                    {
                        const double ra  = (-1.0 - base_d) * inv_slp;
                        const double rb  = ((double) min_n - base_d) * inv_slp;
                        const double rlo = (ra < rb) ? ra : rb;
                        const double rhi = (ra > rb) ? ra : rb;
                        if(rhi < 0.0 || rlo >= (double) maj_n)
                            continue;
                        r_beg = (rlo <= 0.0) ? 0 : (int) floor(rlo);
                        r_end =
                            (rhi >= (double) (maj_n - 2)) ? maj_n : ((int) floor(rhi) + 2);
                        if(r_beg >= r_end)
                            continue;
                        r_in_beg = r_end;
                        r_in_end = r_end;

                        if(min_n >= 2)
                        {
                            const double ia  = (0.002 - base_d) * inv_slp;
                            const double ib  = (min_m2_d - base_d) * inv_slp;
                            const double ilo = (ia < ib) ? ia : ib;
                            const double ihi = (ia > ib) ? ia : ib;
                            if(ihi >= (double) r_beg && ilo <= (double) r_end)
                            {
                                int rb_in = (ilo <= (double) r_beg)
                                                ? r_beg
                                                : ((int) floor(ilo) + 1);
                                int re_in =
                                    (ihi >= (double) r_end) ? r_end : (int) floor(ihi);
                                if(rb_in < r_beg)
                                    rb_in = r_beg;
                                if(re_in > r_end)
                                    re_in = r_end;
                                if(rb_in < re_in)
                                {
                                    r_in_beg = rb_in;
                                    r_in_end = re_in;
                                }
                            }
                        }
                    }

                    float sum_dist2 = 0.0f;
                    float sim0      = 0.0f;
                    int   n_bnd     = 0;

                    /* Left boundary steps */
                    for(int r = r_beg; r < r_in_beg; ++r)
                    {
                        float pos = (float) (base_d + (double) r * slope_d);
                        int   c0  = (int) floorf(pos);
                        float g   = pos - (float) c0;
                        float w0  = (h_over_a - g) * inv_b;
                        w0        = (w0 > 0.0f) ? w0 : 0.0f;
                        w0        = (w0 < inv_a) ? w0 : inv_a;
                        float w1  = (h_over_a_m1 + g) * inv_b;
                        w1        = (w1 > 0.0f) ? w1 : 0.0f;
                        w1        = (w1 < inv_a) ? w1 : inv_a;
                        if(c0 >= 0 && c0 < min_n && w0 > 0.0f)
                        {
                            uint32_t bi = cos_maj ? art_block32_index(r, c0, by_cnt)
                                                  : art_block32_index(c0, r, by_cnt);
                            sum_dist2 += w0 * w0;
                            sim0 += blk0[bi] * w0;
                            bnd_idx[n_bnd] = bi;
                            bnd_w[n_bnd]   = w0;
                            ++n_bnd;
                        }
                        if(c0 + 1 >= 0 && c0 + 1 < min_n && w1 > 0.0f)
                        {
                            uint32_t bi = cos_maj ? art_block32_index(r, c0 + 1, by_cnt)
                                                  : art_block32_index(c0 + 1, r, by_cnt);
                            sum_dist2 += w1 * w1;
                            sim0 += blk0[bi] * w1;
                            bnd_idx[n_bnd] = bi;
                            bnd_w[n_bnd]   = w1;
                            ++n_bnd;
                        }
                    }

                    /* Interior steps: branchless, SIMD-vectorizable exact Siddon weights */
                    const int in_len = (r_in_beg < r_in_end) ? (r_in_end - r_in_beg) : 0;
                    if(in_len > 0)
                    {
                        const float pos0 = (float) (base_d + (double) r_in_beg * slope_d);
                        if(cos_maj)
                        {
#if defined(__clang__)
#    pragma clang loop vectorize(enable)
#endif
                            for(int k = 0; k < in_len; ++k)
                            {
                                const int   r   = r_in_beg + k;
                                const float pos = pos0 + (float) k * slope_f;
                                const int   c0  = (int) pos;
                                const float g   = pos - (float) c0;
                                float       w0  = (h_over_a - g) * inv_b;
                                w0              = (w0 > 0.0f) ? w0 : 0.0f;
                                w0              = (w0 < inv_a) ? w0 : inv_a;
                                float w1        = (h_over_a_m1 + g) * inv_b;
                                w1              = (w1 > 0.0f) ? w1 : 0.0f;
                                w1              = (w1 < inv_a) ? w1 : inv_a;
                                const uint32_t xpart =
                                    (((uint32_t) (r >> 5) * by_cnt) << 10) +
                                    ((uint32_t) (r & 31) << 5);
                                const uint32_t c1 = (uint32_t) (c0 + 1);
                                idx0_buf[k] = xpart + (((uint32_t) c0 >> 5) << 10) +
                                              ((uint32_t) c0 & 31u);
                                idx1_buf[k] = xpart + ((c1 >> 5) << 10) + (c1 & 31u);
                                w0_buf[k]   = w0;
                                w1_buf[k]   = w1;
                            }
                        }
                        else
                        {
#if defined(__clang__)
#    pragma clang loop vectorize(enable)
#endif
                            for(int k = 0; k < in_len; ++k)
                            {
                                const int   c   = r_in_beg + k;
                                const float pos = pos0 + (float) k * slope_f;
                                const int   r0  = (int) pos;
                                const float g   = pos - (float) r0;
                                float       w0  = (h_over_a - g) * inv_b;
                                w0              = (w0 > 0.0f) ? w0 : 0.0f;
                                w0              = (w0 < inv_a) ? w0 : inv_a;
                                float w1        = (h_over_a_m1 + g) * inv_b;
                                w1              = (w1 > 0.0f) ? w1 : 0.0f;
                                w1              = (w1 < inv_a) ? w1 : inv_a;
                                const uint32_t ypart = (((uint32_t) c >> 5) << 10) +
                                                       ((uint32_t) c & 31u);
                                const uint32_t r1 = (uint32_t) (r0 + 1);
                                idx0_buf[k] =
                                    (((uint32_t) r0 >> 5) * by_cnt << 10) +
                                    (((uint32_t) r0 & 31u) << 5) + ypart;
                                idx1_buf[k] = ((r1 >> 5) * by_cnt << 10) +
                                              ((r1 & 31u) << 5) + ypart;
                                w0_buf[k] = w0;
                                w1_buf[k] = w1;
                            }
                        }

                        /* 4-way unrolled dot product & norm-squared to break FP add latency */
                        float s0a = 0.0f, s1a = 0.0f, s2a = 0.0f, s3a = 0.0f;
                        float q0a = 0.0f, q1a = 0.0f, q2a = 0.0f, q3a = 0.0f;
                        int   k = 0;
                        for(; k + 4 <= in_len; k += 4)
                        {
                            float a0 = w0_buf[k + 0], b0 = w1_buf[k + 0];
                            float a1 = w0_buf[k + 1], b1 = w1_buf[k + 1];
                            float a2 = w0_buf[k + 2], b2 = w1_buf[k + 2];
                            float a3 = w0_buf[k + 3], b3 = w1_buf[k + 3];
                            q0a += a0 * a0 + b0 * b0;
                            q1a += a1 * a1 + b1 * b1;
                            q2a += a2 * a2 + b2 * b2;
                            q3a += a3 * a3 + b3 * b3;
                            s0a += blk0[idx0_buf[k + 0]] * a0 +
                                   blk0[idx1_buf[k + 0]] * b0;
                            s1a += blk0[idx0_buf[k + 1]] * a1 +
                                   blk0[idx1_buf[k + 1]] * b1;
                            s2a += blk0[idx0_buf[k + 2]] * a2 +
                                   blk0[idx1_buf[k + 2]] * b2;
                            s3a += blk0[idx0_buf[k + 3]] * a3 +
                                   blk0[idx1_buf[k + 3]] * b3;
                        }
                        for(; k < in_len; ++k)
                        {
                            float a0 = w0_buf[k], b0 = w1_buf[k];
                            q0a += a0 * a0 + b0 * b0;
                            s0a += blk0[idx0_buf[k]] * a0 + blk0[idx1_buf[k]] * b0;
                        }
                        sum_dist2 += (q0a + q1a) + (q2a + q3a);
                        sim0 += (s0a + s1a) + (s2a + s3a);
                    }

                    /* Right boundary steps */
                    for(int r = r_in_end; r < r_end; ++r)
                    {
                        float pos = (float) (base_d + (double) r * slope_d);
                        int   c0  = (int) floorf(pos);
                        float g   = pos - (float) c0;
                        float w0  = (h_over_a - g) * inv_b;
                        w0        = (w0 > 0.0f) ? w0 : 0.0f;
                        w0        = (w0 < inv_a) ? w0 : inv_a;
                        float w1  = (h_over_a_m1 + g) * inv_b;
                        w1        = (w1 > 0.0f) ? w1 : 0.0f;
                        w1        = (w1 < inv_a) ? w1 : inv_a;
                        if(c0 >= 0 && c0 < min_n && w0 > 0.0f)
                        {
                            uint32_t bi = cos_maj ? art_block32_index(r, c0, by_cnt)
                                                  : art_block32_index(c0, r, by_cnt);
                            sum_dist2 += w0 * w0;
                            sim0 += blk0[bi] * w0;
                            bnd_idx[n_bnd] = bi;
                            bnd_w[n_bnd]   = w0;
                            ++n_bnd;
                        }
                        if(c0 + 1 >= 0 && c0 + 1 < min_n && w1 > 0.0f)
                        {
                            uint32_t bi = cos_maj ? art_block32_index(r, c0 + 1, by_cnt)
                                                  : art_block32_index(c0 + 1, r, by_cnt);
                            sum_dist2 += w1 * w1;
                            sim0 += blk0[bi] * w1;
                            bnd_idx[n_bnd] = bi;
                            bnd_w[n_bnd]   = w1;
                            ++n_bnd;
                        }
                    }

                    if(sum_dist2 != 0.0f)
                    {
                        const size_t ray_off = p_off + (size_t) d;
                        const float  upd0 =
                            (data[(size_t) s0 * sino_plane + ray_off] - sim0) /
                            sum_dist2;
                        for(int b = 0; b < n_bnd; ++b)
                        {
                            blk0[bnd_idx[b]] += upd0 * bnd_w[b];
                        }
                        for(int k = 0; k < in_len; ++k)
                        {
                            blk0[idx0_buf[k]] += upd0 * w0_buf[k];
                            blk0[idx1_buf[k]] += upd0 * w1_buf[k];
                        }

                        for(int ks = 1; ks < batch; ++ks)
                        {
                            float* TOMO_RESTRICT blks =
                                recon_blk + (size_t) ks * blk_plane;
                            float sim = 0.0f;
                            for(int b = 0; b < n_bnd; ++b)
                            {
                                sim += blks[bnd_idx[b]] * bnd_w[b];
                            }
                            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                            int   k = 0;
                            for(; k + 4 <= in_len; k += 4)
                            {
                                t0 += blks[idx0_buf[k + 0]] * w0_buf[k + 0] +
                                      blks[idx1_buf[k + 0]] * w1_buf[k + 0];
                                t1 += blks[idx0_buf[k + 1]] * w0_buf[k + 1] +
                                      blks[idx1_buf[k + 1]] * w1_buf[k + 1];
                                t2 += blks[idx0_buf[k + 2]] * w0_buf[k + 2] +
                                      blks[idx1_buf[k + 2]] * w1_buf[k + 2];
                                t3 += blks[idx0_buf[k + 3]] * w0_buf[k + 3] +
                                      blks[idx1_buf[k + 3]] * w1_buf[k + 3];
                            }
                            for(; k < in_len; ++k)
                            {
                                t0 += blks[idx0_buf[k]] * w0_buf[k] +
                                      blks[idx1_buf[k]] * w1_buf[k];
                            }
                            sim += (t0 + t1) + (t2 + t3);
                            const float upd =
                                (data[(size_t) (s0 + ks) * sino_plane + ray_off] - sim) /
                                sum_dist2;
                            for(int b = 0; b < n_bnd; ++b)
                            {
                                blks[bnd_idx[b]] += upd * bnd_w[b];
                            }
                            for(int k2 = 0; k2 < in_len; ++k2)
                            {
                                blks[idx0_buf[k2]] += upd * w0_buf[k2];
                                blks[idx1_buf[k2]] += upd * w1_buf[k2];
                            }
                        }
                    }
                }
            }
        }

        /* Unpack batch slices back to row-major recon once */
        for(int ks = 0; ks < batch; ++ks)
        {
            const float* TOMO_RESTRICT src = recon_blk + (size_t) ks * blk_plane;
            float* TOMO_RESTRICT       dst = recon + (size_t) (s0 + ks) * plane_len;
            for(int ix = 0; ix < ngridx; ++ix)
            {
                const size_t   row_off = (size_t) ix * (size_t) ngridy;
                const uint32_t xb      = (uint32_t) (ix >> 5) * by_cnt;
                const uint32_t xl      = (uint32_t) (ix & 31) << 5;
                for(int iy = 0; iy < ngridy; ++iy)
                {
                    dst[row_off + (size_t) iy] =
                        src[((xb + (uint32_t) (iy >> 5)) << 10) + xl +
                            (uint32_t) (iy & 31)];
                }
            }
        }
    }

    free(recon_blk);
    free(bnd_w);
    free(bnd_idx);
    free(w1_buf);
    free(w0_buf);
    free(idx1_buf);
    free(idx0_buf);
    free(u0);
    tomo_angle_table_free(&tbl);
}

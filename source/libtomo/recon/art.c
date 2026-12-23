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

#include "libtomo/profiler.h"
#include "libtomo/recon.h"
#include "utils.h"

// Threshold above which 32x32 4KB-page-blocked recon layout eliminates STLB/L2 thrashing.
#define ART_BLK32_MIN_PIXELS ((size_t) 128u * 128u)

void
art(const float* data, int dy, int dt, int dx, const float* center, const float* theta,
    float* recon, int ngridx, int ngridy, int num_iter)
{
    if(dy == 0 || dt == 0 || dx == 0 || num_iter <= 0)
        return;

    const size_t  plane_len  = (size_t) ngridx * (size_t) ngridy;
    const size_t  sino_plane = (size_t) dt * (size_t) dx;
    recon_scratch sc;
    int           ok = recon_scratch_init(&sc, ngridx, ngridy, dt, dx);
    assert(ok);
    (void) ok;

    // use_double_fmod=0: upstream art uses float fmodf(theta[p], 2*pi); required for 0 ULP parity.
    recon_precompute_angles(theta, dt, 0, sc.quadrant, sc.sin_p, sc.cos_p);
    // use_double_yi=0: upstream art computes yi in float using center[0]; required for 0 ULP parity.
    recon_precompute_yi(dx, center[0], 0, sc.yi);

    const float xi = (float) (-ngridx - ngridy);

    if(plane_len <= ART_BLK32_MIN_PIXELS)
    {
        // Small grid (<= 128x128): fits in L2 / 16 TLB pages directly; zero geometry cache.
        for(int i = 0; i < num_iter; ++i)
        {
            for(int p = 0; p < dt; ++p)
            {
                const int    quadrant = sc.quadrant[p];
                const float  sin_p    = sc.sin_p[p];
                const float  cos_p    = sc.cos_p[p];
                const size_t p_off    = (size_t) p * (size_t) dx;

                for(int d = 0; d < dx; ++d)
                {
                    int          asize, bsize, csize;
                    const float* ay_p;
                    const float* bx_p;
                    calc_and_trim_coords_fast(ngridx, ngridy, xi, sc.yi[d], sin_p, cos_p,
                                              sc.gridx, sc.gridy, &asize, sc.ax, sc.ay,
                                              &ay_p, &bsize, sc.bx, &bx_p, sc.by);
                    if(asize + bsize < 2)
                        continue;

                    sort_intersections(quadrant, asize, sc.ax, ay_p, bsize, bx_p, sc.by,
                                       &csize, sc.coorx, sc.coory);
                    calc_dist(ngridx, ngridy, csize, sc.coorx, sc.coory, sc.indi,
                              sc.dist);

                    const int    segs      = csize - 1;
                    const size_t r         = p_off + (size_t) d;
                    float        sum_dist2 = 0.0f;
                    float        sim0      = 0.0f;
                    for(int n = 0; n < segs; ++n)
                    {
                        const float dn = sc.dist[n];
                        sum_dist2 += dn * dn;
                        sim0 += recon[sc.indi[n]] * dn;
                    }

                    if(sum_dist2 != 0.0f)
                    {
                        const float upd0 = (data[r] - sim0) / sum_dist2;
                        for(int n = 0; n < segs; ++n)
                        {
                            recon[sc.indi[n]] += upd0 * sc.dist[n];
                        }

                        for(int s = 1; s < dy; ++s)
                        {
                            float* recon_s = recon + (size_t) s * plane_len;
                            float  sim     = 0.0f;
                            for(int n = 0; n < segs; ++n)
                            {
                                sim += recon_s[sc.indi[n]] * sc.dist[n];
                            }
                            const float upd =
                                (data[(size_t) s * sino_plane + r] - sim) / sum_dist2;
                            for(int n = 0; n < segs; ++n)
                            {
                                recon_s[sc.indi[n]] += upd * sc.dist[n];
                            }
                        }
                    }
                }
            }
        }
    }
    else
    {
        // Large grid (> 128x128): pack recon into 32x32 4KB-page-blocked layout (16x fewer
        // TLB pages per ray) across slices in bounded-memory batches (<= 1 slice at 2976^2),
        // preserving exact sequential Kaczmarz updates (0 ULP) with zero 256 MiB cache.
        const int    nbx        = (ngridx + 31) >> 5;
        const int    nby        = (ngridy + 31) >> 5;
        const size_t blk_plane  = (size_t) nbx * (size_t) nby * 1024u;
        const size_t slice_byte = blk_plane * sizeof(float);
        int          batch_cap  = (int) (((size_t) 64u * 1024u * 1024u) / slice_byte);
        if(batch_cap < 1)
            batch_cap = 1;
        if(batch_cap > dy)
            batch_cap = dy;

        float* recon_blk = (float*) malloc((size_t) batch_cap * slice_byte);
        assert(recon_blk != NULL);

        for(int s0 = 0; s0 < dy; s0 += batch_cap)
        {
            const int batch = (dy - s0 < batch_cap) ? (dy - s0) : batch_cap;
            for(int k = 0; k < batch; ++k)
            {
                recon_pack_blk32(recon + (size_t) (s0 + k) * plane_len,
                                 recon_blk + (size_t) k * blk_plane, ngridx, ngridy);
            }

            for(int i = 0; i < num_iter; ++i)
            {
                for(int p = 0; p < dt; ++p)
                {
                    const int    quadrant = sc.quadrant[p];
                    const float  sin_p    = sc.sin_p[p];
                    const float  cos_p    = sc.cos_p[p];
                    const size_t p_off    = (size_t) p * (size_t) dx;

                    for(int d = 0; d < dx; ++d)
                    {
                        int          asize, bsize, csize;
                        const float* ay_p;
                        const float* bx_p;
                        calc_and_trim_coords_fast(ngridx, ngridy, xi, sc.yi[d], sin_p,
                                                  cos_p, sc.gridx, sc.gridy, &asize,
                                                  sc.ax, sc.ay, &ay_p, &bsize, sc.bx,
                                                  &bx_p, sc.by);
                        if(asize + bsize < 2)
                            continue;

                        sort_intersections(quadrant, asize, sc.ax, ay_p, bsize, bx_p,
                                           sc.by, &csize, sc.coorx, sc.coory);
                        calc_dist_blk32(ngridx, ngridy, nby, csize, sc.coorx, sc.coory,
                                        sc.indi, sc.dist);

                        const int    segs      = csize - 1;
                        const size_t r         = p_off + (size_t) d;
                        float        sum_dist2 = 0.0f;
                        if(batch == 2)
                        {
                            float* rb0  = recon_blk;
                            float* rb1  = recon_blk + blk_plane;
                            float  sim0 = 0.0f;
                            float  sim1 = 0.0f;
                            for(int n = 0; n < segs; ++n)
                            {
                                const int   idx = sc.indi[n];
                                const float dn  = sc.dist[n];
                                sum_dist2 += dn * dn;
                                sim0 += rb0[idx] * dn;
                                sim1 += rb1[idx] * dn;
                            }
                            if(sum_dist2 != 0.0f)
                            {
                                const float upd0 =
                                    (data[(size_t) s0 * sino_plane + r] - sim0) /
                                    sum_dist2;
                                const float upd1 =
                                    (data[(size_t) (s0 + 1) * sino_plane + r] - sim1) /
                                    sum_dist2;
                                for(int n = 0; n < segs; ++n)
                                {
                                    const int   idx = sc.indi[n];
                                    const float dn  = sc.dist[n];
                                    rb0[idx] += upd0 * dn;
                                    rb1[idx] += upd1 * dn;
                                }
                            }
                        }
                        else
                        {
                            float sim0 = 0.0f;
                            for(int n = 0; n < segs; ++n)
                            {
                                const float dn = sc.dist[n];
                                sum_dist2 += dn * dn;
                                sim0 += recon_blk[sc.indi[n]] * dn;
                            }

                            if(sum_dist2 != 0.0f)
                            {
                                const float upd0 =
                                    (data[(size_t) s0 * sino_plane + r] - sim0) /
                                    sum_dist2;
                                for(int n = 0; n < segs; ++n)
                                {
                                    recon_blk[sc.indi[n]] += upd0 * sc.dist[n];
                                }

                                for(int k = 1; k < batch; ++k)
                                {
                                    float* rb  = recon_blk + (size_t) k * blk_plane;
                                    float  sim = 0.0f;
                                    for(int n = 0; n < segs; ++n)
                                    {
                                        sim += rb[sc.indi[n]] * sc.dist[n];
                                    }
                                    const float upd =
                                        (data[(size_t) (s0 + k) * sino_plane + r] - sim) /
                                        sum_dist2;
                                    for(int n = 0; n < segs; ++n)
                                    {
                                        rb[sc.indi[n]] += upd * sc.dist[n];
                                    }
                                }
                            }
                        }
                    }
                }
            }

            for(int k = 0; k < batch; ++k)
            {
                recon_unpack_blk32(recon_blk + (size_t) k * blk_plane,
                                   recon + (size_t) (s0 + k) * plane_len, ngridx, ngridy);
            }
        }

        free(recon_blk);
    }

    recon_scratch_free(&sc);
}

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

#include <string.h>

#include "libtomo/recon.h"
#include "utils.h"

// Max equal-center slices batched together inside one L2-resident tile pass.
// For 256x256 tiles, 2 slices = 512 KiB (comfortably fits 1 MiB L2 cache).
#define FBP_TILED_SLICE_BATCH 2

void
fbp(const float* data, int dy, int dt, int dx, const float* center, const float* theta,
    float* recon, int ngridx, int ngridy, const char* fname, const float* filter_par)
{
    (void) fname;
    (void) filter_par;
    if(dy == 0 || dt == 0 || dx == 0)
        return;

    const size_t  plane_len  = (size_t) ngridx * (size_t) ngridy;
    const size_t  sino_plane = (size_t) dt * (size_t) dx;
    const size_t  tile_cap   = (size_t) RECON_TILE_DIM * (size_t) RECON_TILE_DIM;
    const size_t  blk32_cap  = (size_t) 1024u * (size_t) 1024u;
    const int     use_blk32  = (plane_len > tile_cap && plane_len <= blk32_cap);
    const int     use_tiling = (plane_len > blk32_cap);
    const int     nbx        = (ngridx + 31) >> 5;
    const int     nby        = (ngridy + 31) >> 5;
    const size_t  blk_plane  = (size_t) nbx * (size_t) nby * 1024u;
    int           blk_batch_cap = 1;
    if(use_blk32)
    {
        blk_batch_cap =
            (int) (((size_t) 16u * 1024u * 1024u) / (blk_plane * sizeof(float)));
        if(blk_batch_cap < 1)
            blk_batch_cap = 1;
        if(blk_batch_cap > 4)
            blk_batch_cap = 4;
        if(blk_batch_cap > dy)
            blk_batch_cap = dy;
    }
    recon_scratch sc;
    int           ok = recon_scratch_init(&sc, ngridx, ngridy, dt, dx);
    const int     tile_batch = dy < FBP_TILED_SLICE_BATCH ? dy : FBP_TILED_SLICE_BATCH;
    float*        tile_buf =
        use_tiling
            ? (float*) malloc((size_t) tile_batch * tile_cap * sizeof(float))
            : (use_blk32
                   ? (float*) malloc((size_t) blk_batch_cap * blk_plane * sizeof(float))
                   : NULL);

    assert(ok && ((!use_tiling && !use_blk32) || tile_buf != NULL));
    (void) ok;

    // use_double_fmod=0: upstream fbp uses float fmodf(theta[p], 2*pi); required for 0 ULP parity.
    recon_precompute_angles(theta, dt, 0, sc.quadrant, sc.sin_p, sc.cos_p);

    const float xi = (float) (-ngridx - ngridy);

    // Group consecutive slices with identical rotation centers to amortize ray tracing
    // across slices while preserving exact ascending (p, d, n) summation order (0 ULP).
    int s = 0;
    while(s < dy)
    {
        const float cur_center = center[s];
        // use_double_yi=0: upstream fbp computes yi in float; required for 0 ULP parity.
        recon_precompute_yi(dx, cur_center, 0, sc.yi);

        int s_end = s + 1;
        while(s_end < dy && center[s_end] == cur_center)
        {
            ++s_end;
        }

        if(!use_tiling && !use_blk32)
        {
            // Small grid (<= 256x256): already fits in L2 cache; direct multi-slice pass.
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

                    const int segs = csize - 1;
                    for(int sb = s; sb < s_end; ++sb)
                    {
                        float*      recon_s = recon + (size_t) sb * plane_len;
                        const float val = data[(size_t) sb * sino_plane + p_off + (size_t) d];
                        for(int n = 0; n < segs; ++n)
                        {
                            recon_s[sc.indi[n]] += val * sc.dist[n];
                        }
                    }
                }
            }
        }
        else if(use_blk32)
        {
            // Medium grid (256^2 < plane <= 1024^2): single-pass 32x32 page-blocked multi-slice
            // backprojection — traces every ray ONCE instead of per-tile (0 ULP).
            for(int sb0 = s; sb0 < s_end; sb0 += blk_batch_cap)
            {
                const int batch =
                    (s_end - sb0 < blk_batch_cap) ? (s_end - sb0) : blk_batch_cap;
                for(int k = 0; k < batch; ++k)
                {
                    recon_pack_blk32(recon + (size_t) (sb0 + k) * plane_len,
                                     tile_buf + (size_t) k * blk_plane, ngridx, ngridy);
                }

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

                        const int segs = csize - 1;
                        if(batch == 2)
                        {
                            float*      rb0 = tile_buf;
                            float*      rb1 = tile_buf + blk_plane;
                            const float v0 =
                                data[(size_t) sb0 * sino_plane + p_off + (size_t) d];
                            const float v1 =
                                data[(size_t) (sb0 + 1) * sino_plane + p_off +
                                     (size_t) d];
                            for(int n = 0; n < segs; ++n)
                            {
                                const int   idx = sc.indi[n];
                                const float dn  = sc.dist[n];
                                rb0[idx] += v0 * dn;
                                rb1[idx] += v1 * dn;
                            }
                        }
                        else
                        {
                            for(int k = 0; k < batch; ++k)
                            {
                                float*      rb  = tile_buf + (size_t) k * blk_plane;
                                const float val = data[(size_t) (sb0 + k) * sino_plane +
                                                       p_off + (size_t) d];
                                for(int n = 0; n < segs; ++n)
                                {
                                    rb[sc.indi[n]] += val * sc.dist[n];
                                }
                            }
                        }
                    }
                }

                for(int k = 0; k < batch; ++k)
                {
                    recon_unpack_blk32(tile_buf + (size_t) k * blk_plane,
                                       recon + (size_t) (sb0 + k) * plane_len, ngridx,
                                       ngridy);
                }
            }
        }
        else
        {
            // Large grid (> 1024x1024): 2D cache-tiled exact 0 ULP backprojection.
            // Processes up to FBP_TILED_SLICE_BATCH equal-center slices per tile pass.
            const float yi0 = sc.yi[0];
            for(int sb0 = s; sb0 < s_end; sb0 += FBP_TILED_SLICE_BATCH)
            {
                const int batch =
                    (s_end - sb0 < FBP_TILED_SLICE_BATCH) ? (s_end - sb0)
                                                          : FBP_TILED_SLICE_BATCH;

                for(int tx = 0; tx < ngridx; tx += RECON_TILE_DIM)
                {
                    const int tx_end = (tx + RECON_TILE_DIM < ngridx)
                                           ? (tx + RECON_TILE_DIM)
                                           : ngridx;
                    const int th     = tx_end - tx;

                    for(int ty = 0; ty < ngridy; ty += RECON_TILE_DIM)
                    {
                        const int ty_end = (ty + RECON_TILE_DIM < ngridy)
                                               ? (ty + RECON_TILE_DIM)
                                               : ngridy;
                        const int tw     = ty_end - ty;

                        // Load initial recon tile(s) into L2-resident tile_buf
                        for(int k = 0; k < batch; ++k)
                        {
                            const float* src_s = recon + (size_t) (sb0 + k) * plane_len;
                            float*       tb    = tile_buf + (size_t) k * tile_cap;
                            for(int r = 0; r < th; ++r)
                            {
                                memcpy(tb + (size_t) r * (size_t) tw,
                                       src_s + (size_t) (tx + r) * (size_t) ngridy + ty,
                                       (size_t) tw * sizeof(float));
                            }
                        }

                        for(int p = 0; p < dt; ++p)
                        {
                            const int    quadrant = sc.quadrant[p];
                            const float  sin_p    = sc.sin_p[p];
                            const float  cos_p    = sc.cos_p[p];
                            const size_t p_off    = (size_t) p * (size_t) dx;

                            int m_lo, m_hi, n_lo, n_hi, d_lo, d_hi;
                            recon_tile_det_range(ngridx, ngridy, tx, tx_end, ty, ty_end,
                                                 sin_p, cos_p, sc.gridx, sc.gridy, yi0,
                                                 dx, &m_lo, &m_hi, &n_lo, &n_hi, &d_lo,
                                                 &d_hi);

                            for(int d = d_lo; d < d_hi; ++d)
                            {
                                int          asize, bsize, csize;
                                const float* ay_p;
                                const float* bx_p;
                                calc_and_trim_coords_sub_fast(
                                    ngridx, ngridy, m_lo, m_hi, n_lo, n_hi, xi, sc.yi[d],
                                    sin_p, cos_p, sc.gridx, sc.gridy, &asize, sc.ax,
                                    sc.ay, &ay_p, &bsize, sc.bx, &bx_p, sc.by);
                                if(asize + bsize < 2)
                                    continue;

                                sort_intersections(quadrant, asize, sc.ax, ay_p, bsize,
                                                   bx_p, sc.by, &csize, sc.coorx,
                                                   sc.coory);
                                const int segs = calc_dist_tile(
                                    ngridx, ngridy, tx, tx_end, ty, ty_end, csize,
                                    sc.coorx, sc.coory, sc.indi, sc.dist);
                                if(segs == 0)
                                    continue;

                                if(batch == 1)
                                {
                                    const float val =
                                        data[(size_t) sb0 * sino_plane + p_off +
                                             (size_t) d];
                                    for(int n = 0; n < segs; ++n)
                                    {
                                        tile_buf[sc.indi[n]] += val * sc.dist[n];
                                    }
                                }
                                else
                                {
                                    for(int k = 0; k < batch; ++k)
                                    {
                                        float*      tb  = tile_buf + (size_t) k * tile_cap;
                                        const float val = data[(size_t) (sb0 + k) *
                                                                   sino_plane +
                                                               p_off + (size_t) d];
                                        for(int n = 0; n < segs; ++n)
                                        {
                                            tb[sc.indi[n]] += val * sc.dist[n];
                                        }
                                    }
                                }
                            }
                        }

                        // Store updated tile(s) back to recon
                        for(int k = 0; k < batch; ++k)
                        {
                            float*       dst_s = recon + (size_t) (sb0 + k) * plane_len;
                            const float* tb    = tile_buf + (size_t) k * tile_cap;
                            for(int r = 0; r < th; ++r)
                            {
                                memcpy(dst_s + (size_t) (tx + r) * (size_t) ngridy + ty,
                                       tb + (size_t) r * (size_t) tw,
                                       (size_t) tw * sizeof(float));
                            }
                        }
                    }
                }
            }
        }

        s = s_end;
    }

    free(tile_buf);
    recon_scratch_free(&sc);
}

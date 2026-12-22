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
    const int     use_tiling = (plane_len > tile_cap);
    recon_scratch sc;
    int           ok = recon_scratch_init(&sc, ngridx, ngridy, dt, dx);
    float*        tile_buf =
        use_tiling ? (float*) malloc(FBP_TILED_SLICE_BATCH * tile_cap * sizeof(float))
                   : NULL;

    assert(ok && (!use_tiling || tile_buf != NULL));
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

        if(!use_tiling)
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
                    int asize, bsize, csize;
                    calc_and_trim_coords(ngridx, ngridy, xi, sc.yi[d], sin_p, cos_p,
                                         sc.gridx, sc.gridy, &asize, sc.ax, sc.ay, &bsize,
                                         sc.bx, sc.by);
                    if(asize + bsize < 2)
                        continue;

                    sort_intersections(quadrant, asize, sc.ax, sc.ay, bsize, sc.bx, sc.by,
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
        else
        {
            // Large grid (> 256x256): 2D cache-tiled exact 0 ULP backprojection.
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
                                int asize, bsize, csize;
                                calc_and_trim_coords_sub(ngridx, ngridy, m_lo, m_hi, n_lo,
                                                         n_hi, xi, sc.yi[d], sin_p, cos_p,
                                                         sc.gridx, sc.gridy, &asize,
                                                         sc.ax, sc.ay, &bsize, sc.bx,
                                                         sc.by);
                                if(asize + bsize < 2)
                                    continue;

                                sort_intersections(quadrant, asize, sc.ax, sc.ay, bsize,
                                                   sc.bx, sc.by, &csize, sc.coorx,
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

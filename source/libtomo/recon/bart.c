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

// Single-pass ordered-subset update for small grids (<= 256x256, fully L2-resident).
static void
bart_subset_small(const float* data_s, float* recon_s, float* sum_dist, float* update,
                  recon_scratch* sc, int ngridx, int ngridy, int dx, int num_block,
                  const int* ind_block, int subset_start, int subset_end,
                  int reuse_sum_dist)
{
    const size_t plane_len = (size_t) ngridx * (size_t) ngridy;
    const float  xi        = (float) (-ngridx - ngridy);

    if(!reuse_sum_dist)
    {
        memset(sum_dist, 0, plane_len * sizeof(float));
    }
    memset(update, 0, plane_len * sizeof(float));

    for(int q = subset_start; q < subset_end; ++q)
    {
        const int    p        = (num_block == 1) ? q : ind_block[q];
        const int    quadrant = sc->quadrant[p];
        const float  sin_p    = sc->sin_p[p];
        const float  cos_p    = sc->cos_p[p];
        const size_t p_off    = (size_t) p * (size_t) dx;

        for(int d = 0; d < dx; ++d)
        {
            int          asize, bsize, csize;
            const float* ay_p;
            const float* bx_p;
            calc_and_trim_coords_fast(ngridx, ngridy, xi, sc->yi[d], sin_p, cos_p,
                                      sc->gridx, sc->gridy, &asize, sc->ax, sc->ay, &ay_p,
                                      &bsize, sc->bx, &bx_p, sc->by);
            if(asize + bsize < 2)
                continue;

            sort_intersections(quadrant, asize, sc->ax, ay_p, bsize, bx_p, sc->by, &csize,
                               sc->coorx, sc->coory);
            calc_dist(ngridx, ngridy, csize, sc->coorx, sc->coory, sc->indi, sc->dist);

            const int segs      = csize - 1;
            float     sim       = 0.0f;
            float     sum_dist2 = 0.0f;
            if(!reuse_sum_dist)
            {
                for(int n = 0; n < segs; ++n)
                {
                    const int   idx = sc->indi[n];
                    const float dn  = sc->dist[n];
                    sim += recon_s[idx] * dn;
                    sum_dist2 += dn * dn;
                    sum_dist[idx] += dn;
                }
            }
            else
            {
                for(int n = 0; n < segs; ++n)
                {
                    const float dn = sc->dist[n];
                    sim += recon_s[sc->indi[n]] * dn;
                    sum_dist2 += dn * dn;
                }
            }

            if(sum_dist2 != 0.0f)
            {
                const float upd = (data_s[p_off + (size_t) d] - sim) / sum_dist2;
                for(int n = 0; n < segs; ++n)
                {
                    update[sc->indi[n]] += upd * sc->dist[n];
                }
            }
        }
    }

    for(size_t m = 0; m < plane_len; ++m)
    {
        if(sum_dist[m] != 0.0f)
        {
            recon_s[m] += update[m] / sum_dist[m];
        }
    }
}

// Two-pass L2-tiled ordered-subset update for large grids (> 256x256):
//   Pass 1: 32x32 page-blocked forward projection (exact ray order -> 0 ULP).
//   Pass 2: 256x256 L2-resident tiled backprojection + immediate recon_blk update
//           (eliminates full-image 70.8 MB sum_dist + update arrays & 256 MiB cache).
static void
bart_subset_tiled(const float* data_s, float* recon_blk, float* tile_sum,
                  float* tile_upd, float* upd_val, unsigned char* upd_valid,
                  recon_scratch* sc, int ngridx, int ngridy, int nby, int dx,
                  int num_block, const int* ind_block, int subset_start, int subset_end)
{
    const float xi  = (float) (-ngridx - ngridy);
    const float yi0 = sc->yi[0];

    // Pass 1: forward projection on 32x32 page-blocked recon_blk
    for(int q = subset_start; q < subset_end; ++q)
    {
        const int    p        = (num_block == 1) ? q : ind_block[q];
        const int    quadrant = sc->quadrant[p];
        const float  sin_p    = sc->sin_p[p];
        const float  cos_p    = sc->cos_p[p];
        const size_t p_off    = (size_t) p * (size_t) dx;
        const size_t q_off    = (size_t) (q - subset_start) * (size_t) dx;

        for(int d = 0; d < dx; ++d)
        {
            const size_t qr = q_off + (size_t) d;
            int          asize, bsize, csize;
            const float* ay_p;
            const float* bx_p;
            calc_and_trim_coords_fast(ngridx, ngridy, xi, sc->yi[d], sin_p, cos_p,
                                      sc->gridx, sc->gridy, &asize, sc->ax, sc->ay, &ay_p,
                                      &bsize, sc->bx, &bx_p, sc->by);
            if(asize + bsize < 2)
            {
                upd_valid[qr] = 0;
                continue;
            }

            sort_intersections(quadrant, asize, sc->ax, ay_p, bsize, bx_p, sc->by, &csize,
                               sc->coorx, sc->coory);
            calc_dist_blk32(ngridx, ngridy, nby, csize, sc->coorx, sc->coory, sc->indi,
                            sc->dist);

            const int segs      = csize - 1;
            float     sim       = 0.0f;
            float     sum_dist2 = 0.0f;
            for(int n = 0; n < segs; ++n)
            {
                const float dn = sc->dist[n];
                sim += recon_blk[sc->indi[n]] * dn;
                sum_dist2 += dn * dn;
            }

            if(sum_dist2 != 0.0f)
            {
                upd_val[qr]   = (data_s[p_off + (size_t) d] - sim) / sum_dist2;
                upd_valid[qr] = 1;
            }
            else
            {
                upd_valid[qr] = 0;
            }
        }
    }

    // Pass 2: 2D-tiled backprojection + immediate update into recon_blk
    for(int tx = 0; tx < ngridx; tx += RECON_TILE_DIM)
    {
        const int tx_end =
            (tx + RECON_TILE_DIM < ngridx) ? (tx + RECON_TILE_DIM) : ngridx;
        const int th = tx_end - tx;

        for(int ty = 0; ty < ngridy; ty += RECON_TILE_DIM)
        {
            const int    ty_end =
                (ty + RECON_TILE_DIM < ngridy) ? (ty + RECON_TILE_DIM) : ngridy;
            const int    tw       = ty_end - ty;
            const size_t tile_len = (size_t) th * (size_t) tw;

            memset(tile_sum, 0, tile_len * sizeof(float));
            memset(tile_upd, 0, tile_len * sizeof(float));

            for(int q = subset_start; q < subset_end; ++q)
            {
                const int    p        = (num_block == 1) ? q : ind_block[q];
                const int    quadrant = sc->quadrant[p];
                const float  sin_p    = sc->sin_p[p];
                const float  cos_p    = sc->cos_p[p];
                const size_t q_off    = (size_t) (q - subset_start) * (size_t) dx;

                int m_lo, m_hi, n_lo, n_hi, d_lo, d_hi;
                recon_tile_det_range(ngridx, ngridy, tx, tx_end, ty, ty_end, sin_p, cos_p,
                                     sc->gridx, sc->gridy, yi0, dx, &m_lo, &m_hi, &n_lo,
                                     &n_hi, &d_lo, &d_hi);

                for(int d = d_lo; d < d_hi; ++d)
                {
                    int          asize, bsize, csize;
                    const float* ay_p;
                    const float* bx_p;
                    calc_and_trim_coords_sub_fast(ngridx, ngridy, m_lo, m_hi, n_lo, n_hi,
                                                  xi, sc->yi[d], sin_p, cos_p, sc->gridx,
                                                  sc->gridy, &asize, sc->ax, sc->ay,
                                                  &ay_p, &bsize, sc->bx, &bx_p, sc->by);
                    if(asize + bsize < 2)
                        continue;

                    sort_intersections(quadrant, asize, sc->ax, ay_p, bsize, bx_p, sc->by,
                                       &csize, sc->coorx, sc->coory);
                    const int segs =
                        calc_dist_tile(ngridx, ngridy, tx, tx_end, ty, ty_end, csize,
                                       sc->coorx, sc->coory, sc->indi, sc->dist);
                    if(segs == 0)
                        continue;

                    const size_t qr = q_off + (size_t) d;
                    if(upd_valid[qr])
                    {
                        const float upd = upd_val[qr];
                        for(int n = 0; n < segs; ++n)
                        {
                            const int   idx = sc->indi[n];
                            const float dn  = sc->dist[n];
                            tile_sum[idx] += dn;
                            tile_upd[idx] += upd * dn;
                        }
                    }
                    else
                    {
                        for(int n = 0; n < segs; ++n)
                        {
                            tile_sum[sc->indi[n]] += sc->dist[n];
                        }
                    }
                }
            }

            for(int lx = 0; lx < th; ++lx)
            {
                const int    ix     = tx + lx;
                const size_t bx_off = (size_t) (ix >> 5) * (size_t) nby;
                const size_t lx_off = (size_t) (ix & 31) << 5;
                const float* ts_row = tile_sum + (size_t) lx * (size_t) tw;
                const float* tu_row = tile_upd + (size_t) lx * (size_t) tw;
                for(int ly = 0; ly < tw; ++ly)
                {
                    const float sd = ts_row[ly];
                    if(sd != 0.0f)
                    {
                        const int    iy   = ty + ly;
                        const size_t bidx = (((bx_off + (size_t) (iy >> 5)) << 10) |
                                             lx_off | (size_t) (iy & 31));
                        recon_blk[bidx] += tu_row[ly] / sd;
                    }
                }
            }
        }
    }
}

// Single-pass 32x32 page-blocked batched ordered-subset update for L3-resident grids
// (256^2 < plane <= 1024^2): traces each ray ONCE across all `batch` equal-center slices
// and reuses `sum_dist_blk` when num_block == 1 (strict 0 ULP).
static void
bart_subset_blk32_batch(const float* data_base, size_t sino_plane, float* recon_blk,
                        float* sum_dist_blk, float* update_blk, size_t blk_plane,
                        int batch, recon_scratch* sc, int ngridx, int ngridy, int nby,
                        int dx, int num_block, const int* ind_block, int subset_start,
                        int subset_end, int reuse_sum_dist)
{
    const float xi = (float) (-ngridx - ngridy);

    if(!reuse_sum_dist)
    {
        memset(sum_dist_blk, 0, blk_plane * sizeof(float));
    }
    memset(update_blk, 0, (size_t) batch * blk_plane * sizeof(float));

    for(int q = subset_start; q < subset_end; ++q)
    {
        const int    p        = (num_block == 1) ? q : ind_block[q];
        const int    quadrant = sc->quadrant[p];
        const float  sin_p    = sc->sin_p[p];
        const float  cos_p    = sc->cos_p[p];
        const size_t p_off    = (size_t) p * (size_t) dx;

        for(int d = 0; d < dx; ++d)
        {
            int          asize, bsize, csize;
            const float* ay_p;
            const float* bx_p;
            calc_and_trim_coords_fast(ngridx, ngridy, xi, sc->yi[d], sin_p, cos_p,
                                      sc->gridx, sc->gridy, &asize, sc->ax, sc->ay, &ay_p,
                                      &bsize, sc->bx, &bx_p, sc->by);
            if(asize + bsize < 2)
                continue;

            sort_intersections(quadrant, asize, sc->ax, ay_p, bsize, bx_p, sc->by, &csize,
                               sc->coorx, sc->coory);
            calc_dist_blk32(ngridx, ngridy, nby, csize, sc->coorx, sc->coory, sc->indi,
                            sc->dist);

            const int segs      = csize - 1;
            float     sum_dist2 = 0.0f;
            if(batch == 2)
            {
                const float* rb0  = recon_blk;
                const float* rb1  = recon_blk + blk_plane;
                float*       ub0  = update_blk;
                float*       ub1  = update_blk + blk_plane;
                float        sim0 = 0.0f;
                float        sim1 = 0.0f;
                if(!reuse_sum_dist)
                {
                    for(int n = 0; n < segs; ++n)
                    {
                        const int   idx = sc->indi[n];
                        const float dn  = sc->dist[n];
                        sim0 += rb0[idx] * dn;
                        sim1 += rb1[idx] * dn;
                        sum_dist2 += dn * dn;
                        sum_dist_blk[idx] += dn;
                    }
                }
                else
                {
                    for(int n = 0; n < segs; ++n)
                    {
                        const int   idx = sc->indi[n];
                        const float dn  = sc->dist[n];
                        sim0 += rb0[idx] * dn;
                        sim1 += rb1[idx] * dn;
                        sum_dist2 += dn * dn;
                    }
                }
                if(sum_dist2 != 0.0f)
                {
                    const size_t r    = p_off + (size_t) d;
                    const float  upd0 = (data_base[r] - sim0) / sum_dist2;
                    const float  upd1 = (data_base[sino_plane + r] - sim1) / sum_dist2;
                    for(int n = 0; n < segs; ++n)
                    {
                        const int   idx = sc->indi[n];
                        const float dn  = sc->dist[n];
                        ub0[idx] += upd0 * dn;
                        ub1[idx] += upd1 * dn;
                    }
                }
            }
            else
            {
                float sim0 = 0.0f;
                if(!reuse_sum_dist)
                {
                    for(int n = 0; n < segs; ++n)
                    {
                        const int   idx = sc->indi[n];
                        const float dn  = sc->dist[n];
                        sim0 += recon_blk[idx] * dn;
                        sum_dist2 += dn * dn;
                        sum_dist_blk[idx] += dn;
                    }
                }
                else
                {
                    for(int n = 0; n < segs; ++n)
                    {
                        const float dn = sc->dist[n];
                        sim0 += recon_blk[sc->indi[n]] * dn;
                        sum_dist2 += dn * dn;
                    }
                }

                if(sum_dist2 != 0.0f)
                {
                    const size_t r    = p_off + (size_t) d;
                    const float  upd0 = (data_base[r] - sim0) / sum_dist2;
                    for(int n = 0; n < segs; ++n)
                    {
                        update_blk[sc->indi[n]] += upd0 * sc->dist[n];
                    }
                    for(int k = 1; k < batch; ++k)
                    {
                        const float* rb  = recon_blk + (size_t) k * blk_plane;
                        float*       ub  = update_blk + (size_t) k * blk_plane;
                        float        sim = 0.0f;
                        for(int n = 0; n < segs; ++n)
                        {
                            sim += rb[sc->indi[n]] * sc->dist[n];
                        }
                        const float upd =
                            (data_base[(size_t) k * sino_plane + r] - sim) / sum_dist2;
                        for(int n = 0; n < segs; ++n)
                        {
                            ub[sc->indi[n]] += upd * sc->dist[n];
                        }
                    }
                }
            }
        }
    }

    for(int k = 0; k < batch; ++k)
    {
        float*       rb = recon_blk + (size_t) k * blk_plane;
        const float* ub = update_blk + (size_t) k * blk_plane;
        for(size_t m = 0; m < blk_plane; ++m)
        {
            const float sd = sum_dist_blk[m];
            if(sd != 0.0f)
            {
                rb[m] += ub[m] / sd;
            }
        }
    }
}

void
bart(const float* data, int dy, int dt, int dx, const float* center, const float* theta,
     float* recon, int ngridx, int ngridy, int num_iter, int num_block,
     const int* ind_block)
{
    if(dy == 0 || dt == 0 || dx == 0 || num_iter <= 0)
        return;

    const size_t  plane_len  = (size_t) ngridx * (size_t) ngridy;
    const size_t  sino_plane = (size_t) dt * (size_t) dx;
    const size_t  tile_cap   = (size_t) RECON_TILE_DIM * (size_t) RECON_TILE_DIM;
    const size_t  blk32_cap  = (size_t) 1024u * (size_t) 1024u;
    const int     use_blk32  = (plane_len > tile_cap && plane_len <= blk32_cap);
    const int     use_tiling = (plane_len > blk32_cap);
    const int     blocksize  = dt / num_block;
    const int     remainder  = dt % num_block;
    recon_scratch sc;
    int           ok = recon_scratch_init(&sc, ngridx, ngridy, dt, dx);
    assert(ok);
    (void) ok;

    // use_double_fmod=0: upstream bart uses float fmodf(theta[p], 2*pi); required for 0 ULP parity.
    recon_precompute_angles(theta, dt, 0, sc.quadrant, sc.sin_p, sc.cos_p);

    if(!use_tiling && !use_blk32)
    {
        float* sum_dist = (float*) malloc(plane_len * sizeof(float));
        float* update   = (float*) malloc(plane_len * sizeof(float));
        assert(sum_dist != NULL && update != NULL);

        int   has_yi       = 0;
        int   has_sum_dist = 0;
        float last_center  = 0.0f;

        for(int s = 0; s < dy; ++s)
        {
            if(!has_yi || center[s] != last_center)
            {
                // use_double_yi=0: upstream bart computes yi in float; required for 0 ULP parity.
                recon_precompute_yi(dx, center[s], 0, sc.yi);
                last_center  = center[s];
                has_yi       = 1;
                has_sum_dist = 0;
            }

            float*       recon_s = recon + (size_t) s * plane_len;
            const float* data_s  = data + (size_t) s * sino_plane;

            for(int i = 0; i < num_iter; ++i)
            {
                int subset_end = 0;
                for(int os = 0; os < num_block; ++os)
                {
                    const int subset_start = subset_end;
                    subset_end = subset_start + blocksize + ((os < remainder) ? 1 : 0);
                    assert(subset_end <= dt);

                    const int reuse_sum_dist = (num_block == 1 && has_sum_dist);
                    bart_subset_small(data_s, recon_s, sum_dist, update, &sc, ngridx,
                                      ngridy, dx, num_block, ind_block, subset_start,
                                      subset_end, reuse_sum_dist);
                }
                if(num_block == 1)
                    has_sum_dist = 1;
            }
        }

        free(sum_dist);
        free(update);
    }
    else if(use_blk32)
    {
        const int    nbx       = (ngridx + 31) >> 5;
        const int    nby       = (ngridy + 31) >> 5;
        const size_t blk_plane = (size_t) nbx * (size_t) nby * 1024u;
        int          batch_cap =
            (int) (((size_t) 16u * 1024u * 1024u) / (2u * blk_plane * sizeof(float)));
        if(batch_cap < 1)
            batch_cap = 1;
        if(batch_cap > 4)
            batch_cap = 4;
        if(batch_cap > dy)
            batch_cap = dy;

        float* recon_blk    = (float*) malloc((size_t) batch_cap * blk_plane * sizeof(float));
        float* update_blk   = (float*) malloc((size_t) batch_cap * blk_plane * sizeof(float));
        float* sum_dist_blk = (float*) malloc(blk_plane * sizeof(float));
        assert(recon_blk != NULL && update_blk != NULL && sum_dist_blk != NULL);

        int s = 0;
        while(s < dy)
        {
            const float cur_center = center[s];
            recon_precompute_yi(dx, cur_center, 0, sc.yi);
            int s_end = s + 1;
            while(s_end < dy && center[s_end] == cur_center)
                ++s_end;

            int has_sum_dist = 0;
            for(int sb0 = s; sb0 < s_end; sb0 += batch_cap)
            {
                const int batch =
                    (s_end - sb0 < batch_cap) ? (s_end - sb0) : batch_cap;
                for(int k = 0; k < batch; ++k)
                {
                    recon_pack_blk32(recon + (size_t) (sb0 + k) * plane_len,
                                     recon_blk + (size_t) k * blk_plane, ngridx, ngridy);
                }

                for(int i = 0; i < num_iter; ++i)
                {
                    int subset_end = 0;
                    for(int os = 0; os < num_block; ++os)
                    {
                        const int subset_start = subset_end;
                        subset_end =
                            subset_start + blocksize + ((os < remainder) ? 1 : 0);
                        assert(subset_end <= dt);

                        const int reuse_sum_dist = (num_block == 1 && has_sum_dist);
                        bart_subset_blk32_batch(
                            data + (size_t) sb0 * sino_plane, sino_plane, recon_blk,
                            sum_dist_blk, update_blk, blk_plane, batch, &sc, ngridx,
                            ngridy, nby, dx, num_block, ind_block, subset_start,
                            subset_end, reuse_sum_dist);
                    }
                    if(num_block == 1)
                        has_sum_dist = 1;
                }

                for(int k = 0; k < batch; ++k)
                {
                    recon_unpack_blk32(recon_blk + (size_t) k * blk_plane,
                                       recon + (size_t) (sb0 + k) * plane_len, ngridx,
                                       ngridy);
                }
            }
            s = s_end;
        }

        free(sum_dist_blk);
        free(update_blk);
        free(recon_blk);
    }
    else
    {
        const int      nbx            = (ngridx + 31) >> 5;
        const int      nby            = (ngridy + 31) >> 5;
        const size_t   blk_plane      = (size_t) nbx * (size_t) nby * 1024u;
        const size_t   max_subset_len = (size_t) blocksize + (remainder > 0 ? 1u : 0u);
        const size_t   max_subset_ray = max_subset_len * (size_t) dx;
        float*         recon_blk      = (float*) malloc(blk_plane * sizeof(float));
        float*         tile_sum       = (float*) malloc(tile_cap * sizeof(float));
        float*         tile_upd       = (float*) malloc(tile_cap * sizeof(float));
        float*         upd_val        = (float*) malloc(max_subset_ray * sizeof(float));
        unsigned char* upd_valid =
            (unsigned char*) malloc(max_subset_ray * sizeof(unsigned char));
        assert(recon_blk != NULL && tile_sum != NULL && tile_upd != NULL &&
               upd_val != NULL && upd_valid != NULL);

        int   has_yi      = 0;
        float last_center = 0.0f;

        for(int s = 0; s < dy; ++s)
        {
            if(!has_yi || center[s] != last_center)
            {
                // use_double_yi=0: upstream bart computes yi in float; required for 0 ULP parity.
                recon_precompute_yi(dx, center[s], 0, sc.yi);
                last_center = center[s];
                has_yi      = 1;
            }

            float*       recon_s = recon + (size_t) s * plane_len;
            const float* data_s  = data + (size_t) s * sino_plane;

            recon_pack_blk32(recon_s, recon_blk, ngridx, ngridy);

            for(int i = 0; i < num_iter; ++i)
            {
                int subset_end = 0;
                for(int os = 0; os < num_block; ++os)
                {
                    const int subset_start = subset_end;
                    subset_end = subset_start + blocksize + ((os < remainder) ? 1 : 0);
                    assert(subset_end <= dt);

                    bart_subset_tiled(data_s, recon_blk, tile_sum, tile_upd, upd_val,
                                      upd_valid, &sc, ngridx, ngridy, nby, dx, num_block,
                                      ind_block, subset_start, subset_end);
                }
            }

            recon_unpack_blk32(recon_blk, recon_s, ngridx, ngridy);
        }

        free(upd_valid);
        free(upd_val);
        free(tile_upd);
        free(tile_sum);
        free(recon_blk);
    }

    recon_scratch_free(&sc);
}

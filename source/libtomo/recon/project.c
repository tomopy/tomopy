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
#include "libtomo/project.h"
#include "utils.h"

volatile unsigned long counter;

#define PROJECT_BLK32_MIN_PIXELS ((size_t) RECON_TILE_DIM * (size_t) RECON_TILE_DIM)

void
project(const float* obj, int oy, int ox, int oz, float* data, int dy, int dt, int dx,
        const float* center, const float* theta)
{
    (void) oy;
    if(dy == 0 || dt == 0 || dx == 0)
        return;

    const size_t  plane_len  = (size_t) ox * (size_t) oz;
    const size_t  sino_plane = (size_t) dt * (size_t) dx;
    recon_scratch sc;
    int           ok = recon_scratch_init(&sc, ox, oz, dt, dx);
    assert(ok);
    (void) ok;

    // use_double_fmod=1: upstream project uses (float)fmod(theta[p], 2*M_PI); required for 0 ULP parity.
    recon_precompute_angles(theta, dt, 1, sc.quadrant, sc.sin_p, sc.cos_p);
    // use_double_yi=1: upstream project computes (float)((1-dx)/2.0 + d + mov) in double; required for 0 ULP parity.
    recon_precompute_yi(dx, center[0], 1, sc.yi);

    const float xi = (float) (-ox - oz);

    if(plane_len <= PROJECT_BLK32_MIN_PIXELS)
    {
        for(int p = 0; p < dt; ++p)
        {
            const int   quadrant = sc.quadrant[p];
            const float sin_p    = sc.sin_p[p];
            const float cos_p    = sc.cos_p[p];

            for(int d = 0; d < dx; ++d)
            {
                int          asize, bsize, csize;
                const float* ay_p;
                const float* bx_p;
                calc_and_trim_coords_fast(ox, oz, xi, sc.yi[d], sin_p, cos_p, sc.gridx,
                                          sc.gridy, &asize, sc.ax, sc.ay, &ay_p, &bsize,
                                          sc.bx, &bx_p, sc.by);
                if(asize + bsize < 2)
                    continue;

                sort_intersections(quadrant, asize, sc.ax, ay_p, bsize, bx_p, sc.by,
                                   &csize, sc.coorx, sc.coory);
                calc_dist(ox, oz, csize, sc.coorx, sc.coory, sc.indi, sc.dist);

                for(int s = 0; s < dy; ++s)
                {
                    calc_simdata(s, p, d, ox, oz, dt, dx, csize, sc.indi, sc.dist, obj,
                                 data);
                }
            }
        }
    }
    else
    {
        // Large grid (> 256x256): pack object slice(s) into 32x32 4KB-page-blocked layout
        // so consecutive rays stay L2 + STLB resident while summing in exact ray order (0 ULP).
        const int    nbx        = (ox + 31) >> 5;
        const int    nby        = (oz + 31) >> 5;
        const size_t blk_plane  = (size_t) nbx * (size_t) nby * 1024u;
        const size_t slice_byte = blk_plane * sizeof(float);
        int          batch_cap  = (int) (((size_t) 64u * 1024u * 1024u) / slice_byte);
        if(batch_cap < 1)
            batch_cap = 1;
        if(batch_cap > dy)
            batch_cap = dy;

        float* obj_blk = (float*) malloc((size_t) batch_cap * slice_byte);
        assert(obj_blk != NULL);

        for(int s0 = 0; s0 < dy; s0 += batch_cap)
        {
            const int batch = (dy - s0 < batch_cap) ? (dy - s0) : batch_cap;
            for(int k = 0; k < batch; ++k)
            {
                recon_pack_blk32(obj + (size_t) (s0 + k) * plane_len,
                                 obj_blk + (size_t) k * blk_plane, ox, oz);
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
                    calc_and_trim_coords_fast(ox, oz, xi, sc.yi[d], sin_p, cos_p,
                                              sc.gridx, sc.gridy, &asize, sc.ax, sc.ay,
                                              &ay_p, &bsize, sc.bx, &bx_p, sc.by);
                    if(asize + bsize < 2)
                        continue;

                    sort_intersections(quadrant, asize, sc.ax, ay_p, bsize, bx_p, sc.by,
                                       &csize, sc.coorx, sc.coory);
                    calc_dist_blk32(ox, oz, nby, csize, sc.coorx, sc.coory, sc.indi,
                                    sc.dist);

                    const int segs = csize - 1;
                    if(batch == 2)
                    {
                        const float* ob0  = obj_blk;
                        const float* ob1  = obj_blk + blk_plane;
                        const size_t idx0 =
                            (size_t) s0 * sino_plane + p_off + (size_t) d;
                        const size_t idx1 =
                            (size_t) (s0 + 1) * sino_plane + p_off + (size_t) d;
                        float acc0 = data[idx0];
                        float acc1 = data[idx1];
                        for(int n = 0; n < segs; ++n)
                        {
                            const int   idx = sc.indi[n];
                            const float dn  = sc.dist[n];
                            acc0 += ob0[idx] * dn;
                            acc1 += ob1[idx] * dn;
                        }
                        data[idx0] = acc0;
                        data[idx1] = acc1;
                    }
                    else
                    {
                        for(int k = 0; k < batch; ++k)
                        {
                            const float* ob      = obj_blk + (size_t) k * blk_plane;
                            const size_t idx_dat = (size_t) (s0 + k) * sino_plane +
                                                   p_off + (size_t) d;
                            float acc = data[idx_dat];
                            for(int n = 0; n < segs; ++n)
                            {
                                acc += ob[sc.indi[n]] * sc.dist[n];
                            }
                            data[idx_dat] = acc;
                        }
                    }
                }
            }
        }

        free(obj_blk);
    }

    recon_scratch_free(&sc);
}

void
project2(const float* objx, const float* objy, int oy, int ox, int oz, float* data,
         int dy, int dt, int dx, const float* center, const float* theta)
{
    (void) oy;
    if(dy == 0 || dt == 0 || dx == 0)
        return;

    recon_scratch sc;
    int           ok   = recon_scratch_init(&sc, ox, oz, dt, dx);
    int*          indx = (int*) malloc((size_t) (ox + oz + 2) * sizeof(int));
    int*          indy = (int*) malloc((size_t) (ox + oz + 2) * sizeof(int));
    assert(ok && indx != NULL && indy != NULL);
    (void) ok;

    // use_double_fmod=1: upstream project2 uses (float)fmod(theta[p], 2*M_PI); required for 0 ULP parity.
    recon_precompute_angles(theta, dt, 1, sc.quadrant, sc.sin_p, sc.cos_p);
    // use_double_yi=1: upstream project2 computes yi in double; required for 0 ULP parity.
    recon_precompute_yi(dx, center[0], 1, sc.yi);

    const float xi = (float) (-ox - oz);
    int         s, p, d;
    float       srcx, srcy, detx, dety, dv, vx, vy;
    int         asize, bsize, csize;

    for(p = 0; p < dt; p++)
    {
        const int   quadrant = sc.quadrant[p];
        const float sin_p    = sc.sin_p[p];
        const float cos_p    = sc.cos_p[p];

        for(d = 0; d < dx; d++)
        {
            const float yi = sc.yi[d];

            srcx = xi * cos_p - yi * sin_p;
            srcy = xi * sin_p + yi * cos_p;
            detx = -xi * cos_p - yi * sin_p;
            dety = -xi * sin_p + yi * cos_p;

            dv = sqrt(pow(srcx - detx, 2) + pow(srcy - dety, 2));
            vx = (srcx - detx) / dv;
            vy = (srcy - dety) / dv;

            calc_and_trim_coords(ox, oz, xi, yi, sin_p, cos_p, sc.gridx, sc.gridy,
                                 &asize, sc.ax, sc.ay, &bsize, sc.bx, sc.by);
            if(asize + bsize < 2)
                continue;

            sort_intersections(quadrant, asize, sc.ax, sc.ay, bsize, sc.bx, sc.by, &csize,
                               sc.coorx, sc.coory);
            calc_dist2(ox, oz, csize, sc.coorx, sc.coory, indx, indy, sc.dist);

            for(s = 0; s < dy; s++)
            {
                calc_simdata2(s, p, d, ox, oz, dt, dx, csize, indx, indy, sc.dist, vx, vy,
                              objx, objy, data);
            }
        }
    }

    free(indx);
    free(indy);
    recon_scratch_free(&sc);
}

void
project3(const float* objx, const float* objy, const float* objz, int oy, int ox, int oz,
         float* data, int dy, int dt, int dx, const float* center, const float* theta,
         int axis)
{
    (void) oy;
    if(dy == 0 || dt == 0 || dx == 0)
        return;

    recon_scratch sc;
    int           ok   = recon_scratch_init(&sc, ox, oz, dt, dx);
    int*          indx = (int*) malloc((size_t) (ox + oz + 2) * sizeof(int));
    int*          indy = (int*) malloc((size_t) (ox + oz + 2) * sizeof(int));
    assert(ok && indx != NULL && indy != NULL);
    (void) ok;

    // use_double_fmod=1: upstream project3 uses (float)fmod(theta[p], 2*M_PI); required for 0 ULP parity.
    recon_precompute_angles(theta, dt, 1, sc.quadrant, sc.sin_p, sc.cos_p);
    // use_double_yi=1: upstream project3 computes yi in double; required for 0 ULP parity.
    recon_precompute_yi(dx, center[0], 1, sc.yi);

    const float xi = (float) (-ox - oz);
    int         s, p, d;
    float       srcx, srcy, detx, dety, dv, vx, vy;
    int         asize, bsize, csize;

    for(p = 0; p < dt; p++)
    {
        const int   quadrant = sc.quadrant[p];
        const float sin_p    = sc.sin_p[p];
        const float cos_p    = sc.cos_p[p];

        for(d = 0; d < dx; d++)
        {
            const float yi = sc.yi[d];

            srcx = xi * cos_p - yi * sin_p;
            srcy = xi * sin_p + yi * cos_p;
            detx = -xi * cos_p - yi * sin_p;
            dety = -xi * sin_p + yi * cos_p;

            dv = sqrt(pow(srcx - detx, 2) + pow(srcy - dety, 2));
            vx = (srcx - detx) / dv;
            vy = (srcy - dety) / dv;

            calc_and_trim_coords(ox, oz, xi, yi, sin_p, cos_p, sc.gridx, sc.gridy,
                                 &asize, sc.ax, sc.ay, &bsize, sc.bx, sc.by);
            if(asize + bsize < 2)
                continue;

            sort_intersections(quadrant, asize, sc.ax, sc.ay, bsize, sc.bx, sc.by, &csize,
                               sc.coorx, sc.coory);
            calc_dist2(ox, oz, csize, sc.coorx, sc.coory, indx, indy, sc.dist);

            for(s = 0; s < dy; s++)
            {
                calc_simdata3(s, p, d, ox, oz, dt, dx, csize, indx, indy, sc.dist, vx, vy,
                              objx, objy, objz, axis, data);
            }
        }
    }

    free(indx);
    free(indy);
    recon_scratch_free(&sc);
}

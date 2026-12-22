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

#include "libtomo/recon.h"
#include "utils.h"
#include <string.h>

void
ospml_hybrid(const float* data, int dy, int dt, int dx, const float* center,
             const float* theta, float* recon, int ngridx, int ngridy, int num_iter,
             const float* reg_pars, int num_block, const int* ind_block)
{
    if(dy <= 0 || dt <= 0 || dx <= 0 || ngridx <= 0 || ngridy <= 0 || num_iter <= 0 ||
       num_block <= 0)
        return;

    const int    blocksize   = dt / num_block;
    const int    remainder   = dt % num_block;
    const int    max_sub_len = blocksize + ((remainder > 0) ? 1 : 0);
    const size_t plane_len   = (size_t) ngridx * (size_t) ngridy;
    const size_t sino_plane  = (size_t) dt * (size_t) dx;

    tomo_angle_table tbl;
    int              ok       = tomo_angle_table_init(&tbl, theta, dt, 0);
    double*          u0       = (double*) malloc((size_t) dt * sizeof(double));
    float*           sim_sub  = (float*) malloc((size_t) max_sub_len * (size_t) dx * sizeof(float));
    float*           sd2_sub  = (float*) malloc((size_t) max_sub_len * (size_t) dx * sizeof(float));
    float*           tile_upd = (float*) malloc((size_t) TOMO_TILE_ELEMS * sizeof(float));
    float*           tile_sum = (float*) malloc((size_t) TOMO_TILE_ELEMS * sizeof(float));
    float*           img_t    = tbl.has_sin_major
                                    ? (float*) malloc(plane_len * sizeof(float))
                                    : NULL;
    float*           sum_dist = (float*) malloc(plane_len * sizeof(float));
    float*           E        = (float*) malloc(plane_len * sizeof(float));
    float*           F        = (float*) malloc(plane_len * sizeof(float));
    float*           G        = (float*) malloc(plane_len * sizeof(float));

    assert(ok && u0 != NULL && sim_sub != NULL && sd2_sub != NULL && tile_upd != NULL &&
           tile_sum != NULL && (!tbl.has_sin_major || img_t != NULL) &&
           sum_dist != NULL && E != NULL && F != NULL && G != NULL);
    (void) ok;

    const int* blk_ptr = (num_block == 1) ? NULL : ind_block;
    int        s, i, m, n, q, os;
    int        ind0, ind1, indg[8];
    float      totalwg, wg[8], mg[8], rg[8], gammag[8];

    for(i = 0; i < num_iter; i++)
    {
        for(s = 0; s < dy; s++)
        {
            float*       recon_s = recon + (size_t) s * plane_len;
            const float* data_s  = data + (size_t) s * sino_plane;

            if(s == 0 || center[s] != center[s - 1])
            {
                tomo_compute_u0(u0, &tbl, ngridx, ngridy, dt, dx, center[s], 0);
            }

            int subset_end = 0;
            for(os = 0; os < num_block; os++)
            {
                const int subset_start = subset_end;
                subset_end = subset_start + blocksize + ((os < remainder) ? 1 : 0);
                assert(subset_end < dt);

                const int    sub_len   = subset_end - subset_start;
                const size_t sub_elems = (size_t) sub_len * (size_t) dx;

                memset(sim_sub, 0, sub_elems * sizeof(float));
                memset(sd2_sub, 0, sub_elems * sizeof(float));
                tomo_forward_slice_exact(recon_s, img_t, ngridx, ngridy, dx, subset_start,
                                         subset_end, blk_ptr, &tbl, u0, 1, sim_sub,
                                         sd2_sub);

                for(q = subset_start; q < subset_end; ++q)
                {
                    const int    p    = (num_block == 1) ? q : ind_block[q];
                    const size_t qoff = (size_t) (q - subset_start) * (size_t) dx;
                    const size_t poff = (size_t) p * (size_t) dx;
                    const float* TOMO_RESTRICT dp = data_s + poff;
                    float* TOMO_RESTRICT       sp = sim_sub + qoff;
                    const float* TOMO_RESTRICT qp = sd2_sub + qoff;
                    for(int d = 0; d < dx; ++d)
                    {
                        sp[d] = (qp[d] != 0.0f) ? (dp[d] / sp[d]) : 0.0f;
                    }
                }

                tomo_backproj_pair_slice_exact(sim_sub, 1, dx, subset_start, subset_end,
                                               blk_ptr, &tbl, u0, E, sum_dist, ngridx,
                                               ngridy, tile_upd, tile_sum);

                for(size_t k = 0; k < plane_len; ++k)
                {
                    E[k] = -recon_s[k] * E[k];
                }
                memset(F, 0, plane_len * sizeof(float));
                memset(G, 0, plane_len * sizeof(float));

                // Weights for inner neighborhoods.
                totalwg = (float) (4 + 4 / sqrt(2));
                wg[0]   = 1 / totalwg;
                wg[1]   = 1 / totalwg;
                wg[2]   = 1 / totalwg;
                wg[3]   = 1 / totalwg;
                wg[4]   = (float) (1 / sqrt(2) / totalwg);
                wg[5]   = (float) (1 / sqrt(2) / totalwg);
                wg[6]   = (float) (1 / sqrt(2) / totalwg);
                wg[7]   = (float) (1 / sqrt(2) / totalwg);

                // (inner region)
                for(n = 1; n < ngridx - 1; n++)
                {
                    for(m = 1; m < ngridy - 1; m++)
                    {
                        ind0 = m + n * ngridy;
                        ind1 = ind0 + s * ngridx * ngridy;

                        indg[0] = ind1 + 1;
                        indg[1] = ind1 - 1;
                        indg[2] = ind1 + ngridy;
                        indg[3] = ind1 - ngridy;
                        indg[4] = ind1 + ngridy + 1;
                        indg[5] = ind1 + ngridy - 1;
                        indg[6] = ind1 - ngridy + 1;
                        indg[7] = ind1 - ngridy - 1;

                        for(q = 0; q < 8; q++)
                        {
                            mg[q]     = recon[ind1] + recon[indg[q]];
                            rg[q]     = recon[ind1] - recon[indg[q]];
                            gammag[q] = (float) (1.0 / (1.0 + fabs((double) (rg[q] / reg_pars[1]))));
                            F[ind0] += 2 * reg_pars[0] * wg[q] * gammag[q];
                            G[ind0] -= 2 * reg_pars[0] * wg[q] * gammag[q] * mg[q];
                        }
                    }
                }

                // Weights for edges.
                totalwg = (float) (3 + 2 / sqrt(2));
                wg[0]   = 1 / totalwg;
                wg[1]   = 1 / totalwg;
                wg[2]   = 1 / totalwg;
                wg[3]   = (float) (1 / sqrt(2) / totalwg);
                wg[4]   = (float) (1 / sqrt(2) / totalwg);

                // (top)
                for(m = 1; m < ngridy - 1; m++)
                {
                    ind0 = m;
                    ind1 = ind0 + s * ngridx * ngridy;

                    indg[0] = ind1 + 1;
                    indg[1] = ind1 - 1;
                    indg[2] = ind1 + ngridy;
                    indg[3] = ind1 + ngridy + 1;
                    indg[4] = ind1 + ngridy - 1;

                    for(q = 0; q < 5; q++)
                    {
                        mg[q]     = recon[ind1] + recon[indg[q]];
                        rg[q]     = recon[ind1] - recon[indg[q]];
                        gammag[q] = (float) (1.0 / (1.0 + fabs((double) (rg[q] / reg_pars[1]))));
                        F[ind0] += 2 * reg_pars[0] * wg[q] * gammag[q];
                        G[ind0] -= 2 * reg_pars[0] * wg[q] * gammag[q] * mg[q];
                    }
                }

                // (bottom)
                for(m = 1; m < ngridy - 1; m++)
                {
                    ind0 = m + (ngridx - 1) * ngridy;
                    ind1 = ind0 + s * ngridx * ngridy;

                    indg[0] = ind1 + 1;
                    indg[1] = ind1 - 1;
                    indg[2] = ind1 - ngridy;
                    indg[3] = ind1 - ngridy + 1;
                    indg[4] = ind1 - ngridy - 1;

                    for(q = 0; q < 5; q++)
                    {
                        mg[q]     = recon[ind1] + recon[indg[q]];
                        rg[q]     = recon[ind1] - recon[indg[q]];
                        gammag[q] = (float) (1.0 / (1.0 + fabs((double) (rg[q] / reg_pars[1]))));
                        F[ind0] += 2 * reg_pars[0] * wg[q] * gammag[q];
                        G[ind0] -= 2 * reg_pars[0] * wg[q] * gammag[q] * mg[q];
                    }
                }

                // (left)
                for(n = 1; n < ngridx - 1; n++)
                {
                    ind0 = n * ngridy;
                    ind1 = ind0 + s * ngridx * ngridy;

                    indg[0] = ind1 + 1;
                    indg[1] = ind1 + ngridy;
                    indg[2] = ind1 - ngridy;
                    indg[3] = ind1 + ngridy + 1;
                    indg[4] = ind1 - ngridy + 1;

                    for(q = 0; q < 5; q++)
                    {
                        mg[q]     = recon[ind1] + recon[indg[q]];
                        rg[q]     = recon[ind1] - recon[indg[q]];
                        gammag[q] = (float) (1.0 / (1.0 + fabs((double) (rg[q] / reg_pars[1]))));
                        F[ind0] += 2 * reg_pars[0] * wg[q] * gammag[q];
                        G[ind0] -= 2 * reg_pars[0] * wg[q] * gammag[q] * mg[q];
                    }
                }

                // (right)
                for(n = 1; n < ngridx - 1; n++)
                {
                    ind0 = (ngridy - 1) + n * ngridy;
                    ind1 = ind0 + s * ngridx * ngridy;

                    indg[0] = ind1 - 1;
                    indg[1] = ind1 + ngridy;
                    indg[2] = ind1 - ngridy;
                    indg[3] = ind1 + ngridy - 1;
                    indg[4] = ind1 - ngridy - 1;

                    for(q = 0; q < 5; q++)
                    {
                        mg[q]     = recon[ind1] + recon[indg[q]];
                        rg[q]     = recon[ind1] - recon[indg[q]];
                        gammag[q] = (float) (1.0 / (1.0 + fabs((double) (rg[q] / reg_pars[1]))));
                        F[ind0] += 2 * reg_pars[0] * wg[q] * gammag[q];
                        G[ind0] -= 2 * reg_pars[0] * wg[q] * gammag[q] * mg[q];
                    }
                }

                // Weights for corners.
                totalwg = (float) (2 + 1 / sqrt(2));
                wg[0]   = 1 / totalwg;
                wg[1]   = 1 / totalwg;
                wg[2]   = (float) (1 / sqrt(2) / totalwg);

                // (top-left)
                ind0 = 0;
                ind1 = ind0 + s * ngridx * ngridy;

                indg[0] = ind1 + 1;
                indg[1] = ind1 + ngridy;
                indg[2] = ind1 + ngridy + 1;

                for(q = 0; q < 3; q++)
                {
                    mg[q]     = recon[ind1] + recon[indg[q]];
                    rg[q]     = recon[ind1] - recon[indg[q]];
                    gammag[q] = (float) (1.0 / (1.0 + fabs((double) (rg[q] / reg_pars[1]))));
                    F[ind0] += 2 * reg_pars[0] * wg[q] * gammag[q];
                    G[ind0] -= 2 * reg_pars[0] * wg[q] * gammag[q] * mg[q];
                }

                // (top-right)
                ind0 = (ngridy - 1);
                ind1 = ind0 + s * ngridx * ngridy;

                indg[0] = ind1 - 1;
                indg[1] = ind1 + ngridy;
                indg[2] = ind1 + ngridy - 1;

                for(q = 0; q < 3; q++)
                {
                    mg[q]     = recon[ind1] + recon[indg[q]];
                    rg[q]     = recon[ind1] - recon[indg[q]];
                    gammag[q] = (float) (1.0 / (1.0 + fabs((double) (rg[q] / reg_pars[1]))));
                    F[ind0] += 2 * reg_pars[0] * wg[q] * gammag[q];
                    G[ind0] -= 2 * reg_pars[0] * wg[q] * gammag[q] * mg[q];
                }

                // (bottom-left)
                ind0 = (ngridx - 1) * ngridy;
                ind1 = ind0 + s * ngridx * ngridy;

                indg[0] = ind1 + 1;
                indg[1] = ind1 - ngridy;
                indg[2] = ind1 - ngridy + 1;

                for(q = 0; q < 3; q++)
                {
                    mg[q]     = recon[ind1] + recon[indg[q]];
                    rg[q]     = recon[ind1] - recon[indg[q]];
                    gammag[q] = (float) (1.0 / (1.0 + fabs((double) (rg[q] / reg_pars[1]))));
                    F[ind0] += 2 * reg_pars[0] * wg[q] * gammag[q];
                    G[ind0] -= 2 * reg_pars[0] * wg[q] * gammag[q] * mg[q];
                }

                // (bottom-right)
                ind0 = (ngridy - 1) + (ngridx - 1) * ngridy;
                ind1 = ind0 + s * ngridx * ngridy;

                indg[0] = ind1 - 1;
                indg[1] = ind1 - ngridy;
                indg[2] = ind1 - ngridy - 1;

                for(q = 0; q < 3; q++)
                {
                    mg[q]     = recon[ind1] + recon[indg[q]];
                    rg[q]     = recon[ind1] - recon[indg[q]];
                    gammag[q] = (float) (1.0 / (1.0 + fabs((double) (rg[q] / reg_pars[1]))));
                    F[ind0] += 2 * reg_pars[0] * wg[q] * gammag[q];
                    G[ind0] -= 2 * reg_pars[0] * wg[q] * gammag[q] * mg[q];
                }

                for(size_t k = 0; k < plane_len; ++k)
                {
                    G[k] += sum_dist[k];
                    if(F[k] != 0.0f)
                    {
                        recon_s[k] = (float) ((-G[k] + sqrt((double) G[k] * (double) G[k] -
                                                            8.0 * (double) E[k] * (double) F[k])) /
                                              (4.0 * (double) F[k]));
                    }
                }
            }
        }
    }

    free(G);
    free(F);
    free(E);
    free(sum_dist);
    free(img_t);
    free(tile_sum);
    free(tile_upd);
    free(sd2_sub);
    free(sim_sub);
    free(u0);
    tomo_angle_table_free(&tbl);
}

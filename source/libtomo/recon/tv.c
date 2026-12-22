// Copyright (c) 2015, UChicago Argonne, LLC. All rights reserved.

// Copyright 2015. UChicago Argonne, LLC. This software was produced
// under U.S. Government contract DE-AC02-06CH11357 for Argonne National
// Laboratongridx (ANL), which is operated by UChicago Argonne, LLC for the
// U.S. Department of Energy. The U.S. Government has rights to use,
// reproduce, and distribute this software.  NEITHER THE GOVERNMENT NOR
// UChicago Argonne, LLC MAKES ANY WARRANTY, EXPRESS OR IMPLIED, OR
// ASSUMES ANY LIABILITY FOR THE USE OF THIS SOFTWARE.  If software is
// modified to produce derivative works, such modified software should
// be clearly marked, so as not to confuse it with the version available
// from ANL.

// Additionally, redistribution and use in source and binangridx forms, with
// or without modification, are permitted provided that the following
// conditions are met:

//     * Redistributions of source code must retain the above copyright
//       notice, this list of conditions and the following disclaimer.

//     * Redistributions in binangridx form must reproduce the above copyright
//       notice, this list of conditions and the following disclaimer in
//       the documentation and/or other materials provided with the
//       distribution.

//     * Neither the name of UChicago Argonne, LLC, Argonne National
//       Laboratongridx, ANL, the U.S. Government, nor the names of its
//       contributors may be used to endorse or promote products derived
//       from this software without specific prior written permission.

// THIS SOFTWARE IS PROVIDED BY UChicago Argonne, LLC AND CONTRIBUTORS
// "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
// LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS
// FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL UChicago
// Argonne, LLC OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
// INCIDENTAL, SPECIAL, EXEMPLAngridx, OR CONSEQUENTIAL DAMAGES (INCLUDING,
// BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
// LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
// CAUSED AND ON ANY THEOngridx OF LIABILITY, WHETHER IN CONTRACT, STRICT
// LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN
// ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.

#include "libtomo/recon.h"
#include "utils.h"
#include <string.h>

void
tv(const float* data, int dy, int dt, int dx, const float* center, const float* theta,
   float* recon, int ngridx, int ngridy, int num_iter, const float* reg_pars)
{
    if(dy <= 0 || dt <= 0 || dx <= 0 || ngridx <= 0 || ngridy <= 0)
        return;

    const size_t plane_len  = (size_t) ngridx * (size_t) ngridy;
    const size_t sino_plane = (size_t) dt * (size_t) dx;
    const size_t vol_len    = (size_t) dy * plane_len;

    tomo_angle_table tbl;
    int              ok       = tomo_angle_table_init(&tbl, theta, dt, 0);
    double*          u0       = (double*) malloc((size_t) dt * sizeof(double));
    float*           sim_s    = (float*) malloc(sino_plane * sizeof(float));
    float*           sd2_s    = (float*) malloc(sino_plane * sizeof(float));
    float*           sino_bp  = (float*) malloc(sino_plane * sizeof(float));
    float*           tile_buf = (float*) malloc((size_t) TOMO_TILE_ELEMS * sizeof(float));
    float*           img_t    = tbl.has_sin_major
                                    ? (float*) malloc(plane_len * sizeof(float))
                                    : NULL;

    float* update  = (float*) malloc(vol_len * sizeof(float));
    float* prox0x  = (float*) malloc(vol_len * sizeof(float));
    float* prox0y  = (float*) malloc(vol_len * sizeof(float));
    float* prox1   = (float*) malloc((size_t) dy * sino_plane * sizeof(float));
    float* adjdata = (float*) malloc(plane_len * sizeof(float));

    assert(ok && u0 != NULL && sim_s != NULL && sd2_s != NULL && sino_bp != NULL &&
           tile_buf != NULL && (!tbl.has_sin_major || img_t != NULL) && update != NULL &&
           prox0x != NULL && prox0y != NULL && prox1 != NULL && adjdata != NULL);
    (void) ok;

    const float lambda = reg_pars[0];
    const float c      = 0.35f;
    const float r      = (float) (1.0 / sqrt((double) dx * (double) dt / 2.0));

    // scale initial guess
    for(size_t k = 0; k < vol_len; ++k)
    {
        recon[k] /= r;
    }

    memcpy(update, recon, vol_len * sizeof(float));
    memset(prox0x, 0, vol_len * sizeof(float));
    memset(prox0y, 0, vol_len * sizeof(float));
    memset(prox1, 0, (size_t) dy * sino_plane * sizeof(float));

    // Iterations
    for(int i = 0; i < num_iter; ++i)
    {
        for(int s = 0; s < dy; ++s)
        {
            const size_t ind_recon = (size_t) s * plane_len;
            float*       recon_s   = recon + ind_recon;
            float*       update_s  = update + ind_recon;
            float*       px_s      = prox0x + ind_recon;
            float*       py_s      = prox0y + ind_recon;
            const float* data_s    = data + (size_t) s * sino_plane;
            float*       prox1_s   = prox1 + (size_t) s * sino_plane;

            // compute proximal of the gradient in x and y directions
            for(int iy = 0; iy < ngridy - 1; ++iy)
            {
                for(int ix = 0; ix < ngridx - 1; ++ix)
                {
                    size_t idx = (size_t) iy * (size_t) ngridx + (size_t) ix;
                    px_s[idx] += c * (recon_s[idx + 1] - recon_s[idx]);
                    py_s[idx] += c * (recon_s[idx + (size_t) ngridx] - recon_s[idx]);
                }
            }
            for(int iy = 0; iy < ngridy - 1; ++iy)
            {
                for(int ix = 0; ix < ngridx - 1; ++ix)
                {
                    size_t idx = (size_t) iy * (size_t) ngridx + (size_t) ix;
                    double upd = sqrt((double) px_s[idx] * (double) px_s[idx] +
                                      (double) py_s[idx] * (double) py_s[idx]) /
                                 (double) lambda;
                    upd = (upd < 1.0) ? 1.0 : upd;
                    px_s[idx] = (float) ((double) px_s[idx] / upd);
                    py_s[idx] = (float) ((double) py_s[idx] / upd);
                }
            }

            if(s == 0 || center[s] != center[s - 1])
            {
                tomo_compute_u0(u0, &tbl, ngridx, ngridy, dt, dx, center[s], 0);
            }

            memset(sim_s, 0, sino_plane * sizeof(float));
            memset(sd2_s, 0, sino_plane * sizeof(float));
            tomo_forward_slice_exact(recon_s, img_t, ngridx, ngridy, dx, 0, dt, NULL,
                                     &tbl, u0, 0, sim_s, sd2_s);

            const float inv_1pc = 1.0f / (1.0f + c);
            for(size_t k = 0; k < sino_plane; ++k)
            {
                prox1_s[k] = (prox1_s[k] + c * sim_s[k] * r - c * data_s[k]) * inv_1pc;
                sino_bp[k] = (sd2_s[k] != 0.0f) ? (r * prox1_s[k]) : 0.0f;
            }

            memset(adjdata, 0, plane_len * sizeof(float));
            tomo_backproj_add_slice_exact(sino_bp, 0, dx, 0, dt, NULL, &tbl, u0, adjdata,
                                          ngridx, ngridy, tile_buf);

            // copy recon = update
            memcpy(recon_s, update_s, plane_len * sizeof(float));

            // backward step: update = update - c*R^*(prox1) - c*div(prox0)
            for(int iy = 0; iy < ngridy; ++iy)
            {
                for(int ix = 0; ix < ngridx; ++ix)
                {
                    size_t idx = (size_t) iy * (size_t) ngridx + (size_t) ix;
                    float  val = update_s[idx] - c * adjdata[idx];
                    if(ix == 0)
                        val += c * px_s[idx];
                    else
                        val += c * (px_s[idx] - px_s[idx - 1]);
                    if(iy == 0)
                        val += c * py_s[idx];
                    else
                        val += c * (py_s[idx] - py_s[idx - (size_t) ngridx]);
                    update_s[idx] = val;
                }
            }

            // update of recon: recon = 2*update - recon
            for(size_t k = 0; k < plane_len; ++k)
            {
                recon_s[k] = 2.0f * update_s[k] - recon_s[k];
            }
        }
    }

    // scale result
    for(size_t k = 0; k < vol_len; ++k)
    {
        recon[k] *= r;
    }

    free(adjdata);
    free(prox1);
    free(prox0y);
    free(prox0x);
    free(update);
    free(img_t);
    free(tile_buf);
    free(sino_bp);
    free(sd2_s);
    free(sim_s);
    free(u0);
    tomo_angle_table_free(&tbl);
}

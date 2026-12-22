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
tikh(const float* data, int dy, int dt, int dx, const float* center, const float* theta,
     float* recon, int ngridx, int ngridy, int num_iter, const float* reg_data,
     const float* reg_pars)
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
    float*           tile_buf = (float*) malloc((size_t) TOMO_TILE_ELEMS * sizeof(float));
    float*           img_t    = tbl.has_sin_major
                                    ? (float*) malloc(plane_len * sizeof(float))
                                    : NULL;

    float* grad_buf = (float*) malloc(vol_len * sizeof(float));
    float* grad0    = (float*) malloc(vol_len * sizeof(float));
    float* recon0   = (float*) malloc(vol_len * sizeof(float));
    float* lambda   = (float*) malloc((size_t) dy * sizeof(float));

    assert(ok && u0 != NULL && sim_s != NULL && sd2_s != NULL && tile_buf != NULL &&
           (!tbl.has_sin_major || img_t != NULL) && grad_buf != NULL && grad0 != NULL &&
           recon0 != NULL && lambda != NULL);
    (void) ok;

    // scaling constant r such that r*R(r*R^*(data)) ~ data
    const float r = (float) (1.0 / sqrt((double) dx * (double) dt / 2.0));

    // scale initial guess
    for(size_t k = 0; k < vol_len; ++k)
    {
        recon[k] /= r;
    }

    memset(grad0, 0, vol_len * sizeof(float));
    memcpy(recon0, recon, vol_len * sizeof(float));

    // Iterations
    for(int i = 0; i < num_iter; ++i)
    {
        memset(grad_buf, 0, vol_len * sizeof(float));

        // compute gradient, grad = 2*R^*(R(recon)-data)
        for(int s = 0; s < dy; ++s)
        {
            const float* recon_s = recon + (size_t) s * plane_len;
            const float* data_s  = data + (size_t) s * sino_plane;
            float*       grad_s  = grad_buf + (size_t) s * plane_len;

            if(s == 0 || center[s] != center[s - 1])
            {
                tomo_compute_u0(u0, &tbl, ngridx, ngridy, dt, dx, center[s], 0);
            }

            memset(sim_s, 0, sino_plane * sizeof(float));
            memset(sd2_s, 0, sino_plane * sizeof(float));
            tomo_forward_slice_exact(recon_s, img_t, ngridx, ngridy, dx, 0, dt, NULL,
                                     &tbl, u0, 0, sim_s, sd2_s);

            const float two_r = 2.0f * r;
            for(size_t k = 0; k < sino_plane; ++k)
            {
                if(sd2_s[k] != 0.0f)
                {
                    sim_s[k] = two_r * (sim_s[k] * r - data_s[k]);
                }
                else
                {
                    sim_s[k] = 0.0f;
                }
            }

            tomo_backproj_add_slice_exact(sim_s, 0, dx, 0, dt, NULL, &tbl, u0, grad_s,
                                          ngridx, ngridy, tile_buf);
        }

        // add to the gradient 2*reg_pars[1]*(recon-reg_data)
        const float two_reg = 2.0f * reg_pars[1];
        for(size_t k = 0; k < vol_len; ++k)
        {
            grad_buf[k] += two_reg * (recon[k] - reg_data[k]);
        }

        // compute the gradient step
        for(int s = 0; s < dy; ++s)
        {
            if(reg_pars[0] < 0)
            {
                if(i == 0)
                {
                    lambda[s] = 1e-3f;
                }
                else
                {
                    double       upd   = 0.0;
                    const size_t base  = (size_t) s * plane_len;
                    float        lam_s = 0.0f;
                    for(size_t k = 0; k < plane_len; ++k)
                    {
                        float dg = grad_buf[base + k] - grad0[base + k];
                        lam_s += (recon[base + k] - recon0[base + k]) * dg;
                        upd += (double) dg * (double) dg;
                    }
                    lambda[s] = (float) ((double) lam_s / upd);
                }
            }
            else
            {
                lambda[s] = reg_pars[0];
            }
        }

        // save previous iterations
        memcpy(grad0, grad_buf, vol_len * sizeof(float));
        memcpy(recon0, recon, vol_len * sizeof(float));

        // update, recon = recon - lambda*grad
        for(int s = 0; s < dy; ++s)
        {
            const size_t base = (size_t) s * plane_len;
            const float  lam  = lambda[s];
            for(size_t k = 0; k < plane_len; ++k)
            {
                recon[base + k] -= lam * grad_buf[base + k];
            }
        }
    }

    // scale result
    for(size_t k = 0; k < vol_len; ++k)
    {
        recon[k] *= r;
    }

    free(lambda);
    free(recon0);
    free(grad0);
    free(grad_buf);
    free(img_t);
    free(tile_buf);
    free(sd2_s);
    free(sim_s);
    free(u0);
    tomo_angle_table_free(&tbl);
}

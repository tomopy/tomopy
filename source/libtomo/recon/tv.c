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
#include "string.h"

void
tv(const float* data, int dy, int dt, int dx, const float* center, const float* theta,
   float* recon, int ngridx, int ngridy, int num_iter, const float* reg_pars)
{
    if(dy == 0 || dt == 0 || dx == 0)
        return;

    recon_scratch sc;
    int           ok       = recon_scratch_init(&sc, ngridx, ngridy, dt, dx);
    float*        simdata  = (float*) malloc((size_t) dy * dt * dx * sizeof(float));
    float*        sum_dist = (float*) malloc((size_t) ngridx * ngridy * sizeof(float));

    float* update = (float*) malloc((size_t) dy * ngridx * ngridy * sizeof(float));
    float* prox0x = (float*) malloc((size_t) dy * ngridx * ngridy * sizeof(float));
    float* prox0y = (float*) malloc((size_t) dy * ngridx * ngridy * sizeof(float));

    float* prox1   = (float*) malloc((size_t) dy * dt * dx * sizeof(float));
    float* adjdata = (float*) malloc((size_t) dy * ngridx * ngridy * sizeof(float));

    assert(ok && simdata != NULL && sum_dist != NULL && update != NULL &&
           prox0x != NULL && prox0y != NULL && prox1 != NULL && adjdata != NULL);
    (void) ok;

    // use_double_fmod=0: upstream tv uses float fmodf(theta[p], 2*pi); required for 0 ULP parity.
    recon_precompute_angles(theta, dt, 0, sc.quadrant, sc.sin_p, sc.cos_p);

    const float xi          = (float) (-ngridx - ngridy);
    int         has_yi      = 0;
    float       last_center = 0.0f;
    int         s, p, d, i, n;
    int         asize, bsize, csize;
    double      upd;
    int         ind_data, ind_recon;
    float       sum_dist2;
    int         ix, iy;

    // regularization parameters
    float c;
    float lambda;

    // scaling constant r such that r*R(r*R^*(data)) ~ data
    float r;

    lambda = reg_pars[0];
    c      = 0.35;
    r      = 1 / sqrt(dx * dt / 2.0);

    // scale initial guess
    for(s = 0; s < dy; s++)
    {
        ind_recon = s * ngridx * ngridy;
        for(iy = 0; iy < ngridy; iy++)
            for(ix = 0; ix < ngridx; ix++)
                recon[ind_recon + iy * ngridx + ix] /= r;
    }

    memcpy(update, recon, dy * ngridx * ngridy * sizeof(float));
    memset(prox0x, 0, dy * ngridx * ngridy * sizeof(float));
    memset(prox0y, 0, dy * ngridx * ngridy * sizeof(float));
    memset(prox1, 0, dy * dt * dx * sizeof(float));

    // Iterations
    for(i = 0; i < num_iter; i++)
    {
        // initialize simdata to 0
        memset(simdata, 0, dy * dt * dx * sizeof(float));
        memset(adjdata, 0, dy * ngridx * ngridy * sizeof(float));

        // For each slice
        for(s = 0; s < dy; s++)
        {
            ind_recon = s * ngridx * ngridy;
            // compute proximal of the gradient in x and y directions
            // prox0 = prox0+c*grad(recon);
            // prox0 = prox0/max(1,abs(prox0)/lambda);
            for(iy = 0; iy < ngridy - 1; iy++)
                for(ix = 0; ix < ngridx - 1; ix++)
                {
                    prox0x[ind_recon + iy * ngridx + ix] +=
                        c * (recon[ind_recon + iy * ngridx + ix + 1] -
                             recon[ind_recon + iy * ngridx + ix]);
                    prox0y[ind_recon + iy * ngridx + ix] +=
                        c * (recon[ind_recon + (iy + 1) * ngridx + ix] -
                             recon[ind_recon + iy * ngridx + ix]);
                }
            for(iy = 0; iy < ngridy - 1; iy++)
                for(ix = 0; ix < ngridx - 1; ix++)
                {
                    upd = sqrt(prox0x[ind_recon + iy * ngridx + ix] *
                                   prox0x[ind_recon + iy * ngridx + ix] +
                               prox0y[ind_recon + iy * ngridx + ix] *
                                   prox0y[ind_recon + iy * ngridx + ix]) /
                          lambda;
                    upd = upd < 1 ? 1 : upd;
                    prox0x[ind_recon + iy * ngridx + ix] /= upd;
                    prox0y[ind_recon + iy * ngridx + ix] /= upd;
                }

            // compute proximal of the projections
            // prox1 = 1*(prox1+c*R(recon)-c*data)/(1+c);
            if(!has_yi || center[s] != last_center)
            {
                // use_double_yi=0: upstream tv computes yi in float; required for 0 ULP parity.
                recon_precompute_yi(dx, center[s], 0, sc.yi);
                last_center = center[s];
                has_yi      = 1;
            }

            // initialize sum_dist and update to zero
            memset(sum_dist, 0, (size_t) ngridx * ngridy * sizeof(float));

            // For each projection angle
            for(p = 0; p < dt; p++)
            {
                const int   quadrant = sc.quadrant[p];
                const float sin_p    = sc.sin_p[p];
                const float cos_p    = sc.cos_p[p];

                // For each detector pixel
                for(d = 0; d < dx; d++)
                {
                    const float yi = sc.yi[d];
                    calc_and_trim_coords(ngridx, ngridy, xi, yi, sin_p, cos_p, sc.gridx,
                                         sc.gridy, &asize, sc.ax, sc.ay, &bsize, sc.bx,
                                         sc.by);
                    if(asize + bsize < 2)
                        continue;

                    // Sort the array of intersection points (ax, ay) and
                    // (bx, by). The new sorted intersection points are
                    // stored in (coorx, coory). Total number of points
                    // are csize.
                    sort_intersections(quadrant, asize, sc.ax, sc.ay, bsize, sc.bx, sc.by,
                                       &csize, sc.coorx, sc.coory);

                    // Calculate the distances (dist) between the
                    // intersection points (coorx, coory). Find the
                    // indices of the pixels on the reconstruction grid.
                    calc_dist(ngridx, ngridy, csize, sc.coorx, sc.coory, sc.indi,
                              sc.dist);

                    // Calculate simdata
                    calc_simdata(s, p, d, ngridx, ngridy, dt, dx, csize, sc.indi, sc.dist,
                                 recon,
                                 simdata);  // Output: simdata

                    ind_data        = d + p * dx + s * dt * dx;
                    prox1[ind_data] = (prox1[ind_data] + c * simdata[ind_data] * r -
                                       c * data[ind_data]) /
                                      (1 + c);

                    // Calculate dist*dist
                    sum_dist2 = 0.0f;
                    for(n = 0; n < csize - 1; n++)
                    {
                        sum_dist2 += sc.dist[n] * sc.dist[n];
                        sum_dist[sc.indi[n]] += sc.dist[n];
                    }

                    // adjoint Radon of the prox1 for further computations
                    // adjdata = R^*(prox1)
                    if(sum_dist2 != 0.0f)
                        for(n = 0; n < csize - 1; n++)
                            adjdata[ind_recon + sc.indi[n]] +=
                                r * prox1[ind_data] * sc.dist[n];
                }
            }

            // copy recon = update
            memcpy(&recon[ind_recon], &update[ind_recon],
                   ngridx * ngridy * sizeof(float));

            // backward step. update with the divergence of prox0 and the
            // adjoint of prox1 update = update-c*R^*(prox1)-c*div(prox0);
            for(iy = 0; iy < ngridy; iy++)
                for(ix = 0; ix < ngridx; ix++)
                {
                    update[ind_recon + iy * ngridx + ix] -=
                        c * adjdata[ind_recon + iy * ngridx + ix];
                    if(ix == 0)
                        update[ind_recon + iy * ngridx + ix] +=
                            c * prox0x[ind_recon + iy * ngridx + ix];
                    else
                        update[ind_recon + iy * ngridx + ix] +=
                            c * (prox0x[ind_recon + iy * ngridx + ix] -
                                 prox0x[ind_recon + iy * ngridx + ix - 1]);
                    if(iy == 0)
                        update[ind_recon + iy * ngridx + ix] +=
                            c * prox0y[ind_recon + iy * ngridx + ix];
                    else
                        update[ind_recon + iy * ngridx + ix] +=
                            c * (prox0y[ind_recon + iy * ngridx + ix] -
                                 prox0y[ind_recon + (iy - 1) * ngridx + ix]);
                }

            // update of recon
            // recon = 2*update - recon
            for(iy = 0; iy < ngridy; iy++)
                for(ix = 0; ix < ngridx; ix++)
                    recon[ind_recon + iy * ngridx + ix] =
                        2 * update[ind_recon + iy * ngridx + ix] -
                        recon[ind_recon + iy * ngridx + ix];
        }
    }

    // scale result
    for(s = 0; s < dy; s++)
    {
        ind_recon = s * ngridx * ngridy;
        for(iy = 0; iy < ngridy; iy++)
            for(ix = 0; ix < ngridx; ix++)
                recon[ind_recon + iy * ngridx + ix] *= r;
    }

    free(simdata);
    free(sum_dist);
    free(update);
    free(prox0x);
    free(prox0y);
    free(prox1);
    free(adjdata);
    recon_scratch_free(&sc);
}

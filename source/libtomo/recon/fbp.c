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

void
fbp(const float* data, int dy, int dt, int dx, const float* center, const float* theta,
    float* recon, int ngridx, int ngridy, const char* fname, const float* filter_par)
{
    (void) fname;
    (void) filter_par;

    if(dy <= 0 || dt <= 0 || dx <= 0 || ngridx <= 0 || ngridy <= 0)
        return;

    tomo_angle_table tbl;
    int              ok       = tomo_angle_table_init(&tbl, theta, dt, 0);
    double*          u0       = (double*) malloc((size_t) dt * sizeof(double));
    float*           tile_buf = (float*) malloc((size_t) TOMO_TILE_ELEMS * sizeof(float));

    assert(ok && u0 != NULL && tile_buf != NULL);
    (void) ok;

    const size_t plane_len  = (size_t) ngridx * (size_t) ngridy;
    const size_t sino_plane = (size_t) dt * (size_t) dx;

    int s = 0;
    while(s < dy)
    {
        const float cur_center = center[s];
        tomo_compute_u0(u0, &tbl, ngridx, ngridy, dt, dx, cur_center, 0);

        int s_end = s + 1;
        while(s_end < dy && center[s_end] == cur_center)
        {
            ++s_end;
        }

        int sb = s;
        while(sb + 4 <= s_end)
        {
            tomo_backproj_add_slices4_exact(data + (size_t) sb * sino_plane, sino_plane,
                                            dx, dt, &tbl, u0,
                                            recon + (size_t) sb * plane_len, plane_len,
                                            ngridx, ngridy, tile_buf);
            sb += 4;
        }
        if(sb + 2 <= s_end)
        {
            tomo_backproj_add_slices2_exact(data + (size_t) sb * sino_plane, sino_plane,
                                            dx, dt, &tbl, u0,
                                            recon + (size_t) sb * plane_len, plane_len,
                                            ngridx, ngridy, tile_buf);
            sb += 2;
        }
        if(sb < s_end)
        {
            tomo_backproj_add_slice_exact(data + (size_t) sb * sino_plane, 0, dx, 0, dt,
                                          NULL, &tbl, u0,
                                          recon + (size_t) sb * plane_len, ngridx, ngridy,
                                          tile_buf);
        }

        s = s_end;
    }

    free(tile_buf);
    free(u0);
    tomo_angle_table_free(&tbl);
}

#!/usr/bin/env python
# -*- coding: utf-8 -*-

# #########################################################################
# Copyright (c) 2015-2019, UChicago Argonne, LLC. All rights reserved.    #
#                                                                         #
# Copyright 2015-2019. UChicago Argonne, LLC. This software was produced  #
# under U.S. Government contract DE-AC02-06CH11357 for Argonne National   #
# Laboratory (ANL), which is operated by UChicago Argonne, LLC for the    #
# U.S. Department of Energy. The U.S. Government has rights to use,       #
# reproduce, and distribute this software.  NEITHER THE GOVERNMENT NOR    #
# UChicago Argonne, LLC MAKES ANY WARRANTY, EXPRESS OR IMPLIED, OR        #
# ASSUMES ANY LIABILITY FOR THE USE OF THIS SOFTWARE.  If software is     #
# modified to produce derivative works, such modified software should     #
# be clearly marked, so as not to confuse it with the version available   #
# from ANL.                                                               #
#                                                                         #
# Additionally, redistribution and use in source and binary forms, with   #
# or without modification, are permitted provided that the following      #
# conditions are met:                                                     #
#                                                                         #
#     * Redistributions of source code must retain the above copyright    #
#       notice, this list of conditions and the following disclaimer.     #
#                                                                         #
#     * Redistributions in binary form must reproduce the above copyright #
#       notice, this list of conditions and the following disclaimer in   #
#       the documentation and/or other materials provided with the        #
#       distribution.                                                     #
#                                                                         #
#     * Neither the name of UChicago Argonne, LLC, Argonne National       #
#       Laboratory, ANL, the U.S. Government, nor the names of its        #
#       contributors may be used to endorse or promote products derived   #
#       from this software without specific prior written permission.     #
#                                                                         #
# THIS SOFTWARE IS PROVIDED BY UChicago Argonne, LLC AND CONTRIBUTORS     #
# "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT       #
# LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS       #
# FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL UChicago     #
# Argonne, LLC OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,        #
# INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,    #
# BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;        #
# LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER        #
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT      #
# LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN       #
# ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE         #
# POSSIBILITY OF SUCH DAMAGE.                                             #
# #########################################################################

import unittest
from ..util import read_file, loop_dim
from tomopy.misc.morph import downsample, upsample, sino_360_to_180
import numpy as np
from numpy.testing import assert_array_almost_equal

__author__ = "Doga Gursoy"
__copyright__ = "Copyright (c) 2015, UChicago Argonne, LLC."
__docformat__ = 'restructuredtext en'


class MorphingTestCase(unittest.TestCase):
    def test_downsample(self):
        loop_dim(downsample, read_file('obj.npy'))

    def test_downsample_remainder(self):
        # Elements that do not fill a bin are ignored.
        data = np.random.random((9, 10, 11)).astype(np.float32)
        for level in (1, 2):
            size = 2**level
            for axis in range(3):
                moved = np.moveaxis(data, axis, -1)
                dim = moved.shape[-1] // size
                expected = moved[..., :dim * size].reshape(
                    moved.shape[:-1] + (dim, size)).mean(axis=-1)
                assert_array_almost_equal(
                    downsample(data, level=level, axis=axis),
                    np.moveaxis(expected, -1, axis))

    def test_upsample(self):
        loop_dim(upsample, read_file('obj.npy'))

    def test_sino_360_to_180(self):
        ltest_im = np.random.random((32, 32, 128)).astype(np.float32)
        ltest_im[16:, :, :32 ] = ltest_im[:16, :, :32][:,:,::-1]
        ltest = sino_360_to_180(ltest_im, 32, 'left')
        rtest_im = np.random.random((32, 32, 128)).astype(np.float32)
        rtest_im[16:, :, -32:] = rtest_im[:16, :, -32:][:,:,::-1]
        rtest = sino_360_to_180(rtest_im, 32, 'right')
        assert_array_almost_equal(
            ltest[:, :, -128:], ltest_im[:16, :, :])
        assert_array_almost_equal(
            ltest[:, :, :128], ltest_im[16:, :, :][:, :, ::-1])
        assert_array_almost_equal(
            rtest[:, :, :128], rtest_im[:16, :, :])
        assert_array_almost_equal(
            rtest[:, :, -128:], rtest_im[16:, :, :][:, :, ::-1])

#!/usr/bin/env python
# -*- coding: utf-8 -*-

# #########################################################################
# Copyright (c) 2015-2019, UChicago Argonne, LLC. All rights reserved.    #
# #########################################################################

"""Direct tests for tomopy.util.extern.recon helpers.

These exercise the Python-side FBP filter weight builder in isolation,
without going through the full C back-projection. A broken formula in
`_fbp_filter_weights` would be caught here immediately, independent of
whatever `recon(algorithm='fbp')` ends up producing after
back-projection. See #663.
"""

import numpy as np
import unittest
from numpy.testing import assert_allclose, assert_array_equal

from tomopy.util.extern.recon import _fbp_filter_weights


class FbpFilterWeightsTestCase(unittest.TestCase):

    def setUp(self):
        # 32 detector pixels -> padded length 64 -> 33 one-sided freq bins.
        self.dx = 32
        self.n_pad = 64
        self.n_bins = 33
        self.freqs = np.fft.rfftfreq(self.n_pad).astype(np.float32)
        self.default_par = np.array([0.5, 8], dtype=np.float32)

    def _call(self, name, par=None):
        if par is None:
            par = self.default_par
        return _fbp_filter_weights(self.dx, name, par)

    def test_pad_length_is_next_pow2_of_2dx(self):
        # 2 * dx == 64 already a power of two, so n_pad == 64.
        _, n = self._call('ramlak')
        self.assertEqual(n, self.n_pad)
        # dx = 33 -> 2*33 = 66 -> next pow2 = 128.
        _, n = _fbp_filter_weights(33, 'ramlak', self.default_par)
        self.assertEqual(n, 128)

    def test_weights_shape_and_dtype(self):
        w, _ = self._call('ramlak')
        self.assertEqual(w.shape, (self.n_bins,))
        self.assertEqual(w.dtype, np.float32)

    def test_none_is_all_ones(self):
        w, _ = self._call('none')
        assert_array_equal(w, np.ones(self.n_bins, dtype=np.float32))

    def test_ramlak_is_abs_2_times_freqs(self):
        w, _ = self._call('ramlak')
        expected = np.abs(2.0 * self.freqs).astype(np.float32)
        assert_allclose(w, expected, rtol=1e-6)

    def test_shepp_has_zero_at_dc(self):
        # shepp = |2x| * sinc(pi x) / (pi x); x=0 divides by zero so we
        # explicitly return 0 at DC. Check that, and that the first
        # non-DC bin is finite and positive.
        w, _ = self._call('shepp')
        self.assertEqual(w[0], 0.0)
        self.assertTrue(np.isfinite(w[1:]).all())
        self.assertGreater(w[1], 0.0)

    def test_cosine_matches_closed_form(self):
        w, _ = self._call('cosine')
        expected = (np.abs(2.0 * self.freqs) * np.cos(np.pi * self.freqs)).astype(np.float32)
        assert_allclose(w, expected, rtol=1e-6)

    def test_parzen_clipped_below_zero(self):
        # parzen = |2x| * max(1 - |x|/par0, 0)**3 ; our implementation
        # clips the base to [0, inf) so no negatives are cubed into
        # positives. Verify no negative outputs anywhere.
        w, _ = self._call('parzen')
        self.assertTrue((w >= 0).all())

    def test_butterworth_uses_par(self):
        # butterworth = |2x| / (1 + (x / par0)^(2*par1))
        # With par0=0.5 (default), at x=0.5 denominator should be 2.
        par = np.array([0.5, 8], dtype=np.float32)
        w, _ = self._call('butterworth', par=par)
        # Index of freq = 0.5 is the last bin.
        self.assertAlmostEqual(float(w[-1]), 1.0 / 2.0, places=5)

    def test_unknown_name_falls_back_to_shepp(self):
        # Mirrors get_filter() in include/libtomo/filters.h.
        w_unknown, _ = self._call('not-a-real-filter')
        w_shepp, _ = self._call('shepp')
        assert_array_equal(w_unknown, w_shepp)

    def test_filter_name_accepts_bytes(self):
        # The C wrapper hands us the name as bytes (via c_char_p).
        w_bytes, _ = self._call(b'ramlak')
        w_str, _ = self._call('ramlak')
        assert_array_equal(w_bytes, w_str)

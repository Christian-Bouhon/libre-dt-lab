/*
    This file is part of darktable,
    Copyright (C) 2026 the darktable team / Libre DT-lab

    darktable is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    darktable is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with darktable.  If not, see <http://www.gnu.org/licenses/>.
*/
/*
 * cmocka unit tests for the automatic parameter estimator of iop/3dcf.c
 *
 * The .c is included directly (same pattern as test_filmicrgb.c) so that the
 * static auto_adjust_3dcf_params() can be exercised without a module instance,
 * a pipeline or a GUI.
 *
 * Two kinds of tests live here:
 *
 *  - test_manual_* / test_batch_reference: freeze the estimator output so that
 *    any change of the automatic parameters is caught. These numbers were
 *    recorded from the released 1.1.9 behaviour.
 *  - test_manual_clamped_regime: when the estimator needs more than the +/-2 EV
 *    slider bound, the pivot must anchor on the grey the module actually
 *    produces (scene grey shifted by the *clamped* exposure), not on the 0.18
 *    target the uncut shift would have reached.
 */

#include <math.h>
#include <setjmp.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <cmocka.h>

#include "iop/3dcf.c"

#define T_WIDTH  64
#define T_HEIGHT 64

/* A flat patch with equal Rec.2020 D50 RGB channels of value y has a
   luminance of exactly y: the Y row of the working-space matrix sums to 1. */
static float *_t_flat(const float y)
{
  const size_t pixels = (size_t)T_WIDTH * (size_t)T_HEIGHT;
  float *buf = calloc(pixels * 3, sizeof(float));
  assert_non_null(buf);
  for(size_t i = 0; i < pixels; i++)
  {
    buf[3 * i + 0] = y;
    buf[3 * i + 1] = y;
    buf[3 * i + 2] = y;
  }
  return buf;
}

/* Half the pixels at y*2^-spread, half at y*2^+spread: the mean stays y and
   the spread is deterministic, so the contrast estimate is not saturated by a
   zero standard deviation. */
static float *_t_textured(const float y, const float spread_ev)
{
  const size_t pixels = (size_t)T_WIDTH * (size_t)T_HEIGHT;
  float *buf = calloc(pixels * 3, sizeof(float));
  assert_non_null(buf);
  const float lo = y * exp2f(-spread_ev);
  const float hi = y * exp2f(spread_ev);
  for(size_t i = 0; i < pixels; i++)
  {
    const float v = (i % 2) ? hi : lo;
    buf[3 * i + 0] = v;
    buf[3 * i + 1] = v;
    buf[3 * i + 2] = v;
  }
  return buf;
}

static dt_iop_3dcf_params_t _t_auto(const float *buf, const float upstream_ev)
{
  dt_iop_3dcf_params_t params;
  memset(&params, 0, sizeof(params));
  params.contrast = 2.25f; /* module default, the estimator's starting point */
  auto_adjust_3dcf_params(buf, T_WIDTH, T_HEIGHT, 3, &params,
                          DT_ST_AUTO_NEUTRAL, 0.0f, upstream_ev);
  return params;
}

/* Not an assertion: prints the estimator output on a luminance sweep so the
   numbers can be compared across code variants and against real images.
   Run the ctest binary with DT_TEST_3DCF_DUMP=1 to see it. */
static void test_dump_sweep(void **state)
{
  (void)state;
  if(!getenv("DT_TEST_3DCF_DUMP")) return;

  const float greys[] = { 1.0f, 0.90f, 0.72f, 0.30f, 0.18f, 0.12f,
                          0.06f, 0.045f, 0.02f, 0.005f };
  const char *path[] = { "manual", "batch" };
  const float upstream[] = { NAN, 0.5f };

  for(int texture = 0; texture < 2; texture++)
  {
    for(int p = 0; p < 2; p++)
    {
      printf("--- %s, %s (upstream_ev=%s) ---\n",
             texture ? "textured +/-2EV" : "flat", path[p],
             p ? "0.5" : "NAN");
      printf("%8s %10s %10s %10s %10s %10s %10s\n",
             "grey", "in_exp", "contrast", "peak", "pivot", "toe", "shoulder");
      for(size_t i = 0; i < sizeof(greys) / sizeof(greys[0]); i++)
      {
        float *buf = texture ? _t_textured(greys[i], 2.0f) : _t_flat(greys[i]);
        const dt_iop_3dcf_params_t p1 = _t_auto(buf, upstream[p]);
        free(buf);
        printf("%8.4f %10.5f %10.5f %10.4f %10.5f %10.5f %10.5f\n",
               greys[i], p1.input_exposure, p1.contrast, p1.peak_luminance,
               p1.contrast_pivot, p1.toe_power, p1.shoulder_power);
      }
    }
  }
}

static void _t_assert_same(const dt_iop_3dcf_params_t *got,
                           const dt_iop_3dcf_params_t *ref)
{
  assert_float_equal(got->input_exposure, ref->input_exposure, 1e-5);
  assert_float_equal(got->contrast, ref->contrast, 1e-5);
  assert_float_equal(got->peak_luminance, ref->peak_luminance, 1e-4);
  assert_float_equal(got->contrast_pivot, ref->contrast_pivot, 1e-5);
  assert_float_equal(got->toe_power, ref->toe_power, 1e-5);
  assert_float_equal(got->shoulder_power, ref->shoulder_power, 1e-5);
}

/* 1.1.9 reference, manual path (no upstream exposure), shift inside +/-2 EV.
   These must never move: the module is considered stable. */
static void test_manual_reference(void **state)
{
  (void)state;
  static const dt_iop_3dcf_params_t ref[] = {
    /* grey 0.30 */ { .input_exposure = -0.72881f, .contrast = 3.10000f,
                      .peak_luminance = 0.0f, .contrast_pivot = 0.59556f,
                      .toe_power = 1.24154f, .shoulder_power = 1.08000f },
    /* grey 0.18 */ { .input_exposure = -0.00811f, .contrast = 3.10000f,
                      .peak_luminance = 0.0f, .contrast_pivot = 0.59556f,
                      .toe_power = 1.08000f, .shoulder_power = 0.91846f },
    /* grey 0.12 */ { .input_exposure =  0.58955f, .contrast = 3.10000f,
                      .peak_luminance = 0.0f, .contrast_pivot = 0.59556f,
                      .toe_power = 1.24154f, .shoulder_power = 1.08000f },
  };
  const float greys[] = { 0.30f, 0.18f, 0.12f };

  for(int i = 0; i < 3; i++)
  {
    float *buf = _t_flat(greys[i]);
    const dt_iop_3dcf_params_t got = _t_auto(buf, NAN);
    free(buf);
    _t_assert_same(&got, &ref[i]);
  }
}

/* 1.1.9 reference, batch path (upstream exposure finite). */
static void test_batch_reference(void **state)
{
  (void)state;
  static const dt_iop_3dcf_params_t ref[] = {
    /* grey 0.18 */ { .input_exposure = 0.49189f, .contrast = 3.10000f,
                      .peak_luminance = 0.0f, .contrast_pivot = 0.51859f,
                      .toe_power = 1.08000f, .shoulder_power = 0.91846f },
    /* grey 0.02, clamped */ { .input_exposure = 2.00000f, .contrast = 3.10000f,
                               .peak_luminance = 0.0f, .contrast_pivot = 0.74760f,
                               .toe_power = 1.24154f, .shoulder_power = 1.08000f },
  };
  const float greys[] = { 0.18f, 0.02f };

  for(int i = 0; i < 2; i++)
  {
    float *buf = _t_flat(greys[i]);
    const dt_iop_3dcf_params_t got = _t_auto(buf, 0.5f);
    free(buf);
    _t_assert_same(&got, &ref[i]);
  }
}

/* When the estimator needs more than the +/-2 EV slider bound, the slider is
   capped, so the module produces scene_grey * 2^2 instead of scene_grey *
   2^shift. The pivot must anchor on that produced grey: anchoring it on 0.18
   places the S-curve where the subject never lands. */
static void test_manual_clamped_regime(void **state)
{
  (void)state;
  float *buf = _t_flat(0.02f); /* needs +3.17 EV, the slider can give +2 */
  const dt_iop_3dcf_params_t got = _t_auto(buf, NAN);
  free(buf);

  /* the slider bound is respected */
  assert_float_equal(got.input_exposure, 2.0f, 1e-6);

  /* the produced grey is 0.02 * 2^2 = 0.08, well below 0.18, so the pivot has
     to move up. 0.59556 is the value the uncut 0.18 anchor produces. */
  assert_true(got.contrast_pivot > 0.70f);
  assert_true(got.contrast_pivot < 0.85f);
}

/* Non-finite luminances must not leak into the parameters. */
static void test_non_finite_input(void **state)
{
  (void)state;
  float *buf = _t_flat(0.1f);
  buf[0] = NAN;
  buf[7] = INFINITY;
  buf[11] = -INFINITY;
  const dt_iop_3dcf_params_t got = _t_auto(buf, NAN);
  free(buf);

  assert_true(isfinite(got.input_exposure));
  assert_true(isfinite(got.contrast));
  assert_true(isfinite(got.peak_luminance));
  assert_true(isfinite(got.contrast_pivot));
  assert_true(isfinite(got.toe_power));
  assert_true(isfinite(got.shoulder_power));
}

int main(void)
{
  const struct CMUnitTest tests[] = {
    cmocka_unit_test(test_dump_sweep),
    cmocka_unit_test(test_manual_reference),
    cmocka_unit_test(test_batch_reference),
    cmocka_unit_test(test_manual_clamped_regime),
    cmocka_unit_test(test_non_finite_input),
  };

  return cmocka_run_group_tests(tests, NULL, NULL);
}

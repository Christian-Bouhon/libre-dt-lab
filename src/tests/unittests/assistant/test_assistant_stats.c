/*
    This file is part of darktable,
    Copyright (C) 2026 darktable developers.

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

#include <math.h>
#include <setjmp.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include <cmocka.h>
#include <json-glib/json-glib.h>

#include "common/assistant/assistant_stats.h"

static void test_white_is_preserved(void **state)
{
  (void)state;
  const float in[3] = { 1.0f, 1.0f, 1.0f };
  float out[3] = { 0.0f, 0.0f, 0.0f };
  dt_assistant_rec2020_to_linear_srgb(in, out);
  for(int c = 0; c < 3; c++)
    assert_true(fabsf(out[c] - 1.0f) < 1e-5f);
}

static void test_gray_is_preserved(void **state)
{
  (void)state;
  const float in[3] = { 0.5f, 0.5f, 0.5f };
  float out[3] = { 0.0f, 0.0f, 0.0f };
  dt_assistant_rec2020_to_linear_srgb(in, out);
  for(int c = 0; c < 3; c++)
    assert_true(fabsf(out[c] - 0.5f) < 1e-5f);
}

static void test_rec2020_primaries_are_converted(void **state)
{
  (void)state;
  const float green[3] = { 0.0f, 1.0f, 0.0f };
  float out[3] = { 0.0f, 0.0f, 0.0f };
  dt_assistant_rec2020_to_linear_srgb(green, out);

  // Rec.2020 green lies outside the sRGB gamut: the conversion must produce
  // negative red/blue components instead of being treated as sRGB already.
  assert_true(out[0] < -0.5f);
  assert_true(out[1] > 1.1f);
  assert_true(out[2] < 0.0f);
}

typedef struct
{
  JsonParser *parser;
  JsonObject *object;
} stats_json_t;

static stats_json_t _stats_from_pixels(float *pixels,
                                       const int width,
                                       const int height,
                                       const float bias)
{
  char *json
    = dt_assistant_stats_from_pixels(pixels, width, height, bias, NULL);
  assert_non_null(json);

  JsonParser *parser = json_parser_new();
  assert_true(json_parser_load_from_data(parser, json, -1, NULL));
  g_free(json);

  JsonNode *root = json_parser_get_root(parser);
  assert_non_null(root);
  assert_true(JSON_NODE_HOLDS_OBJECT(root));
  const stats_json_t result = { parser, json_node_get_object(root) };
  return result;
}

static void _stats_free(stats_json_t stats)
{
  g_object_unref(stats.parser);
}

static float *_uniform_pixels(const float r,
                              const float g,
                              const float b,
                              const int width,
                              const int height)
{
  const size_t total = (size_t)width * (size_t)height;
  float *pixels = g_new(float, total * 4);
  for(size_t i = 0; i < total; i++)
  {
    pixels[i * 4 + 0] = r;
    pixels[i * 4 + 1] = g;
    pixels[i * 4 + 2] = b;
    pixels[i * 4 + 3] = 1.0f;
  }
  return pixels;
}

static gboolean _hints_contain(JsonObject *object, const char *needle)
{
  JsonArray *hints = json_object_get_array_member(object, "hints");
  if(!hints) return FALSE;
  for(guint i = 0; i < json_array_get_length(hints); i++)
  {
    const char *hint = json_array_get_string_element(hints, i);
    if(hint && strstr(hint, needle)) return TRUE;
  }
  return FALSE;
}

static void test_uniform_gray_stats(void **state)
{
  (void)state;
  float *pixels = _uniform_pixels(0.05f, 0.05f, 0.05f, 8, 8);
  const stats_json_t stats = _stats_from_pixels(pixels, 8, 8, 0.0f);
  g_free(pixels);

  assert_string_equal(json_object_get_string_member(stats.object,
                                                    "color_space"),
                      "sRGB/Rec.709 (converted from linear Rec.2020)");

  // 0.05 linear is about 0.248 in sRGB.
  const double p50 = json_object_get_double_member(stats.object, "luma_p50");
  assert_true(p50 > 0.20 && p50 < 0.30);
  assert_true(fabs(json_object_get_double_member(stats.object,
                                                 "saturation_mean")) < 1e-6);
  assert_true(fabs(json_object_get_double_member(stats.object,
                                                 "color_cast_rb")) < 1e-6);
  assert_true(fabs(json_object_get_double_member(stats.object,
                                                 "suggested_exposure_ev")) < 1e-6);
  assert_true(json_object_get_double_member(stats.object, "clip_high_pct") < 1e-6);
  _stats_free(stats);
}

static void test_mixed_color_stats(void **state)
{
  (void)state;
  const int width = 16;
  const int height = 16;
  const size_t total = (size_t)width * (size_t)height;
  float *pixels = g_new(float, total * 4);
  for(size_t i = 0; i < total; i++)
  {
    const gboolean colorful = i >= total / 2;
    pixels[i * 4 + 0] = colorful ? 0.5f : 0.05f;
    pixels[i * 4 + 1] = 0.05f;
    pixels[i * 4 + 2] = 0.05f;
    pixels[i * 4 + 3] = 1.0f;
  }

  const stats_json_t stats = _stats_from_pixels(pixels, width, height, 0.0f);
  g_free(pixels);

  assert_true(json_object_get_double_member(stats.object, "saturation_mean") > 0.3);
  assert_true(json_object_get_double_member(stats.object, "color_cast_rb") > 0.1);
  assert_true(_hints_contain(stats.object, "warm color cast"));
  _stats_free(stats);
}

static void test_highlight_clipping_stats(void **state)
{
  (void)state;
  float *pixels = _uniform_pixels(1.0f, 1.0f, 1.0f, 8, 8);
  const stats_json_t stats = _stats_from_pixels(pixels, 8, 8, 0.0f);
  g_free(pixels);

  assert_true(json_object_get_double_member(stats.object, "clip_high_pct") > 99.0);
  assert_true(json_object_get_double_member(stats.object,
                                            "suggested_exposure_ev") <= -0.5);
  assert_true(_hints_contain(stats.object, "highlights are clipping"));
  _stats_free(stats);
}

static void test_positive_bias_skipped_on_clipping(void **state)
{
  (void)state;
  float *pixels = _uniform_pixels(1.0f, 1.0f, 1.0f, 8, 8);
  const stats_json_t stats = _stats_from_pixels(pixels, 8, 8, 1.0f);
  g_free(pixels);

  assert_true(fabs(json_object_get_double_member(stats.object,
                                                 "exposure_bias_ev") - 1.0) < 1e-6);
  assert_true(fabs(json_object_get_double_member(stats.object,
                                                 "exposure_bias_applied_ev")) < 1e-6);
  assert_true(_hints_contain(stats.object,
                             "positive exposure bias skipped"));
  _stats_free(stats);
}

static void test_dark_image_stats(void **state)
{
  (void)state;
  float *pixels = _uniform_pixels(0.005f, 0.005f, 0.005f, 8, 8);
  const stats_json_t stats = _stats_from_pixels(pixels, 8, 8, 0.0f);
  g_free(pixels);

  assert_true(json_object_get_double_member(stats.object, "luma_p50") < 0.12);
  assert_true(json_object_get_double_member(stats.object,
                                            "suggested_exposure_ev") >= 0.5);
  assert_true(_hints_contain(stats.object, "image is dark"));
  _stats_free(stats);
}

static void test_subject_shadow_stats(void **state)
{
  (void)state;
  const int width = 20;
  const int height = 20;
  float *pixels = _uniform_pixels(1.0f, 1.0f, 1.0f, width, height);

  // a small dark subject inside a white studio background: 9 dark pixels and
  // 16 midtone pixels, all in the central 15-85% box. The dark area is below
  // 5% of the frame, so the global p5 stays in the midtones while the subject
  // mask still sees the crushed shadows.
  for(int y = 9; y <= 11; y++)
    for(int x = 9; x <= 11; x++)
      for(int c = 0; c < 3; c++)
        pixels[((size_t)y * width + x) * 4 + c] = 0.002f;

  for(int y = 8; y <= 12; y++)
    for(int x = 8; x <= 12; x++)
    {
      if(y >= 9 && y <= 11 && x >= 9 && x <= 11) continue;
      for(int c = 0; c < 3; c++)
        pixels[((size_t)y * width + x) * 4 + c] = 0.3f;
    }

  const stats_json_t stats = _stats_from_pixels(pixels, width, height, 0.0f);
  g_free(pixels);

  assert_true(json_object_get_double_member(stats.object, "subject_pct") > 5.0);
  assert_true(json_object_get_double_member(stats.object, "subject_p10") < 0.08);
  assert_true(json_object_get_double_member(stats.object, "luma_p5") > 0.02);
  assert_true(_hints_contain(stats.object, "subject shadows are crushed"));
  _stats_free(stats);
}

static void test_exposure_fields(void **state)
{
  (void)state;
  float bias = -1.0f;
  float suggested = -1.0f;
  assert_true(dt_assistant_stats_get_exposure(
    "{\"exposure_bias_applied_ev\":0.3,"
    "\"suggested_exposure_ev\":0.8}", &bias, &suggested));
  assert_float_equal(bias, 0.3f, 1e-5f);
  assert_float_equal(suggested, 0.8f, 1e-5f);

  assert_false(dt_assistant_stats_get_exposure("not json", &bias, &suggested));
  assert_false(dt_assistant_stats_get_exposure("{}", &bias, &suggested));
  assert_false(dt_assistant_stats_get_exposure(NULL, &bias, &suggested));
}

static void test_non_finite_pixels(void **state)
{
  (void)state;
  // Broken GPU kernels or uninitialised buffers can hand over NaN and
  // infinite pixels. They must be neutralised, not propagated into the JSON
  // that the assistant sends to the model.
  float *pixels = _uniform_pixels(0.05f, 0.05f, 0.05f, 8, 8);
  for(int i = 0; i < 6; i++)
  {
    pixels[i * 4 + 0] = NAN;
    pixels[i * 4 + 1] = NAN;
    pixels[i * 4 + 2] = NAN;
  }
  for(int i = 6; i < 12; i++)
  {
    pixels[i * 4 + 0] = INFINITY;
    pixels[i * 4 + 1] = -INFINITY;
    pixels[i * 4 + 2] = INFINITY;
  }

  const stats_json_t stats = _stats_from_pixels(pixels, 8, 8, 0.0f);
  g_free(pixels);

  GList *members = json_object_get_members(stats.object);
  guint checked = 0;
  for(GList *l = members; l; l = g_list_next(l))
  {
    JsonNode *node = json_object_get_member(stats.object, l->data);
    if(!node) continue;
    const GType type = json_node_get_value_type(node);
    if(type != G_TYPE_DOUBLE && type != G_TYPE_INT64) continue;
    assert_true(isfinite(json_node_get_double(node)));
    checked++;
  }
  g_list_free(members);
  assert_true(checked > 5);
  _stats_free(stats);
}

int main(int argc, char *argv[])
{
  (void)argc;
  (void)argv;
  const struct CMUnitTest tests[] = {
    cmocka_unit_test(test_white_is_preserved),
    cmocka_unit_test(test_gray_is_preserved),
    cmocka_unit_test(test_rec2020_primaries_are_converted),
    cmocka_unit_test(test_uniform_gray_stats),
    cmocka_unit_test(test_mixed_color_stats),
    cmocka_unit_test(test_highlight_clipping_stats),
    cmocka_unit_test(test_positive_bias_skipped_on_clipping),
    cmocka_unit_test(test_dark_image_stats),
    cmocka_unit_test(test_subject_shadow_stats),
    cmocka_unit_test(test_exposure_fields),
    cmocka_unit_test(test_non_finite_pixels),
  };

  return cmocka_run_group_tests(tests, NULL, NULL);
}

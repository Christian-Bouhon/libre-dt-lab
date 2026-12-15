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

#include "common/assistant/assistant_series.h"

static GPtrArray *_items_new(void)
{
  return g_ptr_array_new_with_free_func(dt_assistant_series_item_free);
}

static void _add(GPtrArray *items, const dt_imgid_t imgid, const int minutes,
                 const char *camera, const char *lens, const int iso,
                 const float luma)
{
  dt_assistant_series_item_t *item = dt_assistant_series_item_new(imgid);
  item->timestamp = (gint64)minutes * 60LL * G_USEC_PER_SEC;
  item->has_timestamp = TRUE;
  g_free(item->camera);
  g_free(item->lens);
  item->camera = g_strdup(camera);
  item->lens = g_strdup(lens);
  item->iso = iso;
  item->luma_p50 = luma;
  g_ptr_array_add(items, item);
}

static void test_single_group(void **state)
{
  (void)state;
  GPtrArray *items = _items_new();
  _add(items, 1, 0, "Canon EOS R5", "RF 24-70", 100, 0.45f);
  _add(items, 2, 5, "Canon EOS R5", "RF 24-70", 100, 0.50f);
  _add(items, 3, 10, "Canon EOS R5", "RF 24-70", 100, 0.40f);

  char *error = NULL;
  GPtrArray *groups = dt_assistant_series_group(items, &error);
  assert_null(error);
  assert_int_equal(groups->len, 1);

  const dt_assistant_series_group_t *group = g_ptr_array_index(groups, 0);
  assert_int_equal(group->items->len, 3);
  assert_int_equal(group->reference, 1); // luma 0.45 is the median
  assert_int_equal(group->start, 0);
  assert_int_equal(group->end, 10LL * 60LL * G_USEC_PER_SEC);

  g_ptr_array_free(groups, TRUE);
  g_ptr_array_free(items, TRUE);
}

static void test_time_gap(void **state)
{
  (void)state;
  GPtrArray *items = _items_new();
  _add(items, 1, 0, "Canon EOS R5", "RF 24-70", 100, 0.45f);
  _add(items, 2, 30, "Canon EOS R5", "RF 24-70", 100, 0.45f);

  GPtrArray *groups = dt_assistant_series_group(items, NULL);
  assert_int_equal(groups->len, 2);
  g_ptr_array_free(groups, TRUE);
  g_ptr_array_free(items, TRUE);
}

static void test_camera_lens_iso(void **state)
{
  (void)state;
  GPtrArray *items = _items_new();
  _add(items, 1, 0, "Canon EOS R5", "RF 24-70", 100, 0.45f);
  _add(items, 2, 1, "Nikon Z8", "RF 24-70", 100, 0.45f);
  _add(items, 3, 2, "Canon EOS R5", "RF 70-200", 100, 0.45f);
  _add(items, 4, 3, "Canon EOS R5", "RF 24-70", 400, 0.45f);

  GPtrArray *groups = dt_assistant_series_group(items, NULL);
  assert_int_equal(groups->len, 4);
  g_ptr_array_free(groups, TRUE);
  g_ptr_array_free(items, TRUE);
}

static void test_luma_gap(void **state)
{
  (void)state;
  GPtrArray *items = _items_new();
  _add(items, 1, 0, "Canon EOS R5", "RF 24-70", 100, 0.20f);
  _add(items, 2, 1, "Canon EOS R5", "RF 24-70", 100, 0.50f);

  GPtrArray *groups = dt_assistant_series_group(items, NULL);
  assert_int_equal(groups->len, 2);
  g_ptr_array_free(groups, TRUE);
  g_ptr_array_free(items, TRUE);
}

static void test_empty(void **state)
{
  (void)state;
  GPtrArray *groups = dt_assistant_series_group(NULL, NULL);
  assert_non_null(groups);
  assert_int_equal(groups->len, 0);
  g_ptr_array_free(groups, TRUE);
}

static gboolean _find_value(const char *json, const char *operation,
                            const char *param, double *value)
{
  JsonParser *parser = json_parser_new();
  if(!json_parser_load_from_data(parser, json, -1, NULL))
  {
    g_object_unref(parser);
    return FALSE;
  }

  gboolean found = FALSE;
  JsonNode *root = json_parser_get_root(parser);
  if(root && JSON_NODE_HOLDS_OBJECT(root))
  {
    JsonObject *object = json_node_get_object(root);
    if(json_object_has_member(object, "changes"))
    {
      JsonArray *changes = json_object_get_array_member(object, "changes");
      for(guint i = 0; i < json_array_get_length(changes); i++)
      {
        JsonObject *change = json_array_get_object_element(changes, i);
        if(change
           && !g_strcmp0(json_object_get_string_member(change, "operation"),
                         operation)
           && !g_strcmp0(json_object_get_string_member(change, "param"), param))
        {
          if(value) *value = json_object_get_double_member(change, "value");
          found = TRUE;
          break;
        }
      }
    }
  }
  g_object_unref(parser);
  return found;
}

static void test_offsets(void **state)
{
  (void)state;
  const char *base
    = "{\"summary\":\"group\",\"changes\":["
      "{\"operation\":\"exposure\",\"param\":\"exposure\",\"value\":0.4},"
      "{\"operation\":\"toneequal\",\"param\":\"highlights\",\"value\":-0.2},"
      "{\"operation\":\"toneequal\",\"param\":\"shadows\",\"value\":0.2}]}";
  const char *reference
    = "{\"suggested_exposure_ev\":0.1,\"clip_high_pct\":0.0,"
      "\"luma_p5\":0.10}";
  const char *image
    = "{\"suggested_exposure_ev\":0.4,\"clip_high_pct\":2.0,"
      "\"luma_p5\":0.02}";

  char *error = NULL;
  char *json = dt_assistant_series_offset_json(base, image, reference, &error);
  assert_non_null(json);
  assert_null(error);

  double value = 0.0;
  // The image already clips 2 % of its pixels, so the positive exposure offset
  // is refused: the group value stays untouched.
  assert_true(_find_value(json, "exposure", "exposure", &value));
  assert_true(fabs(value - 0.4) < 1e-5);
  assert_true(_find_value(json, "toneequal", "highlights", &value));
  assert_true(fabs(value - (-0.35)) < 1e-5);
  assert_true(_find_value(json, "toneequal", "shadows", &value));
  assert_true(fabs(value - 0.24) < 1e-5);

  g_free(json);
}

static void test_offsets_cap(void **state)
{
  (void)state;
  const char *base
    = "{\"changes\":[{\"operation\":\"exposure\",\"param\":\"exposure\","
      "\"value\":0.4}]}";
  const char *reference = "{\"suggested_exposure_ev\":0.0}";
  const char *image = "{\"suggested_exposure_ev\":2.0}";

  char *json = dt_assistant_series_offset_json(base, image, reference, NULL);
  assert_non_null(json);
  double value = 0.0;
  assert_true(_find_value(json, "exposure", "exposure", &value));
  assert_true(fabs(value - 0.7) < 1e-5); // capped at +0.3
  g_free(json);
}

static void test_offsets_no_positive_when_clipping(void **state)
{
  (void)state;
  const char *base
    = "{\"changes\":[{\"operation\":\"exposure\",\"param\":\"exposure\","
      "\"value\":0.4}]}";
  const char *reference = "{\"suggested_exposure_ev\":0.0}";

  // Above either clipping threshold, a positive offset is refused.
  const char *by_pct
    = "{\"suggested_exposure_ev\":1.0,\"clip_high_pct\":0.6}";
  const char *by_p99
    = "{\"suggested_exposure_ev\":1.0,\"clip_high_pct\":0.0,"
      "\"luma_p99\":0.996}";
  // Exactly at the thresholds, and just below them, the image is still safe.
  const char *at_threshold
    = "{\"suggested_exposure_ev\":1.0,\"clip_high_pct\":0.5,"
      "\"luma_p99\":0.995}";
  // A negative offset darkens, which never adds clipping.
  const char *darker
    = "{\"suggested_exposure_ev\":-1.0,\"clip_high_pct\":3.0}";

  double value = 0.0;
  char *json = dt_assistant_series_offset_json(base, by_pct, reference, NULL);
  assert_true(_find_value(json, "exposure", "exposure", &value));
  assert_true(fabs(value - 0.4) < 1e-5);
  g_free(json);

  json = dt_assistant_series_offset_json(base, by_p99, reference, NULL);
  assert_true(_find_value(json, "exposure", "exposure", &value));
  assert_true(fabs(value - 0.4) < 1e-5);
  g_free(json);

  json = dt_assistant_series_offset_json(base, at_threshold, reference, NULL);
  assert_true(_find_value(json, "exposure", "exposure", &value));
  assert_true(fabs(value - 0.7) < 1e-5); // capped at +0.3, not refused
  g_free(json);

  json = dt_assistant_series_offset_json(base, darker, reference, NULL);
  assert_true(_find_value(json, "exposure", "exposure", &value));
  assert_true(fabs(value - 0.1) < 1e-5); // capped at -0.3
  g_free(json);
}

static void test_rebase(void **state)
{
  (void)state;
  const char *plan
    = "{\"changes\":["
      "{\"operation\":\"exposure\",\"param\":\"exposure\","
      "\"value\":0.4},"
      "{\"operation\":\"toneequal\",\"param\":\"highlights\","
      "\"value\":-0.2}]}";
  // The reference sat at 0.2 EV and -0.10 of highlights, so the group intent
  // is +0.2 EV and -0.10 of highlights.
  const char *reference_current
    = "{\"exposure|exposure\":0.2,\"toneequal|highlights\":-0.10}";
  // The target image sits at -0.5 EV and 0.0 of highlights.
  const char *image_current
    = "{\"exposure|exposure\":-0.5,\"toneequal|highlights\":0.0}";

  char *error = NULL;
  char *json = dt_assistant_series_rebase_json(plan, reference_current,
                                              image_current, &error);
  assert_non_null(json);
  assert_null(error);

  double value = 0.0;
  assert_true(_find_value(json, "exposure", "exposure", &value));
  assert_true(fabs(value - (-0.3)) < 1e-5); // -0.5 + 0.2
  assert_true(_find_value(json, "toneequal", "highlights", &value));
  assert_true(fabs(value - (-0.10)) < 1e-5); // 0.0 + (-0.10)
  g_free(json);

  // The reference itself keeps the group values: both bases are the same.
  json = dt_assistant_series_rebase_json(plan, reference_current,
                                        reference_current, NULL);
  assert_non_null(json);
  assert_true(_find_value(json, "exposure", "exposure", &value));
  assert_true(fabs(value - 0.4) < 1e-5);
  assert_true(_find_value(json, "toneequal", "highlights", &value));
  assert_true(fabs(value - (-0.2)) < 1e-5);
  g_free(json);
}

static void test_rebase_without_current(void **state)
{
  (void)state;
  const char *plan
    = "{\"changes\":[{\"operation\":\"exposure\",\"param\":\"exposure\","
      "\"value\":0.4}]}";
  const char *reference_current = "{\"exposure|exposure\":0.2}";
  const char *image_current = "{\"exposure|exposure\":-0.5}";

  double value = 0.0;
  // No maps at all: the absolute value is kept, the caller clamps it.
  char *json = dt_assistant_series_rebase_json(plan, NULL, NULL, NULL);
  assert_non_null(json);
  assert_true(_find_value(json, "exposure", "exposure", &value));
  assert_true(fabs(value - 0.4) < 1e-5);
  g_free(json);

  // Only one side known: the intent cannot be read, so nothing moves either.
  json = dt_assistant_series_rebase_json(plan, reference_current, NULL, NULL);
  assert_non_null(json);
  assert_true(_find_value(json, "exposure", "exposure", &value));
  assert_true(fabs(value - 0.4) < 1e-5);
  g_free(json);

  json = dt_assistant_series_rebase_json(plan, NULL, image_current, NULL);
  assert_non_null(json);
  assert_true(_find_value(json, "exposure", "exposure", &value));
  assert_true(fabs(value - 0.4) < 1e-5);
  g_free(json);

  // A parameter absent from the maps keeps the group value.
  const char *partial = "{\"exposure|exposure\":0.2}";
  const char *other
    = "{\"changes\":[{\"operation\":\"toneequal\",\"param\":\"shadows\","
      "\"value\":0.3}]}";
  json = dt_assistant_series_rebase_json(other, partial, partial, NULL);
  assert_non_null(json);
  assert_true(_find_value(json, "toneequal", "shadows", &value));
  assert_true(fabs(value - 0.3) < 1e-5);
  g_free(json);
}

static void test_rebase_invalid(void **state)
{
  (void)state;
  char *error = NULL;
  char *json = dt_assistant_series_rebase_json("{", "{}", "{}", &error);
  assert_null(json);
  assert_non_null(error);
  g_free(error);

  error = NULL;
  json = dt_assistant_series_rebase_json("[]", "{}", "{}", &error);
  assert_null(json);
  assert_non_null(error);
  g_free(error);
}

static void test_offsets_without_stats(void **state)
{
  (void)state;
  const char *base
    = "{\"changes\":[{\"operation\":\"exposure\",\"param\":\"exposure\","
      "\"value\":0.4}]}";

  char *json = dt_assistant_series_offset_json(base, NULL, NULL, NULL);
  assert_non_null(json);
  double value = 0.0;
  assert_true(_find_value(json, "exposure", "exposure", &value));
  assert_true(fabs(value - 0.4) < 1e-5);
  g_free(json);
}

static void test_offsets_invalid(void **state)
{
  (void)state;
  char *error = NULL;
  char *json = dt_assistant_series_offset_json("{", NULL, NULL, &error);
  assert_null(json);
  assert_non_null(error);
  g_free(error);
}

static void test_offsets_non_finite_stats(void **state)
{
  (void)state;
  // A statistics payload with a wrongly typed member must read as zero, not
  // poison the offset. The resulting value has to stay finite.
  const char *base
    = "{\"changes\":[{\"operation\":\"exposure\",\"param\":\"exposure\","
      "\"value\":0.4}]}";
  const char *reference = "{\"suggested_exposure_ev\":0.0}";
  const char *image = "{\"suggested_exposure_ev\":\"not a number\"}";

  char *json = dt_assistant_series_offset_json(base, image, reference, NULL);
  assert_non_null(json);
  double value = 0.0;
  assert_true(_find_value(json, "exposure", "exposure", &value));
  assert_true(isfinite(value));
  assert_true(fabs(value - 0.4) < 1e-5);
  g_free(json);
}

static void test_condition_key_stable(void **state)
{
  (void)state;
  char *a = dt_assistant_series_condition_key_values(
    "Pentax K-1", "D FA 28-105", 200, 0.42f);
  char *b = dt_assistant_series_condition_key_values(
    "  pentax k-1 ", "d fa 28-105", 200, 0.42f);
  assert_non_null(a);
  assert_non_null(b);
  assert_int_equal(strlen(a), 16);
  assert_string_equal(a, b);
  assert_null(strstr(a, "Pentax"));
  assert_null(strstr(a, "K-1"));
  g_free(a);
  g_free(b);
}

static void test_condition_key_sensitive(void **state)
{
  (void)state;
  char *base = dt_assistant_series_condition_key_values(
    "Pentax K-1", "D FA 28-105", 200, 0.42f);
  char *other_iso = dt_assistant_series_condition_key_values(
    "Pentax K-1", "D FA 28-105", 800, 0.42f);
  char *other_luma = dt_assistant_series_condition_key_values(
    "Pentax K-1", "D FA 28-105", 200, 0.82f);
  char *other_cam = dt_assistant_series_condition_key_values(
    "Pentax K-3", "D FA 28-105", 200, 0.42f);
  char *other_lens = dt_assistant_series_condition_key_values(
    "Pentax K-1", "D FA 50", 200, 0.42f);

  const char *all[] = { base, other_iso, other_luma, other_cam, other_lens };
  for(int i = 0; i < 5; i++)
  {
    assert_non_null(all[i]);
    for(int j = i + 1; j < 5; j++)
      assert_string_not_equal(all[i], all[j]);
  }
  g_free(base);
  g_free(other_iso);
  g_free(other_luma);
  g_free(other_cam);
  g_free(other_lens);
}

int main(int argc, char *argv[])
{
  (void)argc;
  (void)argv;
  const struct CMUnitTest tests[] = {
    cmocka_unit_test(test_condition_key_stable),
    cmocka_unit_test(test_condition_key_sensitive),
    cmocka_unit_test(test_single_group),
    cmocka_unit_test(test_time_gap),
    cmocka_unit_test(test_camera_lens_iso),
    cmocka_unit_test(test_luma_gap),
    cmocka_unit_test(test_empty),
    cmocka_unit_test(test_offsets),
    cmocka_unit_test(test_offsets_cap),
    cmocka_unit_test(test_offsets_no_positive_when_clipping),
    cmocka_unit_test(test_offsets_without_stats),
    cmocka_unit_test(test_offsets_invalid),
    cmocka_unit_test(test_offsets_non_finite_stats),
    cmocka_unit_test(test_rebase),
    cmocka_unit_test(test_rebase_without_current),
    cmocka_unit_test(test_rebase_invalid),
  };
  return cmocka_run_group_tests(tests, NULL, NULL);
}

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on

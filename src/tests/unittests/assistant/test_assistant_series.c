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

#include <setjmp.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include <cmocka.h>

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

int main(int argc, char *argv[])
{
  (void)argc;
  (void)argv;
  const struct CMUnitTest tests[] = {
    cmocka_unit_test(test_single_group),
    cmocka_unit_test(test_time_gap),
    cmocka_unit_test(test_camera_lens_iso),
    cmocka_unit_test(test_luma_gap),
    cmocka_unit_test(test_empty),
  };
  return cmocka_run_group_tests(tests, NULL, NULL);
}

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on

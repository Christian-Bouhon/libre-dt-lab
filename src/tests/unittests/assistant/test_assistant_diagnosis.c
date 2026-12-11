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
#include <math.h>
#include <string.h>

#include <cmocka.h>

#include "common/assistant/assistant_diagnosis.h"

static void test_parse(void **state)
{
  (void)state;
  const char *json
    = "{\"scene\":\"food\",\"light\":{\"key\":\"bright\","
      "\"contrast\":\"flat\"},\"color\":{\"cast\":\"warm\","
      "\"saturation\":\"muted\"},\"issues\":[\"clipped_highlights\","
      "\"flat_contrast\",\"unknown\"],\"look\":\"cinematic\","
      "\"confidence\":0.82}";

  char *error = NULL;
  dt_assistant_diagnosis_t *diagnosis
    = dt_assistant_diagnosis_parse(json, &error);
  assert_non_null(diagnosis);
  assert_null(error);
  assert_string_equal(diagnosis->scene, "food");
  assert_string_equal(diagnosis->light_key, "bright");
  assert_string_equal(diagnosis->light_contrast, "flat");
  assert_string_equal(diagnosis->color_cast, "warm");
  assert_string_equal(diagnosis->color_saturation, "muted");
  assert_string_equal(diagnosis->look, "cinematic");
  assert_int_equal(diagnosis->issues->len, 2);
  assert_true(dt_assistant_diagnosis_has_issue(diagnosis,
                                               "clipped_highlights"));
  assert_true(dt_assistant_diagnosis_has_issue(diagnosis, "flat_contrast"));
  assert_false(dt_assistant_diagnosis_has_issue(diagnosis, "color_cast"));
  assert_true(fabsf(diagnosis->confidence - 0.82f) < 1e-6f);

  char *summary = dt_assistant_diagnosis_summary(diagnosis);
  assert_non_null(strstr(summary, "cinematic"));
  assert_non_null(strstr(summary, "clipped_highlights"));
  g_free(summary);

  dt_assistant_diagnosis_free(diagnosis);
}

static void test_defaults(void **state)
{
  (void)state;
  dt_assistant_diagnosis_t *diagnosis
    = dt_assistant_diagnosis_parse("{}", NULL);
  assert_non_null(diagnosis);
  assert_string_equal(diagnosis->scene, "other");
  assert_string_equal(diagnosis->look, "natural");
  assert_string_equal(diagnosis->light_key, "normal");
  assert_true(fabsf(diagnosis->confidence - 0.5f) < 1e-6f);
  dt_assistant_diagnosis_free(diagnosis);
}

static void test_invalid(void **state)
{
  (void)state;
  char *error = NULL;
  dt_assistant_diagnosis_t *diagnosis
    = dt_assistant_diagnosis_parse("{", &error);
  assert_null(diagnosis);
  assert_non_null(error);
  g_free(error);
}

int main(int argc, char *argv[])
{
  (void)argc;
  (void)argv;
  const struct CMUnitTest tests[] = {
    cmocka_unit_test(test_parse),
    cmocka_unit_test(test_defaults),
    cmocka_unit_test(test_invalid),
  };
  return cmocka_run_group_tests(tests, NULL, NULL);
}

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on

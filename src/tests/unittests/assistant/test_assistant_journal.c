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
#include <glib/gstdio.h>
#include <json-glib/json-glib.h>

#include "common/assistant/assistant_journal.h"

/* The journal is the one place that writes assistant data to disk, so these
   tests check the two promises made to the user: one self-contained JSON line
   per decision, and nothing that could identify the photograph beyond a short
   hash. */

static dt_assistant_plan_t *_plan(void)
{
  dt_assistant_plan_t *plan = g_new0(dt_assistant_plan_t, 1);
  plan->changes = g_ptr_array_new_with_free_func(g_free);
  dt_assistant_change_t *change = g_new0(dt_assistant_change_t, 1);
  change->operation = g_strdup("exposure");
  change->param = g_strdup("exposure");
  change->current = 0.5f;
  change->proposed = 0.75f;
  change->apply = TRUE;
  g_ptr_array_add(plan->changes, change);
  return plan;
}

static JsonObject *_parse(const char *line)
{
  JsonParser *parser = json_parser_new();
  GError *error = NULL;
  assert_true(json_parser_load_from_data(parser, line, -1, &error));
  assert_null(error);
  JsonNode *root = json_parser_get_root(parser);
  assert_non_null(root);
  JsonObject *object = json_node_get_object(root);
  // keep the parser alive with the object: copy what the tests need
  JsonObject *copy = json_object_ref(object);
  g_object_unref(parser);
  return copy;
}

static void test_line_is_one_object(void **state)
{
  (void)state;
  dt_assistant_plan_t *plan = _plan();
  char *line = dt_assistant_journal_line(42, "fast path",
                                         DT_ASSISTANT_OUTCOME_APPLIED, plan,
                                         NULL, 0.25);
  assert_non_null(line);
  assert_null(strchr(line, '\n'));

  JsonObject *object = _parse(line);
  assert_int_equal(json_object_get_int_member(object, "schema"),
                   DT_ASSISTANT_JOURNAL_SCHEMA);
  assert_string_equal(json_object_get_string_member(object, "source"),
                      "fast path");
  assert_string_equal(json_object_get_string_member(object, "outcome"),
                      "applied");
  assert_int_equal(json_array_get_length(
                     json_object_get_array_member(object, "plan")),
                   1);

  const char *image = json_object_get_string_member(object, "image");
  assert_int_equal(strlen(image), 12);

  json_object_unref(object);
  g_free(line);
  dt_assistant_plan_free(plan);
}

static void test_line_has_no_path(void **state)
{
  (void)state;
  char *line = dt_assistant_journal_line(
    42, "model", DT_ASSISTANT_OUTCOME_FAILED, NULL,
    "could not render /mnt/Data/Images/2025/IMGP0122.DNG", 1.5);
  assert_non_null(line);
  assert_null(strstr(line, "/mnt"));
  assert_null(strstr(line, ".DNG"));

  JsonObject *object = _parse(line);
  assert_non_null(strstr(json_object_get_string_member(object, "note"),
                          "<path>"));
  json_object_unref(object);
  g_free(line);
}

static void test_invalid_imgid(void **state)
{
  (void)state;
  char *line = dt_assistant_journal_line(0, "fast path",
                                         DT_ASSISTANT_OUTCOME_NO_CHANGE, NULL,
                                         NULL, 0.0);
  assert_null(line);
}

static void test_line_context_fields(void **state)
{
  (void)state;
  dt_assistant_plan_t *plan = _plan();
  dt_assistant_journal_context_t context = {
    .context = "group",
    .catalog_hash = "0123456789abcdef",
    .job_id = "job-1",
    .group_id = "abcdef012345",
    .reference = TRUE,
    .conditions = "fedcba9876543210",
    .provenance = "assistant",
    .reason = "no_group_plan",
  };
  char *line = dt_assistant_journal_line_ex(
    42, "model", DT_ASSISTANT_OUTCOME_APPLIED, plan, &context, NULL, 1.0);
  assert_non_null(line);

  JsonObject *object = _parse(line);
  assert_string_equal(
    json_object_get_string_member(object, "catalog_hash"),
    "0123456789abcdef");
  assert_string_equal(json_object_get_string_member(object, "context"),
                      "group");
  assert_string_equal(json_object_get_string_member(object, "job"), "job-1");
  assert_string_equal(json_object_get_string_member(object, "group"),
                      "abcdef012345");
  assert_true(json_object_get_boolean_member(object, "reference"));
  assert_string_equal(json_object_get_string_member(object, "conditions"),
                      "fedcba9876543210");
  assert_string_equal(json_object_get_string_member(object, "provenance"),
                      "assistant");
  assert_string_equal(json_object_get_string_member(object, "reason"),
                      "no_group_plan");

  JsonArray *changes = json_object_get_array_member(object, "plan");
  assert_int_equal(json_array_get_length(changes), 1);
  JsonObject *change = json_array_get_object_element(changes, 0);
  assert_true(json_object_get_boolean_member(change, "applied"));

  json_object_unref(object);
  g_free(line);
  dt_assistant_plan_free(plan);
}

static void test_ignored_outcome(void **state)
{
  (void)state;
  char *line = dt_assistant_journal_line(
    42, "darkroom", DT_ASSISTANT_OUTCOME_IGNORED, NULL, NULL, 0.0);
  assert_non_null(line);
  JsonObject *object = _parse(line);
  assert_string_equal(json_object_get_string_member(object, "outcome"),
                      "ignored");
  json_object_unref(object);
  g_free(line);
}

static void test_append_and_clear(void **state)
{
  (void)state;
  char *dir = g_dir_make_tmp("dt-journal-XXXXXX", NULL);
  assert_non_null(dir);
  char *path = g_build_filename(dir, "assistant", "feedback.jsonl", NULL);

  char *first = dt_assistant_journal_line(1, "fast path",
                                          DT_ASSISTANT_OUTCOME_APPLIED, NULL,
                                          NULL, 0.1);
  char *second = dt_assistant_journal_line(2, "model",
                                           DT_ASSISTANT_OUTCOME_REJECTED, NULL,
                                           "too many modules", 0.2);
  char *error = NULL;
  assert_true(dt_assistant_journal_append(path, first, &error));
  assert_true(dt_assistant_journal_append(path, second, &error));
  assert_null(error);

  char *contents = NULL;
  assert_true(g_file_get_contents(path, &contents, NULL, NULL));
  guint lines = 0;
  for(const char *p = contents; *p; p++)
    if(*p == '\n') lines++;
  assert_int_equal(lines, 2);
  g_free(contents);

  assert_int_equal(dt_assistant_journal_clear_at(path), 1);
  assert_false(g_file_test(path, G_FILE_TEST_EXISTS));

  g_free(first);
  g_free(second);
  g_free(path);
  g_free(dir);
}

int main(void)
{
  const struct CMUnitTest tests[] = {
    cmocka_unit_test(test_line_is_one_object),
    cmocka_unit_test(test_line_has_no_path),
    cmocka_unit_test(test_invalid_imgid),
    cmocka_unit_test(test_line_context_fields),
    cmocka_unit_test(test_ignored_outcome),
    cmocka_unit_test(test_append_and_clear),
  };
  return cmocka_run_group_tests(tests, NULL, NULL);
}

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on

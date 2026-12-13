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

#include "common/assistant/assistant_job.h"
#include "common/darktable.h"
#include "control/conf.h"

static dt_conf_t _conf;

static int _setup(void **state)
{
  (void)state;
  // The catalog hash includes the allowed-module list, which is a preference.
  if(!_conf.table)
  {
    memset(&_conf, 0, sizeof(_conf));
    _conf.x_confgen = g_hash_table_new(g_str_hash, g_str_equal);
    darktable.conf = &_conf;
    dt_conf_init(&_conf, "", FALSE, NULL);
  }
  g_hash_table_remove_all(_conf.table);
  g_hash_table_remove_all(_conf.override_entries);
  return 0;
}

static char *_temp_path(void)
{
  return g_strdup_printf("%s/test-assistant-job-%u.json", g_get_tmp_dir(),
                         g_random_int());
}

static GList *_ids(void)
{
  GList *ids = NULL;
  ids = g_list_append(ids, GINT_TO_POINTER(1));
  ids = g_list_append(ids, GINT_TO_POINTER(2));
  ids = g_list_append(ids, GINT_TO_POINTER(3));
  return ids;
}

static void test_roundtrip(void **state)
{
  (void)state;
  char *path = _temp_path();
  GList *ids = _ids();
  dt_assistant_job_t *job = dt_assistant_job_new(ids);
  g_list_free(ids);

  assert_non_null(job);
  assert_int_equal(job->items->len, 3);
  assert_int_equal(dt_assistant_job_next_pending(job), 1);

  guint done = 0;
  guint total = 0;
  dt_assistant_job_progress(job, &done, &total);
  assert_int_equal(done, 0);
  assert_int_equal(total, 3);

  char *error = NULL;
  assert_true(dt_assistant_job_save(job, path, &error));
  assert_null(error);

  assert_true(dt_assistant_job_mark(job, 1, DT_ASSISTANT_JOB_DONE, "ok"));
  assert_true(dt_assistant_job_mark(job, 2, DT_ASSISTANT_JOB_FAILED, "bad"));
  assert_true(dt_assistant_job_save(job, NULL, &error));
  assert_null(error);
  dt_assistant_job_free(job);

  job = dt_assistant_job_load(path, &error);
  assert_non_null(job);
  assert_null(error);
  assert_int_equal(job->items->len, 3);
  assert_int_equal(dt_assistant_job_next_pending(job), 3);

  const dt_assistant_job_item_t *first = g_ptr_array_index(job->items, 0);
  const dt_assistant_job_item_t *second = g_ptr_array_index(job->items, 1);
  assert_int_equal(first->state, DT_ASSISTANT_JOB_DONE);
  assert_string_equal(first->note, "ok");
  assert_int_equal(second->state, DT_ASSISTANT_JOB_FAILED);
  assert_string_equal(second->note, "bad");

  dt_assistant_job_progress(job, &done, &total);
  assert_int_equal(done, 2);
  assert_int_equal(total, 3);

  dt_assistant_job_free(job);
  g_remove(path);
  g_free(path);
}

static void test_invalid_json(void **state)
{
  (void)state;
  char *path = _temp_path();
  assert_true(g_file_set_contents(path, "{", -1, NULL));

  char *error = NULL;
  dt_assistant_job_t *job = dt_assistant_job_load(path, &error);
  assert_null(job);
  assert_non_null(error);
  g_free(error);

  g_remove(path);
  g_free(path);
}

static void test_schema_version(void **state)
{
  (void)state;
  char *path = _temp_path();
  assert_true(g_file_set_contents(
    path, "{\"schema_version\":99,\"id\":\"x\",\"items\":[]}", -1, NULL));

  char *error = NULL;
  dt_assistant_job_t *job = dt_assistant_job_load(path, &error);
  assert_null(job);
  assert_non_null(error);
  g_free(error);

  g_remove(path);
  g_free(path);
}

static void test_wrong_types(void **state)
{
  (void)state;
  // Members with the wrong JSON type must be rejected with a clear error
  // instead of being read through json_object_get_int_member() and turned
  // into garbage.
  char *path = _temp_path();
  assert_true(g_file_set_contents(
    path,
    "{\"schema_version\":\"one\",\"id\":42,\"items\":"
    "[{\"imgid\":\"x\",\"state\":{}}]}", -1, NULL));

  char *error = NULL;
  dt_assistant_job_t *job = dt_assistant_job_load(path, &error);
  assert_null(job);
  assert_non_null(error);
  g_free(error);

  g_remove(path);
  g_free(path);
}

static void test_catalog_hash(void **state)
{
  (void)state;
  const char *hash = dt_assistant_job_catalog_hash();
  assert_non_null(hash);
  assert_int_equal(strlen(hash), 16);

  GList *ids = _ids();
  dt_assistant_job_t *job = dt_assistant_job_new(ids);
  g_list_free(ids);
  assert_string_equal(job->catalog_hash, hash);
  dt_assistant_job_free(job);
}

static void test_catalog_mismatch(void **state)
{
  (void)state;
  char *path = _temp_path();
  const char *hash = dt_assistant_job_catalog_hash();
  char *contents = g_strdup_printf(
    "{\"schema_version\":2,\"id\":\"x\",\"catalog_hash\":\"%s\","
    "\"items\":[]}",
    g_strcmp0(hash, "0000000000000000") ? "0000000000000000"
                                        : "1111111111111111");
  assert_true(g_file_set_contents(path, contents, -1, NULL));
  g_free(contents);

  char *error = NULL;
  dt_assistant_job_t *job = dt_assistant_job_load(path, &error);
  assert_null(job);
  assert_non_null(error);
  g_free(error);

  g_remove(path);
  g_free(path);
}

static void test_pending_images(void **state)
{
  (void)state;
  GList *ids = _ids();
  dt_assistant_job_t *job = dt_assistant_job_new(ids);
  g_list_free(ids);

  assert_true(dt_assistant_job_mark(job, 2, DT_ASSISTANT_JOB_DONE, NULL));
  assert_int_equal(dt_assistant_job_state(job, 2), DT_ASSISTANT_JOB_DONE);
  assert_int_equal(dt_assistant_job_state(job, 3), DT_ASSISTANT_JOB_PENDING);
  assert_int_equal(dt_assistant_job_state(job, 99), DT_ASSISTANT_JOB_PENDING);

  GList *pending = dt_assistant_job_pending_images(job);
  assert_non_null(pending);
  assert_int_equal(g_list_length(pending), 2);
  assert_int_equal(GPOINTER_TO_INT(pending->data), 1);
  assert_int_equal(GPOINTER_TO_INT(g_list_nth_data(pending, 1)), 3);
  g_list_free(pending);

  dt_assistant_job_free(job);
}

static void test_report(void **state)
{
  (void)state;
  char *path = _temp_path();
  GList *ids = _ids();
  dt_assistant_job_t *job = dt_assistant_job_new(ids);
  g_list_free(ids);

  assert_true(dt_assistant_job_set_report(job, 1, "applied", NULL));
  assert_true(dt_assistant_job_set_report(job, 2, "failed", "apply_failed"));
  assert_false(dt_assistant_job_set_report(job, 99, "applied", NULL));
  // A NULL outcome clears the report, as the resume path does for requeued
  // images that failed on a previous run.
  assert_true(dt_assistant_job_set_report(job, 2, NULL, NULL));

  const dt_assistant_job_item_t *second = g_ptr_array_index(job->items, 1);
  assert_null(second->outcome);
  assert_null(second->reason);

  assert_true(dt_assistant_job_set_report(job, 2, "failed", "apply_failed"));
  char *error = NULL;
  assert_true(dt_assistant_job_save(job, path, &error));
  assert_null(error);
  dt_assistant_job_free(job);

  job = dt_assistant_job_load(path, &error);
  assert_non_null(job);
  assert_null(error);
  const dt_assistant_job_item_t *first = g_ptr_array_index(job->items, 0);
  second = g_ptr_array_index(job->items, 1);
  assert_string_equal(first->outcome, "applied");
  assert_null(first->reason);
  assert_string_equal(second->outcome, "failed");
  assert_string_equal(second->reason, "apply_failed");

  dt_assistant_job_free(job);
  g_remove(path);
  g_free(path);
}

static void test_older_schema(void **state)
{
  (void)state;
  // A job written by 1.1.9 (schema 3) must still be resumable: the report
  // fields it cannot contain stay empty instead of failing the load.
  char *path = _temp_path();
  char *contents = g_strdup_printf(
    "{\"schema_version\":3,\"id\":\"old\",\"catalog_hash\":\"%s\","
    "\"items\":[{\"imgid\":1,\"state\":\"done\",\"note\":\"ok\","
    "\"strong\":true,\"low_confidence\":true}]}",
    dt_assistant_job_catalog_hash());
  assert_true(g_file_set_contents(path, contents, -1, NULL));
  g_free(contents);

  char *error = NULL;
  dt_assistant_job_t *job = dt_assistant_job_load(path, &error);
  assert_non_null(job);
  assert_null(error);
  const dt_assistant_job_item_t *item = g_ptr_array_index(job->items, 0);
  assert_int_equal(item->state, DT_ASSISTANT_JOB_DONE);
  assert_string_equal(item->note, "ok");
  assert_true(item->strong);
  assert_true(item->low_confidence);
  assert_null(item->outcome);
  assert_null(item->reason);
  dt_assistant_job_free(job);

  g_remove(path);
  g_free(path);
}

static void test_schema_too_old(void **state)
{
  (void)state;
  // Schema 1 has no catalog_hash, so the job cannot be resumed safely.
  char *path = _temp_path();
  assert_true(g_file_set_contents(
    path, "{\"schema_version\":1,\"id\":\"x\",\"items\":[]}", -1, NULL));

  char *error = NULL;
  dt_assistant_job_t *job = dt_assistant_job_load(path, &error);
  assert_null(job);
  assert_non_null(error);
  g_free(error);

  g_remove(path);
  g_free(path);
}

static void test_missing_file(void **state)
{
  (void)state;
  char *path = _temp_path();
  char *error = NULL;
  dt_assistant_job_t *job = dt_assistant_job_load(path, &error);
  assert_null(job);
  assert_non_null(error);
  g_free(error);
  g_free(path);
}

int main(int argc, char *argv[])
{
  (void)argc;
  (void)argv;
  const struct CMUnitTest tests[] = {
    cmocka_unit_test(test_roundtrip),
    cmocka_unit_test(test_invalid_json),
    cmocka_unit_test(test_schema_version),
    cmocka_unit_test(test_wrong_types),
    cmocka_unit_test(test_catalog_hash),
    cmocka_unit_test(test_catalog_mismatch),
    cmocka_unit_test(test_pending_images),
    cmocka_unit_test(test_report),
    cmocka_unit_test(test_older_schema),
    cmocka_unit_test(test_schema_too_old),
    cmocka_unit_test(test_missing_file),
  };
  return cmocka_run_group_tests(tests, _setup, NULL);
}

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on

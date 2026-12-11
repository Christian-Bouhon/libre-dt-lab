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

#include "common/assistant/assistant_actions.h"
#include "common/assistant/assistant_candidates.h"
#include "common/assistant/assistant_diagnosis.h"
#include "common/darktable.h"
#include "common/introspection.h"
#include "control/conf.h"
#include "develop/develop.h"
#include "develop/imageop.h"

#include <json-glib/json-glib.h>

typedef struct fake_op_t
{
  dt_iop_module_so_t so;
  dt_iop_module_t module;
  float value;
} fake_op_t;

static dt_conf_t _conf;
static dt_develop_t _dev;

static dt_introspection_type_float_t _fake_field = {
  .header = {
    .type = DT_INTROSPECTION_TYPE_FLOAT,
    .name = "value",
    .field_name = "value",
    .size = sizeof(float),
    .offset = 0,
  },
  .Min = -3.0f,
  .Max = 3.0f,
  .Default = 0.0f,
};

static dt_introspection_field_t *_fake_get_f(const char *name)
{
  return name && name[0] ? (dt_introspection_field_t *)&_fake_field : NULL;
}

#define DEFINE_FAKE_OP(NAME)                                                 \
  static fake_op_t _fake_##NAME = {                                          \
    .so = { .op = #NAME, .get_f = _fake_get_f, .have_introspection = TRUE },  \
    .module = { .so = &_fake_##NAME.so, .op = #NAME, .enabled = TRUE,         \
                .params = &_fake_##NAME.value,                               \
                .default_params = &_fake_##NAME.value,                       \
                .params_size = sizeof(float) },                              \
    .value = 0.0f                                                            \
  }

DEFINE_FAKE_OP(exposure);
DEFINE_FAKE_OP(toneequal);
DEFINE_FAKE_OP(contrast);
DEFINE_FAKE_OP(colorbalancergb);

static fake_op_t *_fake_ops[] = {
  &_fake_exposure, &_fake_toneequal, &_fake_contrast, &_fake_colorbalancergb,
};

static int _setup(void **state)
{
  (void)state;
  if(!_conf.table)
  {
    memset(&_conf, 0, sizeof(_conf));
    _conf.x_confgen = g_hash_table_new(g_str_hash, g_str_equal);
    darktable.conf = &_conf;
    dt_conf_init(&_conf, "", FALSE, NULL);
  }
  g_hash_table_remove_all(_conf.table);
  g_hash_table_remove_all(_conf.override_entries);

  memset(&_dev, 0, sizeof(_dev));
  darktable.develop = &_dev;
  darktable.iop = NULL;
  for(guint i = 0; i < G_N_ELEMENTS(_fake_ops); i++)
  {
    darktable.iop = g_list_append(darktable.iop, &_fake_ops[i]->so);
    _dev.iop = g_list_append(_dev.iop, &_fake_ops[i]->module);
    _fake_ops[i]->value = 0.0f;
  }

  darktable.datadir = g_strdup(DT_ASSISTANT_TEST_DATA_DIR);
  dt_conf_set_string("plugins/assistant/tone_mapper", "");
  dt_conf_set_string("plugins/darkroom/workflow", "");
  dt_conf_set_string("plugins/assistant/modules", "");
  dt_conf_set_string("plugins/assistant/tone_texture", "");
  return 0;
}

static int _teardown(void **state)
{
  (void)state;
  g_list_free(darktable.iop);
  darktable.iop = NULL;
  g_list_free(_dev.iop);
  _dev.iop = NULL;
  g_free(darktable.datadir);
  darktable.datadir = NULL;
  darktable.develop = NULL;
  return 0;
}

static gboolean _find_change(const char *json,
                             const char *operation,
                             const char *param,
                             double *value)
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

static void test_exposure(void **state)
{
  (void)state;
  const char *stats
    = "{\"suggested_exposure_ev\":0.5,\"clip_high_pct\":0.0,"
      "\"luma_p5\":0.1,\"luma_p95\":0.6,\"contrast_spread\":0.5,"
      "\"saturation_p50\":0.2,\"saturation_p95\":0.35}";
  char *error = NULL;
  char *json = dt_assistant_candidates_json_for_dev(&_dev, stats, 0, &error);
  assert_non_null(json);
  assert_null(error);

  double value = 0.0;
  assert_true(_find_change(json, "exposure", "exposure", &value));
  assert_true(fabs(value - 0.5) < 1e-5);
  g_free(json);
}

static void test_highlight_recovery(void **state)
{
  (void)state;
  const char *stats
    = "{\"suggested_exposure_ev\":0.0,\"clip_high_pct\":2.0,"
      "\"luma_p5\":0.1,\"luma_p95\":1.0,\"contrast_spread\":0.5,"
      "\"saturation_p50\":0.2,\"saturation_p95\":0.35}";
  char *json = dt_assistant_candidates_json_for_dev(&_dev, stats, 0, NULL);
  assert_non_null(json);

  double value = 0.0;
  assert_true(_find_change(json, "toneequal", "highlights", &value));
  assert_true(value < 0.0);
  assert_true(_find_change(json, "toneequal", "whites", &value));
  assert_true(value < 0.0);
  g_free(json);
}

static void test_intent_scope(void **state)
{
  (void)state;
  const char *stats
    = "{\"suggested_exposure_ev\":0.5,\"clip_high_pct\":0.0,"
      "\"luma_p5\":0.1,\"luma_p95\":0.6,\"contrast_spread\":0.5,"
      "\"saturation_p50\":0.05,\"saturation_p95\":0.1}";
  char *json = dt_assistant_candidates_json_for_dev(
    &_dev, stats, DT_ASSISTANT_INTENT_COLOR, NULL);
  assert_non_null(json);

  assert_false(_find_change(json, "exposure", "exposure", NULL));
  assert_true(_find_change(json, "colorbalancergb", "saturation_global", NULL));
  g_free(json);
}

static void test_invalid_stats(void **state)
{
  (void)state;
  char *error = NULL;
  char *json = dt_assistant_candidates_json_for_dev(&_dev, "{", 0, &error);
  assert_null(json);
  assert_non_null(error);
  g_free(error);
}

static void test_diagnosis_mapper(void **state)
{
  (void)state;
  const char *stats
    = "{\"luma_p50\":0.5,\"contrast_spread\":0.5,\"clip_high_pct\":0.0,"
      "\"suggested_exposure_ev\":0.0,\"saturation_p50\":0.2,"
      "\"saturation_p95\":0.35}";
  dt_assistant_diagnosis_t *diagnosis = dt_assistant_diagnosis_parse(
    "{\"look\":\"cinematic\",\"confidence\":0.8,\"issues\":[]}", NULL);
  assert_non_null(diagnosis);

  char *json = dt_assistant_candidates_json_for_dev_with_diagnosis(
    &_dev, stats, diagnosis, 0, NULL);
  assert_non_null(json);

  double value = 0.0;
  assert_true(_find_change(json, "contrast", "global_scale", &value));
  assert_true(fabs(value - 0.15) < 1e-5);
  assert_true(_find_change(json, "colorbalancergb", "saturation_global",
                           &value));
  assert_true(fabs(value - (-0.1)) < 1e-5);

  g_free(json);
  dt_assistant_diagnosis_free(diagnosis);
}

static void test_diagnosis_refine_mapper(void **state)
{
  (void)state;
  const char *stats
    = "{\"luma_p50\":0.5,\"contrast_spread\":0.5,\"clip_high_pct\":0.0,"
      "\"suggested_exposure_ev\":0.0,\"saturation_p50\":0.2,"
      "\"saturation_p95\":0.35}";
  dt_assistant_diagnosis_t *diagnosis = dt_assistant_diagnosis_parse(
    "{\"look\":\"cinematic\",\"confidence\":0.8,"
    "\"issues\":[\"flat_contrast\"]}", NULL);
  assert_non_null(diagnosis);

  char *json = dt_assistant_candidates_json_for_dev_with_diagnosis_refine(
    &_dev, stats, diagnosis, 0, NULL);
  assert_non_null(json);

  double value = 0.0;
  assert_true(_find_change(json, "contrast", "global_scale", &value));
  assert_true(fabs(value - 0.075) < 1e-5);
  assert_false(_find_change(json, "colorbalancergb", "saturation_global",
                            NULL));

  g_free(json);
  dt_assistant_diagnosis_free(diagnosis);
}

int main(int argc, char *argv[])
{
  (void)argc;
  (void)argv;
  const struct CMUnitTest tests[] = {
    cmocka_unit_test_setup_teardown(test_exposure, _setup, _teardown),
    cmocka_unit_test_setup_teardown(test_highlight_recovery, _setup, _teardown),
    cmocka_unit_test_setup_teardown(test_intent_scope, _setup, _teardown),
    cmocka_unit_test_setup_teardown(test_invalid_stats, _setup, _teardown),
    cmocka_unit_test_setup_teardown(test_diagnosis_mapper, _setup, _teardown),
    cmocka_unit_test_setup_teardown(test_diagnosis_refine_mapper, _setup,
                                    _teardown),
  };
  return cmocka_run_group_tests(tests, NULL, NULL);
}

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on

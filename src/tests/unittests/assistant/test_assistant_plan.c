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
#include "common/assistant/assistant_catalog.h"
#include "common/darktable.h"
#include "common/introspection.h"
#include "control/conf.h"
#include "develop/develop.h"
#include "develop/imageop.h"

// Minimal darktable state: a conf with no defaults, a develop with a few
// enabled fake modules, and introspection for a single float slider.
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
    .name = "exposure",
    .field_name = "exposure",
    .size = sizeof(float),
    .offset = 0,
  },
  .Min = -3.0f,
  .Max = 3.0f,
  .Default = 0.5f,
};

static dt_introspection_field_t *_fake_get_f(const char *name)
{
  return name && name[0] ? (dt_introspection_field_t *)&_fake_field : NULL;
}

#define DEFINE_FAKE_OP(NAME, VALUE)                                          \
  static fake_op_t _fake_##NAME = {                                          \
    .so = { .op = #NAME, .get_f = _fake_get_f, .have_introspection = TRUE }, \
    .module = { .so = &_fake_##NAME.so, .op = #NAME, .enabled = TRUE,        \
                .params = &_fake_##NAME.value,                               \
                .default_params = &_fake_##NAME.value,                       \
                .params_size = sizeof(float) },                              \
    .value = (VALUE)                                                         \
  }

DEFINE_FAKE_OP(exposure, 0.5f);
DEFINE_FAKE_OP(toneequal, 0.0f);
DEFINE_FAKE_OP(sharpen, 0.0f);
DEFINE_FAKE_OP(colorbalancergb, 0.0f);
DEFINE_FAKE_OP(primaries, 0.0f);

static fake_op_t *_fake_ops[] = {
  &_fake_exposure, &_fake_toneequal, &_fake_sharpen,
  &_fake_colorbalancergb, &_fake_primaries,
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
  }

  darktable.datadir = g_strdup(DT_ASSISTANT_TEST_DATA_DIR);
  dt_conf_set_string("plugins/assistant/tone_mapper", "");
  dt_conf_set_string("plugins/darkroom/workflow", "");
  dt_conf_set_string("plugins/assistant/modules", "");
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

static void _change_free(gpointer data)
{
  dt_assistant_change_t *change = data;
  if(!change) return;
  g_free(change->operation);
  g_free(change->param);
  g_free(change->reason);
  g_free(change);
}

static dt_assistant_plan_t *_new_plan(void)
{
  dt_assistant_plan_t *plan = g_new0(dt_assistant_plan_t, 1);
  plan->changes = g_ptr_array_new_with_free_func(_change_free);
  return plan;
}

static dt_assistant_change_t *_add_change(dt_assistant_plan_t *plan,
                                          const char *operation,
                                          const char *param,
                                          const float value)
{
  dt_assistant_change_t *change = g_new0(dt_assistant_change_t, 1);
  change->operation = g_strdup(operation);
  change->param = g_strdup(param);
  change->proposed = value;
  change->apply = TRUE;
  g_ptr_array_add(plan->changes, change);
  return change;
}

static const char *_simple_json =
  "{\"summary\":\"warmer image\","
  "\"changes\":[{\"operation\":\"exposure\",\"param\":\"exposure\","
  "\"value\":1.0,\"reason\":\"too dark\"}]}";

static void test_parse_basic(void **state)
{
  (void)state;
  char *error = NULL;
  dt_assistant_plan_t *plan = dt_assistant_plan_parse(_simple_json, &error);
  assert_non_null(plan);
  assert_null(error);
  assert_string_equal(plan->summary, "warmer image");
  assert_int_equal(plan->changes->len, 1);

  dt_assistant_change_t *change = g_ptr_array_index(plan->changes, 0);
  assert_string_equal(change->operation, "exposure");
  assert_string_equal(change->param, "exposure");
  assert_true(fabsf(change->proposed - 1.0f) < 1e-6f);
  assert_string_equal(change->reason, "too dark");
  assert_true(change->apply);
  assert_false(change->will_enable);
  dt_assistant_plan_free(plan);
}

static void test_parse_markdown_fence(void **state)
{
  (void)state;
  char *json = g_strdup_printf("Here is the plan:\n```json\n%s\n```\n",
                               _simple_json);
  dt_assistant_plan_t *plan = dt_assistant_plan_parse(json, NULL);
  assert_non_null(plan);
  assert_int_equal(plan->changes->len, 1);
  dt_assistant_plan_free(plan);
  g_free(json);
}

static void test_parse_invalid(void **state)
{
  (void)state;
  const char *const invalid[] = {
    "no JSON here",
    "{\"summary\":\"no changes\"}",
    "{\"changes\":[{\"operation\":\"exposure\",\"param\":\"exposure\","
    "\"value\":\"bright\"}]}",
  };
  for(guint i = 0; i < G_N_ELEMENTS(invalid); i++)
  {
    char *error = NULL;
    dt_assistant_plan_t *plan = dt_assistant_plan_parse(invalid[i], &error);
    assert_null(plan);
    assert_non_null(error);
    assert_true(error[0] != '\0');
    g_free(error);
  }
}

static void test_trim_duplicates(void **state)
{
  (void)state;
  dt_assistant_plan_t *plan = _new_plan();
  _add_change(plan, "exposure", "exposure", 1.0f);
  _add_change(plan, "exposure", "black", 0.1f);
  _add_change(plan, "exposure", "exposure", 0.5f);

  char *note = NULL;
  assert_int_equal(dt_assistant_plan_trim(plan, &note), 1);
  assert_int_equal(plan->changes->len, 2);
  assert_non_null(note);
  assert_non_null(strstr(note, "exposure.exposure"));
  g_free(note);
  dt_assistant_plan_free(plan);
}

static void test_trim_cap_five(void **state)
{
  (void)state;
  // All these modules are enabled in the fixture, so only the 5-change cap
  // applies.
  const char *const ops[] = {
    "exposure", "exposure", "toneequal", "sharpen",
    "colorbalancergb", "primaries",
  };
  const char *const params[] = {
    "exposure", "black", "noise", "amount",
    "contrast", "achromatic_tint_hue",
  };
  dt_assistant_plan_t *plan = _new_plan();
  for(guint i = 0; i < G_N_ELEMENTS(ops); i++)
    _add_change(plan, ops[i], params[i], 0.5f);

  char *note = NULL;
  assert_int_equal(dt_assistant_plan_trim(plan, &note), 1);
  assert_int_equal(plan->changes->len, 5);
  assert_non_null(note);
  assert_non_null(strstr(note, "primaries.achromatic_tint_hue"));
  g_free(note);
  dt_assistant_plan_free(plan);
}

static void test_trim_new_module_cap(void **state)
{
  (void)state;
  // None of these modules is enabled in the fixture: the third new module
  // must be dropped, and dropped changes must not consume a slot.
  dt_conf_set_string("plugins/assistant/tone_mapper", "agx");
  dt_assistant_plan_t *plan = _new_plan();
  _add_change(plan, "diffuse", "sharpness", 0.5f);
  _add_change(plan, "colorharmonizer", "pull_strength", 0.5f);
  _add_change(plan, "agx", "look_brightness", 0.5f);

  char *note = NULL;
  assert_int_equal(dt_assistant_plan_trim(plan, &note), 1);
  assert_int_equal(plan->changes->len, 2);
  assert_non_null(note);
  assert_non_null(strstr(note, "agx.look_brightness"));
  g_free(note);
  dt_assistant_plan_free(plan);
}

static void test_trim_tone_mapper_policy(void **state)
{
  (void)state;
  dt_conf_set_string("plugins/assistant/tone_mapper", "sigmoid");
  dt_assistant_plan_t *plan = _new_plan();
  _add_change(plan, "agx", "look_brightness", 0.5f);

  char *note = NULL;
  assert_int_equal(dt_assistant_plan_trim(plan, &note), 1);
  assert_int_equal(plan->changes->len, 0);
  assert_non_null(strstr(note, "agx.look_brightness"));
  g_free(note);
  dt_assistant_plan_free(plan);
}

static void test_trim_no_preference_keeps_tone_mapper(void **state)
{
  (void)state;
  dt_assistant_plan_t *plan = _new_plan();
  _add_change(plan, "agx", "look_brightness", 0.5f);

  char *note = NULL;
  assert_int_equal(dt_assistant_plan_trim(plan, &note), 0);
  assert_int_equal(plan->changes->len, 1);
  assert_null(note);
  dt_assistant_plan_free(plan);
}

static void test_trim_for_dev_sees_target_modules(void **state)
{
  (void)state;
  dt_assistant_plan_t *plan = _new_plan();
  _add_change(plan, "agx", "look_brightness", 0.5f);

  // The live develop copy has no active tone mapper: the change is allowed.
  char *note = NULL;
  assert_int_equal(dt_assistant_plan_trim(plan, &note), 0);
  assert_null(note);

  // The target image has sigmoid active: adding agx must be dropped even
  // though the live develop copy does not know about it.
  dt_iop_module_t sigmoid = { 0 };
  g_strlcpy(sigmoid.op, "sigmoid", sizeof(sigmoid.op));
  sigmoid.enabled = TRUE;
  dt_develop_t target = { 0 };
  target.iop = g_list_append(target.iop, &sigmoid);

  note = NULL;
  assert_int_equal(dt_assistant_plan_trim_for_dev(&target, plan, &note), 1);
  assert_int_equal(plan->changes->len, 0);
  assert_non_null(strstr(note, "agx.look_brightness"));
  g_free(note);
  g_list_free(target.iop);
  dt_assistant_plan_free(plan);
}

static void test_trim_noop(void **state)
{
  (void)state;
  dt_assistant_plan_t *plan = _new_plan();
  _add_change(plan, "exposure", "exposure", 1.0f);

  char *note = NULL;
  assert_int_equal(dt_assistant_plan_trim(plan, &note), 0);
  assert_int_equal(plan->changes->len, 1);
  assert_null(note);
  dt_assistant_plan_free(plan);
}

static void test_batch_exposure_fallback(void **state)
{
  (void)state;
  const char *stats
    = "{\"exposure_bias_applied_ev\":0.3,"
      "\"suggested_exposure_ev\":0.8}";

  dt_assistant_plan_t *plan = _new_plan();
  assert_true(dt_assistant_plan_add_exposure_from_stats(
    &_dev, plan, stats, FALSE, 0));
  assert_int_equal(plan->changes->len, 1);
  dt_assistant_change_t *change = g_ptr_array_index(plan->changes, 0);
  assert_string_equal(change->operation, "exposure");
  assert_string_equal(change->param, "exposure");
  assert_float_equal(change->current, 0.5f, 1e-6f);
  assert_float_equal(change->proposed, 1.3f, 1e-6f);
  dt_assistant_plan_free(plan);

  // An explicit color request must not receive the global exposure bias.
  plan = _new_plan();
  assert_false(dt_assistant_plan_add_exposure_from_stats(
    &_dev, plan, stats, TRUE, DT_ASSISTANT_INTENT_COLOR));
  assert_int_equal(plan->changes->len, 0);
  dt_assistant_plan_free(plan);

  // The same explicit request with exposure in scope does.
  plan = _new_plan();
  assert_true(dt_assistant_plan_add_exposure_from_stats(
    &_dev, plan, stats, TRUE, DT_ASSISTANT_INTENT_EXPOSURE));
  assert_int_equal(plan->changes->len, 1);
  dt_assistant_plan_free(plan);

  // No applied bias means no deterministic fallback.
  plan = _new_plan();
  assert_false(dt_assistant_plan_add_exposure_from_stats(
    &_dev, plan, "{\"exposure_bias_applied_ev\":0.0,"
                 "\"suggested_exposure_ev\":0.8}", FALSE, 0));
  assert_int_equal(plan->changes->len, 0);
  dt_assistant_plan_free(plan);
}

static void test_validate_range_and_delta(void **state)
{
  (void)state;
  dt_assistant_plan_t *plan = _new_plan();
  dt_assistant_change_t *change
    = _add_change(plan, "exposure", "exposure", 2.0f);

  char *error = NULL;
  assert_true(dt_assistant_plan_validate(plan, &error));
  assert_null(error);
  assert_true(fabsf(change->current - 0.5f) < 1e-6f);

  // Outside the slider range [-3, 3].
  change->proposed = 5.0f;
  assert_false(dt_assistant_plan_validate(plan, &error));
  assert_non_null(strstr(error, "exposure.exposure"));
  g_free(error);
  error = NULL;

  // Inside the range, but more than max_delta (2 EV) from the current value.
  change->proposed = 3.0f;
  assert_false(dt_assistant_plan_validate(plan, &error));
  assert_non_null(strstr(error, "exposure.exposure"));
  g_free(error);

  dt_assistant_plan_free(plan);
}

static void test_validate_structure(void **state)
{
  (void)state;
  char *error = NULL;

  dt_assistant_plan_t *plan = _new_plan();
  for(int i = 0; i < 6; i++)
    _add_change(plan, "exposure", "exposure", 1.0f);
  assert_false(dt_assistant_plan_validate(plan, &error));
  assert_non_null(error);
  g_free(error);
  error = NULL;
  dt_assistant_plan_free(plan);

  plan = _new_plan();
  _add_change(plan, "exposure", "exposure", 1.0f);
  _add_change(plan, "exposure", "exposure", 1.5f);
  assert_false(dt_assistant_plan_validate(plan, &error));
  assert_non_null(error);
  g_free(error);
  error = NULL;
  dt_assistant_plan_free(plan);

  plan = _new_plan();
  _add_change(plan, "not_a_module", "exposure", 1.0f);
  assert_false(dt_assistant_plan_validate(plan, &error));
  assert_non_null(error);
  g_free(error);
  dt_assistant_plan_free(plan);
}

static void test_clamp_then_validate(void **state)
{
  (void)state;
  dt_assistant_plan_t *plan = _new_plan();
  dt_assistant_change_t *change
    = _add_change(plan, "exposure", "exposure", 5.0f);

  char *note = NULL;
  assert_true(dt_assistant_plan_clamp_values(plan, &note) > 0);
  assert_non_null(note);
  assert_non_null(strstr(note, "exposure.exposure"));
  assert_true(fabsf(change->proposed - 2.5f) < 1e-6f);
  g_free(note);

  char *error = NULL;
  assert_true(dt_assistant_plan_validate(plan, &error));
  assert_null(error);
  dt_assistant_plan_free(plan);
}

static void test_allowed_windows(void **state)
{
  (void)state;
  dt_assistant_plan_t *plan = _new_plan();
  _add_change(plan, "exposure", "exposure", 5.0f);

  char *windows = dt_assistant_plan_allowed_windows(plan);
  assert_non_null(windows);
  assert_non_null(strstr(windows, "`exposure.exposure`"));
  assert_non_null(strstr(windows, "-1.5"));
  assert_non_null(strstr(windows, "2.5"));
  assert_non_null(strstr(windows, "0.5"));
  g_free(windows);
  dt_assistant_plan_free(plan);
}

static void test_request_intent(void **state)
{
  (void)state;

  const guint saturation = dt_assistant_request_intent("un peu plus de saturation");
  assert_true(saturation & DT_ASSISTANT_INTENT_COLOR);
  assert_false(saturation & DT_ASSISTANT_INTENT_EXPOSURE);

  const guint brighter = dt_assistant_request_intent("rends l'image plus claire");
  assert_true(brighter & DT_ASSISTANT_INTENT_EXPOSURE);
  assert_false(brighter & DT_ASSISTANT_INTENT_COLOR);

  const guint mixed
    = dt_assistant_request_intent("plus de saturation et un peu plus clair");
  assert_true(mixed & DT_ASSISTANT_INTENT_COLOR);
  assert_true(mixed & DT_ASSISTANT_INTENT_EXPOSURE);

  assert_true(dt_assistant_request_intent("moins de contraste")
              & DT_ASSISTANT_INTENT_TONALITY);
  assert_true(dt_assistant_request_intent("plus de piqué")
              & DT_ASSISTANT_INTENT_DETAIL);
  assert_true(dt_assistant_request_intent("balance des blancs plus chaude")
              & DT_ASSISTANT_INTENT_COLOR);

  assert_int_equal(dt_assistant_request_intent("fais quelque chose de beau"),
                   DT_ASSISTANT_INTENT_NONE);
  assert_int_equal(dt_assistant_request_intent(NULL), DT_ASSISTANT_INTENT_NONE);
}

static void test_intent_prompt(void **state)
{
  (void)state;

  assert_null(dt_assistant_intent_prompt(DT_ASSISTANT_INTENT_COLOR, FALSE));

  char *color = dt_assistant_intent_prompt(DT_ASSISTANT_INTENT_COLOR, TRUE);
  assert_non_null(color);
  assert_non_null(strstr(color, "color/saturation"));
  assert_non_null(strstr(color, "empty changes array"));
  g_free(color);

  char *general = dt_assistant_intent_prompt(DT_ASSISTANT_INTENT_NONE, TRUE);
  assert_non_null(general);
  assert_non_null(strstr(general, "priority"));
  g_free(general);
}

static void test_plan_scope_filter(void **state)
{
  (void)state;
  dt_assistant_plan_t *plan = _new_plan();
  _add_change(plan, "exposure", "exposure", 0.3f);
  _add_change(plan, "colorbalancergb", "saturation_global", 0.1f);
  _add_change(plan, "filmicrgb", "contrast", 0.2f);
  _add_change(plan, "filmicrgb", "saturation", 0.1f);

  char *note = NULL;
  const guint removed
    = dt_assistant_plan_limit_to_intent(plan, DT_ASSISTANT_INTENT_COLOR, &note);
  assert_int_equal(removed, 2);
  assert_non_null(note);
  assert_non_null(strstr(note, "exposure.exposure"));
  assert_non_null(strstr(note, "filmicrgb.contrast"));
  assert_int_equal(plan->changes->len, 2);

  dt_assistant_change_t *first = g_ptr_array_index(plan->changes, 0);
  dt_assistant_change_t *second = g_ptr_array_index(plan->changes, 1);
  assert_string_equal(first->operation, "colorbalancergb");
  assert_string_equal(second->param, "saturation");

  g_free(note);
  dt_assistant_plan_free(plan);
}

static void test_plan_scope_filter_mixed(void **state)
{
  (void)state;
  dt_assistant_plan_t *plan = _new_plan();
  _add_change(plan, "exposure", "exposure", 0.3f);
  _add_change(plan, "colorbalancergb", "vibrance", 0.1f);

  char *note = NULL;
  assert_int_equal(dt_assistant_plan_limit_to_intent(
                     plan,
                     DT_ASSISTANT_INTENT_COLOR | DT_ASSISTANT_INTENT_EXPOSURE,
                     &note),
                   0);
  assert_null(note);
  assert_int_equal(plan->changes->len, 2);
  dt_assistant_plan_free(plan);
}

static void test_plan_scope_filter_overlap(void **state)
{
  (void)state;

  // Color Balance RGB contrast is both a color and a tonal change.
  dt_assistant_plan_t *tonal = _new_plan();
  _add_change(tonal, "exposure", "exposure", 0.3f);
  _add_change(tonal, "colorbalancergb", "contrast", 0.1f);
  assert_int_equal(dt_assistant_plan_limit_to_intent(
                     tonal, DT_ASSISTANT_INTENT_TONALITY, NULL),
                   1);
  assert_int_equal(tonal->changes->len, 1);
  dt_assistant_plan_free(tonal);

  // Tone Equalizer can implement a brightness request.
  dt_assistant_plan_t *bright = _new_plan();
  _add_change(bright, "toneequal", "shadows", 0.2f);
  _add_change(bright, "colorbalancergb", "vibrance", 0.1f);
  assert_int_equal(dt_assistant_plan_limit_to_intent(
                     bright, DT_ASSISTANT_INTENT_EXPOSURE, NULL),
                   1);
  assert_int_equal(bright->changes->len, 1);
  dt_assistant_plan_free(bright);
}

static void test_plan_scope_filter_general(void **state)
{
  (void)state;
  dt_assistant_plan_t *plan = _new_plan();
  _add_change(plan, "exposure", "exposure", 0.3f);
  _add_change(plan, "colorbalancergb", "saturation_global", 0.1f);

  char *note = NULL;
  assert_int_equal(dt_assistant_plan_limit_to_intent(
                     plan, DT_ASSISTANT_INTENT_NONE, &note),
                   0);
  assert_null(note);
  assert_int_equal(plan->changes->len, 2);
  dt_assistant_plan_free(plan);
}

static void test_merge_refined_plan(void **state)
{
  (void)state;
  dt_assistant_plan_t *base = _new_plan();
  base->summary = g_strdup("first plan");
  dt_assistant_change_t *exposure
    = _add_change(base, "exposure", "exposure", 0.5f);
  exposure->reason = g_strdup("initial exposure");
  _add_change(base, "colorbalancergb", "vibrance", 0.1f);

  dt_assistant_plan_t *delta = _new_plan();
  delta->summary = g_strdup("refinement");
  dt_assistant_change_t *adjusted
    = _add_change(delta, "exposure", "exposure", 0.2f);
  adjusted->reason = g_strdup("reduce exposure");
  _add_change(delta, "colorbalancergb", "saturation_global", 0.1f);

  dt_assistant_plan_merge(base, delta);
  assert_int_equal(base->changes->len, 3);
  assert_string_equal(exposure->reason, "reduce exposure");
  assert_true(fabsf(exposure->proposed - 0.2f) < 1e-6f);
  assert_non_null(strstr(base->summary, "first plan"));
  assert_non_null(strstr(base->summary, "refinement"));

  const dt_assistant_change_t *saturation = NULL;
  for(guint i = 0; i < base->changes->len; i++)
  {
    const dt_assistant_change_t *change = g_ptr_array_index(base->changes, i);
    if(!strcmp(change->operation, "colorbalancergb")
       && !strcmp(change->param, "saturation_global"))
      saturation = change;
  }
  assert_non_null(saturation);
  assert_true(fabsf(saturation->proposed - 0.1f) < 1e-6f);

  dt_assistant_plan_free(delta);
  dt_assistant_plan_free(base);
}

static void test_system_prompt_few_shot(void **state)
{
  (void)state;
  char *prompt = dt_assistant_system_prompt(0);
  assert_non_null(prompt);
  assert_non_null(strstr(prompt, "JSON schema"));
  assert_non_null(strstr(prompt, "Worked examples"));
  assert_non_null(strstr(prompt, "Example 1"));
  assert_non_null(strstr(prompt, "Example 2"));
  assert_non_null(strstr(prompt, "Example 3"));
  assert_non_null(strstr(prompt, "asks only for a little more saturation"));
  assert_non_null(strstr(prompt, "changes"));
  assert_non_null(strstr(prompt, "Available modules"));
  assert_non_null(strstr(prompt, "Tone & Texture"));
  assert_non_null(strstr(prompt, "use for:"));
  assert_non_null(strstr(prompt, "[Mid-tones]"));
  assert_non_null(strstr(prompt, "internal name means mid-tones"));
  g_free(prompt);

  // Intent-aware prompt sorts the relevant modules first.
  char *color_prompt
    = dt_assistant_system_prompt(DT_ASSISTANT_INTENT_COLOR);
  assert_non_null(color_prompt);
  assert_non_null(strstr(color_prompt, "start from these modules"));
  assert_non_null(strstr(color_prompt, "`colorbalancergb`"));
  g_free(color_prompt);
}

int main(int argc, char *argv[])
{
  (void)argc;
  (void)argv;
  const struct CMUnitTest tests[] = {
    cmocka_unit_test_setup_teardown(test_parse_basic, _setup, _teardown),
    cmocka_unit_test_setup_teardown(test_parse_markdown_fence, _setup, _teardown),
    cmocka_unit_test_setup_teardown(test_parse_invalid, _setup, _teardown),
    cmocka_unit_test_setup_teardown(test_trim_duplicates, _setup, _teardown),
    cmocka_unit_test_setup_teardown(test_trim_cap_five, _setup, _teardown),
    cmocka_unit_test_setup_teardown(test_trim_new_module_cap, _setup, _teardown),
    cmocka_unit_test_setup_teardown(test_trim_tone_mapper_policy, _setup, _teardown),
    cmocka_unit_test_setup_teardown(test_trim_for_dev_sees_target_modules,
                                    _setup, _teardown),
    cmocka_unit_test_setup_teardown(test_trim_no_preference_keeps_tone_mapper,
                                    _setup, _teardown),
    cmocka_unit_test_setup_teardown(test_trim_noop, _setup, _teardown),
    cmocka_unit_test_setup_teardown(test_batch_exposure_fallback, _setup, _teardown),
    cmocka_unit_test_setup_teardown(test_validate_range_and_delta, _setup, _teardown),
    cmocka_unit_test_setup_teardown(test_validate_structure, _setup, _teardown),
    cmocka_unit_test_setup_teardown(test_clamp_then_validate, _setup, _teardown),
    cmocka_unit_test_setup_teardown(test_allowed_windows, _setup, _teardown),
    cmocka_unit_test_setup_teardown(test_request_intent, _setup, _teardown),
    cmocka_unit_test_setup_teardown(test_intent_prompt, _setup, _teardown),
    cmocka_unit_test_setup_teardown(test_plan_scope_filter, _setup, _teardown),
    cmocka_unit_test_setup_teardown(test_plan_scope_filter_mixed, _setup, _teardown),
    cmocka_unit_test_setup_teardown(test_plan_scope_filter_overlap, _setup, _teardown),
    cmocka_unit_test_setup_teardown(test_plan_scope_filter_general, _setup, _teardown),
    cmocka_unit_test_setup_teardown(test_merge_refined_plan, _setup, _teardown),
    cmocka_unit_test_setup_teardown(test_system_prompt_few_shot, _setup, _teardown),
  };

  return cmocka_run_group_tests(tests, NULL, NULL);
}

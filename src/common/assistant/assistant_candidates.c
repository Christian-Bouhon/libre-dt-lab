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

#include "common/assistant/assistant_candidates.h"

#include "common/assistant/assistant_actions.h"
#include "common/assistant/assistant_catalog.h"
#include "common/assistant/assistant_diagnosis.h"
#include "common/darktable.h"
#include "develop/develop.h"

#include <json-glib/json-glib.h>
#include <math.h>
#include <string.h>

#define CANDIDATE_MAX_CHANGES 5

static gboolean _module_enabled_for_dev(dt_develop_t *dev, const char *operation)
{
  if(!dev || !operation) return FALSE;
  for(GList *l = dev->iop; l; l = g_list_next(l))
  {
    dt_iop_module_t *module = l->data;
    if(module && module->enabled && !g_strcmp0(module->op, operation))
      return TRUE;
  }
  return FALSE;
}

// the active tone mapper owns part of the contrast. When it is already hard,
// reducing its own contrast avoids pushing more work onto the tone engine.
static const char *_tone_mapper_contrast_for_dev(dt_develop_t *dev,
                                                 const char **param)
{
  static const struct
  {
    const char *operation;
    const char *parameter;
  } mappers[] = {
    { "3dcf", "contrast" },
    { "agx", "curve_contrast_around_pivot" },
    { "filmicrgb", "contrast" },
    { "sigmoid", "middle_grey_contrast" },
  };

  for(guint i = 0; i < G_N_ELEMENTS(mappers); i++)
  {
    if(_module_enabled_for_dev(dev, mappers[i].operation)
       && dt_assistant_catalog_is_allowed(mappers[i].operation))
    {
      if(param) *param = mappers[i].parameter;
      return mappers[i].operation;
    }
  }
  return NULL;
}

static gboolean _stats_double(JsonObject *object, const char *key, double *out)
{
  if(!object || !key || !out) return FALSE;
  if(!json_object_has_member(object, key)) return FALSE;
  JsonNode *node = json_object_get_member(object, key);
  if(!node || !JSON_NODE_HOLDS_VALUE(node)) return FALSE;
  const GType type = json_node_get_value_type(node);
  if(type != G_TYPE_DOUBLE && type != G_TYPE_INT64 && type != G_TYPE_INT)
    return FALSE;
  *out = json_node_get_double(node);
  return TRUE;
}

// Mirrors _change_scope() in assistant_actions.c for the parameters this
// engine proposes. A request with a recognised scope only accepts changes in
// that scope; an analyse request (intent 0) accepts all of them.
static guint _scope_for(const char *operation, const char *param)
{
  if(!g_strcmp0(operation, "exposure"))
    return DT_ASSISTANT_INTENT_EXPOSURE;
  if(!g_strcmp0(operation, "toneequal"))
    return DT_ASSISTANT_INTENT_EXPOSURE | DT_ASSISTANT_INTENT_TONALITY;
  if(!g_strcmp0(operation, "contrast"))
  {
    if(!g_strcmp0(param, "colorful_contrast")
       || !g_strcmp0(param, "contrast_balance"))
      return DT_ASSISTANT_INTENT_COLOR | DT_ASSISTANT_INTENT_TONALITY;
    if(!g_strcmp0(param, "color_balance"))
      return DT_ASSISTANT_INTENT_COLOR;
    return DT_ASSISTANT_INTENT_TONALITY;
  }
  if(!g_strcmp0(operation, "colorbalancergb"))
  {
    if(!g_strcmp0(param, "contrast"))
      return DT_ASSISTANT_INTENT_COLOR | DT_ASSISTANT_INTENT_TONALITY;
    return DT_ASSISTANT_INTENT_COLOR;
  }
  return 0;
}

static gboolean _add_change(JsonBuilder *builder,
                            dt_develop_t *dev,
                            GHashTable *seen,
                            const guint intent,
                            const char *operation,
                            const char *param,
                            const float delta,
                            const char *reason)
{
  if(!operation || !param || !reason) return FALSE;
  if(g_hash_table_size(seen) >= CANDIDATE_MAX_CHANGES) return FALSE;
  if(intent && !(_scope_for(operation, param) & intent)) return FALSE;
  if(!dt_assistant_catalog_is_allowed(operation)) return FALSE;

  const dt_assistant_catalog_module_t *module
    = dt_assistant_catalog_get(operation);
  if(!module) return FALSE;
  const dt_assistant_catalog_param_t *info
    = dt_assistant_catalog_param(module, param);
  if(!info) return FALSE;

  float current = 0.0f;
  if(!dt_assistant_module_float_for_dev(dev, operation, param, &current))
    return FALSE;

  float proposed = current + delta;
  proposed = CLAMP(proposed, current - info->max_delta,
                   current + info->max_delta);
  // the tone engine's CSF adaptation is only useful in a narrow band: below
  // 40% it barely protects the midtones, above 60% it flattens the response.
  if(!g_strcmp0(operation, "contrast")
     && !g_strcmp0(param, "csf_adaptation"))
  {
    proposed = CLAMP(proposed, 0.4f, 0.6f);
    // do not reverse a change only to pull an existing out-of-band value back:
    // when the user already sits above or below the band, leave it alone.
    if((current < 0.4f && proposed < current)
       || (current > 0.6f && proposed > current))
      return FALSE;
  }
  if(!isfinite(proposed) || fabsf(proposed - current) < 1e-4f) return FALSE;

  char *key = g_strdup_printf("%s.%s", operation, param);
  const gboolean duplicate = g_hash_table_contains(seen, key);
  if(!duplicate) g_hash_table_add(seen, key);
  else g_free(key);
  if(duplicate) return FALSE;

  json_builder_begin_object(builder);
  json_builder_set_member_name(builder, "operation");
  json_builder_add_string_value(builder, operation);
  json_builder_set_member_name(builder, "param");
  json_builder_add_string_value(builder, param);
  json_builder_set_member_name(builder, "value");
  json_builder_add_double_value(builder, proposed);
  json_builder_set_member_name(builder, "reason");
  json_builder_add_string_value(builder, reason);
  json_builder_end_object(builder);
  return TRUE;
}

static void _add_diagnosis(JsonBuilder *builder,
                           dt_develop_t *dev,
                           GHashTable *seen,
                           const guint intent,
                           const dt_assistant_diagnosis_t *diagnosis,
                           const gboolean refine,
                           const double spread,
                           const double p50,
                           const gboolean contrasty)
{
  if(!diagnosis) return;

  const float scale
    = (diagnosis->confidence < 0.4f || refine) ? 0.5f : 1.0f;
  float contrast = 0.0f;
  float saturation = 0.0f;

  if(!refine)
  {
    if(!g_strcmp0(diagnosis->look, "cinematic"))
    {
      contrast += 0.15f;
      saturation -= 0.10f;
    }
    else if(!g_strcmp0(diagnosis->look, "food"))
    {
      contrast += 0.10f;
      saturation += 0.15f;
    }
    else if(!g_strcmp0(diagnosis->look, "portrait"))
    {
      contrast += 0.05f;
      saturation += 0.05f;
    }
    else if(!g_strcmp0(diagnosis->look, "landscape"))
    {
      contrast += 0.10f;
      saturation += 0.10f;
    }
    else if(!g_strcmp0(diagnosis->look, "street"))
    {
      contrast += 0.15f;
      saturation -= 0.05f;
    }
    else if(!g_strcmp0(diagnosis->look, "macro"))
    {
      contrast += 0.10f;
      saturation += 0.05f;
    }
    else if(!g_strcmp0(diagnosis->look, "concert"))
    {
      contrast += 0.15f;
      saturation -= 0.05f;
    }
  }

  if(dt_assistant_diagnosis_has_issue(diagnosis, "flat_contrast")
     && spread < 0.75 && !contrasty)
    contrast += 0.15f;
  if(dt_assistant_diagnosis_has_issue(diagnosis, "muted_colors"))
    saturation += 0.10f;

  // a look that adds contrast on an already hard render only makes the tone
  // mapper's work worse. Keep the saturation part and drop the contrast part.
  if(contrasty && contrast > 0.0f) contrast = 0.0f;

  if(fabsf(contrast) > 1e-4f)
    _add_change(builder, dev, seen, intent, "contrast", "global_scale",
                contrast * scale, _("scene diagnosis"));
  if(fabsf(saturation) > 1e-4f)
    _add_change(builder, dev, seen, intent, "colorbalancergb",
                "saturation_global", saturation * scale,
                _("scene diagnosis"));

  if(dt_assistant_diagnosis_has_issue(diagnosis, "overexposed")
     && p50 > 0.35)
    _add_change(builder, dev, seen, intent, "exposure", "exposure",
                -0.3f * scale, _("scene diagnosis"));
  if(dt_assistant_diagnosis_has_issue(diagnosis, "underexposed")
     && p50 < 0.12)
    _add_change(builder, dev, seen, intent, "exposure", "exposure",
                0.3f * scale, _("scene diagnosis"));
}

static char *_build(dt_develop_t *dev,
                    JsonObject *stats,
                    const dt_assistant_diagnosis_t *diagnosis,
                    const gboolean refine,
                    const guint intent,
                    char **error)
{
  double p5 = 0.0;
  double p50 = 0.0;
  double p95 = 0.0;
  double spread = 0.0;
  double clip_low = 0.0;
  double clip_high = 0.0;
  double sat_p50 = 0.0;
  double sat_p95 = 0.0;
  double suggested_ev = 0.0;
  double subject_p10 = 0.0;
  double subject_spread = 0.0;
  double subject_clip_low = 0.0;
  double subject_pct = 0.0;

  _stats_double(stats, "luma_p5", &p5);
  _stats_double(stats, "luma_p50", &p50);
  _stats_double(stats, "luma_p95", &p95);
  _stats_double(stats, "contrast_spread", &spread);
  _stats_double(stats, "clip_low_pct", &clip_low);
  _stats_double(stats, "clip_high_pct", &clip_high);
  _stats_double(stats, "saturation_p50", &sat_p50);
  _stats_double(stats, "saturation_p95", &sat_p95);
  const gboolean has_ev
    = _stats_double(stats, "suggested_exposure_ev", &suggested_ev);
  const gboolean has_subject
    = _stats_double(stats, "subject_p10", &subject_p10);
  _stats_double(stats, "subject_contrast_spread", &subject_spread);
  _stats_double(stats, "subject_clip_low_pct", &subject_clip_low);
  _stats_double(stats, "subject_pct", &subject_pct);
  // the central subject mask can be too small to trust: a distant subject or
  // a mostly empty central crop then falls back to the scene diagnosis.
  const gboolean subject_reliable = has_subject && subject_pct >= 5.0;

  JsonBuilder *builder = json_builder_new();
  json_builder_begin_object(builder);
  json_builder_set_member_name(builder, "changes");
  json_builder_begin_array(builder);
  GHashTable *seen
    = g_hash_table_new_full(g_str_hash, g_str_equal, g_free, NULL);

  float exposure_delta = 0.0f;
  if(has_ev && fabs(suggested_ev) >= 0.15)
  {
    exposure_delta = (float)suggested_ev;
    // A positive exposure change on clipped highlights only makes them worse.
    if(clip_high > 0.5 && exposure_delta > 0.0f) exposure_delta = 0.0f;
    if(fabsf(exposure_delta) >= 0.15f)
    {
      const char *reason;
      if(exposure_delta > 0.0f)
        reason = p50 < 0.12 ? _("the image is dark")
                            : _("the exposure suggestion");
      else
        reason = p50 > 0.35 ? _("the image is bright")
                            : _("the exposure suggestion");
      _add_change(builder, dev, seen, intent, "exposure", "exposure",
                  exposure_delta, reason);
    }
  }

  const char *tone_module = dt_assistant_tone_engine_for_dev(dev);
  const gboolean use_toneequal = !g_strcmp0(tone_module, "toneequal");
  const gboolean use_contrast_gains = !g_strcmp0(tone_module, "contrast");

  const gboolean diagnosis_hard
    = diagnosis && !g_strcmp0(diagnosis->light_contrast, "hard")
      && (spread >= 0.55 || (subject_reliable && subject_spread >= 0.55));
  const gboolean contrasty
    = spread > 0.85
      || (subject_reliable && subject_spread > 0.90 && spread > 0.50)
      || diagnosis_hard;

  if(clip_high > 0.5 || p95 > 0.99)
  {
    if(exposure_delta > -0.3f)
    {
      if(use_toneequal)
      {
        _add_change(builder, dev, seen, intent, "toneequal", "highlights",
                    -0.25f, _("highlights are clipping"));
        _add_change(builder, dev, seen, intent, "toneequal", "whites",
                    -0.15f, _("highlights are clipping"));
      }
      else if(use_contrast_gains)
        _add_change(builder, dev, seen, intent, "contrast", "gain_highlights",
                    -0.2f, _("highlights are clipping"));
    }
  }
  else if(diagnosis
          && dt_assistant_diagnosis_has_issue(diagnosis, "clipped_highlights")
          && clip_high > 0.2)
  {
    const float scale
      = (diagnosis->confidence < 0.4f || refine) ? 0.5f : 1.0f;
    if(use_toneequal)
    {
      _add_change(builder, dev, seen, intent, "toneequal", "highlights",
                  -0.2f * scale, _("scene diagnosis"));
      _add_change(builder, dev, seen, intent, "toneequal", "whites",
                  -0.1f * scale, _("scene diagnosis"));
    }
    else if(use_contrast_gains)
      _add_change(builder, dev, seen, intent, "contrast", "gain_highlights",
                  -0.15f * scale, _("scene diagnosis"));
  }

  // the global percentiles are dominated by a bright studio background, so the
  // shadow decision starts from the central subject mask and takes the scene
  // diagnosis as reinforcement when the mask is small or the subject is not
  // measurably crushed.
  float shadow_lift = 0.0f;
  if(subject_reliable)
  {
    if(subject_p10 < 0.08 || subject_clip_low > 2.0)
      shadow_lift = 1.0f;
    else if(subject_p10 < 0.12)
      shadow_lift = 0.5f;
  }
  const float diagnosis_scale
    = (diagnosis && diagnosis->confidence < 0.4f) || refine ? 0.5f : 1.0f;
  if(diagnosis
     && dt_assistant_diagnosis_has_issue(diagnosis, "crushed_shadows"))
  {
    if(subject_reliable)
    {
      if(shadow_lift > 0.0f)
        shadow_lift = fmaxf(shadow_lift, 0.5f * diagnosis_scale);
      else if(diagnosis->confidence > 0.7f)
        shadow_lift = 0.5f * diagnosis_scale;
    }
    else
      shadow_lift = fmaxf(shadow_lift, 0.5f * diagnosis_scale);
  }
  if(shadow_lift == 0.0f && !subject_reliable
     && (clip_low > 1.0 || p5 < 0.02))
    shadow_lift = 0.5f;

  if(shadow_lift > 0.0f && exposure_delta < 0.3f)
  {
    const char *reason = subject_reliable ? _("subject shadows are crushed")
                                          : _("shadows are crushed");
    if(use_toneequal)
    {
      _add_change(builder, dev, seen, intent, "toneequal", "deep_blacks",
                  0.25f * shadow_lift, reason);
      _add_change(builder, dev, seen, intent, "toneequal", "shadows",
                  0.2f * shadow_lift, reason);
    }
    else if(use_contrast_gains)
    {
      _add_change(builder, dev, seen, intent, "contrast", "gain_shadows",
                  0.2f * shadow_lift, reason);
      float csf = 0.5f;
      if(dt_assistant_module_float_for_dev(dev, "contrast", "csf_adaptation",
                                           &csf))
      {
        const float delta = CLAMP(0.6f - csf, 0.0f, 0.1f * shadow_lift);
        if(delta > 1e-4f)
          _add_change(builder, dev, seen, intent, "contrast", "csf_adaptation",
                      delta, _("protect the midtones while lifting shadows"));
      }
    }
  }

  // an already hard render gets a small reduction on the active tone mapper
  // and the tone engine, each carrying half of the correction so the two do
  // not stack into a flat result.
  if(contrasty)
  {
    const char *mapper_param = NULL;
    const char *mapper_op = _tone_mapper_contrast_for_dev(dev, &mapper_param);
    const gboolean split = mapper_op && tone_module;
    if(mapper_op)
      _add_change(builder, dev, seen, intent, mapper_op, mapper_param,
                  split ? -0.1f : -0.15f,
                  _("the render is already contrasty"));
    if(use_contrast_gains)
      _add_change(builder, dev, seen, intent, "contrast", "global_scale",
                  split ? -0.1f : -0.15f,
                  _("the render is already contrasty"));
    else if(use_toneequal)
    {
      _add_change(builder, dev, seen, intent, "toneequal", "highlights",
                  -0.1f, _("the render is already contrasty"));
      _add_change(builder, dev, seen, intent, "toneequal", "shadows",
                  0.1f, _("the render is already contrasty"));
    }
  }

  _add_diagnosis(builder, dev, seen, intent, diagnosis, refine, spread, p50,
                 contrasty);

  if(!contrasty && spread > 0.0 && spread < 0.45)
  {
    if(!_add_change(builder, dev, seen, intent, "contrast", "global_scale",
                    0.15f, _("the image has low contrast")))
      _add_change(builder, dev, seen, intent, "colorbalancergb", "contrast",
                  0.1f, _("the image has low contrast"));
  }

  if(sat_p50 > 0.0 && sat_p50 < 0.08)
  {
    if(!_add_change(builder, dev, seen, intent, "colorbalancergb",
                    "saturation_global", 0.12f, _("colors are muted")))
      _add_change(builder, dev, seen, intent, "contrast", "colorful_contrast",
                  0.1f, _("colors are muted"));
    _add_change(builder, dev, seen, intent, "colorbalancergb", "vibrance",
                0.08f, _("colors are muted"));
  }

  if(sat_p95 > 0.0 && sat_p95 - sat_p50 < 0.12)
  {
    if(!_add_change(builder, dev, seen, intent, "contrast",
                    "colorful_contrast", 0.1f,
                    _("low color separation")))
      _add_change(builder, dev, seen, intent, "colorbalancergb", "contrast",
                  0.1f, _("low color separation"));
  }

  const guint count = g_hash_table_size(seen);
  g_hash_table_destroy(seen);
  json_builder_end_array(builder);

  if(count == 0)
  {
    json_builder_end_object(builder);
    g_object_unref(builder);
    if(error) *error = g_strdup(_("no confident local adjustment"));
    return NULL;
  }

  json_builder_set_member_name(builder, "summary");
  if(diagnosis)
  {
    char *summary = dt_assistant_diagnosis_summary(diagnosis);
    json_builder_add_string_value(builder, summary);
    g_free(summary);
  }
  else
    json_builder_add_string_value(
      builder, _("Local suggestion based on the image statistics."));
  json_builder_end_object(builder);

  JsonNode *root = json_builder_get_root(builder);
  JsonGenerator *generator = json_generator_new();
  json_generator_set_root(generator, root);
  char *result = json_generator_to_data(generator, NULL);

  json_node_free(root);
  g_object_unref(generator);
  g_object_unref(builder);
  return result;
}

static char *_for_dev_full(dt_develop_t *dev,
                           const char *stats_json,
                           const dt_assistant_diagnosis_t *diagnosis,
                           const gboolean refine,
                           guint intent,
                           char **error)
{
  if(error) *error = NULL;
  if(!dev || !stats_json)
  {
    if(error) *error = g_strdup(_("no image statistics"));
    return NULL;
  }

  JsonParser *parser = json_parser_new();
  if(!json_parser_load_from_data(parser, stats_json, -1, NULL))
  {
    g_object_unref(parser);
    if(error) *error = g_strdup(_("invalid image statistics"));
    return NULL;
  }

  JsonNode *root = json_parser_get_root(parser);
  if(!root || !JSON_NODE_HOLDS_OBJECT(root))
  {
    g_object_unref(parser);
    if(error) *error = g_strdup(_("invalid image statistics"));
    return NULL;
  }

  char *result = _build(dev, json_node_get_object(root), diagnosis, refine,
                        intent, error);
  g_object_unref(parser);
  return result;
}

char *dt_assistant_candidates_json_for_dev(dt_develop_t *dev,
                                           const char *stats_json,
                                           guint intent,
                                           char **error)
{
  return _for_dev_full(dev, stats_json, NULL, FALSE, intent, error);
}

char *dt_assistant_candidates_json_for_dev_with_diagnosis(
  dt_develop_t *dev,
  const char *stats_json,
  const dt_assistant_diagnosis_t *diagnosis,
  guint intent,
  char **error)
{
  return _for_dev_full(dev, stats_json, diagnosis, FALSE, intent, error);
}

char *dt_assistant_candidates_json_for_dev_with_diagnosis_refine(
  dt_develop_t *dev,
  const char *stats_json,
  const dt_assistant_diagnosis_t *diagnosis,
  guint intent,
  char **error)
{
  return _for_dev_full(dev, stats_json, diagnosis, TRUE, intent, error);
}

static char *_for_image_full(dt_imgid_t imgid,
                             const char *stats_json,
                             const dt_assistant_diagnosis_t *diagnosis,
                             const gboolean refine,
                             guint intent,
                             char **error)
{
  if(error) *error = NULL;
  if(!dt_is_valid_imgid(imgid))
  {
    if(error) *error = g_strdup(_("no image is open in the darkroom"));
    return NULL;
  }

  dt_develop_t dev;
  dt_dev_init(&dev, FALSE);
  dt_dev_load_image(&dev, imgid);
  dt_dev_pop_history_items_ext(&dev, dev.history_end);

  char *result = _for_dev_full(&dev, stats_json, diagnosis, refine, intent,
                               error);
  dt_dev_cleanup(&dev);
  return result;
}

char *dt_assistant_candidates_json_for_image(dt_imgid_t imgid,
                                             const char *stats_json,
                                             guint intent,
                                             char **error)
{
  return _for_image_full(imgid, stats_json, NULL, FALSE, intent, error);
}

char *dt_assistant_candidates_json_for_image_with_diagnosis(
  dt_imgid_t imgid,
  const char *stats_json,
  const dt_assistant_diagnosis_t *diagnosis,
  guint intent,
  char **error)
{
  return _for_image_full(imgid, stats_json, diagnosis, FALSE, intent, error);
}

char *dt_assistant_candidates_json_for_image_with_diagnosis_refine(
  dt_imgid_t imgid,
  const char *stats_json,
  const dt_assistant_diagnosis_t *diagnosis,
  guint intent,
  char **error)
{
  return _for_image_full(imgid, stats_json, diagnosis, TRUE, intent, error);
}

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on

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

#include "common/assistant/assistant_actions.h"

#include "common/assistant/assistant_catalog.h"
#include "common/assistant/assistant_stats.h"
#include "common/colorspaces.h"
#include "common/darktable.h"
#include "common/history.h"
#include "common/history_snapshot.h"
#include "common/iop_order.h"
#include "common/iop_profile.h"
#include "common/introspection.h"
#include "control/conf.h"
#include "control/control.h"
#include "control/signal.h"
#include "develop/develop.h"
#include "develop/imageop.h"
#include "libs/workflow_helpers.h"

#include <gmodule.h>
#include <json-glib/json-glib.h>
#include <math.h>
#include <string.h>

static const char *_tone_mapper_ops[] = {
  "agx", "filmicrgb", "sigmoid", "basecurve", "3dcf", "aces20", NULL
};

static gboolean _tone_mapper_enabled_for_dev(dt_develop_t *dev,
                                              const char *except_operation);

static gboolean _is_tone_mapper_op(const char *operation)
{
  for(int i = 0; _tone_mapper_ops[i]; i++)
    if(!g_strcmp0(_tone_mapper_ops[i], operation)) return TRUE;
  return FALSE;
}

static gboolean _field_for_op(const char *operation,
                              const char *param,
                              dt_iop_module_so_t **so_out,
                              dt_introspection_field_t **field_out)
{
  dt_iop_module_so_t *so = dt_iop_get_module_so(operation);
  if(!so || !so->get_f) return FALSE;
  dt_introspection_field_t *field = so->get_f(param);
  if(!field || field->header.type != DT_INTROSPECTION_TYPE_FLOAT) return FALSE;
  if(so_out) *so_out = so;
  if(field_out) *field_out = field;
  return TRUE;
}

static float _current_value(dt_iop_module_t *module,
                            dt_introspection_field_t *field)
{
  const void *base = NULL;
  if(module && module->enabled && module->params)
    base = module->params;
  else if(module && module->default_params)
    base = module->default_params;

  if(base)
    return *(float *)((char *)base + field->header.offset);
  return field->Float.Default;
}

static dt_iop_module_t *_find_module_in_dev(dt_develop_t *dev,
                                            const char *operation)
{
  if(!dev || !operation) return NULL;
  for(GList *l = dev->iop; l; l = g_list_next(l))
  {
    dt_iop_module_t *module = l->data;
    if(module && !g_strcmp0(module->op, operation)) return module;
  }
  for(GList *l = dev->alliop; l; l = g_list_next(l))
  {
    dt_iop_module_t *module = l->data;
    if(module && !g_strcmp0(module->op, operation)) return module;
  }
  return NULL;
}

gboolean dt_assistant_module_float_for_dev(dt_develop_t *dev,
                                           const char *operation,
                                           const char *param,
                                           float *value)
{
  dt_iop_module_so_t *so = NULL;
  dt_introspection_field_t *field = NULL;
  if(!_field_for_op(operation, param, &so, &field)) return FALSE;
  if(value)
    *value = _current_value(_find_module_in_dev(dev, operation), field);
  return TRUE;
}

const char *dt_assistant_tone_engine_for_dev(dt_develop_t *dev)
{
  char *preference = dt_conf_get_string(DT_ASSISTANT_CONF_TONE_TEXTURE);
  const gboolean contrast_allowed = dt_assistant_catalog_is_allowed("contrast");
  const gboolean toneequal_allowed
    = dt_assistant_catalog_is_allowed("toneequal");
  dt_iop_module_t *contrast = _find_module_in_dev(dev, "contrast");
  dt_iop_module_t *toneequal = _find_module_in_dev(dev, "toneequal");
  const gboolean contrast_active
    = contrast && contrast->enabled && dev && g_list_find(dev->iop, contrast);
  const gboolean toneequal_active
    = toneequal && toneequal->enabled && dev && g_list_find(dev->iop, toneequal);

  const char *result = NULL;
  if(!g_strcmp0(preference, "toneequal") && toneequal_allowed)
    result = "toneequal";
  else if(!g_strcmp0(preference, "contrast") && contrast_allowed)
    result = "contrast";
  else if(contrast_allowed && contrast_active)
    result = "contrast";
  else if(toneequal_allowed && toneequal_active)
    result = "toneequal";
  else if(contrast_allowed)
    result = "contrast";
  else if(toneequal_allowed)
    result = "toneequal";

  g_free(preference);
  return result;
}

gboolean dt_assistant_module_float(const char *operation,
                                   const char *param,
                                   float *value)
{
  return dt_assistant_module_float_for_dev(darktable.develop, operation,
                                           param, value);
}

static const char *_active_tone_mapper_for_dev(dt_develop_t *dev)
{
  if(!dev) return NULL;
  for(GList *l = dev->iop; l; l = g_list_next(l))
  {
    dt_iop_module_t *module = l->data;
    if(module && module->enabled && _is_tone_mapper_op(module->op))
      return module->op;
  }
  return NULL;
}

static void _menu_add(GPtrArray *menu, const char *operation)
{
  if(!operation || !operation[0]) return;
  if(!dt_assistant_catalog_is_allowed(operation)) return;
  if(!dt_assistant_catalog_get(operation)) return;
  for(guint i = 0; i < menu->len; i++)
    if(!g_strcmp0(g_ptr_array_index(menu, i), operation)) return;
  g_ptr_array_add(menu, (gpointer)operation);
}

// The full catalog is 64 parameters. A request never needs more than a
// handful, and a short menu keeps small models on the listed names. The
// parameters kept for the large modules are the ones a first pass uses; the
// validator still rejects anything outside the range or the delta.
static gboolean _param_in_menu(const char *operation, const char *param)
{
  static const char *const contrast_params[] = {
    "global_scale", "gain_highlights", "gain_shadows", "pivot_percentile",
    "csf_adaptation", "colorful_contrast", "contrast_balance",
    "color_balance", NULL
  };
  static const char *const dcf_params[] = {
    "contrast", "gamma", "vibrance", "input_exposure",
    "hl_desaturation", NULL
  };
  static const char *const harmonizer_params[] = {
    "anchor_hue", "pull_strength", "neutral_protection", NULL
  };
  static const char *const primaries_params[] = {
    "red_hue", "green_hue", "blue_hue", "achromatic_tint_purity", NULL
  };

  const char *const *keep = NULL;
  if(!g_strcmp0(operation, "contrast")) keep = contrast_params;
  else if(!g_strcmp0(operation, "3dcf")) keep = dcf_params;
  else if(!g_strcmp0(operation, "colorharmonizer")) keep = harmonizer_params;
  else if(!g_strcmp0(operation, "primaries")) keep = primaries_params;
  if(!keep) return TRUE;
  for(int i = 0; keep[i]; i++)
    if(!g_strcmp0(keep[i], param)) return TRUE;
  return FALSE;
}

static void _append_menu_module(GString *prompt, const char *operation)
{
  const dt_assistant_catalog_module_t *module
    = dt_assistant_catalog_get(operation);
  if(!module || !dt_iop_get_module_so(operation)) return;

  g_string_append_printf(prompt, "- %s (%s", module->operation, module->name);
  if(module->role && module->role[0])
    g_string_append_printf(prompt, ", role: %s", module->role);
  if(module->exclusive_role) g_string_append(prompt, ", exclusive tone mapper");
  g_string_append_c(prompt, ')');
  if(module->description && module->description[0])
    g_string_append_printf(prompt, ": %s", module->description);
  g_string_append_c(prompt, '\n');

  for(guint j = 0; j < module->params->len; j++)
  {
    dt_assistant_catalog_param_t *param = g_ptr_array_index(module->params, j);
    if(!_param_in_menu(module->operation, param->name)) continue;
    g_string_append_printf(prompt, "  - %s", param->name);
    if(param->label && param->label[0])
      g_string_append_printf(prompt, " [%s]", param->label);
    g_string_append_printf(prompt, " (max delta %.3g)", param->max_delta);
    const char *detail = (param->effect && param->effect[0])
                           ? param->effect
                           : param->description;
    if(detail && detail[0])
      g_string_append_printf(prompt, ": %s", detail);
    g_string_append_c(prompt, '\n');
  }
}

char *dt_assistant_system_prompt_for_dev(dt_develop_t *dev, guint intent)
{
  GString *prompt = g_string_new(NULL);

  g_string_append(prompt,
                  "You are a photography assistant inside darktable. Propose a "
                  "conservative first-pass set of slider adjustments for the "
                  "current image. The photographer reviews and refines them.\n"
                  "\n"
                  "Rules:\n"
                  "- use only the modules and parameters listed under "
                  "\"Available modules\", with their exact names; if the request "
                  "needs a slider that is not listed, omit it and return an "
                  "empty changes array when nothing listed fits.\n"
                  "- you may target active modules and inactive available "
                  "modules; targeting an inactive module enables it.\n"
                  "- at most 5 changes, one parameter per change, at most 2 new "
                  "modules, and never more than one tone mapper.\n"
                  "- respect each max delta: it is measured from the current "
                  "value, not from the range.\n"
                  "- adjust the active tone mapper from the context; when none "
                  "is active, use the preferred tone mapper. use Exposure for "
                  "global brightness.\n"
                  "- for color, prefer the selected color module and keep the "
                  "change conservative.\n"
                  "- never touch masks, curves, blending, crop, white balance, "
                  "lens correction, denoise, or file/export operations.\n"
                  "- use the image statistics and hints to justify each change. "
                  "if no adjustment is clearly useful, return an empty changes "
                  "array.\n"
                  "- the user request is authoritative: implement it directly, "
                  "without bonus exposure, tone, color or detail changes.\n"
                  "- return one JSON object only, with no markdown fences and no "
                  "prose. write summary and reason strings in the user "
                  "interface language given in the user message.\n");

  if(intent)
  {
    g_string_append(prompt, "- requested scope: ");
    gboolean first = TRUE;
    if(intent & DT_ASSISTANT_INTENT_COLOR)
    {
      g_string_append(prompt, "color/saturation");
      first = FALSE;
    }
    if(intent & DT_ASSISTANT_INTENT_EXPOSURE)
    {
      if(!first) g_string_append(prompt, ", ");
      g_string_append(prompt, "exposure/brightness");
      first = FALSE;
    }
    if(intent & DT_ASSISTANT_INTENT_TONALITY)
    {
      if(!first) g_string_append(prompt, ", ");
      g_string_append(prompt, "contrast/tonality");
      first = FALSE;
    }
    if(intent & DT_ASSISTANT_INTENT_DETAIL)
    {
      if(!first) g_string_append(prompt, ", ");
      g_string_append(prompt, "detail/sharpness");
    }
    g_string_append(prompt,
                    ". propose only changes in this scope; if nothing in "
                    "scope is useful, return an empty changes array.\n");
  }

  const float exposure_bias
    = CLAMP(dt_conf_get_float(DT_ASSISTANT_CONF_EXPOSURE_BIAS), -2.0f, 2.0f);
  if(fabsf(exposure_bias) > 0.01f)
    g_string_append_printf(prompt,
                           "- the photographer prefers a base exposure bias of "
                           "%+.1f EV. the image statistics already include it "
                           "in suggested_exposure_ev when highlights are safe; "
                           "do not add it twice.\n",
                           exposure_bias);

  char *tone_mapper = dt_conf_get_string(DT_ASSISTANT_CONF_TONE_MAPPER);
  if(tone_mapper && tone_mapper[0] && g_strcmp0(tone_mapper, "auto")
     && dt_assistant_catalog_is_allowed(tone_mapper))
  {
    const dt_assistant_catalog_module_t *module
      = dt_assistant_catalog_get(tone_mapper);
    if(module)
      g_string_append_printf(prompt,
                             "- preferred tone mapper: %s (`%s`); use it when "
                             "none is active, keep an active one.\n",
                             module->name, module->operation);
  }
  g_free(tone_mapper);

  char *tone_texture = dt_conf_get_string(DT_ASSISTANT_CONF_TONE_TEXTURE);
  if(!g_strcmp0(tone_texture, "toneequal"))
    g_string_append(prompt,
                    "- for local tone and texture work, prefer Tone Equalizer "
                    "(`toneequal`).\n");
  else if(!g_strcmp0(tone_texture, "auto"))
    g_string_append(prompt,
                    "- for local tone and texture work, use the active module, "
                    "or Tone & Texture (`contrast`) when none is active.\n");
  else
    g_string_append(prompt,
                    "- for local tone and texture work, prefer Tone & Texture "
                    "(`contrast`).\n");
  g_free(tone_texture);

  char *color = dt_conf_get_string(DT_ASSISTANT_CONF_COLOR);
  if(color && color[0] && g_strcmp0(color, "auto")
     && dt_assistant_catalog_is_allowed(color))
  {
    const dt_assistant_catalog_module_t *module = dt_assistant_catalog_get(color);
    if(module)
      g_string_append_printf(prompt,
                             "- preferred color module: %s (`%s`).\n",
                             module->name, module->operation);
  }
  g_free(color);

  char *detail = dt_conf_get_string(DT_ASSISTANT_CONF_DETAIL);
  if((intent & DT_ASSISTANT_INTENT_DETAIL) && detail && detail[0]
     && g_strcmp0(detail, "auto") && dt_assistant_catalog_is_allowed(detail))
  {
    const dt_assistant_catalog_module_t *module = dt_assistant_catalog_get(detail);
    if(module)
      g_string_append_printf(prompt,
                             "- preferred detail module: %s (`%s`).\n",
                             module->name, module->operation);
  }
  g_free(detail);

  g_string_append(prompt,
                  "\nJSON schema:\n"
                  "{\"summary\": \"short explanation\", \"changes\": ["
                  "{\"operation\": \"module op\", \"param\": \"parameter name\", "
                  "\"value\": 0.0, \"reason\": \"short reason\"}]}\n"
                  "\n"
                  "Example - the user asks only for a little more saturation:\n"
                  "{\"summary\": \"Increase saturation without changing "
                  "brightness.\", \"changes\": [{\"operation\": "
                  "\"colorbalancergb\", \"param\": \"saturation_global\", "
                  "\"value\": 0.1, \"reason\": \"requested more saturation\"}]}\n"
                  "\n"
                  "Available modules (only these are allowed):\n");

  GPtrArray *menu = g_ptr_array_new();
  _menu_add(menu, "exposure");

  const char *active = _active_tone_mapper_for_dev(dev);
  if(active)
    _menu_add(menu, active);
  else
    _menu_add(menu, dt_assistant_preferred_tone_mapper());

  _menu_add(menu, dt_assistant_tone_engine_for_dev(dev));

  char *preferred_color = dt_conf_get_string(DT_ASSISTANT_CONF_COLOR);
  if(preferred_color && preferred_color[0]
     && g_strcmp0(preferred_color, "auto")
     && dt_assistant_catalog_is_allowed(preferred_color))
    _menu_add(menu, preferred_color);
  else
    _menu_add(menu, "colorbalancergb");
  g_free(preferred_color);

  if(intent & DT_ASSISTANT_INTENT_DETAIL)
  {
    char *preferred_detail = dt_conf_get_string(DT_ASSISTANT_CONF_DETAIL);
    if(preferred_detail && preferred_detail[0]
       && g_strcmp0(preferred_detail, "auto")
       && dt_assistant_catalog_is_allowed(preferred_detail))
      _menu_add(menu, preferred_detail);
    else
      _menu_add(menu, "sharpen");
    g_free(preferred_detail);
  }

  for(guint i = 0; i < menu->len; i++)
    _append_menu_module(prompt, g_ptr_array_index(menu, i));

  g_ptr_array_free(menu, TRUE);
  return g_string_free(prompt, FALSE);
}

char *dt_assistant_system_prompt(guint intent)
{
  return dt_assistant_system_prompt_for_dev(NULL, intent);
}

// Case-fold and strip accents so "saturé", "Saturation" and "sature" all match
// the same keyword.
static char *_fold_text(const char *text)
{
  if(!text) return g_strdup("");
  char *casefolded = g_utf8_casefold(text, -1);
  char *normalized = g_utf8_normalize(casefolded, -1, G_NORMALIZE_ALL);
  g_free(casefolded);
  if(!normalized) return g_strdup("");

  GString *out = g_string_new(NULL);
  for(char *p = normalized; *p;)
  {
    const gunichar ch = g_utf8_get_char(p);
    if(!g_unichar_combining_class(ch)) g_string_append_unichar(out, ch);
    p = g_utf8_next_char(p);
  }
  g_free(normalized);
  return g_string_free(out, FALSE);
}

static gboolean _matches_any(const char *text, const char *const *words)
{
  for(int i = 0; words[i]; i++)
    if(strstr(text, words[i])) return TRUE;
  return FALSE;
}

guint dt_assistant_request_intent(const char *request)
{
  if(!request || !request[0]) return DT_ASSISTANT_INTENT_NONE;

  char *folded = _fold_text(request);
  guint intent = DT_ASSISTANT_INTENT_NONE;

  static const char *const color_words[] = {
    "satur", "couleur", "color", "chroma", "vibrance", "vibrant",
    "vif", "vive", "terne", "muted", "fade", "peps",
    "balance des blancs", "white balance", "temperature", "teinte", "tint",
    "chaud", "froid", "warm", "cool", NULL
  };
  static const char *const exposure_words[] = {
    "expos", "luminos", "bright", "sombre", "dark", "clair", "light",
    "highlights", "ombre", "shadow", "eclair", "assombr", "black", "noir",
    NULL
  };
  static const char *const tonality_words[] = {
    "contrast", "tonal", "courbe", "curve", "punch", "plat", "flat",
    "dynamique", "dynamic", "gamma", "recuper", NULL
  };
  static const char *const detail_words[] = {
    "nettet", "sharp", "detail", "texture", "pique", "acutance",
    "bruit", "noise", NULL
  };

  if(_matches_any(folded, color_words)) intent |= DT_ASSISTANT_INTENT_COLOR;
  if(_matches_any(folded, exposure_words)) intent |= DT_ASSISTANT_INTENT_EXPOSURE;
  if(_matches_any(folded, tonality_words)) intent |= DT_ASSISTANT_INTENT_TONALITY;
  if(_matches_any(folded, detail_words)) intent |= DT_ASSISTANT_INTENT_DETAIL;

  g_free(folded);
  return intent;
}

char *dt_assistant_intent_prompt(guint intent, gboolean explicit_request)
{
  if(!explicit_request) return NULL;

  GString *out = g_string_new(NULL);
  if(!intent)
  {
    g_string_append(out,
                    "The user request has priority over the image statistics. "
                    "Propose only changes that directly implement it; do not add "
                    "exposure, tone mapper, contrast or detail changes as a "
                    "bonus.\n");
    return g_string_free(out, FALSE);
  }

  g_string_append(out,
                  "Requested scope (the user request has priority over the "
                  "image statistics): ");
  gboolean first = TRUE;
  if(intent & DT_ASSISTANT_INTENT_COLOR)
  {
    g_string_append(out, "color/saturation");
    first = FALSE;
  }
  if(intent & DT_ASSISTANT_INTENT_EXPOSURE)
  {
    if(!first) g_string_append(out, ", ");
    g_string_append(out, "exposure/brightness");
    first = FALSE;
  }
  if(intent & DT_ASSISTANT_INTENT_TONALITY)
  {
    if(!first) g_string_append(out, ", ");
    g_string_append(out, "contrast/tonality");
    first = FALSE;
  }
  if(intent & DT_ASSISTANT_INTENT_DETAIL)
  {
    if(!first) g_string_append(out, ", ");
    g_string_append(out, "detail/sharpness");
  }
  g_string_append(out,
                  ". Propose only changes that directly implement this scope; "
                  "do not add unrelated exposure, tone mapper, contrast, detail "
                  "or color changes. If nothing in scope is useful, return an "
                  "empty changes array.\n");
  return g_string_free(out, FALSE);
}

static guint _change_scope(const char *operation, const char *param)
{
  if(!operation || !param) return DT_ASSISTANT_INTENT_NONE;

  if(!g_strcmp0(operation, "exposure"))
    return !g_strcmp0(param, "black")
             ? (DT_ASSISTANT_INTENT_EXPOSURE | DT_ASSISTANT_INTENT_TONALITY)
             : DT_ASSISTANT_INTENT_EXPOSURE;
  if(!g_strcmp0(operation, "toneequal"))
    return DT_ASSISTANT_INTENT_EXPOSURE | DT_ASSISTANT_INTENT_TONALITY;

  if(!g_strcmp0(operation, "agx"))
  {
    if(!g_strcmp0(param, "look_saturation")) return DT_ASSISTANT_INTENT_COLOR;
    if(!g_strcmp0(param, "look_brightness"))
      return DT_ASSISTANT_INTENT_EXPOSURE | DT_ASSISTANT_INTENT_TONALITY;
    return DT_ASSISTANT_INTENT_TONALITY;
  }

  if(!g_strcmp0(operation, "filmicrgb"))
    return !g_strcmp0(param, "saturation")
             ? DT_ASSISTANT_INTENT_COLOR
             : DT_ASSISTANT_INTENT_TONALITY;

  if(!g_strcmp0(operation, "sigmoid"))
    return !g_strcmp0(param, "input_exposure")
             ? DT_ASSISTANT_INTENT_EXPOSURE
             : DT_ASSISTANT_INTENT_TONALITY;

  if(!g_strcmp0(operation, "3dcf"))
  {
    if(!g_strcmp0(param, "vibrance") || !g_strcmp0(param, "hl_desaturation"))
      return DT_ASSISTANT_INTENT_COLOR;
    if(!g_strcmp0(param, "input_exposure"))
      return DT_ASSISTANT_INTENT_EXPOSURE;
    return DT_ASSISTANT_INTENT_TONALITY;
  }

  if(!g_strcmp0(operation, "aces20"))
    return !g_strcmp0(param, "exposure_ev")
             ? DT_ASSISTANT_INTENT_EXPOSURE
             : DT_ASSISTANT_INTENT_TONALITY;

  if(!g_strcmp0(operation, "contrast"))
  {
    if(!g_strcmp0(param, "colorful_contrast")
       || !g_strcmp0(param, "contrast_balance"))
      return DT_ASSISTANT_INTENT_COLOR | DT_ASSISTANT_INTENT_TONALITY;
    if(!g_strcmp0(param, "color_balance")) return DT_ASSISTANT_INTENT_COLOR;
    return DT_ASSISTANT_INTENT_TONALITY;
  }

  if(!g_strcmp0(operation, "colorbalancergb"))
    return !g_strcmp0(param, "contrast")
             ? (DT_ASSISTANT_INTENT_COLOR | DT_ASSISTANT_INTENT_TONALITY)
             : DT_ASSISTANT_INTENT_COLOR;

  if(!g_strcmp0(operation, "colorharmonizer")
     || !g_strcmp0(operation, "primaries"))
    return DT_ASSISTANT_INTENT_COLOR;

  if(!g_strcmp0(operation, "sharpen") || !g_strcmp0(operation, "diffuse"))
    return DT_ASSISTANT_INTENT_DETAIL;

  return DT_ASSISTANT_INTENT_NONE;
}

guint dt_assistant_plan_limit_to_intent(dt_assistant_plan_t *plan,
                                        guint intent,
                                        char **note)
{
  if(note) *note = NULL;
  if(!plan || !plan->changes || !intent) return 0;

  GString *dropped = g_string_new(NULL);
  guint removed = 0;
  for(gint i = (gint)plan->changes->len - 1; i >= 0; i--)
  {
    dt_assistant_change_t *change = g_ptr_array_index(plan->changes, i);
    const guint scope = _change_scope(change->operation, change->param);
    if(!scope || (scope & intent)) continue;

    if(dropped->len) g_string_append(dropped, "; ");
    g_string_append_printf(dropped,
                           _("`%s.%s` is outside the requested scope"),
                           change->operation, change->param);
    g_ptr_array_remove_index(plan->changes, i);
    removed++;
  }

  if(removed)
  {
    if(note) *note = g_string_free(dropped, FALSE);
    else g_string_free(dropped, TRUE);
  }
  else
    g_string_free(dropped, TRUE);
  return removed;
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

void dt_assistant_plan_free(dt_assistant_plan_t *plan)
{
  if(!plan) return;
  g_free(plan->summary);
  if(plan->changes) g_ptr_array_free(plan->changes, TRUE);
  g_free(plan);
}

dt_assistant_plan_t *dt_assistant_plan_copy(const dt_assistant_plan_t *plan)
{
  if(!plan) return NULL;
  dt_assistant_plan_t *copy = g_new0(dt_assistant_plan_t, 1);
  copy->summary = g_strdup(plan->summary);
  copy->changes = g_ptr_array_new_with_free_func(_change_free);
  if(plan->changes)
  {
    for(guint i = 0; i < plan->changes->len; i++)
    {
      const dt_assistant_change_t *source
        = g_ptr_array_index(plan->changes, i);
      dt_assistant_change_t *change = g_new0(dt_assistant_change_t, 1);
      change->operation = g_strdup(source->operation);
      change->param = g_strdup(source->param);
      change->current = source->current;
      change->proposed = source->proposed;
      change->reason = g_strdup(source->reason);
      change->apply = source->apply;
      change->will_enable = source->will_enable;
      g_ptr_array_add(copy->changes, change);
    }
  }
  return copy;
}

char *dt_assistant_plan_to_json(const dt_assistant_plan_t *plan)
{
  if(!plan) return NULL;
  JsonBuilder *builder = json_builder_new();
  json_builder_begin_object(builder);
  json_builder_set_member_name(builder, "summary");
  json_builder_add_string_value(builder, plan->summary ? plan->summary : "");
  json_builder_set_member_name(builder, "changes");
  json_builder_begin_array(builder);
  if(plan->changes)
  {
    for(guint i = 0; i < plan->changes->len; i++)
    {
      const dt_assistant_change_t *change
        = g_ptr_array_index(plan->changes, i);
      json_builder_begin_object(builder);
      json_builder_set_member_name(builder, "operation");
      json_builder_add_string_value(builder, change->operation);
      json_builder_set_member_name(builder, "param");
      json_builder_add_string_value(builder, change->param);
      json_builder_set_member_name(builder, "value");
      json_builder_add_double_value(builder, change->proposed);
      json_builder_set_member_name(builder, "reason");
      json_builder_add_string_value(builder,
                                    change->reason ? change->reason : "");
      json_builder_end_object(builder);
    }
  }
  json_builder_end_array(builder);
  json_builder_end_object(builder);

  JsonNode *root = json_builder_get_root(builder);
  JsonGenerator *generator = json_generator_new();
  json_generator_set_root(generator, root);
  char *data = json_generator_to_data(generator, NULL);
  json_node_free(root);
  g_object_unref(generator);
  g_object_unref(builder);
  return data;
}

dt_assistant_plan_t *dt_assistant_plan_parse(const char *text, char **error)
{
  if(error) *error = NULL;
  if(!text || !text[0])
  {
    if(error) *error = g_strdup(_("assistant returned an empty response"));
    return NULL;
  }

  const char *start = strchr(text, '{');
  const char *end = strrchr(text, '}');
  if(!start || !end || end < start)
  {
    if(error) *error = g_strdup(_("assistant did not return a JSON object"));
    return NULL;
  }

  char *json = g_strndup(start, (gsize)(end - start + 1));
  JsonParser *parser = json_parser_new();
  if(!json_parser_load_from_data(parser, json, -1, NULL))
  {
    g_free(json);
    g_object_unref(parser);
    if(error) *error = g_strdup(_("assistant returned invalid JSON"));
    return NULL;
  }
  g_free(json);

  JsonNode *root = json_parser_get_root(parser);
  if(!root || !JSON_NODE_HOLDS_OBJECT(root))
  {
    g_object_unref(parser);
    if(error) *error = g_strdup(_("assistant returned an unexpected response"));
    return NULL;
  }

  JsonObject *obj = json_node_get_object(root);
  dt_assistant_plan_t *plan = g_new0(dt_assistant_plan_t, 1);
  plan->changes = g_ptr_array_new_with_free_func(_change_free);

  if(json_object_has_member(obj, "summary"))
  {
    const char *summary = json_object_get_string_member(obj, "summary");
    if(summary) plan->summary = g_strdup(summary);
  }

  if(!json_object_has_member(obj, "changes")
     || !JSON_NODE_HOLDS_ARRAY(json_object_get_member(obj, "changes")))
  {
    g_object_unref(parser);
    dt_assistant_plan_free(plan);
    if(error) *error = g_strdup(_("assistant response has no changes array"));
    return NULL;
  }

  JsonArray *changes = json_object_get_array_member(obj, "changes");
  const guint length = json_array_get_length(changes);
  for(guint i = 0; i < length; i++)
  {
    JsonNode *node = json_array_get_element(changes, i);
    if(!node || !JSON_NODE_HOLDS_OBJECT(node))
    {
      g_object_unref(parser);
      dt_assistant_plan_free(plan);
      if(error) *error = g_strdup(_("assistant returned an invalid change"));
      return NULL;
    }

    JsonObject *change_obj = json_node_get_object(node);
    if(!json_object_has_member(change_obj, "operation"))
    {
      g_object_unref(parser);
      dt_assistant_plan_free(plan);
      if(error) *error = g_strdup(_("assistant returned an incomplete change"));
      return NULL;
    }

    const char *operation
      = json_object_get_string_member(change_obj, "operation");
    if(!operation)
    {
      g_object_unref(parser);
      dt_assistant_plan_free(plan);
      if(error) *error = g_strdup(_("assistant returned an invalid change"));
      return NULL;
    }

    const char *param = NULL;
    JsonNode *value_node = NULL;
    if(json_object_has_member(change_obj, "param")
       && json_object_has_member(change_obj, "value"))
    {
      param = json_object_get_string_member(change_obj, "param");
      value_node = json_object_get_member(change_obj, "value");
    }
    else if(json_object_has_member(change_obj, "params"))
    {
      JsonNode *params_node = json_object_get_member(change_obj, "params");
      if(params_node && JSON_NODE_HOLDS_OBJECT(params_node))
      {
        JsonObject *params_obj = json_node_get_object(params_node);
        GList *members = json_object_get_members(params_obj);
        if(g_list_length(members) == 1)
        {
          param = (const char *)members->data;
          value_node = json_object_get_member(params_obj, param);
        }
        g_list_free(members);
      }
    }

    if(!param || !value_node || !JSON_NODE_HOLDS_VALUE(value_node))
    {
      g_object_unref(parser);
      dt_assistant_plan_free(plan);
      if(error) *error = g_strdup(_("assistant returned an incomplete change"));
      return NULL;
    }

    const GType value_type = json_node_get_value_type(value_node);
    if(value_type != G_TYPE_DOUBLE && value_type != G_TYPE_INT64
       && value_type != G_TYPE_INT)
    {
      g_object_unref(parser);
      dt_assistant_plan_free(plan);
      if(error) *error = g_strdup(_("assistant returned a non-numeric value"));
      return NULL;
    }

    dt_assistant_change_t *change = g_new0(dt_assistant_change_t, 1);
    change->operation = g_strdup(operation);
    change->param = g_strdup(param);
    change->proposed = (float)json_node_get_double(value_node);
    change->apply = TRUE;
    change->will_enable = FALSE;
    if(json_object_has_member(change_obj, "reason"))
    {
      const char *reason = json_object_get_string_member(change_obj, "reason");
      if(reason) change->reason = g_strdup(reason);
    }
    g_ptr_array_add(plan->changes, change);
  }

  g_object_unref(parser);
  return plan;
}

guint dt_assistant_plan_sanitize(dt_assistant_plan_t *plan, char **error)
{
  if(error) *error = NULL;
  if(!plan || !plan->changes) return 0;

  GString *dropped = g_string_new(NULL);
  guint removed = 0;
  for(gint i = (gint)plan->changes->len - 1; i >= 0; i--)
  {
    dt_assistant_change_t *change = g_ptr_array_index(plan->changes, i);
    gboolean valid = FALSE;
    if(dt_assistant_catalog_is_allowed(change->operation))
    {
      const dt_assistant_catalog_module_t *module
        = dt_assistant_catalog_get(change->operation);
      const dt_assistant_catalog_param_t *param
        = dt_assistant_catalog_param(module, change->param);
      dt_iop_module_so_t *so = NULL;
      dt_introspection_field_t *field = NULL;
      valid = module && param
              && _field_for_op(change->operation, change->param, &so, &field);
    }
    if(valid) continue;

    if(dropped->len) g_string_append(dropped, "; ");
    g_string_append_printf(dropped, "`%s.%s` is not an allowed slider",
                           change->operation, change->param);
    g_ptr_array_remove_index(plan->changes, i);
    removed++;
  }

  if(removed)
  {
    if(error) *error = g_string_free(dropped, FALSE);
    else g_string_free(dropped, TRUE);
  }
  else
    g_string_free(dropped, TRUE);
  return removed;
}

// Reduce a proposal that dt_assistant_plan_validate() would reject as a
// whole to the part that can be applied: drop duplicate sliders, drop what
// would activate a third new module, keep a single preferred tone mapper and
// cap the plan at 5 changes. Returns the number of dropped changes; note
// receives the reasons (caller frees it).
guint dt_assistant_plan_trim_for_dev(dt_develop_t *dev,
                                     dt_assistant_plan_t *plan,
                                     char **note)
{
  if(note) *note = NULL;
  if(!plan || !plan->changes) return 0;

  const char *preferred = dt_assistant_preferred_tone_mapper();
  if(preferred && !dt_assistant_catalog_is_allowed(preferred)) preferred = NULL;

  GString *dropped = g_string_new(NULL);
  guint removed = 0;

  GHashTable *seen = g_hash_table_new_full(g_str_hash, g_str_equal, g_free, NULL);
  GHashTable *new_ops = g_hash_table_new_full(g_str_hash, g_str_equal, g_free, NULL);

  for(guint i = 0; i < plan->changes->len;)
  {
    dt_assistant_change_t *change = g_ptr_array_index(plan->changes, i);
    char *key = g_strdup_printf("%s.%s", change->operation, change->param);
    const gboolean duplicate = g_hash_table_contains(seen, key);
    if(!duplicate) g_hash_table_add(seen, g_strdup(key));

    dt_iop_module_t *module = _find_module_in_dev(dev, change->operation);
    const gboolean will_enable = !module || !module->enabled;
    const dt_assistant_catalog_module_t *catalog
      = dt_assistant_catalog_get(change->operation);

    char *entry = NULL;
    if(duplicate)
      entry = g_strdup_printf(_("`%s` is proposed twice"), key);
    else if(will_enable && catalog && !catalog->addable)
      entry = g_strdup_printf(_("module `%s` cannot be activated"),
                              change->operation);
    else
    {
      // mirror validate(): a newly-enabled tone mapper must be the preferred
      // one and must not coexist with an already active tone mapper
      if(will_enable && _is_tone_mapper_op(change->operation))
      {
        if(_tone_mapper_enabled_for_dev(dev, change->operation))
          entry = g_strdup_printf(_("`%s`: another tone mapper is already active"),
                                  key);
        else if(preferred && g_strcmp0(preferred, change->operation))
          entry = g_strdup_printf(_("`%s`: preferred tone mapper is `%s`"),
                                  key, preferred);
      }
      // at most 2 newly-enabled modules; dropped changes never claim a slot
      if(!entry && will_enable
         && !g_hash_table_contains(new_ops, change->operation))
      {
        if(g_hash_table_size(new_ops) >= 2)
          entry = g_strdup_printf(_("`%s`: too many new modules"), key);
        else
          g_hash_table_add(new_ops, g_strdup(change->operation));
      }
    }
    g_free(key);

    if(entry)
    {
      if(dropped->len) g_string_append(dropped, "; ");
      g_string_append(dropped, entry);
      g_ptr_array_remove_index(plan->changes, i);
      removed++;
      g_free(entry);
      continue;
    }
    i++;
  }

  // finally: at most 5 changes, keep the ones the model listed first
  while(plan->changes->len > 5)
  {
    dt_assistant_change_t *change = g_ptr_array_index(plan->changes, 5);
    if(dropped->len) g_string_append(dropped, "; ");
    g_string_append_printf(dropped, _("`%s.%s`: too many changes"),
                           change->operation, change->param);
    g_ptr_array_remove_index(plan->changes, 5);
    removed++;
  }

  g_hash_table_destroy(seen);
  g_hash_table_destroy(new_ops);

  if(removed)
  {
    if(note) *note = g_string_free(dropped, FALSE);
    else g_string_free(dropped, TRUE);
  }
  else
    g_string_free(dropped, TRUE);
  return removed;
}

guint dt_assistant_plan_trim(dt_assistant_plan_t *plan, char **note)
{
  return dt_assistant_plan_trim_for_dev(darktable.develop, plan, note);
}

static dt_assistant_change_t *_find_change(dt_assistant_plan_t *plan,
                                           const char *operation,
                                           const char *param)
{
  if(!plan || !plan->changes) return NULL;
  for(guint i = 0; i < plan->changes->len; i++)
  {
    dt_assistant_change_t *change = g_ptr_array_index(plan->changes, i);
    if(!g_strcmp0(change->operation, operation)
       && !g_strcmp0(change->param, param))
      return change;
  }
  return NULL;
}

// A refinement plan is expressed against the provisional edit and usually
// contains only the additional corrections. Fold it into the base plan:
// existing sliders receive the final target value, new sliders are appended.
void dt_assistant_plan_merge(dt_assistant_plan_t *base,
                             const dt_assistant_plan_t *delta)
{
  if(!base || !delta || !base->changes || !delta->changes) return;

  for(guint i = 0; i < delta->changes->len; i++)
  {
    const dt_assistant_change_t *source = g_ptr_array_index(delta->changes, i);
    dt_assistant_change_t *target
      = _find_change(base, source->operation, source->param);
    if(target)
    {
      target->proposed = source->proposed;
      if(source->reason)
      {
        g_free(target->reason);
        target->reason = g_strdup(source->reason);
      }
      continue;
    }

    dt_assistant_change_t *copy = g_new0(dt_assistant_change_t, 1);
    copy->operation = g_strdup(source->operation);
    copy->param = g_strdup(source->param);
    copy->current = source->current;
    copy->proposed = source->proposed;
    copy->reason = g_strdup(source->reason);
    copy->apply = TRUE;
    copy->will_enable = FALSE;
    g_ptr_array_add(base->changes, copy);
  }

  if(delta->summary && delta->summary[0])
  {
    char *summary = base->summary
                      ? g_strdup_printf("%s / %s", base->summary, delta->summary)
                      : g_strdup(delta->summary);
    g_free(base->summary);
    base->summary = summary;
  }
}

guint dt_assistant_plan_clamp_values_for_dev(dt_develop_t *dev,
                                             dt_assistant_plan_t *plan,
                                             char **note)
{
  if(note) *note = NULL;
  if(!plan || !plan->changes) return 0;

  GString *limited = g_string_new(NULL);
  guint adjusted = 0;
  for(gint i = (gint)plan->changes->len - 1; i >= 0; i--)
  {
    dt_assistant_change_t *change = g_ptr_array_index(plan->changes, i);
    const dt_assistant_catalog_module_t *module
      = dt_assistant_catalog_get(change->operation);
    const dt_assistant_catalog_param_t *param
      = dt_assistant_catalog_param(module, change->param);
    dt_iop_module_so_t *so = NULL;
    dt_introspection_field_t *field = NULL;
    if(!module || !param
       || !_field_for_op(change->operation, change->param, &so, &field))
      continue;

    const float current
      = _current_value(_find_module_in_dev(dev, change->operation), field);
    if(!isfinite(current) || !isfinite(change->proposed))
    {
      g_ptr_array_remove_index(plan->changes, i);
      continue;
    }

    float proposed = CLAMP(change->proposed, field->Float.Min, field->Float.Max);
    proposed = CLAMP(proposed, current - param->max_delta,
                     current + param->max_delta);
    proposed = CLAMP(proposed, field->Float.Min, field->Float.Max);
    if(!g_strcmp0(change->operation, "contrast")
       && !g_strcmp0(change->param, "csf_adaptation"))
      proposed = CLAMP(proposed, 0.4f, 0.6f);

    if(fabsf(proposed - change->proposed) > 1e-6f)
    {
      if(limited->len) g_string_append(limited, "; ");
      g_string_append_printf(limited,
                             "`%s.%s` limited from %.3g to %.3g "
                             "(max delta %.3g)",
                             change->operation, change->param,
                             change->proposed, proposed, param->max_delta);
      change->proposed = proposed;
      char *old_reason = change->reason;
      change->reason = old_reason
                         ? g_strdup_printf("%s (%s)", old_reason,
                                           _("safety-limited"))
                         : g_strdup(_("safety-limited"));
      g_free(old_reason);
      adjusted++;
    }

    if(fabsf(change->proposed - current) < 1e-4f)
      g_ptr_array_remove_index(plan->changes, i);
  }

  if(adjusted && note) *note = g_string_free(limited, FALSE);
  else g_string_free(limited, TRUE);
  return adjusted;
}

guint dt_assistant_plan_clamp_values(dt_assistant_plan_t *plan, char **note)
{
  return dt_assistant_plan_clamp_values_for_dev(darktable.develop, plan, note);
}

static gboolean _tone_mapper_enabled_for_dev(dt_develop_t *dev,
                                              const char *except_operation)
{
  if(!dev) return FALSE;
  for(GList *l = dev->iop; l; l = g_list_next(l))
  {
    dt_iop_module_t *module = l->data;
    if(!module || !module->enabled) continue;
    if(!g_strcmp0(module->op, except_operation)) continue;
    if(_is_tone_mapper_op(module->op)) return TRUE;
  }
  return FALSE;
}

gboolean dt_assistant_plan_validate_for_dev(dt_develop_t *dev,
                                            dt_assistant_plan_t *plan,
                                            char **error)
{
  if(error) *error = NULL;
  if(!plan)
  {
    if(error) *error = g_strdup(_("no plan to validate"));
    return FALSE;
  }

  if(plan->changes->len > 5)
  {
    if(error) *error = g_strdup(_("assistant proposed too many changes"));
    return FALSE;
  }

  GHashTable *seen = g_hash_table_new_full(g_str_hash, g_str_equal, g_free, NULL);
  GHashTable *new_ops = g_hash_table_new_full(g_str_hash, g_str_equal, g_free, NULL);
  gboolean ok = TRUE;

  for(guint i = 0; i < plan->changes->len && ok; i++)
  {
    dt_assistant_change_t *change = g_ptr_array_index(plan->changes, i);
    change->will_enable = FALSE;

    if(!dt_assistant_catalog_is_allowed(change->operation))
    {
      if(error)
        *error = g_strdup_printf(_("module `%s` is not allowed in preferences"),
                                 change->operation);
      ok = FALSE;
      break;
    }

    const dt_assistant_catalog_module_t *catalog
      = dt_assistant_catalog_get(change->operation);
    const dt_assistant_catalog_param_t *param_info
      = dt_assistant_catalog_param(catalog, change->param);
    if(!catalog || !param_info)
    {
      if(error)
        *error = g_strdup_printf(_("`%s.%s` is not allowed"),
                                 change->operation, change->param);
      ok = FALSE;
      break;
    }

    char *key = g_strdup_printf("%s.%s", change->operation, change->param);
    if(g_hash_table_contains(seen, key))
    {
      if(error) *error = g_strdup_printf(_("`%s` is proposed twice"), key);
      g_free(key);
      ok = FALSE;
      break;
    }
    g_hash_table_add(seen, key);

    dt_iop_module_so_t *so = NULL;
    dt_introspection_field_t *field = NULL;
    if(!_field_for_op(change->operation, change->param, &so, &field))
    {
      if(error)
        *error = g_strdup_printf(_("module `%s` cannot expose `%s`"),
                                 change->operation, change->param);
      ok = FALSE;
      break;
    }

    dt_iop_module_t *module = _find_module_in_dev(dev, change->operation);
    const gboolean will_enable = !module || !module->enabled;
    if(will_enable && !catalog->addable)
    {
      if(error)
        *error = g_strdup_printf(_("module `%s` cannot be activated"),
                                 change->operation);
      ok = FALSE;
      break;
    }

    if(will_enable)
    {
      if(!g_hash_table_contains(new_ops, change->operation))
      {
        g_hash_table_add(new_ops, g_strdup(change->operation));
        if(g_hash_table_size(new_ops) > 2)
        {
          if(error) *error = g_strdup(_("assistant proposed too many new modules"));
          ok = FALSE;
          break;
        }
      }

      if(_is_tone_mapper_op(change->operation))
      {
        if(_tone_mapper_enabled_for_dev(dev, change->operation))
        {
          if(error)
            *error = g_strdup(_("another tone mapper is already active"));
          ok = FALSE;
          break;
        }

        const char *preferred = dt_assistant_preferred_tone_mapper();
        if(preferred && !dt_assistant_catalog_is_allowed(preferred)) preferred = NULL;
        if(preferred && g_strcmp0(preferred, change->operation))
        {
          if(error)
            *error = g_strdup_printf(_("preferred tone mapper is `%s`"), preferred);
          ok = FALSE;
          break;
        }
      }
    }

    const float current = _current_value(module, field);
    if(!isfinite(change->proposed))
    {
      if(error) *error = g_strdup(_("assistant proposed an invalid value"));
      ok = FALSE;
      break;
    }
    if(change->proposed < field->Float.Min || change->proposed > field->Float.Max)
    {
      if(error)
        *error = g_strdup_printf(_("`%s.%s` proposed %.3g is outside [%.3g, %.3g]"),
                                 change->operation, change->param,
                                 change->proposed,
                                 field->Float.Min, field->Float.Max);
      ok = FALSE;
      break;
    }
    if(fabsf(change->proposed - current) > param_info->max_delta + 1e-4f)
    {
      if(error)
      {
        GString *message = g_string_new(NULL);
        g_string_append_printf(
          message,
          _("`%s.%s` change is too large (current %.3g, proposed %.3g, "
            "max delta %.3g)"),
          change->operation, change->param, current, change->proposed,
          param_info->max_delta);
        const gboolean exposure_like
          = !g_strcmp0(change->param, "exposure_ev")
            || !g_strcmp0(change->param, "input_exposure");
        if(exposure_like && _is_tone_mapper_op(change->operation)
           && dt_assistant_catalog_is_allowed("exposure"))
          g_string_append(message,
                          _("; use `exposure.exposure` for a larger global "
                            "exposure change"));
        *error = g_string_free(message, FALSE);
      }
      ok = FALSE;
      break;
    }

    change->current = current;
    change->will_enable = will_enable;
  }

  g_hash_table_destroy(seen);
  g_hash_table_destroy(new_ops);
  return ok;
}

gboolean dt_assistant_plan_validate(dt_assistant_plan_t *plan, char **error)
{
  return dt_assistant_plan_validate_for_dev(darktable.develop, plan, error);
}

// Exact allowed windows for the sliders of `plan`, used by the repair
// prompt: a value must stay inside the slider range and within max_delta of
// the current value. Returns NULL when no slider of the plan is known.
char *dt_assistant_plan_allowed_windows(dt_assistant_plan_t *plan)
{
  if(!plan || !plan->changes || !plan->changes->len) return NULL;

  GString *out = g_string_new(NULL);
  for(guint i = 0; i < plan->changes->len; i++)
  {
    const dt_assistant_change_t *change = g_ptr_array_index(plan->changes, i);
    const dt_assistant_catalog_module_t *module
      = dt_assistant_catalog_get(change->operation);
    const dt_assistant_catalog_param_t *param
      = dt_assistant_catalog_param(module, change->param);
    if(!module || !param) continue;

    dt_iop_module_so_t *so = dt_iop_get_module_so(change->operation);
    dt_introspection_field_t *field
      = so && so->get_f ? so->get_f(change->param) : NULL;
    const gboolean is_float
      = field && field->header.type == DT_INTROSPECTION_TYPE_FLOAT;

    float current = 0.0f;
    const gboolean has_current
      = dt_assistant_module_float(change->operation, change->param, &current);

    if(is_float && has_current)
    {
      const float low = MAX(field->Float.Min, current - param->max_delta);
      const float high = MIN(field->Float.Max, current + param->max_delta);
      g_string_append_printf(out, "- `%s.%s`: %.3g to %.3g (current %.3g)\n",
                             change->operation, change->param,
                             low, high, current);
    }
    else if(is_float)
      g_string_append_printf(out, "- `%s.%s`: %.3g to %.3g (max delta %.3g)\n",
                             change->operation, change->param,
                             field->Float.Min, field->Float.Max,
                             param->max_delta);
    else
      g_string_append_printf(out,
                             "- `%s.%s`: max delta %.3g from the current value\n",
                             change->operation, change->param,
                             param->max_delta);
  }

  if(!out->len)
  {
    g_string_free(out, TRUE);
    return NULL;
  }
  return g_string_free(out, FALSE);
}

gboolean dt_assistant_plan_add_exposure_adjustment_for_dev(
  dt_develop_t *dev,
  dt_assistant_plan_t *plan,
  const float exposure_ev)
{
  if(!plan || fabsf(exposure_ev) < 0.05f) return FALSE;
  if(!dt_assistant_catalog_is_allowed("exposure")) return FALSE;
  if(plan->changes->len >= 5) return FALSE;

  for(guint i = 0; i < plan->changes->len; i++)
  {
    const dt_assistant_change_t *change = g_ptr_array_index(plan->changes, i);
    if(!g_strcmp0(change->param, "exposure_ev")
       || !g_strcmp0(change->param, "input_exposure"))
      return FALSE;
    if(!g_strcmp0(change->operation, "exposure")
       && !g_strcmp0(change->param, "exposure"))
      return FALSE;
  }

  const dt_assistant_catalog_module_t *catalog
    = dt_assistant_catalog_get("exposure");
  const dt_assistant_catalog_param_t *param
    = dt_assistant_catalog_param(catalog, "exposure");
  dt_iop_module_so_t *so = NULL;
  dt_introspection_field_t *field = NULL;
  if(!catalog || !param || !_field_for_op("exposure", "exposure", &so, &field))
    return FALSE;

  dt_iop_module_t *module = _find_module_in_dev(dev, "exposure");
  const gboolean will_enable = !module || !module->enabled;
  if(will_enable)
  {
    guint new_modules = 0;
    for(guint i = 0; i < plan->changes->len; i++)
    {
      const dt_assistant_change_t *change = g_ptr_array_index(plan->changes, i);
      if(change->will_enable) new_modules++;
    }
    if(new_modules >= 2) return FALSE;
  }

  const float current = _current_value(module, field);
  if(!isfinite(current)) return FALSE;
  float proposed = current + exposure_ev;
  proposed = CLAMP(proposed, current - param->max_delta,
                   current + param->max_delta);
  proposed = CLAMP(proposed, field->Float.Min, field->Float.Max);
  if(!isfinite(proposed) || fabsf(proposed - current) < 1e-4f) return FALSE;

  dt_assistant_change_t *change = g_new0(dt_assistant_change_t, 1);
  change->operation = g_strdup("exposure");
  change->param = g_strdup("exposure");
  change->current = current;
  change->proposed = proposed;
  change->reason = g_strdup(_("exposure bias preference"));
  change->apply = TRUE;
  change->will_enable = will_enable;
  g_ptr_array_add(plan->changes, change);
  return TRUE;
}

gboolean dt_assistant_plan_add_exposure_adjustment(dt_assistant_plan_t *plan,
                                                   const float exposure_ev)
{
  return dt_assistant_plan_add_exposure_adjustment_for_dev(
    darktable.develop, plan, exposure_ev);
}

gboolean dt_assistant_plan_add_exposure_from_stats(
  dt_develop_t *dev,
  dt_assistant_plan_t *plan,
  const char *stats_json,
  const gboolean explicit_request,
  const guint intent)
{
  if(!plan || !stats_json) return FALSE;

  float bias_applied = 0.0f;
  float suggested_ev = 0.0f;
  if(!dt_assistant_stats_get_exposure(stats_json, &bias_applied, &suggested_ev))
    return FALSE;
  if(fabsf(bias_applied) < 0.05f) return FALSE;
  if(explicit_request && !(intent & DT_ASSISTANT_INTENT_EXPOSURE))
    return FALSE;

  return dt_assistant_plan_add_exposure_adjustment_for_dev(dev, plan,
                                                           suggested_ev);
}

typedef struct
{
  dt_imgid_t imgid;
  int snap_id;
  int history_end;
} dt_assistant_revert_t;

static void _revert_free(gpointer data)
{
  g_free(data);
}

void dt_assistant_revert_free(GPtrArray *revert)
{
  if(!revert) return;
  if(revert->len > 0)
  {
    dt_assistant_revert_t *first = g_ptr_array_index(revert, 0);
    if(first && dt_is_valid_imgid(first->imgid) && first->snap_id > 0)
      dt_history_snapshot_clear(first->imgid, first->snap_id);
  }
  g_ptr_array_free(revert, TRUE);
}

typedef struct
{
  char *operation;
  dt_iop_module_t *module;
  gboolean was_loaded;
  gboolean was_enabled;
} _apply_module_t;

static void _apply_module_clear(_apply_module_t *item)
{
  if(!item) return;
  g_free(item->operation);
}

struct dt_assistant_apply_session_t
{
  dt_imgid_t imgid;
  int snap_id;
  int history_end;
  GPtrArray *revert;
  guint steps;
};

dt_assistant_apply_session_t *dt_assistant_apply_session_new(void)
{
  dt_assistant_apply_session_t *session = g_new0(dt_assistant_apply_session_t, 1);
  session->revert = g_ptr_array_new_with_free_func(_revert_free);
  return session;
}

gboolean dt_assistant_apply_session_has_changes(
  const dt_assistant_apply_session_t *session)
{
  return session && session->snap_id > 0;
}

static void _session_drop_snapshot(dt_assistant_apply_session_t *session)
{
  if(!session) return;
  if(session->snap_id > 0 && dt_is_valid_imgid(session->imgid))
    dt_history_snapshot_clear(session->imgid, session->snap_id);
  session->snap_id = 0;
  session->history_end = 0;
  session->imgid = NO_IMGID;
}

gboolean dt_assistant_apply_session_begin(dt_assistant_apply_session_t *session,
                                          char **error)
{
  if(error) *error = NULL;
  if(!session)
  {
    if(error) *error = g_strdup(_("no apply session"));
    return FALSE;
  }
  if(session->snap_id > 0) return TRUE;
  if(!darktable.gui || !darktable.develop)
  {
    if(error) *error = g_strdup(_("assistant changes require the darkroom view"));
    return FALSE;
  }

  const dt_imgid_t imgid = darktable.develop->image_storage.id;
  int snap_id = 0;
  int history_end = 0;
  if(!dt_history_snapshot_undo_create(imgid, &snap_id, &history_end))
  {
    if(error)
      *error = g_strdup(_("could not create the revert snapshot; no change "
                          "was applied"));
    return FALSE;
  }
  session->imgid = imgid;
  session->snap_id = snap_id;
  session->history_end = history_end;
  return TRUE;
}

gboolean dt_assistant_apply_session_step(dt_assistant_apply_session_t *session,
                                         dt_assistant_plan_t *plan,
                                         char **error)
{
  if(error) *error = NULL;
  if(!session || !plan || !plan->changes)
  {
    if(error) *error = g_strdup(_("no plan to apply"));
    return FALSE;
  }
  if(!darktable.gui || !darktable.develop)
  {
    if(error) *error = g_strdup(_("assistant changes require the darkroom view"));
    return FALSE;
  }

  char *validate_error = NULL;
  if(!dt_assistant_plan_validate(plan, &validate_error))
  {
    if(error) *error = validate_error ? validate_error : g_strdup(_("invalid plan"));
    return FALSE;
  }
  g_free(validate_error);

  const dt_imgid_t imgid = darktable.develop->image_storage.id;
  if(session->snap_id > 0 && session->imgid != imgid)
  {
    if(error)
      *error = g_strdup(_("this apply session belongs to another image"));
    return FALSE;
  }

  if(session->snap_id == 0 && !dt_assistant_apply_session_begin(session, error))
    return FALSE;

  const gboolean first_step = session->steps == 0;
  GArray *modules = g_array_new(FALSE, FALSE, sizeof(_apply_module_t));
  GHashTable *seen_ops = g_hash_table_new_full(g_str_hash, g_str_equal, g_free, NULL);
  gboolean ok = TRUE;

  for(guint i = 0; i < plan->changes->len && ok; i++)
  {
    dt_assistant_change_t *change = g_ptr_array_index(plan->changes, i);
    if(!change->apply) continue;
    if(g_hash_table_contains(seen_ops, change->operation)) continue;
    g_hash_table_add(seen_ops, g_strdup(change->operation));

    dt_iop_module_t *found = dt_iop_get_module(change->operation);
    dt_iop_module_t *module = dt_workflow_find_or_load_module(change->operation);
    if(!module)
    {
      if(error)
        *error = g_strdup_printf(_("cannot load module `%s`"),
                                 change->operation);
      ok = FALSE;
      break;
    }

    _apply_module_t item = { 0 };
    item.operation = g_strdup(change->operation);
    item.module = module;
    item.was_loaded = found != NULL;
    item.was_enabled = module->enabled;
    g_array_append_val(modules, item);
  }

  if(!ok || modules->len == 0)
  {
    if(first_step) _session_drop_snapshot(session);
    for(guint i = 0; i < modules->len; i++)
    {
      _apply_module_t *item = &g_array_index(modules, _apply_module_t, i);
      if(!item->was_loaded)
      {
        // _ensure_module_in_pipe() moved it out of alliop. Put it back
        // instead of leaving it in neither list; a module loaded just above
        // is cached there too, as the GUI delete path does.
        dt_dev_module_remove(darktable.develop, item->module);
        darktable.develop->alliop
          = g_list_append(darktable.develop->alliop, item->module);
      }
      _apply_module_clear(item);
    }
    g_array_free(modules, TRUE);
    g_hash_table_destroy(seen_ops);
    if(!ok) return FALSE;
    if(error) *error = g_strdup(_("no valid change is selected"));
    return FALSE;
  }

  dt_dev_undo_start_record(darktable.develop);

  for(guint i = 0; i < modules->len; i++)
  {
    _apply_module_t *item = &g_array_index(modules, _apply_module_t, i);
    if(!item->was_enabled)
      dt_iop_reload_defaults(item->module);

    for(guint j = 0; j < plan->changes->len; j++)
    {
      dt_assistant_change_t *change = g_ptr_array_index(plan->changes, j);
      if(!change->apply || g_strcmp0(change->operation, item->operation)) continue;

      dt_iop_module_so_t *so = NULL;
      dt_introspection_field_t *field = NULL;
      if(!_field_for_op(change->operation, change->param, &so, &field)) continue;
      float *value = (float *)((char *)item->module->params + field->header.offset);
      *value = change->proposed;
    }

    item->module->enabled = TRUE;
    dt_dev_add_history_item(darktable.develop, item->module, TRUE);
    if(item->module->gui_data) dt_iop_gui_update(item->module);

    dt_assistant_revert_t *entry = g_new0(dt_assistant_revert_t, 1);
    entry->imgid = session->imgid;
    entry->snap_id = session->snap_id;
    entry->history_end = session->history_end;
    g_ptr_array_add(session->revert, entry);
  }

  session->steps++;
  dt_dev_undo_end_record(darktable.develop);
  dt_control_queue_redraw_center();

  for(guint i = 0; i < modules->len; i++)
    _apply_module_clear(&g_array_index(modules, _apply_module_t, i));
  g_array_free(modules, TRUE);
  g_hash_table_destroy(seen_ops);
  return TRUE;
}

static gboolean _revert_snapshot(const dt_imgid_t imgid,
                                 const int snap_id,
                                 const int history_end,
                                 char **error);

// ---- headless auto 3DCF / AGX used by the lighttable batch ----------------

typedef gboolean (*auto_3dcf_apply_fn)(dt_iop_module_t *, const float *,
                                       int, int, int, int, float);
typedef gboolean (*auto_3dcf_set_look_fn)(dt_iop_module_t *, int);
typedef void (*auto_agx_levels_fn)(dt_iop_module_t *, float);
typedef gboolean (*auto_agx_pivot_fn)(dt_iop_module_t *, const float *,
                                      int, int, int,
                                      const dt_iop_order_iccprofile_info_t *);
typedef float (*exposure_effective_fn)(dt_iop_module_t *);

static gpointer _module_symbol(dt_iop_module_t *module, const char *name)
{
  if(!module || !module->module) return NULL;
  gpointer symbol = NULL;
  return g_module_symbol(module->module, name, &symbol) ? symbol : NULL;
}

// dt_dev_exposure_get_effective_exposure() is gated on the darkroom view and
// looks at the live develop copy, so the batch asks the exposure module itself.
// When target is non-NULL, sum enabled exposure modules before target in pipeline
// order (policy B: auto compensates scene luminance but preserves exposure).
static float _effective_exposure_for_dev(dt_develop_t *dev,
                                         dt_iop_module_t *target)
{
  float ev = 0.0f;
  for(GList *l = dev->iop; l; l = g_list_next(l))
  {
    dt_iop_module_t *module = l->data;
    if(target && module == target) break;
    if(module && module->enabled && !g_strcmp0(module->op, "exposure"))
    {
      exposure_effective_fn effective
        = (exposure_effective_fn)_module_symbol(module,
                                                "dt_iop_exposure_effective_ev");
      if(effective) ev += effective(module);
    }
  }
  return ev;
}

static gboolean _render_module_input(dt_develop_t *dev,
                                     const dt_imgid_t imgid,
                                     dt_iop_module_t *module,
                                     int *width,
                                     int *height,
                                     float **pixels)
{
  if(!dev || !module)
    return FALSE;

  // `prem:<op>#<multi_priority>` disables the target module instance and
  // everything after it in pipeline order, so the render returns the target's
  // real input buffer. This uses current history state (history_end = -1) and
  // pipeline order, never a history prefix.
  char *filter = g_strdup_printf("prem:%s#%d", module->op,
                                 module->multi_priority);
  char *render_error = NULL;
  const gboolean ok = dt_assistant_render_linear(imgid, -1, 1024, filter,
                                                 width, height, pixels,
                                                 &render_error);
  if(!ok)
  {
    dt_print(DT_DEBUG_AI, "[assistant] cannot sample the input of `%s`: %s",
             module->op, render_error ? render_error : "render failed");
    g_free(render_error);
  }
  g_free(filter);
  return ok;
}

static gboolean _ensure_snapshot(const dt_imgid_t imgid,
                                 int *snap_id,
                                 int *history_end,
                                 char **error)
{
  if(snap_id && *snap_id > 0) return TRUE;

  int snap = 0;
  int end = 0;
  if(!dt_history_snapshot_undo_create(imgid, &snap, &end))
  {
    if(error) *error = g_strdup(_("could not create the revert snapshot"));
    return FALSE;
  }
  if(snap_id) *snap_id = snap;
  if(history_end) *history_end = end;
  return TRUE;
}

static gboolean _auto_apply_3dcf(const dt_imgid_t imgid,
                                 const dt_assistant_auto_config_t *config,
                                 int *snap_id,
                                 int *history_end,
                                 char **error)
{
  if(!config || (!config->auto_3dcf && !config->auto_3dcf_look)
     || !dt_assistant_catalog_is_allowed("3dcf"))
    return FALSE;

  dt_develop_t dev;
  dt_dev_init(&dev, FALSE);
  dt_dev_load_image(&dev, imgid);
  dt_dev_pop_history_items_ext(&dev, dev.history_end);

  gboolean changed = FALSE;
  dt_iop_module_t *module = _find_module_in_dev(&dev, "3dcf");
  if(module && (!module->enabled || !module->params_size))
    module = NULL;

  if(module)
  {
    if(config->auto_3dcf)
    {
      auto_3dcf_apply_fn apply
        = (auto_3dcf_apply_fn)_module_symbol(module, "dt_iop_3dcf_auto_apply");
      int width = 0;
      int height = 0;
      float *pixels = NULL;
      if(apply && _render_module_input(&dev, imgid, module, &width, &height,
                                       &pixels))
      {
        // Policy B (batch/group only): compensate scene luminance but preserve
        // creative exposure. Manual darkroom pipette keeps historical behavior.
        const float upstream_ev = _effective_exposure_for_dev(&dev, module);
        changed = apply(module, pixels, width, height, 4,
                        config->auto_3dcf_mode, upstream_ev);
        g_free(pixels);
      }
      else
        g_free(pixels);
    }

    if(config->auto_3dcf_look)
    {
      auto_3dcf_set_look_fn set
        = (auto_3dcf_set_look_fn)_module_symbol(module,
                                                "dt_iop_3dcf_set_look");
      if(set && set(module, config->auto_3dcf_look_value))
      {
        changed = TRUE;
        dt_print(DT_DEBUG_AI,
                 "[assistant] batch %d: 3DCF look applied (look=%d)", imgid,
                 config->auto_3dcf_look_value);
      }
    }
  }

  if(changed && _ensure_snapshot(imgid, snap_id, history_end, error))
  {
    dt_dev_add_history_item_ext(&dev, module, TRUE, TRUE);
    dt_dev_write_history_ext(&dev, imgid);
  }
  else
    changed = FALSE;

  dt_dev_cleanup(&dev);
  return changed;
}

static gboolean _auto_apply_agx(const dt_imgid_t imgid,
                                const dt_assistant_auto_config_t *config,
                                int *snap_id,
                                int *history_end,
                                char **error)
{
  const gboolean want_levels = config && config->auto_agx_levels;
  const gboolean want_pivot = config && config->auto_agx_pivot;
  if((!want_levels && !want_pivot)
     || !dt_assistant_catalog_is_allowed("agx"))
    return FALSE;

  dt_develop_t dev;
  dt_dev_init(&dev, FALSE);
  dt_dev_load_image(&dev, imgid);
  dt_dev_pop_history_items_ext(&dev, dev.history_end);

  gboolean changed = FALSE;
  dt_iop_module_t *module = _find_module_in_dev(&dev, "agx");
  if(module && (!module->enabled || !module->params_size))
    module = NULL;

  if(module)
  {
    uint8_t *before = g_malloc(module->params_size);
    memcpy(before, module->params, module->params_size);

    if(want_levels)
    {
      auto_agx_levels_fn levels
        = (auto_agx_levels_fn)_module_symbol(module, "dt_iop_agx_auto_levels");
      if(levels) levels(module, _effective_exposure_for_dev(&dev, module));
    }

    if(want_pivot)
    {
      auto_agx_pivot_fn pivot
        = (auto_agx_pivot_fn)_module_symbol(module, "dt_iop_agx_auto_pivot");
      int width = 0;
      int height = 0;
      float *pixels = NULL;
      if(pivot && _render_module_input(&dev, imgid, module, &width, &height,
                                       &pixels))
      {
        // The buffer is linear Rec2020, so describe it with that profile even
        // when the pipeline's working profile differs.
        const dt_iop_order_iccprofile_info_t *profile
          = dt_ioppr_add_profile_info_to_list(&dev, DT_COLORSPACE_LIN_REC2020,
                                              "", DT_INTENT_PERCEPTUAL);
        if(profile)
          pivot(module, pixels, width, height, 4, profile);
      }
      g_free(pixels);
    }

    changed = memcmp(before, module->params, module->params_size) != 0;
    g_free(before);
  }

  if(changed && _ensure_snapshot(imgid, snap_id, history_end, error))
  {
    dt_dev_add_history_item_ext(&dev, module, TRUE, TRUE);
    dt_dev_write_history_ext(&dev, imgid);
  }
  else
    changed = FALSE;

  dt_dev_cleanup(&dev);
  return changed;
}

guint dt_assistant_auto_apply_3dcf_image(
  const dt_imgid_t imgid,
  const dt_assistant_auto_config_t *config,
  int *snap_id,
  int *history_end,
  char **error)
{
  if(error) *error = NULL;
  if(!dt_is_valid_imgid(imgid) || !config) return 0;
  return _auto_apply_3dcf(imgid, config, snap_id, history_end, error) ? 1 : 0;
}

guint dt_assistant_auto_apply_image(const dt_imgid_t imgid,
                                    const dt_assistant_auto_config_t *config,
                                    int *snap_id,
                                    int *history_end,
                                    char **error)
{
  if(error) *error = NULL;
  if(!dt_is_valid_imgid(imgid) || !config) return 0;

  // 3DCF first: its history item must be in the database before AGX samples
  // its own input buffer, like the darkroom order.
  guint applied = 0;
  if(dt_assistant_auto_apply_3dcf_image(imgid, config, snap_id, history_end,
                                        error))
    applied++;
  if(error && *error) return applied;
  if(_auto_apply_agx(imgid, config, snap_id, history_end, error)) applied++;
  if(applied)
    DT_CONTROL_SIGNAL_RAISE(DT_SIGNAL_DEVELOP_MIPMAP_UPDATED, imgid);
  return applied;
}

gboolean dt_assistant_apply_plan_to_image(const dt_imgid_t imgid,
                                          dt_assistant_plan_t *plan,
                                          int *snap_id,
                                          int *history_end,
                                          char **error)
{
  if(error) *error = NULL;
  if(!dt_is_valid_imgid(imgid) || !plan || !plan->changes)
  {
    if(error) *error = g_strdup(_("no image or plan to apply"));
    return FALSE;
  }

  dt_develop_t dev;
  dt_dev_init(&dev, FALSE);
  dt_dev_load_image(&dev, imgid);
  dt_dev_pop_history_items_ext(&dev, dev.history_end);

  // A pre-existing snapshot means the caller (the batch) already took one for
  // this image, e.g. before its auto 3DCF/AGX step. Reuse it so every step can
  // be undone by a single Revert, and do not clear it when a step fails: the
  // earlier steps still need it.
  const gboolean own_snapshot = !snap_id || *snap_id <= 0;
  int local_snap = snap_id ? *snap_id : 0;
  int local_end = history_end ? *history_end : 0;
  if(own_snapshot)
  {
    if(!dt_history_snapshot_undo_create(imgid, &local_snap, &local_end))
    {
      dt_dev_cleanup(&dev);
      if(error) *error = g_strdup(_("could not create the revert snapshot"));
      return FALSE;
    }
  }

  gboolean applied = FALSE;
  GList *touched = NULL; // modules that received at least one change
  for(guint i = 0; i < plan->changes->len; i++)
  {
    dt_assistant_change_t *change = g_ptr_array_index(plan->changes, i);
    if(!change->apply) continue;

    const dt_assistant_catalog_module_t *catalog
      = dt_assistant_catalog_get(change->operation);
    const dt_assistant_catalog_param_t *param_info
      = dt_assistant_catalog_param(catalog, change->param);
    dt_iop_module_so_t *so = NULL;
    dt_introspection_field_t *field = NULL;
    if(!_field_for_op(change->operation, change->param, &so, &field)
       || !param_info)
      continue;

    dt_iop_module_t *module = _find_module_in_dev(&dev, change->operation);
    if(!module)
    {
      if(error)
        *error = g_strdup_printf(_("module `%s` is not available"),
                                 change->operation);
      goto fail;
    }

    if(!module->enabled) dt_iop_reload_defaults(module);
    if(!g_list_find(dev.iop, module))
    {
      dev.alliop = g_list_remove(dev.alliop, module);
      dev.iop = g_list_insert_sorted(dev.iop, module, dt_sort_iop_by_order);
      dt_ioppr_insert_module_instance(&dev, module);
      dt_ioppr_resync_modules_order(&dev);
    }
    const float current = _current_value(module, field);
    float proposed = CLAMP(change->proposed, field->Float.Min, field->Float.Max);
    proposed = CLAMP(proposed, current - param_info->max_delta,
                     current + param_info->max_delta);
    if(fabsf(proposed - current) < 1e-6f) continue;

    *(float *)((char *)module->params + field->header.offset) = proposed;
    module->enabled = TRUE;
    if(!g_list_find(touched, module)) touched = g_list_append(touched, module);
    applied = TRUE;
  }

  // One history entry per module, as the darkroom apply session does: a plan
  // touching several parameters of the same module stays a single step.
  // This develop copy is headless: dt_dev_init(dev, FALSE) leaves the pixel
  // pipes NULL, so the history item must not try to flag them as changed.
  for(GList *l = touched; l; l = g_list_next(l))
    dt_dev_add_history_item_ext(&dev, l->data, TRUE, TRUE);
  g_list_free(touched);
  touched = NULL;

  if(!applied)
  {
    if(error) *error = g_strdup(_("no valid change is selected"));
    if(own_snapshot) dt_history_snapshot_clear(imgid, local_snap);
    dt_dev_cleanup(&dev);
    return FALSE;
  }

  dt_dev_write_history_ext(&dev, imgid);
  dt_dev_cleanup(&dev);
  // the batch applies from the lighttable: let it redraw the thumbnails now
  // that the history in the database has changed
  DT_CONTROL_SIGNAL_RAISE(DT_SIGNAL_DEVELOP_MIPMAP_UPDATED, imgid);
  if(own_snapshot)
  {
    if(snap_id) *snap_id = local_snap;
    if(history_end) *history_end = local_end;
  }
  return TRUE;

fail:
  g_list_free(touched);
  if(own_snapshot) dt_history_snapshot_clear(imgid, local_snap);
  dt_dev_cleanup(&dev);
  return FALSE;
}

gboolean dt_assistant_revert_image(const dt_imgid_t imgid,
                                   int snap_id,
                                   int history_end,
                                   char **error)
{
  if(error) *error = NULL;
  if(snap_id > 0)
  {
    if(_revert_snapshot(imgid, snap_id, history_end, error)) return TRUE;
    // The in-memory snapshot is gone after a restart (it lived in the
    // :memory: DB). Fall back to the durable truncation when the pre-apply
    // history length is known.
    if(error && *error) { g_free(*error); *error = NULL; }
    if(history_end < 0) return FALSE;
  }
  return dt_assistant_revert_history(imgid, history_end, error);
}

static void _refresh_live_after_revert(const dt_imgid_t imgid,
                                       const int history_end);

static gboolean _revert_snapshot(const dt_imgid_t imgid,
                                 const int snap_id,
                                 const int history_end,
                                 char **error)
{
  if(error) *error = NULL;
  if(!dt_is_valid_imgid(imgid) || snap_id <= 0)
  {
    if(error) *error = g_strdup(_("revert snapshot is unavailable"));
    return FALSE;
  }

  if(!dt_history_snapshot_restore(imgid, snap_id, history_end))
  {
    if(error)
      *error = g_strdup(_("could not restore the revert snapshot; the current "
                          "history was left unchanged"));
    return FALSE;
  }
  dt_history_snapshot_clear(imgid, snap_id);
  _refresh_live_after_revert(imgid, history_end);
  return TRUE;
}

// A detached refinement worker may need to restore the previous image after
// the user already switched away. The database is restored above; only touch
// the live develop view when it still shows that image.
static void _refresh_live_after_revert(const dt_imgid_t imgid,
                                       const int history_end)
{
  if(!darktable.develop || !darktable.gui
     || darktable.develop->image_storage.id != imgid)
    return;

  dt_dev_undo_start_record(darktable.develop);
  dt_dev_reload_history_items(darktable.develop);
  dt_dev_pixelpipe_rebuild(darktable.develop);
  darktable.develop->history_end = history_end;
  dt_dev_pop_history_items(darktable.develop, history_end);
  dt_ioppr_resync_modules_order(darktable.develop);
  dt_dev_modulegroups_set(darktable.develop,
                          dt_dev_modulegroups_get(darktable.develop));
  dt_image_update_final_size(imgid);
  dt_dev_write_history(darktable.develop);
  dt_dev_undo_end_record(darktable.develop);
  dt_control_queue_redraw_center();
}

// Durable revert: truncate the history back to the pre-apply length in the
// database. Used when the in-memory snapshot is gone (new process), which is
// always the case after a restart since snapshots live in the :memory: DB.
// The assistant's apply only appends history entries, so truncating at the
// recorded history_end restores the exact pre-apply prefix.
gboolean dt_assistant_revert_history(const dt_imgid_t imgid,
                                     const int history_end,
                                     char **error)
{
  if(error) *error = NULL;
  if(!dt_is_valid_imgid(imgid) || history_end < 0)
  {
    if(error) *error = g_strdup(_("no revert information for this image"));
    return FALSE;
  }
  dt_history_truncate_on_image(imgid, history_end);
  _refresh_live_after_revert(imgid, history_end);
  DT_CONTROL_SIGNAL_RAISE(DT_SIGNAL_DEVELOP_MIPMAP_UPDATED, imgid);
  return TRUE;
}

gboolean dt_assistant_apply_session_revert(dt_assistant_apply_session_t *session,
                                           char **error)
{
  if(error) *error = NULL;
  if(!session || session->snap_id <= 0)
  {
    if(error) *error = g_strdup(_("nothing to revert"));
    return FALSE;
  }
  if(!_revert_snapshot(session->imgid, session->snap_id,
                       session->history_end, error))
    return FALSE;
  if(session->revert) g_ptr_array_set_size(session->revert, 0);
  session->snap_id = 0;
  session->history_end = 0;
  session->steps = 0;
  return TRUE;
}

void dt_assistant_apply_session_free(dt_assistant_apply_session_t *session)
{
  if(!session) return;
  if(session->revert && session->revert->len > 0)
  {
    dt_assistant_revert_free(session->revert);
    session->revert = NULL;
  }
  else
  {
    if(session->snap_id > 0 && dt_is_valid_imgid(session->imgid))
      dt_history_snapshot_clear(session->imgid, session->snap_id);
    if(session->revert)
    {
      g_ptr_array_free(session->revert, TRUE);
      session->revert = NULL;
    }
  }
  g_free(session);
}

gboolean dt_assistant_apply(dt_assistant_plan_t *plan,
                            GPtrArray **revert,
                            char **error)
{
  if(revert) *revert = NULL;
  dt_assistant_apply_session_t *session = dt_assistant_apply_session_new();
  if(!dt_assistant_apply_session_step(session, plan, error))
  {
    dt_assistant_apply_session_free(session);
    return FALSE;
  }

  if(revert)
  {
    *revert = session->revert;
    session->revert = NULL;
  }
  else if(session->revert)
  {
    dt_assistant_revert_free(session->revert);
    session->revert = NULL;
  }
  dt_assistant_apply_session_free(session);
  return TRUE;
}

gboolean dt_assistant_revert(GPtrArray *revert, char **error)
{
  if(error) *error = NULL;
  if(!revert || revert->len == 0)
  {
    if(error) *error = g_strdup(_("nothing to revert"));
    return FALSE;
  }
  dt_assistant_revert_t *first = g_ptr_array_index(revert, 0);
  if(!first)
  {
    if(error) *error = g_strdup(_("revert snapshot is unavailable"));
    return FALSE;
  }
  if(!_revert_snapshot(first->imgid, first->snap_id, first->history_end, error))
    return FALSE;
  first->snap_id = 0;
  return TRUE;
}

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on

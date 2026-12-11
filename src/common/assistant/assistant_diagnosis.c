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

#include "common/assistant/assistant_diagnosis.h"

#include "common/darktable.h"

#include <json-glib/json-glib.h>
#include <math.h>
#include <string.h>

static const char *_known_issues[] = {
  "clipped_highlights", "crushed_shadows", "overexposed", "underexposed",
  "flat_contrast", "muted_colors", "color_cast", NULL
};

static const char *_known_looks[] = {
  "cinematic", "natural", "food", "portrait", "landscape", "street",
  "macro", "concert", NULL
};

static const char *_known_scenes[] = {
  "food", "portrait", "landscape", "street", "architecture", "macro",
  "concert", "other", NULL
};

static gboolean _in_list(const char *value, const char *const *list)
{
  if(!value) return FALSE;
  for(int i = 0; list[i]; i++)
    if(!g_strcmp0(value, list[i])) return TRUE;
  return FALSE;
}

static char *_json_string(JsonObject *object, const char *key)
{
  if(!object || !key || !json_object_has_member(object, key)) return NULL;
  JsonNode *node = json_object_get_member(object, key);
  if(!node || !JSON_NODE_HOLDS_VALUE(node)
     || json_node_get_value_type(node) != G_TYPE_STRING)
    return NULL;
  const char *value = json_node_get_string(node);
  return value ? g_ascii_strdown(value, -1) : NULL;
}

char *dt_assistant_diagnosis_system_prompt(void)
{
  return g_strdup(
    "You are a photography analyst. Look at the attached image and return "
    "one JSON object only, with no prose and no markdown.\n"
    "\n"
    "Schema:\n"
    "{\n"
    "  \"scene\": \"food|portrait|landscape|street|architecture|macro|concert|other\",\n"
    "  \"light\": {\"key\": \"bright|normal|dark\", "
    "\"contrast\": \"flat|normal|hard\"},\n"
    "  \"color\": {\"cast\": \"neutral|warm|cool\", "
    "\"saturation\": \"muted|normal|vivid\"},\n"
    "  \"issues\": [\"clipped_highlights\", \"crushed_shadows\", "
    "\"overexposed\", \"underexposed\", \"flat_contrast\", "
    "\"muted_colors\", \"color_cast\"],\n"
    "  \"look\": \"cinematic|natural|food|portrait|landscape|street|macro|"
    "concert\",\n"
    "  \"confidence\": 0.0\n"
    "}\n"
    "\n"
    "Rules:\n"
    "- describe what you see, not how to correct it;\n"
    "- do not propose slider values, module names or parameter names;\n"
    "- use only the listed values for look, scene, light, color and issues;\n"
    "- confidence is a number between 0.0 and 1.0;\n"
    "- write the JSON in English, even if the user request is in another "
    "language.\n");
}

char *dt_assistant_diagnosis_user_prompt(const char *request,
                                         const char *stats_json)
{
  const char *text = (request && request[0])
                       ? request
                       : "Analyze the image for a first-pass edit.";
  if(stats_json && stats_json[0])
    return g_strdup_printf(
      "User request:\n%s\n\nImage statistics (JSON):\n%s\n\n"
      "The attached preview is the image to describe.",
      text, stats_json);
  return g_strdup_printf(
    "User request:\n%s\n\nThe attached preview is the image to describe.",
    text);
}

char *dt_assistant_diagnosis_refine_prompt(const char *request,
                                           const char *stats_json)
{
  const char *text = (request && request[0])
                       ? request
                       : "Analyze the provisional image.";
  if(stats_json && stats_json[0])
    return g_strdup_printf(
      "User request:\n%s\n\n"
      "The attached preview is the provisional result after a first "
      "assistant pass. Describe only what still needs correction. Do not "
      "repeat the intended look; set \"look\" to \"natural\" unless the "
      "intended look is clearly not reached.\n\n"
      "Image statistics (JSON):\n%s",
      text, stats_json);
  return g_strdup_printf(
    "User request:\n%s\n\n"
    "The attached preview is the provisional result after a first assistant "
    "pass. Describe only what still needs correction. Do not repeat the "
    "intended look; set \"look\" to \"natural\" unless the intended look is "
    "clearly not reached.",
    text);
}

static void _defaults(dt_assistant_diagnosis_t *diagnosis)
{
  diagnosis->scene = g_strdup("other");
  diagnosis->light_key = g_strdup("normal");
  diagnosis->light_contrast = g_strdup("normal");
  diagnosis->color_cast = g_strdup("neutral");
  diagnosis->color_saturation = g_strdup("normal");
  diagnosis->look = g_strdup("natural");
  diagnosis->confidence = 0.5f;
  diagnosis->issues = g_ptr_array_new_with_free_func(g_free);
}

dt_assistant_diagnosis_t *dt_assistant_diagnosis_parse(const char *json,
                                                       char **error)
{
  if(error) *error = NULL;
  if(!json || !json[0])
  {
    if(error) *error = g_strdup("the diagnosis is empty");
    return NULL;
  }

  const char *start = strchr(json, '{');
  const char *end = strrchr(json, '}');
  if(!start || !end || end < start)
  {
    if(error) *error = g_strdup("the diagnosis is not a JSON object");
    return NULL;
  }

  char *clean = g_strndup(start, (gsize)(end - start + 1));
  JsonParser *parser = json_parser_new();
  if(!json_parser_load_from_data(parser, clean, -1, NULL))
  {
    g_free(clean);
    g_object_unref(parser);
    if(error) *error = g_strdup("the diagnosis is not valid JSON");
    return NULL;
  }
  g_free(clean);

  JsonNode *root = json_parser_get_root(parser);
  if(!root || !JSON_NODE_HOLDS_OBJECT(root))
  {
    g_object_unref(parser);
    if(error) *error = g_strdup("the diagnosis is not a JSON object");
    return NULL;
  }

  JsonObject *object = json_node_get_object(root);
  dt_assistant_diagnosis_t *diagnosis
    = g_new0(dt_assistant_diagnosis_t, 1);
  _defaults(diagnosis);

  char *scene = _json_string(object, "scene");
  if(scene && _in_list(scene, _known_scenes))
  {
    g_free(diagnosis->scene);
    diagnosis->scene = scene;
  }
  else
    g_free(scene);

  if(json_object_has_member(object, "light"))
  {
    JsonNode *light_node = json_object_get_member(object, "light");
    if(light_node && JSON_NODE_HOLDS_OBJECT(light_node))
    {
      JsonObject *light = json_node_get_object(light_node);
      char *key = _json_string(light, "key");
      if(key && (!g_strcmp0(key, "bright") || !g_strcmp0(key, "normal")
                 || !g_strcmp0(key, "dark")))
      {
        g_free(diagnosis->light_key);
        diagnosis->light_key = key;
      }
      else
        g_free(key);

      char *contrast = _json_string(light, "contrast");
      if(contrast && (!g_strcmp0(contrast, "flat")
                      || !g_strcmp0(contrast, "normal")
                      || !g_strcmp0(contrast, "hard")))
      {
        g_free(diagnosis->light_contrast);
        diagnosis->light_contrast = contrast;
      }
      else
        g_free(contrast);
    }
  }

  if(json_object_has_member(object, "color"))
  {
    JsonNode *color_node = json_object_get_member(object, "color");
    if(color_node && JSON_NODE_HOLDS_OBJECT(color_node))
    {
      JsonObject *color = json_node_get_object(color_node);
      char *cast = _json_string(color, "cast");
      if(cast && (!g_strcmp0(cast, "neutral") || !g_strcmp0(cast, "warm")
                  || !g_strcmp0(cast, "cool")))
      {
        g_free(diagnosis->color_cast);
        diagnosis->color_cast = cast;
      }
      else
        g_free(cast);

      char *saturation = _json_string(color, "saturation");
      if(saturation && (!g_strcmp0(saturation, "muted")
                        || !g_strcmp0(saturation, "normal")
                        || !g_strcmp0(saturation, "vivid")))
      {
        g_free(diagnosis->color_saturation);
        diagnosis->color_saturation = saturation;
      }
      else
        g_free(saturation);
    }
  }

  char *look = _json_string(object, "look");
  if(look && _in_list(look, _known_looks))
  {
    g_free(diagnosis->look);
    diagnosis->look = look;
  }
  else
    g_free(look);

  if(json_object_has_member(object, "issues"))
  {
    JsonNode *issues_node = json_object_get_member(object, "issues");
    if(issues_node && JSON_NODE_HOLDS_ARRAY(issues_node))
    {
      JsonArray *issues = json_node_get_array(issues_node);
      for(guint i = 0; i < json_array_get_length(issues); i++)
      {
        JsonNode *node = json_array_get_element(issues, i);
        if(!node || !JSON_NODE_HOLDS_VALUE(node)
           || json_node_get_value_type(node) != G_TYPE_STRING)
          continue;
        char *issue = g_ascii_strdown(json_node_get_string(node), -1);
        if(issue && _in_list(issue, _known_issues))
          g_ptr_array_add(diagnosis->issues, issue);
        else
          g_free(issue);
      }
    }
  }

  if(json_object_has_member(object, "confidence"))
  {
    JsonNode *confidence = json_object_get_member(object, "confidence");
    if(confidence && JSON_NODE_HOLDS_VALUE(confidence)
       && (json_node_get_value_type(confidence) == G_TYPE_DOUBLE
           || json_node_get_value_type(confidence) == G_TYPE_INT64
           || json_node_get_value_type(confidence) == G_TYPE_INT))
      diagnosis->confidence
        = CLAMP((float)json_node_get_double(confidence), 0.0f, 1.0f);
  }

  g_object_unref(parser);
  return diagnosis;
}

void dt_assistant_diagnosis_free(dt_assistant_diagnosis_t *diagnosis)
{
  if(!diagnosis) return;
  g_free(diagnosis->scene);
  g_free(diagnosis->light_key);
  g_free(diagnosis->light_contrast);
  g_free(diagnosis->color_cast);
  g_free(diagnosis->color_saturation);
  g_free(diagnosis->look);
  g_ptr_array_free(diagnosis->issues, TRUE);
  g_free(diagnosis);
}

gboolean dt_assistant_diagnosis_has_issue(
  const dt_assistant_diagnosis_t *diagnosis,
  const char *issue)
{
  if(!diagnosis || !issue) return FALSE;
  for(guint i = 0; i < diagnosis->issues->len; i++)
    if(!g_strcmp0(g_ptr_array_index(diagnosis->issues, i), issue))
      return TRUE;
  return FALSE;
}

char *dt_assistant_diagnosis_summary(const dt_assistant_diagnosis_t *diagnosis)
{
  if(!diagnosis) return g_strdup("");

  GString *summary = g_string_new(NULL);
  g_string_append_printf(
    summary,
    _("Scene: %s | Light: %s / %s | Color: %s / %s | Look: %s"),
    diagnosis->scene, diagnosis->light_key, diagnosis->light_contrast,
    diagnosis->color_cast, diagnosis->color_saturation, diagnosis->look);

  g_string_append_c(summary, '\n');
  if(diagnosis->issues->len == 0)
    g_string_append(summary, _("Issues: none"));
  else
  {
    g_string_append(summary, _("Issues: "));
    for(guint i = 0; i < diagnosis->issues->len; i++)
    {
      if(i) g_string_append(summary, ", ");
      g_string_append(summary, g_ptr_array_index(diagnosis->issues, i));
    }
  }
  g_string_append_printf(summary, _(" | %d%% confidence"),
                         (int)roundf(diagnosis->confidence * 100.0f));
  return g_string_free(summary, FALSE);
}

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on

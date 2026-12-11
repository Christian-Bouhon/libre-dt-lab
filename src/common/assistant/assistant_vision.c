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

#include "common/assistant/assistant_vision.h"

#include "common/assistant/assistant_candidates.h"
#include "common/assistant/assistant_diagnosis.h"
#include "common/assistant/assistant_image.h"
#include "common/assistant/assistant_provider.h"
#include "common/darktable.h"

#include <string.h>

static char *_empty_plan_json(void)
{
  return g_strdup("{\"summary\":\"No change proposed.\",\"changes\":[]}");
}

gboolean dt_assistant_vision_plan(const dt_assistant_config_t *config,
                                  dt_imgid_t imgid,
                                  const char *stats_json,
                                  const char *request,
                                  gboolean refine,
                                  gboolean check_vision,
                                  volatile gint *cancel,
                                  char **plan_json,
                                  char **diagnosis_summary,
                                  char **error)
{
  if(plan_json) *plan_json = NULL;
  if(diagnosis_summary) *diagnosis_summary = NULL;
  if(error) *error = NULL;

  if(!config || !stats_json)
  {
    if(error) *error = g_strdup(_("no image statistics"));
    return FALSE;
  }

  if(check_vision
     && !dt_assistant_model_supports_vision(config, error))
    return FALSE;

  char *preview_error = NULL;
  char *preview = dt_assistant_preview_build(imgid, DT_ASSISTANT_PREVIEW_DIM,
                                             &preview_error);
  if(!preview)
  {
    if(error)
      *error = preview_error ? preview_error
                             : g_strdup(_("preview image unavailable"));
    else
      g_free(preview_error);
    return FALSE;
  }
  g_free(preview_error);

  char *system = dt_assistant_diagnosis_system_prompt();
  char *prompt = refine
                   ? dt_assistant_diagnosis_refine_prompt(request, stats_json)
                   : dt_assistant_diagnosis_user_prompt(request, stats_json);
  char *chat_error = NULL;
  char *text = dt_assistant_chat_json(config, system, prompt, preview, cancel,
                                      &chat_error);
  g_free(system);
  g_free(prompt);
  g_free(preview);

  if(!text)
  {
    if(error) *error = chat_error ? chat_error : g_strdup(_("vision request failed"));
    else g_free(chat_error);
    return FALSE;
  }

  char *parse_error = NULL;
  dt_assistant_diagnosis_t *diagnosis
    = dt_assistant_diagnosis_parse(text, &parse_error);
  g_free(text);
  if(!diagnosis)
  {
    if(error)
      *error = parse_error ? parse_error : g_strdup(_("invalid diagnosis"));
    else
      g_free(parse_error);
    return FALSE;
  }

  if(diagnosis_summary)
    *diagnosis_summary = dt_assistant_diagnosis_summary(diagnosis);

  char *plan = refine
                 ? dt_assistant_candidates_json_for_image_with_diagnosis_refine(
                     imgid, stats_json, diagnosis, 0, NULL)
                 : dt_assistant_candidates_json_for_image_with_diagnosis(
                     imgid, stats_json, diagnosis, 0, NULL);
  dt_assistant_diagnosis_free(diagnosis);

  if(plan_json)
    *plan_json = plan ? plan : _empty_plan_json();
  else
    g_free(plan);
  return TRUE;
}

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on

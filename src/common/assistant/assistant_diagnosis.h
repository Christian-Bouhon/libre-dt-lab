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

#pragma once

#include <glib.h>

// A short, semantic description of the image. It contains no slider values:
// the C mapper turns it into a bounded plan.
typedef struct
{
  char *scene;
  char *light_key;        // bright, normal, dark
  char *light_contrast;   // flat, normal, hard
  char *color_cast;       // neutral, warm, cool
  char *color_saturation; // muted, normal, vivid
  GPtrArray *issues;      // char*, canonical names
  char *look;             // cinematic, natural, food, ...
  float confidence;       // 0..1
} dt_assistant_diagnosis_t;

char *dt_assistant_diagnosis_system_prompt(void);
char *dt_assistant_diagnosis_user_prompt(const char *request,
                                         const char *stats_json);
char *dt_assistant_diagnosis_refine_prompt(const char *request,
                                           const char *stats_json);

dt_assistant_diagnosis_t *dt_assistant_diagnosis_parse(const char *json,
                                                       char **error);
void dt_assistant_diagnosis_free(dt_assistant_diagnosis_t *diagnosis);
gboolean dt_assistant_diagnosis_has_issue(
  const dt_assistant_diagnosis_t *diagnosis,
  const char *issue);

// Short, user-visible summary for the panel.
char *dt_assistant_diagnosis_summary(const dt_assistant_diagnosis_t *diagnosis);

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on

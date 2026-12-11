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

#include "common/image.h"
#include "common/assistant/assistant_diagnosis.h"

struct dt_develop_t;

// Build a bounded plan from the image statistics, without a model. The result
// is a JSON object with the same shape as the model response, ready for
// dt_assistant_plan_parse(), or NULL when no confident change is available.
// `intent` limits the changes to the requested scope; 0 means no explicit
// scope. The caller owns the returned string.
char *dt_assistant_candidates_json_for_dev(struct dt_develop_t *dev,
                                           const char *stats_json,
                                           guint intent,
                                           char **error);

// Same, loading the image history into a temporary develop copy. Used by the
// darkroom worker, which must not read the live develop state from a thread.
char *dt_assistant_candidates_json_for_image(dt_imgid_t imgid,
                                             const char *stats_json,
                                             guint intent,
                                             char **error);

// Map a scene diagnosis to a bounded plan. The diagnosis only describes the
// image; the deltas, ranges and module choices stay in the code.
char *dt_assistant_candidates_json_for_dev_with_diagnosis(
  struct dt_develop_t *dev,
  const char *stats_json,
  const dt_assistant_diagnosis_t *diagnosis,
  guint intent,
  char **error);
char *dt_assistant_candidates_json_for_dev_with_diagnosis_refine(
  struct dt_develop_t *dev,
  const char *stats_json,
  const dt_assistant_diagnosis_t *diagnosis,
  guint intent,
  char **error);
char *dt_assistant_candidates_json_for_image_with_diagnosis(
  dt_imgid_t imgid,
  const char *stats_json,
  const dt_assistant_diagnosis_t *diagnosis,
  guint intent,
  char **error);
char *dt_assistant_candidates_json_for_image_with_diagnosis_refine(
  dt_imgid_t imgid,
  const char *stats_json,
  const dt_assistant_diagnosis_t *diagnosis,
  guint intent,
  char **error);

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on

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

#include "common/assistant/assistant_provider.h"
#include "common/image.h"

// One vision diagnosis followed by the deterministic mapper. The caller owns
// *plan_json and *diagnosis_summary. Returns FALSE on a technical failure
// (server, vision capability, image, diagnosis, mapper).
gboolean dt_assistant_vision_plan(const dt_assistant_config_t *config,
                                  dt_imgid_t imgid,
                                  const char *stats_json,
                                  const char *request,
                                  gboolean refine,
                                  gboolean check_vision,
                                  volatile gint *cancel,
                                  char **plan_json,
                                  char **diagnosis_summary,
                                  char **error);

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on

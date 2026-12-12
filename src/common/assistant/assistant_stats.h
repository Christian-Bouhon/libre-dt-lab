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

// Convert linear Rec.2020 D65 RGB to linear sRGB/Rec.709 D65 RGB.
void dt_assistant_rec2020_to_linear_srgb(const float in[3], float out[3]);

// Compute the statistics JSON from a buffer of linear Rec.2020 RGB pixels
// (four floats per pixel, alpha ignored). Exposed for unit tests so the final
// percentiles, saturation, casts and hints can be checked without a pipeline.
char *dt_assistant_stats_from_pixels(const float *pixels,
                                     int width,
                                     int height,
                                     float configured_bias,
                                     char **error);

char *dt_assistant_stats_build(const dt_imgid_t imgid,
                               const float configured_bias,
                               char **error);

// Read the exposure fields produced by dt_assistant_stats_build(). Returns
// FALSE when the JSON is invalid or neither field is present.
gboolean dt_assistant_stats_get_exposure(const char *stats_json,
                                         float *bias_applied,
                                         float *suggested_ev);

// Render the image to a linear Rec.2020 RGB float buffer (four floats per
// pixel, alpha in the fourth slot). history_end < 0 renders the whole history,
// otherwise only the first history_end items. Used by the headless batch to
// sample the image at the input of a module. The caller owns *pixels.
gboolean dt_assistant_render_linear(const dt_imgid_t imgid,
                                    const int history_end,
                                    const int max_dim,
                                    const char *filter,
                                    int *width,
                                    int *height,
                                    float **pixels,
                                    char **error);

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on

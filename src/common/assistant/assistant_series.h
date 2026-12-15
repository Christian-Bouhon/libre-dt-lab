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

// One image as seen by the series grouper. `luma_p50` is negative when the
// caller has no statistics yet; grouping then ignores the light axis.
typedef struct
{
  dt_imgid_t imgid;
  gint64 timestamp;   // exif_datetime_taken, in microseconds, 0 if unknown
  gboolean has_timestamp;
  char *camera;       // maker and model, never NULL
  char *lens;         // never NULL
  int iso;            // 0 if unknown
  float luma_p50;     // < 0 if unknown
} dt_assistant_series_item_t;

typedef struct
{
  GPtrArray *items;   // dt_assistant_series_item_t*, owned by the group
  dt_imgid_t reference;
  gint64 start;
  gint64 end;
  float luma_median;
} dt_assistant_series_group_t;

dt_assistant_series_item_t *dt_assistant_series_item_new(dt_imgid_t imgid);
void dt_assistant_series_item_free(gpointer data);

// Build items from the image cache. The caller owns the array and its items.
GPtrArray *dt_assistant_series_items_from_images(const GList *imgids,
                                                 char **error);

// stable one-way condition key for learning: a truncated SHA-256 of the
// normalized camera, lens, ISO octave and light bucket; never exposes the raw
// metadata. luma_p50 < 0 or iso <= 0 leave that axis unknown.
char *dt_assistant_series_condition_key_values(const char *camera,
                                               const char *lens, int iso,
                                               float luma_p50);
char *dt_assistant_series_condition_key_for_image(const dt_imgid_t imgid);

// Group items by capture time, camera, lens, ISO octave and, when known,
// median luminance. The items are copied; the input array stays owned by the
// caller. Returns an array of groups, each with its own item copies.
GPtrArray *dt_assistant_series_group(const GPtrArray *items, char **error);
void dt_assistant_series_group_free(gpointer data);

// Adjust a group plan for one image: exposure follows the difference in
// suggested exposure, tone bands follow the clipping and shadow differences.
// The adjustment is bounded; the caller still validates the result against the
// target image. Returns a new JSON string.
char *dt_assistant_series_offset_json(const char *base_json,
                                      const char *image_stats,
                                      const char *reference_stats,
                                      char **error);

// Rebase a group plan on one image. The plan holds absolute values computed on
// the reference image, so the group's intent is the delta between those values
// and the reference's current settings. This function keeps that delta and
// applies it to the image's own current values, so every image keeps its own
// base exposure and tone instead of inheriting the reference's absolute
// settings.
//
// Both current maps are JSON objects keyed "<operation>|<param>", built by the
// caller from the develop copies. A parameter missing from either map keeps
// the group value untouched; the caller still bounds every value against the
// target image. Returns a new JSON string.
char *dt_assistant_series_rebase_json(const char *plan_json,
                                     const char *reference_current,
                                     const char *image_current,
                                     char **error);

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on

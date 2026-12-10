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

#include "common/assistant/assistant_series.h"

#include "common/darktable.h"
#include "common/image_cache.h"

#include <float.h>
#include <math.h>
#include <string.h>

#define SERIES_MAX_GAP (20LL * 60LL * G_USEC_PER_SEC)
#define SERIES_MAX_SIZE 60
#define SERIES_LUMA_GAP 0.12f

dt_assistant_series_item_t *dt_assistant_series_item_new(dt_imgid_t imgid)
{
  dt_assistant_series_item_t *item = g_new0(dt_assistant_series_item_t, 1);
  item->imgid = imgid;
  item->camera = g_strdup("");
  item->lens = g_strdup("");
  item->luma_p50 = -1.0f;
  return item;
}

void dt_assistant_series_item_free(gpointer data)
{
  dt_assistant_series_item_t *item = data;
  if(!item) return;
  g_free(item->camera);
  g_free(item->lens);
  g_free(item);
}

static dt_assistant_series_item_t *_item_copy(
  const dt_assistant_series_item_t *source)
{
  dt_assistant_series_item_t *item = dt_assistant_series_item_new(source->imgid);
  item->timestamp = source->timestamp;
  item->has_timestamp = source->has_timestamp;
  item->iso = source->iso;
  item->luma_p50 = source->luma_p50;
  g_free(item->camera);
  g_free(item->lens);
  item->camera = g_strdup(source->camera ? source->camera : "");
  item->lens = g_strdup(source->lens ? source->lens : "");
  return item;
}

GPtrArray *dt_assistant_series_items_from_images(const GList *imgids,
                                                 char **error)
{
  if(error) *error = NULL;

  GPtrArray *items
    = g_ptr_array_new_with_free_func(dt_assistant_series_item_free);
  for(const GList *l = imgids; l; l = g_list_next(l))
  {
    const dt_imgid_t imgid = GPOINTER_TO_INT(l->data);
    dt_assistant_series_item_t *item = dt_assistant_series_item_new(imgid);

    const dt_image_t *img = dt_image_cache_get(imgid, 'r');
    if(img)
    {
      item->timestamp = img->exif_datetime_taken;
      item->has_timestamp = item->timestamp != 0;
      item->iso = (int)img->exif_iso;

      g_free(item->lens);
      item->lens = g_strdup(img->exif_lens);
      g_free(item->camera);
      if(img->camera_makermodel[0])
        item->camera = g_strdup(img->camera_makermodel);
      else
        item->camera = g_strdup_printf("%s %s", img->camera_maker,
                                       img->camera_model);
      dt_image_cache_read_release(img);
    }

    g_ptr_array_add(items, item);
  }
  return items;
}

static gint _compare_timestamp(gconstpointer a, gconstpointer b)
{
  const dt_assistant_series_item_t *ia
    = *(const dt_assistant_series_item_t *const *)a;
  const dt_assistant_series_item_t *ib
    = *(const dt_assistant_series_item_t *const *)b;

  if(!ia->has_timestamp && !ib->has_timestamp) return 0;
  if(!ia->has_timestamp) return 1;
  if(!ib->has_timestamp) return -1;
  if(ia->timestamp < ib->timestamp) return -1;
  if(ia->timestamp > ib->timestamp) return 1;
  return 0;
}

static gint _compare_float(gconstpointer a, gconstpointer b)
{
  const float fa = *(const float *)a;
  const float fb = *(const float *)b;
  return fa < fb ? -1 : fa > fb ? 1 : 0;
}

static dt_assistant_series_group_t *_group_new(void)
{
  dt_assistant_series_group_t *group = g_new0(dt_assistant_series_group_t, 1);
  group->items
    = g_ptr_array_new_with_free_func(dt_assistant_series_item_free);
  group->reference = NO_IMGID;
  group->luma_median = -1.0f;
  group->start = G_MAXINT64;
  group->end = G_MININT64;
  return group;
}

void dt_assistant_series_group_free(gpointer data)
{
  dt_assistant_series_group_t *group = data;
  if(!group) return;
  g_ptr_array_free(group->items, TRUE);
  g_free(group);
}

static gboolean _same_group(const dt_assistant_series_group_t *group,
                            const dt_assistant_series_item_t *item)
{
  if(group->items->len >= SERIES_MAX_SIZE) return FALSE;

  const dt_assistant_series_item_t *first
    = g_ptr_array_index(group->items, 0);
  const dt_assistant_series_item_t *last
    = g_ptr_array_index(group->items, group->items->len - 1);

  if(g_strcmp0(first->camera, item->camera)) return FALSE;
  if(g_strcmp0(first->lens, item->lens)) return FALSE;

  if(first->iso > 0 && item->iso > 0)
  {
    const int low = MIN(first->iso, item->iso);
    const int high = MAX(first->iso, item->iso);
    if(high > low * 2) return FALSE;
  }

  if(first->has_timestamp && item->has_timestamp
     && last->has_timestamp
     && item->timestamp - last->timestamp > SERIES_MAX_GAP)
    return FALSE;

  if(first->luma_p50 >= 0.0f && item->luma_p50 >= 0.0f
     && fabsf(first->luma_p50 - item->luma_p50) > SERIES_LUMA_GAP)
    return FALSE;

  return TRUE;
}

static void _finalize_group(dt_assistant_series_group_t *group)
{
  if(group->start == G_MAXINT64) group->start = 0;
  if(group->end == G_MININT64) group->end = 0;

  GArray *lumas = g_array_new(FALSE, FALSE, sizeof(float));
  for(guint i = 0; i < group->items->len; i++)
  {
    const dt_assistant_series_item_t *item
      = g_ptr_array_index(group->items, i);
    if(item->luma_p50 >= 0.0f)
    {
      const float luma = item->luma_p50;
      g_array_append_val(lumas, luma);
    }
  }

  if(lumas->len == 0)
  {
    const dt_assistant_series_item_t *middle
      = g_ptr_array_index(group->items, group->items->len / 2);
    group->reference = middle->imgid;
    g_array_free(lumas, TRUE);
    return;
  }

  g_array_sort(lumas, _compare_float);
  group->luma_median = g_array_index(lumas, float, lumas->len / 2);

  float best_delta = FLT_MAX;
  for(guint i = 0; i < group->items->len; i++)
  {
    const dt_assistant_series_item_t *item
      = g_ptr_array_index(group->items, i);
    if(item->luma_p50 < 0.0f) continue;
    const float delta = fabsf(item->luma_p50 - group->luma_median);
    if(delta < best_delta)
    {
      best_delta = delta;
      group->reference = item->imgid;
    }
  }
  g_array_free(lumas, TRUE);
}

GPtrArray *dt_assistant_series_group(const GPtrArray *items, char **error)
{
  if(error) *error = NULL;

  GPtrArray *groups
    = g_ptr_array_new_with_free_func(dt_assistant_series_group_free);
  if(!items || items->len == 0) return groups;

  GPtrArray *sorted = g_ptr_array_new();
  for(guint i = 0; i < items->len; i++)
    g_ptr_array_add(sorted, g_ptr_array_index(items, i));
  g_ptr_array_sort(sorted, _compare_timestamp);

  dt_assistant_series_group_t *group = NULL;
  for(guint i = 0; i < sorted->len; i++)
  {
    const dt_assistant_series_item_t *item
      = g_ptr_array_index(sorted, i);
    if(!group || !_same_group(group, item))
    {
      group = _group_new();
      g_ptr_array_add(groups, group);
    }
    g_ptr_array_add(group->items, _item_copy(item));
    if(item->has_timestamp)
    {
      if(item->timestamp < group->start)
        group->start = item->timestamp;
      if(item->timestamp > group->end) group->end = item->timestamp;
    }
  }

  g_ptr_array_free(sorted, TRUE);
  for(guint i = 0; i < groups->len; i++)
    _finalize_group(g_ptr_array_index(groups, i));
  return groups;
}

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on

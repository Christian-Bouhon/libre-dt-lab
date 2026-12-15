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
#include "common/mipmap_cache.h"

#include <float.h>
#include <json-glib/json-glib.h>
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

// cheap light estimate from an already cached 8-bit thumbnail; only the cache
// is consulted (best effort, never blocks) and unknown leaves luma_p50 negative.
static void _fill_item_luma(dt_assistant_series_item_t *item)
{
  if(!item || !dt_is_valid_imgid(item->imgid) || !darktable.mipmap_cache)
    return;

  dt_mipmap_buffer_t buf = { 0 };
  dt_mipmap_cache_get(&buf, item->imgid, DT_MIPMAP_1, DT_MIPMAP_BEST_EFFORT,
                      'r');
  if(buf.buf && buf.width >= 32 && buf.height >= 32)
  {
    uint32_t hist[256] = { 0 };
    uint32_t count = 0;
    const uint8_t *in = buf.buf;
    for(int i = 0; i < buf.height; i++)
    {
      for(int j = 0; j < buf.width; j++, in += 4)
      {
        // mipmap thumbs are BGRA 8-bit, display encoded.
        const float r = in[2] / 255.0f;
        const float g = in[1] / 255.0f;
        const float b = in[0] / 255.0f;
        const float y = 0.2126f * r + 0.7152f * g + 0.0722f * b;
        const int bin = (int)(y * 255.0f + 0.5f);
        hist[CLAMP(bin, 0, 255)]++;
        count++;
      }
    }
    if(count > 0)
    {
      const uint32_t target = count / 2;
      uint32_t acc = 0;
      for(int k = 0; k < 256; k++)
      {
        acc += hist[k];
        if(acc > target)
        {
          item->luma_p50 = k / 255.0f;
          break;
        }
      }
    }
  }
  if(buf.buf) dt_mipmap_cache_release(&buf);
}

static void _fill_item_from_image(dt_assistant_series_item_t *item,
                                  const dt_imgid_t imgid)
{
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
  _fill_item_luma(item);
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
    _fill_item_from_image(item, imgid);
    g_ptr_array_add(items, item);
  }
  return items;
}

char *dt_assistant_series_condition_key_values(const char *camera,
                                               const char *lens, const int iso,
                                               const float luma_p50)
{
  char *cam = camera ? g_utf8_strdown(camera, -1) : g_strdup("");
  char *lns = lens ? g_utf8_strdown(lens, -1) : g_strdup("");
  g_strstrip(cam);
  g_strstrip(lns);

  int iso_bucket = -1;
  if(iso > 0) iso_bucket = (int)floor(log2((double)iso));
  int luma_bucket = -1;
  if(luma_p50 >= 0.0f)
    luma_bucket = CLAMP((int)floorf(luma_p50 * 10.0f), 0, 9);

  char *raw = g_strdup_printf("%s|%s|%d|%d", cam, lns, iso_bucket,
                              luma_bucket);
  char *digest = g_compute_checksum_for_string(G_CHECKSUM_SHA256, raw, -1);
  char *key = g_strndup(digest, 16);
  g_free(digest);
  g_free(raw);
  g_free(cam);
  g_free(lns);
  return key;
}

char *dt_assistant_series_condition_key_for_image(const dt_imgid_t imgid)
{
  if(!dt_is_valid_imgid(imgid)) return NULL;
  dt_assistant_series_item_t *item = dt_assistant_series_item_new(imgid);
  _fill_item_from_image(item, imgid);
  char *key = dt_assistant_series_condition_key_values(
    item->camera, item->lens, item->iso, item->luma_p50);
  dt_assistant_series_item_free(item);
  return key;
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

// The group plan is the look. The per-image offset only follows the capture
// differences that the reference image cannot represent: exposure, highlight
// headroom and shadow level. It is deliberately smaller than the group plan.
#define SERIES_EXPOSURE_OFFSET 0.3
#define SERIES_TONE_OFFSET 0.15

typedef struct
{
  double exposure_ev;
  double clip_high_pct;
  double luma_p5;
  double luma_p99;
  gboolean has_exposure;
  gboolean has_clip;
  gboolean has_p5;
  gboolean has_p99;
} _series_stats_t;

// Same thresholds as the image statistics: above either one the image already
// clips its highlights and must not be brightened further.
#define SERIES_CLIP_HIGH_PCT 0.5
#define SERIES_CLIP_LUMA_P99 0.995

static gboolean _stats_clipping(const _series_stats_t *stats)
{
  if(!stats) return FALSE;
  if(stats->has_clip && stats->clip_high_pct > SERIES_CLIP_HIGH_PCT)
    return TRUE;
  if(stats->has_p99 && stats->luma_p99 > SERIES_CLIP_LUMA_P99) return TRUE;
  return FALSE;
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
  return isfinite(*out);
}

static void _read_stats(const char *json, _series_stats_t *out)
{
  memset(out, 0, sizeof(*out));
  if(!json) return;

  JsonParser *parser = json_parser_new();
  if(!json_parser_load_from_data(parser, json, -1, NULL))
  {
    g_object_unref(parser);
    return;
  }

  JsonNode *root = json_parser_get_root(parser);
  if(root && JSON_NODE_HOLDS_OBJECT(root))
  {
    JsonObject *object = json_node_get_object(root);
    out->has_exposure
      = _stats_double(object, "suggested_exposure_ev", &out->exposure_ev);
    out->has_clip
      = _stats_double(object, "clip_high_pct", &out->clip_high_pct);
    out->has_p5 = _stats_double(object, "luma_p5", &out->luma_p5);
    out->has_p99 = _stats_double(object, "luma_p99", &out->luma_p99);
  }
  g_object_unref(parser);
}

char *dt_assistant_series_offset_json(const char *base_json,
                                      const char *image_stats,
                                      const char *reference_stats,
                                      char **error)
{
  if(error) *error = NULL;
  if(!base_json || !base_json[0])
  {
    if(error) *error = g_strdup("no group plan");
    return NULL;
  }

  JsonParser *parser = json_parser_new();
  if(!json_parser_load_from_data(parser, base_json, -1, NULL))
  {
    g_object_unref(parser);
    if(error) *error = g_strdup("the group plan is not valid JSON");
    return NULL;
  }

  JsonNode *root = json_parser_get_root(parser);
  if(!root || !JSON_NODE_HOLDS_OBJECT(root))
  {
    g_object_unref(parser);
    if(error) *error = g_strdup("the group plan is not a JSON object");
    return NULL;
  }

  JsonObject *object = json_node_get_object(root);
  if(!json_object_has_member(object, "changes")
     || !JSON_NODE_HOLDS_ARRAY(json_object_get_member(object, "changes")))
  {
    g_object_unref(parser);
    if(error) *error = g_strdup("the group plan has no changes array");
    return NULL;
  }

  _series_stats_t image = { 0 };
  _series_stats_t reference = { 0 };
  _read_stats(image_stats, &image);
  _read_stats(reference_stats, &reference);

  JsonArray *changes = json_object_get_array_member(object, "changes");
  for(guint i = 0; i < json_array_get_length(changes); i++)
  {
    JsonObject *change = json_array_get_object_element(changes, i);
    if(!change || !json_object_has_member(change, "operation")
       || !json_object_has_member(change, "param")
       || !json_object_has_member(change, "value"))
      continue;

    const char *operation
      = json_object_get_string_member(change, "operation");
    const char *param = json_object_get_string_member(change, "param");
    if(!operation || !param) continue;

    double delta = 0.0;
    if(!g_strcmp0(operation, "exposure") && !g_strcmp0(param, "exposure")
       && image.has_exposure && reference.has_exposure)
    {
      delta = CLAMP(image.exposure_ev - reference.exposure_ev,
                    -SERIES_EXPOSURE_OFFSET, SERIES_EXPOSURE_OFFSET);
      // Never brighten an image that already clips: the group look may still
      // open the shadows or pull the highlights down, but a positive exposure
      // offset would only add clipping.
      if(delta > 0.0 && _stats_clipping(&image)) delta = 0.0;
    }
    else if(!g_strcmp0(operation, "toneequal"))
    {
      const gboolean highlight
        = !g_strcmp0(param, "highlights") || !g_strcmp0(param, "whites");
      const gboolean shadow
        = !g_strcmp0(param, "deep_blacks") || !g_strcmp0(param, "shadows");
      if(highlight && image.has_clip && reference.has_clip)
        delta = CLAMP((reference.clip_high_pct - image.clip_high_pct) * 0.08,
                      -SERIES_TONE_OFFSET, SERIES_TONE_OFFSET);
      else if(shadow && image.has_p5 && reference.has_p5)
        delta = CLAMP((reference.luma_p5 - image.luma_p5) * 0.5,
                      -SERIES_TONE_OFFSET, SERIES_TONE_OFFSET);
    }

    if(fabs(delta) < 1e-6) continue;
    double value = 0.0;
    if(!_stats_double(change, "value", &value)) continue;
    json_object_set_double_member(change, "value", value + delta);
  }

  JsonGenerator *generator = json_generator_new();
  json_generator_set_root(generator, root);
  char *result = json_generator_to_data(generator, NULL);
  g_object_unref(generator);
  g_object_unref(parser);
  return result;
}

static JsonParser *_current_map_new(const char *json)
{
  if(!json || !json[0]) return NULL;
  JsonParser *parser = json_parser_new();
  if(!json_parser_load_from_data(parser, json, -1, NULL))
  {
    g_object_unref(parser);
    return NULL;
  }
  JsonNode *root = json_parser_get_root(parser);
  if(!root || !JSON_NODE_HOLDS_OBJECT(root))
  {
    g_object_unref(parser);
    return NULL;
  }
  return parser;
}

static gboolean _current_map_double(const JsonParser *parser, const char *key,
                                    double *out)
{
  if(!parser || !key || !out) return FALSE;
  JsonNode *root = json_parser_get_root((JsonParser *)parser);
  if(!root || !JSON_NODE_HOLDS_OBJECT(root)) return FALSE;
  return _stats_double(json_node_get_object(root), key, out);
}

static const char *_stats_string(JsonObject *object, const char *key)
{
  if(!object || !key || !json_object_has_member(object, key)) return NULL;
  JsonNode *node = json_object_get_member(object, key);
  if(!node || !JSON_NODE_HOLDS_VALUE(node)) return NULL;
  if(json_node_get_value_type(node) != G_TYPE_STRING) return NULL;
  return json_node_get_string(node);
}

char *dt_assistant_series_rebase_json(const char *plan_json,
                                     const char *reference_current,
                                     const char *image_current,
                                     char **error)
{
  if(error) *error = NULL;
  if(!plan_json || !plan_json[0])
  {
    if(error) *error = g_strdup("no group plan");
    return NULL;
  }

  JsonParser *parser = json_parser_new();
  if(!json_parser_load_from_data(parser, plan_json, -1, NULL))
  {
    g_object_unref(parser);
    if(error) *error = g_strdup("the group plan is not valid JSON");
    return NULL;
  }

  JsonNode *root = json_parser_get_root(parser);
  if(!root || !JSON_NODE_HOLDS_OBJECT(root))
  {
    g_object_unref(parser);
    if(error) *error = g_strdup("the group plan is not a JSON object");
    return NULL;
  }

  JsonObject *object = json_node_get_object(root);
  if(!json_object_has_member(object, "changes")
     || !JSON_NODE_HOLDS_ARRAY(json_object_get_member(object, "changes")))
  {
    g_object_unref(parser);
    if(error) *error = g_strdup("the group plan has no changes array");
    return NULL;
  }

  // Without both maps the plan is returned as is: the absolute value is what
  // the previous versions applied, and the caller still clamps it.
  JsonParser *references = _current_map_new(reference_current);
  JsonParser *images = _current_map_new(image_current);

  JsonArray *changes = json_object_get_array_member(object, "changes");
  for(guint i = 0; i < json_array_get_length(changes); i++)
  {
    JsonObject *change = json_array_get_object_element(changes, i);
    if(!change) continue;
    const char *operation = _stats_string(change, "operation");
    const char *param = _stats_string(change, "param");
    if(!operation || !param) continue;

    double value = 0.0;
    if(!_stats_double(change, "value", &value)) continue;

    char *key = g_strdup_printf("%s|%s", operation, param);
    double reference = 0.0;
    double current = 0.0;
    const gboolean have_reference = _current_map_double(references, key, &reference);
    const gboolean have_current = _current_map_double(images, key, &current);
    g_free(key);
    if(!have_reference || !have_current) continue;

    json_object_set_double_member(change, "value", current + (value - reference));
  }

  if(references) g_object_unref(references);
  if(images) g_object_unref(images);

  JsonGenerator *generator = json_generator_new();
  json_generator_set_root(generator, root);
  char *result = json_generator_to_data(generator, NULL);
  g_object_unref(generator);
  g_object_unref(parser);
  return result;
}

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on

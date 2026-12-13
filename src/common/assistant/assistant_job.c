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

#include "common/assistant/assistant_job.h"

#include "common/assistant/assistant_catalog.h"
#include "common/darktable.h"
#include "common/file_location.h"

#include <errno.h>
#include <glib/gstdio.h>
#include <json-glib/json-glib.h>
#include <limits.h>
#include <string.h>

// Schema history:
//   2: catalog_hash, per-image state and note
//   3: strong and low_confidence flags
//   4: per-image outcome and reason (the machine-readable report)
//   5: per-image revert information (pre-apply history_end and snap_id)
// Older files are read with the missing fields left at their defaults (notably
// history_end = -1, "no revert information"); only versions older than 2 (no
// catalog_hash) and newer than 5 are refused.
#define JOB_SCHEMA_VERSION 5
#define JOB_SCHEMA_MIN_VERSION 2

static void _item_free(gpointer data)
{
  dt_assistant_job_item_t *item = data;
  if(!item) return;
  g_free(item->note);
  g_free(item->outcome);
  g_free(item->reason);
  g_free(item);
}

static const char *_state_name(const dt_assistant_job_state_t state)
{
  switch(state)
  {
    case DT_ASSISTANT_JOB_DONE: return "done";
    case DT_ASSISTANT_JOB_FAILED: return "failed";
    case DT_ASSISTANT_JOB_SKIPPED: return "skipped";
    default: return "pending";
  }
}

static gboolean _state_from_name(const char *name,
                                 dt_assistant_job_state_t *state)
{
  if(!name || !state) return FALSE;
  if(!g_strcmp0(name, "pending")) *state = DT_ASSISTANT_JOB_PENDING;
  else if(!g_strcmp0(name, "done")) *state = DT_ASSISTANT_JOB_DONE;
  else if(!g_strcmp0(name, "failed")) *state = DT_ASSISTANT_JOB_FAILED;
  else if(!g_strcmp0(name, "skipped")) *state = DT_ASSISTANT_JOB_SKIPPED;
  else return FALSE;
  return TRUE;
}

/* Type-checked JSON accessors. json_object_get_int_member() and
   json_object_get_string_member() emit a runtime warning and return 0/NULL
   when the member has the wrong type; a hand-edited or corrupted job file
   must be tolerated rather than trusted. */
static gboolean _json_int_member(JsonObject *object, const char *key,
                                 gint64 *out)
{
  if(!object || !key || !out || !json_object_has_member(object, key))
    return FALSE;
  JsonNode *node = json_object_get_member(object, key);
  if(!node || !JSON_NODE_HOLDS_VALUE(node)) return FALSE;
  if(json_node_get_value_type(node) != G_TYPE_INT64) return FALSE;
  *out = json_node_get_int(node);
  return TRUE;
}

static const char *_json_string_member(JsonObject *object, const char *key)
{
  if(!object || !key || !json_object_has_member(object, key)) return NULL;
  JsonNode *node = json_object_get_member(object, key);
  if(!node || !JSON_NODE_HOLDS_VALUE(node)) return NULL;
  if(json_node_get_value_type(node) != G_TYPE_STRING) return NULL;
  return json_node_get_string(node);
}

static gboolean _json_bool_member(JsonObject *object, const char *key)
{
  if(!object || !key || !json_object_has_member(object, key)) return FALSE;
  JsonNode *node = json_object_get_member(object, key);
  if(!node || !JSON_NODE_HOLDS_VALUE(node)) return FALSE;
  if(json_node_get_value_type(node) != G_TYPE_BOOLEAN) return FALSE;
  return json_node_get_boolean(node);
}

static char *_catalog_hash_new(void)
{
  GString *buffer = g_string_new(NULL);
  const GPtrArray *modules = dt_assistant_catalog_modules();
  for(guint i = 0; modules && i < modules->len; i++)
  {
    const dt_assistant_catalog_module_t *module
      = g_ptr_array_index(modules, i);
    g_string_append_printf(buffer, "%s|%d|%u;", module->operation,
                           module->addable ? 1 : 0,
                           module->params ? module->params->len : 0);
    for(guint p = 0; module->params && p < module->params->len; p++)
    {
      const dt_assistant_catalog_param_t *param
        = g_ptr_array_index(module->params, p);
      g_string_append_printf(buffer, "%s=%.6f;", param->name,
                             param->max_delta);
    }
  }
  char *allowed = dt_assistant_allowed_string();
  g_string_append_printf(buffer, "allowed=%s", allowed ? allowed : "");
  g_free(allowed);

  char *full = g_compute_checksum_for_string(G_CHECKSUM_SHA256, buffer->str,
                                             -1);
  char *hash = g_strndup(full, 16);
  g_free(full);
  g_string_free(buffer, TRUE);
  return hash;
}

const char *dt_assistant_job_catalog_hash(void)
{
  static char *hash = NULL;
  static gsize once = 0;
  if(g_once_init_enter(&once))
  {
    hash = _catalog_hash_new();
    g_once_init_leave(&once, 1);
  }
  return hash;
}

char *dt_assistant_job_default_path(const char *id)
{
  if(!id || !id[0]) return NULL;
  char cachedir[PATH_MAX] = { 0 };
  dt_loc_get_user_cache_dir(cachedir, sizeof(cachedir));
  char *dir = g_build_filename(cachedir, "assistant", "jobs", NULL);
  char *name = g_strdup_printf("%s.json", id);
  char *path = g_build_filename(dir, name, NULL);
  g_free(dir);
  g_free(name);
  return path;
}

dt_assistant_job_t *dt_assistant_job_new(const GList *imgids)
{
  dt_assistant_job_t *job = g_new0(dt_assistant_job_t, 1);
  job->id = g_strdup_printf("%" G_GINT64_FORMAT "-%u", g_get_real_time(),
                            g_random_int());
  job->schema_version = JOB_SCHEMA_VERSION;
  job->catalog_hash = g_strdup(dt_assistant_job_catalog_hash());
  job->created_us = g_get_real_time();
  job->updated_us = job->created_us;
  job->items
    = g_ptr_array_new_with_free_func(_item_free);

  for(const GList *l = imgids; l; l = g_list_next(l))
  {
    const dt_imgid_t imgid = GPOINTER_TO_INT(l->data);
    if(!dt_is_valid_imgid(imgid)) continue;
    dt_assistant_job_item_t *item = g_new0(dt_assistant_job_item_t, 1);
    item->imgid = imgid;
    item->state = DT_ASSISTANT_JOB_PENDING;
    item->history_end = -1;
    g_ptr_array_add(job->items, item);
  }
  return job;
}

void dt_assistant_job_free(dt_assistant_job_t *job)
{
  if(!job) return;
  g_free(job->id);
  g_free(job->path);
  g_free(job->catalog_hash);
  g_ptr_array_free(job->items, TRUE);
  g_free(job);
}

gboolean dt_assistant_job_mark(dt_assistant_job_t *job, const dt_imgid_t imgid,
                               const dt_assistant_job_state_t state,
                               const char *note)
{
  if(!job) return FALSE;
  for(guint i = 0; i < job->items->len; i++)
  {
    dt_assistant_job_item_t *item = g_ptr_array_index(job->items, i);
    if(item->imgid != imgid) continue;
    item->state = state;
    g_free(item->note);
    item->note = note ? g_strdup(note) : NULL;
    job->updated_us = g_get_real_time();
    return TRUE;
  }
  return FALSE;
}

gboolean dt_assistant_job_set_flags(dt_assistant_job_t *job,
                                    const dt_imgid_t imgid,
                                    const gboolean strong,
                                    const gboolean low_confidence)
{
  if(!job) return FALSE;
  for(guint i = 0; i < job->items->len; i++)
  {
    dt_assistant_job_item_t *item = g_ptr_array_index(job->items, i);
    if(item->imgid != imgid) continue;
    item->strong = strong;
    item->low_confidence = low_confidence;
    job->updated_us = g_get_real_time();
    return TRUE;
  }
  return FALSE;
}

gboolean dt_assistant_job_set_revert(dt_assistant_job_t *job,
                                     const dt_imgid_t imgid,
                                     const int history_end,
                                     const int snap_id)
{
  if(!job) return FALSE;
  for(guint i = 0; i < job->items->len; i++)
  {
    dt_assistant_job_item_t *item = g_ptr_array_index(job->items, i);
    if(item->imgid != imgid) continue;
    item->history_end = history_end;
    item->snap_id = snap_id;
    job->updated_us = g_get_real_time();
    return TRUE;
  }
  return FALSE;
}

gboolean dt_assistant_job_set_report(dt_assistant_job_t *job,
                                     const dt_imgid_t imgid,
                                     const char *outcome, const char *reason)
{
  if(!job) return FALSE;
  for(guint i = 0; i < job->items->len; i++)
  {
    dt_assistant_job_item_t *item = g_ptr_array_index(job->items, i);
    if(item->imgid != imgid) continue;
    g_free(item->outcome);
    item->outcome = (outcome && outcome[0]) ? g_strdup(outcome) : NULL;
    g_free(item->reason);
    item->reason = (reason && reason[0]) ? g_strdup(reason) : NULL;
    job->updated_us = g_get_real_time();
    return TRUE;
  }
  return FALSE;
}

dt_imgid_t dt_assistant_job_next_pending(const dt_assistant_job_t *job)
{
  if(!job) return NO_IMGID;
  for(guint i = 0; i < job->items->len; i++)
  {
    const dt_assistant_job_item_t *item
      = g_ptr_array_index(job->items, i);
    if(item->state == DT_ASSISTANT_JOB_PENDING) return item->imgid;
  }
  return NO_IMGID;
}

void dt_assistant_job_progress(const dt_assistant_job_t *job, guint *done,
                               guint *total)
{
  if(done) *done = 0;
  if(total) *total = job ? job->items->len : 0;
  if(!job) return;

  guint count = 0;
  for(guint i = 0; i < job->items->len; i++)
  {
    const dt_assistant_job_item_t *item
      = g_ptr_array_index(job->items, i);
    if(item->state != DT_ASSISTANT_JOB_PENDING) count++;
  }
  if(done) *done = count;
}

static char *_serialize_job(const dt_assistant_job_t *job)
{
  JsonBuilder *builder = json_builder_new();
  json_builder_begin_object(builder);

  json_builder_set_member_name(builder, "schema_version");
  json_builder_add_int_value(builder, job->schema_version);
  json_builder_set_member_name(builder, "id");
  json_builder_add_string_value(builder, job->id ? job->id : "");
  json_builder_set_member_name(builder, "catalog_hash");
  json_builder_add_string_value(builder, job->catalog_hash ? job->catalog_hash
                                                          : "");
  json_builder_set_member_name(builder, "created_us");
  json_builder_add_int_value(builder, job->created_us);
  json_builder_set_member_name(builder, "updated_us");
  json_builder_add_int_value(builder, job->updated_us);

  json_builder_set_member_name(builder, "items");
  json_builder_begin_array(builder);
  for(guint i = 0; i < job->items->len; i++)
  {
    const dt_assistant_job_item_t *item
      = g_ptr_array_index(job->items, i);
    json_builder_begin_object(builder);
    json_builder_set_member_name(builder, "imgid");
    json_builder_add_int_value(builder, item->imgid);
    json_builder_set_member_name(builder, "state");
    json_builder_add_string_value(builder, _state_name(item->state));
    json_builder_set_member_name(builder, "note");
    json_builder_add_string_value(builder, item->note ? item->note : "");
    json_builder_set_member_name(builder, "outcome");
    json_builder_add_string_value(builder, item->outcome ? item->outcome : "");
    json_builder_set_member_name(builder, "reason");
    json_builder_add_string_value(builder, item->reason ? item->reason : "");
    json_builder_set_member_name(builder, "strong");
    json_builder_add_boolean_value(builder, item->strong);
    json_builder_set_member_name(builder, "low_confidence");
    json_builder_add_boolean_value(builder, item->low_confidence);
    json_builder_set_member_name(builder, "history_end");
    json_builder_add_int_value(builder, item->history_end);
    json_builder_set_member_name(builder, "snap_id");
    json_builder_add_int_value(builder, item->snap_id);
    json_builder_end_object(builder);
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

gboolean dt_assistant_job_save(dt_assistant_job_t *job, const char *path,
                               char **error)
{
  if(error) *error = NULL;
  if(!job || !job->id)
  {
    if(error) *error = g_strdup("invalid job");
    return FALSE;
  }

  char *target = path ? g_strdup(path)
                      : (job->path ? g_strdup(job->path)
                                   : dt_assistant_job_default_path(job->id));
  if(!target)
  {
    if(error) *error = g_strdup("could not resolve the job path");
    return FALSE;
  }

  char *dir = g_path_get_dirname(target);
  if(g_mkdir_with_parents(dir, 0700) != 0)
  {
    if(error)
      *error = g_strdup_printf("could not create %s: %s", dir,
                               g_strerror(errno));
    g_free(dir);
    g_free(target);
    return FALSE;
  }
  g_free(dir);

  job->updated_us = g_get_real_time();
  char *data = _serialize_job(job);
  char *tmp = g_strdup_printf("%s.tmp", target);
  GError *gerror = NULL;
  gboolean ok = g_file_set_contents(tmp, data, -1, &gerror);
  g_free(data);
  if(!ok)
  {
    if(error)
      *error = g_strdup_printf("could not write %s: %s", tmp,
                               gerror ? gerror->message : "unknown error");
    if(gerror) g_error_free(gerror);
    g_remove(tmp);
    g_free(tmp);
    g_free(target);
    return FALSE;
  }

  if(g_rename(tmp, target) != 0)
  {
    // Windows does not replace an existing target with g_rename().
    const int saved_errno = errno;
    gboolean replaced = FALSE;
    if(g_remove(target) == 0 && g_rename(tmp, target) == 0) replaced = TRUE;
    if(!replaced)
    {
      if(error)
        *error = g_strdup_printf("could not rename %s: %s", tmp,
                                 g_strerror(saved_errno));
      g_remove(tmp);
      g_free(tmp);
      g_free(target);
      return FALSE;
    }
  }

  g_free(job->path);
  job->path = g_strdup(target);
  g_free(tmp);
  g_free(target);
  return TRUE;
}

dt_assistant_job_t *dt_assistant_job_load(const char *path, char **error)
{
  if(error) *error = NULL;
  if(!path)
  {
    if(error) *error = g_strdup("no job path");
    return NULL;
  }

  JsonParser *parser = json_parser_new();
  GError *gerror = NULL;
  if(!json_parser_load_from_file(parser, path, &gerror))
  {
    if(error)
      *error = g_strdup_printf("could not read %s: %s", path,
                               gerror ? gerror->message : "unknown error");
    if(gerror) g_error_free(gerror);
    g_object_unref(parser);
    return NULL;
  }

  JsonNode *root = json_parser_get_root(parser);
  if(!root || !JSON_NODE_HOLDS_OBJECT(root))
  {
    if(error) *error = g_strdup("job file is not a JSON object");
    g_object_unref(parser);
    return NULL;
  }

  JsonObject *object = json_node_get_object(root);
  gint64 version = 0;
  _json_int_member(object, "schema_version", &version);
  if(version < JOB_SCHEMA_MIN_VERSION || version > JOB_SCHEMA_VERSION)
  {
    if(error)
      *error = g_strdup_printf("unsupported job schema version: %" G_GINT64_FORMAT,
                               version);
    g_object_unref(parser);
    return NULL;
  }

  dt_assistant_job_t *job = g_new0(dt_assistant_job_t, 1);
  const char *file_hash = _json_string_member(object, "catalog_hash");
  if(g_strcmp0(file_hash, dt_assistant_job_catalog_hash()))
  {
    if(error)
      *error = g_strdup("the module catalogue changed since this job was "
                        "written");
    g_free(job);
    g_object_unref(parser);
    return NULL;
  }

  job->schema_version = JOB_SCHEMA_VERSION;
  job->path = g_strdup(path);
  job->catalog_hash = g_strdup(file_hash);
  const char *id = _json_string_member(object, "id");
  job->id = g_strdup(id && id[0] ? id : "unknown");
  _json_int_member(object, "created_us", &job->created_us);
  _json_int_member(object, "updated_us", &job->updated_us);
  job->items = g_ptr_array_new_with_free_func(_item_free);

  if(!json_object_has_member(object, "items")
     || !JSON_NODE_HOLDS_ARRAY(json_object_get_member(object, "items")))
  {
    if(error) *error = g_strdup("job file has no items array");
    dt_assistant_job_free(job);
    g_object_unref(parser);
    return NULL;
  }

  JsonArray *items = json_object_get_array_member(object, "items");
  for(guint i = 0; i < json_array_get_length(items); i++)
  {
    JsonObject *entry = json_array_get_object_element(items, i);
    if(!entry) continue;

    gint64 imgid = 0;
    if(!_json_int_member(entry, "imgid", &imgid)) continue;
    if(!dt_is_valid_imgid((dt_imgid_t)imgid)) continue;

    dt_assistant_job_state_t state = DT_ASSISTANT_JOB_PENDING;
    const char *state_name = _json_string_member(entry, "state");
    if(!_state_from_name(state_name, &state)) state = DT_ASSISTANT_JOB_PENDING;

    dt_assistant_job_item_t *item = g_new0(dt_assistant_job_item_t, 1);
    item->imgid = (dt_imgid_t)imgid;
    item->state = state;
    const char *note = _json_string_member(entry, "note");
    item->note = (note && note[0]) ? g_strdup(note) : NULL;
    const char *outcome = _json_string_member(entry, "outcome");
    item->outcome = (outcome && outcome[0]) ? g_strdup(outcome) : NULL;
    const char *reason = _json_string_member(entry, "reason");
    item->reason = (reason && reason[0]) ? g_strdup(reason) : NULL;
    item->strong = _json_bool_member(entry, "strong");
    item->low_confidence = _json_bool_member(entry, "low_confidence");
    item->history_end = -1;  // older files have no revert information
    gint64 history_end = -1;
    if(_json_int_member(entry, "history_end", &history_end))
      item->history_end = (int)history_end;
    gint64 snap_id = 0;
    if(_json_int_member(entry, "snap_id", &snap_id))
      item->snap_id = (int)snap_id;
    g_ptr_array_add(job->items, item);
  }

  g_object_unref(parser);
  return job;
}

char *dt_assistant_job_latest_path(void)
{
  char cachedir[PATH_MAX] = { 0 };
  dt_loc_get_user_cache_dir(cachedir, sizeof(cachedir));
  char *dir = g_build_filename(cachedir, "assistant", "jobs", NULL);
  GDir *gdir = g_dir_open(dir, 0, NULL);
  if(!gdir)
  {
    g_free(dir);
    return NULL;
  }

  char *best = NULL;
  GStatBuf best_stat = { 0 };
  const char *name = NULL;
  while((name = g_dir_read_name(gdir)))
  {
    if(!g_str_has_suffix(name, ".json")) continue;
    char *candidate = g_build_filename(dir, name, NULL);
    GStatBuf candidate_stat;
    if(g_stat(candidate, &candidate_stat) == 0
       && (!best || candidate_stat.st_mtime > best_stat.st_mtime))
    {
      g_free(best);
      best = candidate;
      best_stat = candidate_stat;
    }
    else g_free(candidate);
  }
  g_dir_close(gdir);
  g_free(dir);
  return best;
}

dt_assistant_job_state_t dt_assistant_job_state(const dt_assistant_job_t *job,
                                                const dt_imgid_t imgid)
{
  if(job)
  {
    for(guint i = 0; i < job->items->len; i++)
    {
      const dt_assistant_job_item_t *item
        = g_ptr_array_index(job->items, i);
      if(item->imgid == imgid) return item->state;
    }
  }
  return DT_ASSISTANT_JOB_PENDING;
}

GList *dt_assistant_job_pending_images(const dt_assistant_job_t *job)
{
  GList *images = NULL;
  if(!job) return NULL;
  for(guint i = 0; i < job->items->len; i++)
  {
    const dt_assistant_job_item_t *item
      = g_ptr_array_index(job->items, i);
    if(item->state == DT_ASSISTANT_JOB_PENDING)
      images = g_list_append(images, GINT_TO_POINTER(item->imgid));
  }
  return images;
}

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on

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

#include "common/assistant/assistant_journal.h"

#include "common/darktable.h"
#include "common/file_location.h"
#include "control/conf.h"

#include <errno.h>
#include <json-glib/json-glib.h>
#include <stdio.h>
#include <string.h>

static GMutex _journal_lock;

static const char *_outcome_name(const dt_assistant_outcome_t outcome)
{
  switch(outcome)
  {
    case DT_ASSISTANT_OUTCOME_APPLIED:
      return "applied";
    case DT_ASSISTANT_OUTCOME_IGNORED:
      return "ignored";
    case DT_ASSISTANT_OUTCOME_NO_CHANGE:
      return "no change";
    case DT_ASSISTANT_OUTCOME_REJECTED:
      return "rejected";
    case DT_ASSISTANT_OUTCOME_FAILED:
      return "failed";
    case DT_ASSISTANT_OUTCOME_REVERTED:
      return "reverted";
  }
  return "unknown";
}

/* The note comes from error strings, which may quote a path or a URL. The
   journal must not leak either, so any whitespace-delimited token containing a
   slash is replaced wholesale. */
static char *_scrub_note(const char *note)
{
  if(!note) return g_strdup("");
  char **tokens = g_strsplit_set(note, " \t\r\n", -1);
  GString *out = g_string_new(NULL);
  for(int i = 0; tokens && tokens[i]; i++)
  {
    if(!tokens[i][0]) continue;
    if(out->len) g_string_append_c(out, ' ');
    if(strchr(tokens[i], '/'))
      g_string_append(out, "<path>");
    else
      g_string_append(out, tokens[i]);
    if(out->len > 240) break;
  }
  g_strfreev(tokens);
  if(out->len > 240)
  {
    g_string_truncate(out, 240);
    g_string_append(out, "...");
  }
  return g_string_free(out, FALSE);
}

char *dt_assistant_journal_default_path(void)
{
  char cachedir[PATH_MAX] = { 0 };
  dt_loc_get_user_cache_dir(cachedir, sizeof(cachedir));
  return g_build_filename(cachedir, "assistant", "feedback.jsonl", NULL);
}

gboolean dt_assistant_journal_enabled(void)
{
  return dt_conf_get_bool(DT_ASSISTANT_CONF_JOURNAL);
}

static const char *_ctx_string(const char *value)
{
  return value ? value : "";
}

char *dt_assistant_journal_line_ex(
  const dt_imgid_t imgid, const char *source, dt_assistant_outcome_t outcome,
  const dt_assistant_plan_t *plan,
  const dt_assistant_journal_context_t *context, const char *note,
  const double duration_s)
{
  if(!dt_is_valid_imgid(imgid)) return NULL;

  // Identity: a truncated digest of the imgid. It identifies the image inside
  // one catalogue without storing its name, folder or metadata.
  char *key = g_strdup_printf("%d", imgid);
  char *digest = g_compute_checksum_for_string(G_CHECKSUM_SHA256, key, -1);
  g_free(key);
  char *image = g_strndup(digest, 12);
  g_free(digest);

  GDateTime *now = g_date_time_new_now_utc();
  char *timestamp = now ? g_date_time_format(now, "%Y-%m-%dT%H:%M:%SZ")
                        : g_strdup("");
  if(now) g_date_time_unref(now);

  JsonBuilder *builder = json_builder_new();
  json_builder_begin_object(builder);

  json_builder_set_member_name(builder, "schema");
  json_builder_add_int_value(builder, DT_ASSISTANT_JOURNAL_SCHEMA);
  json_builder_set_member_name(builder, "ts");
  json_builder_add_string_value(builder, timestamp);
  json_builder_set_member_name(builder, "image");
  json_builder_add_string_value(builder, image);
  json_builder_set_member_name(builder, "catalog_hash");
  json_builder_add_string_value(
    builder, _ctx_string(context ? context->catalog_hash : NULL));
  json_builder_set_member_name(builder, "context");
  json_builder_add_string_value(
    builder, _ctx_string(context ? context->context : NULL));
  json_builder_set_member_name(builder, "job");
  json_builder_add_string_value(
    builder, _ctx_string(context ? context->job_id : NULL));
  json_builder_set_member_name(builder, "group");
  json_builder_add_string_value(
    builder, _ctx_string(context ? context->group_id : NULL));
  json_builder_set_member_name(builder, "reference");
  json_builder_add_boolean_value(builder,
                                 context ? context->reference : FALSE);
  json_builder_set_member_name(builder, "conditions");
  json_builder_add_string_value(
    builder, _ctx_string(context ? context->conditions : NULL));
  json_builder_set_member_name(builder, "source");
  json_builder_add_string_value(builder, source ? source : "");
  json_builder_set_member_name(builder, "provenance");
  json_builder_add_string_value(
    builder, _ctx_string(context ? context->provenance : NULL));
  json_builder_set_member_name(builder, "outcome");
  json_builder_add_string_value(builder, _outcome_name(outcome));
  json_builder_set_member_name(builder, "reason");
  json_builder_add_string_value(
    builder, _ctx_string(context ? context->reason : NULL));
  json_builder_set_member_name(builder, "duration_s");
  json_builder_add_double_value(builder, duration_s);

  json_builder_set_member_name(builder, "plan");
  json_builder_begin_array(builder);
  if(plan && plan->changes)
  {
    for(guint i = 0; i < plan->changes->len; i++)
    {
      const dt_assistant_change_t *change
        = g_ptr_array_index(plan->changes, i);
      if(!change) continue;
      json_builder_begin_object(builder);
      json_builder_set_member_name(builder, "operation");
      json_builder_add_string_value(builder,
                                    change->operation ? change->operation : "");
      json_builder_set_member_name(builder, "param");
      json_builder_add_string_value(builder,
                                    change->param ? change->param : "");
      json_builder_set_member_name(builder, "current");
      json_builder_add_double_value(builder, change->current);
      json_builder_set_member_name(builder, "proposed");
      json_builder_add_double_value(builder, change->proposed);
      json_builder_set_member_name(builder, "applied");
      json_builder_add_boolean_value(builder, change->apply);
      json_builder_end_object(builder);
    }
  }
  json_builder_end_array(builder);

  json_builder_set_member_name(builder, "note");
  char *safe_note = _scrub_note(note);
  json_builder_add_string_value(builder, safe_note);
  g_free(safe_note);

  json_builder_end_object(builder);

  JsonNode *root = json_builder_get_root(builder);
  JsonGenerator *generator = json_generator_new();
  json_generator_set_root(generator, root);
  json_generator_set_pretty(generator, FALSE);
  char *line = json_generator_to_data(generator, NULL);

  json_node_free(root);
  g_object_unref(generator);
  g_object_unref(builder);
  g_free(timestamp);
  g_free(image);
  return line;
}

char *dt_assistant_journal_line(const dt_imgid_t imgid, const char *source,
                                dt_assistant_outcome_t outcome,
                                const dt_assistant_plan_t *plan,
                                const char *note, const double duration_s)
{
  return dt_assistant_journal_line_ex(imgid, source, outcome, plan, NULL, note,
                                      duration_s);
}

static gboolean _rotate_if_full(const char *path, const gsize incoming,
                                char **error)
{
  GStatBuf st;
  if(g_stat(path, &st) != 0) return TRUE;  // nothing to rotate yet
  if((gsize)st.st_size + incoming <= DT_ASSISTANT_JOURNAL_MAX_BYTES) return TRUE;

  char *rotated = g_strdup_printf("%s.1", path);
  const gboolean ok = (g_rename(path, rotated) == 0);
  if(!ok && error)
    *error = g_strdup_printf("could not rotate %s: %s", path,
                             g_strerror(errno));
  g_free(rotated);
  return ok;
}

gboolean dt_assistant_journal_append(const char *path, const char *line,
                                     char **error)
{
  if(error) *error = NULL;
  if(!path || !line) return FALSE;

  char *dir = g_path_get_dirname(path);
  if(g_mkdir_with_parents(dir, 0700) != 0)
  {
    if(error)
      *error = g_strdup_printf("could not create %s: %s", dir,
                               g_strerror(errno));
    g_free(dir);
    return FALSE;
  }
  g_free(dir);

  g_mutex_lock(&_journal_lock);
  gboolean ok = _rotate_if_full(path, strlen(line) + 1, error);
  if(ok)
  {
    FILE *file = g_fopen(path, "a");
    if(!file)
    {
      if(error)
        *error = g_strdup_printf("could not open %s: %s", path,
                                 g_strerror(errno));
      ok = FALSE;
    }
    else
    {
      if(fputs(line, file) == EOF || fputc('\n', file) == EOF)
      {
        if(error)
          *error = g_strdup_printf("could not write %s: %s", path,
                                   g_strerror(errno));
        ok = FALSE;
      }
      if(fclose(file) != 0 && ok)
      {
        if(error)
          *error = g_strdup_printf("could not close %s: %s", path,
                                   g_strerror(errno));
        ok = FALSE;
      }
    }
  }
  g_mutex_unlock(&_journal_lock);
  return ok;
}

gboolean dt_assistant_journal_record_ex(
  const dt_imgid_t imgid, const char *source, dt_assistant_outcome_t outcome,
  const dt_assistant_plan_t *plan,
  const dt_assistant_journal_context_t *context, const char *note,
  const double duration_s, char **error)
{
  if(error) *error = NULL;
  if(!dt_assistant_journal_enabled()) return TRUE;

  char *line = dt_assistant_journal_line_ex(imgid, source, outcome, plan,
                                            context, note, duration_s);
  if(!line) return TRUE;  // invalid imgid: nothing worth recording

  char *path = dt_assistant_journal_default_path();
  const gboolean ok = dt_assistant_journal_append(path, line, error);
  g_free(path);
  g_free(line);
  return ok;
}

gboolean dt_assistant_journal_record(const dt_imgid_t imgid, const char *source,
                                     dt_assistant_outcome_t outcome,
                                     const dt_assistant_plan_t *plan,
                                     const char *note, const double duration_s,
                                     char **error)
{
  return dt_assistant_journal_record_ex(imgid, source, outcome, plan, NULL,
                                        note, duration_s, error);
}

guint dt_assistant_journal_clear_at(const char *path)
{
  if(!path) return 0;
  guint removed = 0;
  if(g_remove(path) == 0) removed++;
  char *rotated = g_strdup_printf("%s.1", path);
  if(g_remove(rotated) == 0) removed++;
  g_free(rotated);
  return removed;
}

guint dt_assistant_journal_clear(void)
{
  char *path = dt_assistant_journal_default_path();
  const guint removed = dt_assistant_journal_clear_at(path);
  g_free(path);
  return removed;
}

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on

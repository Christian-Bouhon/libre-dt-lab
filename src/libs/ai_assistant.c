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

#include "common/assistant/assistant_actions.h"
#include "common/assistant/assistant_candidates.h"
#include "common/assistant/assistant_catalog.h"
#include "common/assistant/assistant_context.h"
#include "common/assistant/assistant_diagnosis.h"
#include "common/assistant/assistant_image.h"
#include "common/assistant/assistant_job.h"
#include "common/assistant/assistant_journal.h"
#include "common/assistant/assistant_provider.h"
#include "common/assistant/assistant_series.h"
#include "common/assistant/assistant_stats.h"
#include "common/assistant/assistant_vision.h"
#include "common/colorlabels.h"
#include "common/darktable.h"
#include "common/history_snapshot.h"
#include "common/image.h"
#include "common/iop_order.h"
#include "common/selection.h"
#include "common/tags.h"
#include "control/control.h"
#include "control/signal.h"
#include "develop/develop.h"
#include "develop/imageop.h"
#include "gui/gtk.h"
#include "gui/preferences.h"
#include "libs/collect.h"
#include "libs/lib.h"
#include "libs/lib_api.h"
#include "libs/workflow_helpers.h"
#include "views/view.h"

#include <gmodule.h>
#include <gtk/gtk.h>
#include <json-glib/json-glib.h>
#include <math.h>
#include <string.h>

DT_MODULE(1)

typedef struct dt_assistant_agx_ctx_t dt_assistant_agx_ctx_t;

typedef struct
{
  GtkWidget *status;
  GtkWidget *diagnosis;
  GtkWidget *log_label;
  GString *log_text;
  GtkWidget *plan_grid;
  GPtrArray *plan_checks;
  gboolean applied;
  GtkWidget *entry;
  GtkWidget *analyze_button;
  GtkWidget *send_button;
  GtkWidget *apply_button;
  GtkWidget *revert_button;
  GtkWidget *stop_button;
  GtkWidget *settings_button;
  GtkWidget *new_chat_button;
  GtkWidget *send_image;
  gboolean send_image_available;
  GtkWidget *autoapply;
  GtkWidget *auto_refine;
  GtkWidget *auto_3dcf_box;
  GtkWidget *auto_3dcf;
  GtkWidget *auto_3dcf_mode;
  GtkWidget *auto_3dcf_look;
  GtkWidget *auto_3dcf_look_combo;

  GtkWidget *auto_agx_levels;
  GtkWidget *auto_agx_pivot;
  gboolean auto_agx_running;
  dt_imgid_t auto_agx_imgid;
  guint auto_agx_generation;
  guint auto_agx_timeout;
  guint auto_agx_done_mask;
  dt_assistant_agx_ctx_t *auto_agx_ctx;

  GtkWidget *batch_button;
  GtkWidget *series_button;
  GtkWidget *batch_revert_button;
  GtkWidget *batch_stop_button;
  GtkWidget *batch_box;
  GPtrArray *batch_revert;
  struct dt_assistant_batch_t *batch;
  dt_assistant_job_t *resume_job;
  GtkWidget *resume_button;

  GPtrArray *history;
  dt_assistant_apply_session_t *apply_session;

  int auto_3dcf_snap;
  int auto_3dcf_history_end;
  dt_imgid_t auto_3dcf_imgid;
  char *pending_text;
  gboolean pending_analyze;

  dt_assistant_plan_t *plan;
  dt_imgid_t plan_imgid;
  GPtrArray *revert;
  GPtrArray *refine_revert;
  dt_assistant_plan_t *refine_base_plan;

  GThread *worker;
  struct dt_assistant_result_t *pending;
  gint request_id;
  gboolean busy;
} dt_lib_ai_assistant_t;

typedef struct dt_assistant_result_t
{
  dt_lib_ai_assistant_t *panel;
  gint request_id;
  char *text;
  char *error;
  char *prompt;
  char *request;
  guint intent;
  gboolean explicit_request;
  gboolean auto_refine;
  gboolean autoapply;
  gboolean refine;
  char *image_note;
  gboolean vision_rejected;
  gboolean local;
  gboolean vision;
  char *diagnosis;
  char *vision_error;
  gboolean disable_send_image;
  float exposure_bias_applied;
  float suggested_exposure_ev;
  gboolean retry;
  gint64 started_us;
  gint cancel;
  gint abandoned;
} dt_assistant_result_t;

typedef struct
{
  dt_assistant_result_t *result;
  dt_assistant_config_t config;
  char *system_prompt;
  char *user_prompt;
  char *request;
  dt_imgid_t imgid;
  gboolean with_stats;
  gboolean use_candidates;
  float exposure_bias;
} dt_assistant_worker_t;

typedef struct
{
  char *user;
  char *assistant;
} dt_assistant_turn_t;

struct dt_assistant_agx_ctx_t
{
  dt_lib_ai_assistant_t *panel;
  dt_imgid_t imgid;
  guint generation;
  gint refs;
  gboolean levels;
  gboolean pivot;
};

typedef struct
{
  dt_imgid_t imgid;
  int snap_id;
  int history_end;
  gboolean applied;
  gboolean strong;
  gboolean low_confidence;
  // Stable, language-independent classification of what happened, so the
  // end-of-batch report never has to compare translated notes.
  dt_assistant_outcome_t outcome;
  char *note;
} dt_assistant_batch_item_t;

struct dt_assistant_batch_t
{
  dt_lib_ai_assistant_t *panel;
  GList *images;
  char *request;
  GPtrArray *results;
  gint cancel;
  gint refs;
  guint total;
  guint current;
  dt_imgid_t current_imgid;
  gint64 started_us;
  dt_assistant_config_t config;
  guint intent;
  gboolean auto_refine;
  float exposure_bias;
  dt_assistant_auto_config_t auto_cfg;
  gboolean send_image;
  gboolean series;
  dt_assistant_job_t *job;
  guint groups;
  GList *pretreated;
  char *diagnosis;
};

static gpointer _worker_thread(gpointer data);
static void _start_prompt(dt_lib_ai_assistant_t *d,
                          dt_assistant_config_t config,
                          char *system_prompt,
                          char *user_prompt,
                          char *request,
                          guint intent,
                          gboolean explicit_request,
                          gboolean auto_refine,
                          gboolean autoapply,
                          gboolean refine,
                          gboolean use_candidates,
                          gboolean with_stats,
                          gboolean retry,
                          float exposure_bias_applied,
                          float suggested_exposure_ev);

static void _start_request_now(dt_lib_ai_assistant_t *d,
                               const char *user_text,
                               gboolean analyze);
static void _auto_3dcf_forget(dt_lib_ai_assistant_t *d);
static void _auto_agx_cancel(dt_lib_ai_assistant_t *d);
static void _update_3dcf_widgets(dt_lib_ai_assistant_t *d);
static void _update_agx_widgets(dt_lib_ai_assistant_t *d);
static void _update_send_image_widget(dt_lib_ai_assistant_t *d);
static void _update_panel_visibility(dt_lib_module_t *self,
                                     dt_lib_ai_assistant_t *d);

const char *name(dt_lib_module_t *self)
{
  (void)self;
  return _("Assistant");
}

const char *description(dt_lib_module_t *self)
{
  (void)self;
  return _("Analyze the current settings and propose a first-pass set of slider changes");
}

dt_view_type_flags_t views(dt_lib_module_t *self)
{
  (void)self;
  if(!dt_assistant_is_enabled()) return 0;
  // The assistant is mostly a lighttable tool: the darkroom has the modules
  // themselves. dt_lib_is_visible_in_view() calls this on every view change,
  // so the preference applies without a restart.
  dt_view_type_flags_t flags = DT_VIEW_LIGHTTABLE;
  if(dt_conf_get_bool(DT_ASSISTANT_CONF_DARKROOM_ENABLED))
    flags |= DT_VIEW_DARKROOM;
  return flags;
}

uint32_t container(dt_lib_module_t *self)
{
  return DT_UI_CONTAINER_PANEL_RIGHT_CENTER;
}

int position(const dt_lib_module_t *self)
{
  (void)self;
  // In the darkroom the right-center container is remapped to the left panel.
  // Higher positions are higher in the panel: 1000 snapshots, 900 history,
  // 850 duplicate. Sit just below history and above duplicate. In the
  // lighttable keep the existing position in the right panel.
  return dt_view_get_current() == DT_VIEW_DARKROOM ? 895 : 0;
}

static void _result_free(dt_assistant_result_t *result)
{
  if(!result) return;
  g_free(result->text);
  g_free(result->error);
  g_free(result->prompt);
  g_free(result->request);
  g_free(result->image_note);
  g_free(result->diagnosis);
  g_free(result->vision_error);
  g_free(result);
}

// Clip a UTF-8 string for prompt history and debug logs without cutting a
// multibyte character in the middle.
static char *_clip_utf8(const char *text, const gsize limit)
{
  if(!text) return g_strdup("");
  char *clipped = g_strndup(text, limit);
  char *valid = g_utf8_make_valid(clipped, -1);
  g_free(clipped);
  return valid;
}

static void _turn_free(gpointer data)
{
  dt_assistant_turn_t *turn = data;
  if(!turn) return;
  g_free(turn->user);
  g_free(turn->assistant);
  g_free(turn);
}

static void _history_clear(dt_lib_ai_assistant_t *d)
{
  if(d->history) g_ptr_array_free(d->history, TRUE);
  d->history = g_ptr_array_new_with_free_func(_turn_free);
}

static void _history_append(dt_lib_ai_assistant_t *d,
                            const char *user,
                            const char *assistant)
{
  if(!d->history || (!user && !assistant)) return;
  dt_assistant_turn_t *turn = g_new0(dt_assistant_turn_t, 1);
  turn->user = _clip_utf8(user, 600);
  turn->assistant = _clip_utf8(assistant, 1600);
  g_ptr_array_add(d->history, turn);
  while(d->history->len > 1) g_ptr_array_remove_index(d->history, 0);
}

// Compact conversation transcript included in the next user message. Slider
// values in the image context are always current, older answers are only
// intent history.
static char *_history_prompt(dt_lib_ai_assistant_t *d)
{
  if(!d->history || !d->history->len) return NULL;
  GString *out = g_string_new(NULL);
  g_string_append(out,
                  "Previous exchanges in this session (newest last; the image "
                  "context below holds the current values and is authoritative; "
                  "older plans are intent history, not a state to repeat):\n");
  for(guint i = 0; i < d->history->len; i++)
  {
    const dt_assistant_turn_t *turn = g_ptr_array_index(d->history, i);
    g_string_append_printf(out, "%u. User: %s\nAssistant: %s\n", i + 1,
                           turn->user ? turn->user : "",
                           turn->assistant ? turn->assistant : "");
  }
  return g_string_free(out, FALSE);
}

static void _set_status(dt_lib_ai_assistant_t *d, const char *text)
{
  gtk_label_set_text(GTK_LABEL(d->status), text ? text : "");
}

static void _set_diagnosis(dt_lib_ai_assistant_t *d, const char *text)
{
  if(!d || !d->diagnosis) return;
  if(text && text[0])
  {
    gtk_label_set_text(GTK_LABEL(d->diagnosis), text);
    gtk_widget_show(d->diagnosis);
  }
  else
  {
    gtk_label_set_text(GTK_LABEL(d->diagnosis), "");
    gtk_widget_hide(d->diagnosis);
  }
}

static void _log_clear(dt_lib_ai_assistant_t *d)
{
  if(d->log_text) g_string_truncate(d->log_text, 0);
  gtk_label_set_text(GTK_LABEL(d->log_label), "");
}

static void _log_append(dt_lib_ai_assistant_t *d, const char *text)
{
  if(!text || !text[0]) return;
  g_string_append(d->log_text, text);
  g_string_append_c(d->log_text, '\n');
  if(d->log_text->len > 4000)
    g_string_erase(d->log_text, 0, d->log_text->len - 4000);
  gtk_label_set_text(GTK_LABEL(d->log_label), d->log_text->str);
}

static void _disable_send_image(dt_lib_ai_assistant_t *d,
                                const char *message)
{
  if(!d) return;
  dt_conf_set_bool(DT_ASSISTANT_CONF_SEND_IMAGE, FALSE);
  if(d->send_image)
  {
    gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(d->send_image), FALSE);
    _update_send_image_widget(d);
  }
  if(message) _log_append(d, message);
}

static char *_config_summary(void)
{
  dt_assistant_config_t config = dt_assistant_config_load();
  char *reason = NULL;
  char *summary = NULL;

  if(!dt_assistant_config_is_ready(&config, &reason))
    summary = g_strdup_printf(_("Assistant not configured: %s"),
                              reason ? reason : _("check preferences"));
  else
    summary = g_strdup_printf("Local · %s", config.model);

  g_free(reason);
  dt_assistant_config_clear(&config);
  return summary;
}

static guint _selected_changes(const dt_lib_ai_assistant_t *d)
{
  if(!d->plan || !d->plan->changes) return 0;
  guint selected = 0;
  for(guint i = 0; i < d->plan->changes->len; i++)
  {
    const dt_assistant_change_t *change = g_ptr_array_index(d->plan->changes, i);
    if(change->apply) selected++;
  }
  return selected;
}

static void _update_visibility(dt_lib_ai_assistant_t *d)
{
  if(!d || !d->analyze_button) return;
  const gboolean lighttable = dt_view_get_current() == DT_VIEW_LIGHTTABLE;

  // The analyze/apply/revert/chat controls act on the image open in the
  // darkroom. In the lighttable the batch buttons do the work, so hide them
  // instead of leaving a row of greyed-out buttons.
  GtkWidget *darkroom_only[] = {
    d->analyze_button, d->apply_button, d->revert_button, d->stop_button,
    d->new_chat_button, d->send_button, d->autoapply, d->plan_grid, NULL
  };
  for(int i = 0; darkroom_only[i]; i++)
    gtk_widget_set_visible(darkroom_only[i], !lighttable);

  if(d->batch_box) gtk_widget_set_visible(d->batch_box, lighttable);
  if(d->batch_stop_button)
    gtk_widget_set_visible(d->batch_stop_button, lighttable && d->batch != NULL);
  if(d->entry)
    gtk_entry_set_placeholder_text(
      GTK_ENTRY(d->entry),
      lighttable ? _("Ask for a batch instruction…")
                 : _("Ask for a first-pass adjustment…"));
}

static void _update_buttons(dt_lib_ai_assistant_t *d)
{
  _update_visibility(d);

  const gboolean has_image
    = darktable.develop && dt_is_valid_imgid(darktable.develop->image_storage.id);
  const gboolean has_selected = _selected_changes(d) > 0;
  const gboolean has_revert = (d->revert && d->revert->len > 0)
                              || d->auto_3dcf_snap > 0
                              || dt_assistant_apply_session_has_changes(
                                   d->apply_session);

  const gboolean idle = !d->busy
                        && !d->auto_agx_running && !d->pending;
  const gboolean lighttable = dt_view_get_current() == DT_VIEW_LIGHTTABLE;
  const gboolean no_batch = d->batch == NULL;
  gtk_widget_set_sensitive(d->analyze_button, has_image && !lighttable && idle);
  gtk_widget_set_sensitive(d->send_button, has_image && !lighttable && idle);
  gtk_widget_set_sensitive(d->entry, (has_image || lighttable) && idle);
  gtk_widget_set_sensitive(d->apply_button, has_image && idle && has_selected);
  gtk_widget_set_sensitive(d->revert_button, has_image && idle && has_revert);
  gtk_widget_set_sensitive(d->stop_button,
                           d->busy || d->auto_agx_running);
  gtk_widget_set_sensitive(d->settings_button, TRUE);
  gtk_widget_set_sensitive(d->send_image, d->send_image_available && no_batch);
  const gboolean send_image
    = dt_conf_get_bool(DT_ASSISTANT_CONF_SEND_IMAGE);
  if(d->auto_refine)
  {
    gtk_widget_set_visible(d->auto_refine, send_image);
    gtk_widget_set_sensitive(d->auto_refine, no_batch && send_image);
  }
  gtk_widget_set_sensitive(d->auto_3dcf, no_batch);
  gtk_widget_set_sensitive(d->auto_3dcf_mode, no_batch);
  gtk_widget_set_sensitive(d->auto_3dcf_look, no_batch);
  gtk_widget_set_sensitive(d->auto_3dcf_look_combo, no_batch);
  gtk_widget_set_sensitive(d->auto_agx_levels, no_batch);
  gtk_widget_set_sensitive(d->auto_agx_pivot, no_batch);
  gtk_widget_set_sensitive(d->new_chat_button,
                           idle && d->history && d->history->len > 0);
  if(d->batch_button)
  {
    gtk_widget_set_sensitive(
      d->batch_button,
      lighttable && !d->batch && idle);
    gtk_widget_set_sensitive(
      d->batch_revert_button,
      !d->batch && idle && d->batch_revert && d->batch_revert->len > 0);
    if(d->batch_stop_button)
      gtk_widget_set_sensitive(d->batch_stop_button, d->batch != NULL);
  }
  if(d->series_button)
  {
    gtk_widget_set_visible(d->series_button,
                           dt_conf_get_bool(DT_ASSISTANT_CONF_BATCH_ENABLED));
    gtk_widget_set_sensitive(d->series_button,
                             lighttable && !d->batch && idle);
  }
  if(d->resume_button)
    gtk_widget_set_sensitive(d->resume_button,
                             lighttable && !d->batch && idle
                               && d->resume_job != NULL);
  if(d->plan_grid)
    gtk_widget_set_sensitive(d->plan_grid, !d->busy && !d->applied);
}

static void _update_idle_status(dt_lib_ai_assistant_t *d)
{
  if(d->auto_agx_running)
  {
    _set_status(d, _("Computing AGX auto levels…"));
    return;
  }
  if(d->batch)
  {
    _set_status(d, _("Batch running…"));
    return;
  }
  if(dt_view_get_current() == DT_VIEW_LIGHTTABLE)
  {
    _set_status(d, _("Select images and use Batch pre-processing."));
    return;
  }
  if(d->busy)
  {
    _set_status(d, _("Analyzing…"));
    return;
  }

  if(!darktable.develop || !dt_is_valid_imgid(darktable.develop->image_storage.id))
  {
    _set_status(d, _("Open an image in the darkroom."));
    return;
  }

  if(d->applied)
    _set_status(d, _("Changes applied. Proposals cleared; use Revert to undo."));
  else if(d->plan)
    _set_status(d, _("Plan ready. Review and apply."));
  else if(d->revert)
    _set_status(d, _("Changes applied. Proposals cleared; use Revert to undo."));
  else
  {
    char *summary = _config_summary();
    _set_status(d, summary);
    g_free(summary);
  }
}

static void _clear_plan(dt_lib_ai_assistant_t *d)
{
  if(d->plan)
  {
    dt_assistant_plan_free(d->plan);
    d->plan = NULL;
  }
  if(d->plan_grid)
  {
    GList *children = gtk_container_get_children(GTK_CONTAINER(d->plan_grid));
    for(GList *l = children; l; l = l->next)
      gtk_widget_destroy(GTK_WIDGET(l->data));
    g_list_free(children);
  }
  if(d->plan_checks) g_ptr_array_set_size(d->plan_checks, 0);
  d->applied = FALSE;
  d->plan_imgid = NO_IMGID;
}

static char *_journal_conditions(const dt_imgid_t imgid)
{
  if(!dt_assistant_journal_enabled()) return g_strdup("");
  return dt_is_valid_imgid(imgid)
           ? dt_assistant_series_condition_key_for_image(imgid)
           : g_strdup("");
}

static dt_assistant_journal_context_t _journal_ctx(
  const char *context, const char *job_id, const char *group_id,
  const gboolean reference, const char *conditions, const char *provenance,
  const char *reason)
{
  dt_assistant_journal_context_t ctx = { 0 };
  ctx.context = context;
  ctx.catalog_hash = dt_assistant_job_catalog_hash();
  ctx.job_id = job_id;
  ctx.group_id = group_id;
  ctx.reference = reference;
  ctx.conditions = conditions;
  ctx.provenance = provenance;
  ctx.reason = reason;
  return ctx;
}

static char *_journal_group_id(const char *job_id, const dt_imgid_t refid)
{
  char *seed = g_strdup_printf("%s|%d", job_id ? job_id : "local", refid);
  char *digest = g_compute_checksum_for_string(G_CHECKSUM_SHA256, seed, -1);
  char *group = g_strndup(digest, 12);
  g_free(digest);
  g_free(seed);
  return group;
}

// a pending plan that the user leaves, replaces or drops without applying it
// is an explicit enough decision to keep as "ignored".
static void _journal_pending_plan_ignored(dt_lib_ai_assistant_t *d,
                                          const char *reason)
{
  if(!dt_assistant_journal_enabled() || !d || !d->plan || d->applied
     || !d->plan->changes || d->plan->changes->len == 0)
    return;
  dt_imgid_t imgid = d->plan_imgid;
  if(!dt_is_valid_imgid(imgid) && darktable.develop)
    imgid = darktable.develop->image_storage.id;
  if(!dt_is_valid_imgid(imgid)) return;

  char *conditions = _journal_conditions(imgid);
  dt_assistant_journal_context_t ctx = _journal_ctx(
    "darkroom", NULL, NULL, FALSE, conditions, "user", reason);
  dt_assistant_journal_record_ex(imgid, "darkroom",
                                 DT_ASSISTANT_OUTCOME_IGNORED, d->plan, &ctx,
                                 NULL, 0.0, NULL);
  g_free(conditions);
}

static gboolean _restore_refine_preview(dt_lib_ai_assistant_t *d, char **error)
{
  if(error) *error = NULL;
  if(!d->refine_revert) return TRUE;

  GPtrArray *revert = d->refine_revert;
  d->refine_revert = NULL;
  char *restore_error = NULL;
  if(!dt_assistant_revert(revert, &restore_error))
  {
    d->refine_revert = revert;
    if(error) *error = restore_error ? restore_error : g_strdup(_("unknown error"));
    else g_free(restore_error);
    return FALSE;
  }
  g_free(restore_error);
  dt_assistant_revert_free(revert);
  return TRUE;
}

static void _restore_refine_on_failure(dt_lib_ai_assistant_t *d,
                                       const dt_assistant_result_t *result)
{
  if(!result || !result->refine) return;
  char *restore_error = NULL;
  if(!_restore_refine_preview(d, &restore_error))
  {
    dt_print(DT_DEBUG_ALWAYS,
             "[assistant] could not restore the refinement preview: %s",
             restore_error ? restore_error : "unknown error");
    if(d->refine_revert)
    {
      if(d->revert) dt_assistant_revert_free(d->revert);
      d->revert = d->refine_revert;
      d->refine_revert = NULL;
      d->applied = TRUE;
    }
  }
  g_free(restore_error);
  if(d->refine_base_plan)
  {
    dt_assistant_plan_free(d->refine_base_plan);
    d->refine_base_plan = NULL;
  }
}

static void _abandon_pending(dt_lib_ai_assistant_t *d)
{
  char *restore_error = NULL;
  if(!_restore_refine_preview(d, &restore_error))
    dt_print(DT_DEBUG_ALWAYS,
             "[assistant] could not restore the refinement preview: %s",
             restore_error ? restore_error : "unknown error");
  g_free(restore_error);
  if(d->refine_base_plan)
  {
    dt_assistant_plan_free(d->refine_base_plan);
    d->refine_base_plan = NULL;
  }

  if(!d->pending) return;

  dt_assistant_result_t *result = d->pending;
  // The worker may free result as soon as abandoned becomes visible, so the
  // id is captured and cancel is set before that final signal. Nothing below
  // touches result after setting abandoned.
  const gint request_id = result->request_id;
  d->pending = NULL;
  d->request_id++;
  g_atomic_int_set(&result->cancel, 1);
  g_atomic_int_set(&result->abandoned, 1);

  // Statistics and preview generation run through the export pipeline and are
  // not cancellable. Never join here: that would freeze the UI until a costly
  // export finishes. The worker owns the result once abandoned and frees it
  // when it returns; it never posts an idle callback after this flag is set.
  dt_print(DT_DEBUG_AI, "[assistant] request %d abandoned; worker detached",
           request_id);
  if(d->worker)
  {
    g_thread_unref(d->worker);
    d->worker = NULL;
  }

  d->busy = FALSE;
}

static void _plan_check_toggled(GtkToggleButton *button, gpointer user_data)
{
  dt_lib_ai_assistant_t *d = (dt_lib_ai_assistant_t *)user_data;
  const gint index
    = GPOINTER_TO_INT(g_object_get_data(G_OBJECT(button), "change-index")) - 1;
  if(index >= 0 && d->plan && d->plan->changes
     && index < (gint)d->plan->changes->len)
  {
    dt_assistant_change_t *change = g_ptr_array_index(d->plan->changes, index);
    change->apply = gtk_toggle_button_get_active(button);
  }
  _update_buttons(d);
}

static void _populate_plan(dt_lib_ai_assistant_t *d)
{
  if(!d->plan || !d->plan->changes) return;

  const char *headers[] = { _("Apply"), _("Module"), _("Slider"),
                            _("Value"), _("Why") };
  for(int c = 0; c < 5; c++)
  {
    GtkWidget *label = gtk_label_new(headers[c]);
    gtk_label_set_xalign(GTK_LABEL(label), 0.0f);
    gtk_grid_attach(GTK_GRID(d->plan_grid), label, c, 0, 1, 1);
  }

  for(guint i = 0; i < d->plan->changes->len; i++)
  {
    dt_assistant_change_t *change = g_ptr_array_index(d->plan->changes, i);
    const int row = (int)i + 1;

    GtkWidget *check = gtk_check_button_new();
    gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(check), change->apply);
    g_object_set_data(G_OBJECT(check), "change-index",
                      GINT_TO_POINTER((gint)i + 1));
    g_signal_connect(check, "toggled", G_CALLBACK(_plan_check_toggled), d);
    gtk_grid_attach(GTK_GRID(d->plan_grid), check, 0, row, 1, 1);
    g_ptr_array_add(d->plan_checks, check);

    char *module_text = change->will_enable
                          ? g_strdup_printf(_("%s · enable"),
                                            change->operation)
                          : g_strdup(change->operation);
    GtkWidget *module = gtk_label_new(module_text);
    gtk_label_set_xalign(GTK_LABEL(module), 0.0f);
    gtk_grid_attach(GTK_GRID(d->plan_grid), module, 1, row, 1, 1);
    g_free(module_text);

    GtkWidget *param = gtk_label_new(change->param);
    gtk_label_set_xalign(GTK_LABEL(param), 0.0f);
    gtk_grid_attach(GTK_GRID(d->plan_grid), param, 2, row, 1, 1);

    const dt_assistant_catalog_module_t *catalog
      = dt_assistant_catalog_get(change->operation);
    char *current_text
      = dt_assistant_catalog_format_value(catalog, change->param,
                                          change->current);
    char *proposed_text
      = dt_assistant_catalog_format_value(catalog, change->param,
                                          change->proposed);
    char *value = g_strdup_printf("%s → %s", current_text, proposed_text);
    g_free(current_text);
    g_free(proposed_text);
    GtkWidget *value_label = gtk_label_new(value);
    gtk_label_set_xalign(GTK_LABEL(value_label), 0.0f);
    gtk_grid_attach(GTK_GRID(d->plan_grid), value_label, 3, row, 1, 1);
    g_free(value);

    GtkWidget *reason = gtk_label_new(change->reason ? change->reason : "");
    gtk_label_set_xalign(GTK_LABEL(reason), 0.0f);
    gtk_label_set_ellipsize(GTK_LABEL(reason), PANGO_ELLIPSIZE_END);
    gtk_label_set_max_width_chars(GTK_LABEL(reason), 20);
    gtk_label_set_single_line_mode(GTK_LABEL(reason), TRUE);
    gtk_widget_set_tooltip_text(reason, change->reason ? change->reason : "");
    gtk_grid_attach(GTK_GRID(d->plan_grid), reason, 4, row, 1, 1);
  }

  gtk_widget_show_all(d->plan_grid);
  gtk_widget_set_sensitive(d->plan_grid, TRUE);
}

static gboolean _retry_after_error(dt_lib_ai_assistant_t *d,
                                    dt_assistant_result_t *result,
                                    const char *message)
{
  if(result->local || result->retry || !result->prompt) return FALSE;

  dt_assistant_config_t config = dt_assistant_config_load();
  char *reason = NULL;
  if(!dt_assistant_config_is_ready(&config, &reason))
  {
    g_free(reason);
    dt_assistant_config_clear(&config);
    return FALSE;
  }
  g_free(reason);

  // Repeat the request and add the rejected answer together with the exact
  // allowed window of every slider it used, so the model only has to fix
  // what was rejected.
  GString *repair = g_string_new(result->prompt);
  g_string_append_printf(repair,
                         "\n\nYour previous answer was rejected by the "
                         "application: %s",
                         message ? message : _("invalid plan"));

  if(result->text && result->text[0])
  {
    char *clipped = g_strndup(result->text, 4000);
    char *previous = g_utf8_make_valid(clipped, -1);
    g_string_append_printf(repair, "\n\nYour previous answer:\n%s", previous);
    g_free(previous);
    g_free(clipped);

    dt_assistant_plan_t *previous_plan
      = dt_assistant_plan_parse(result->text, NULL);
    if(previous_plan)
    {
      char *windows = dt_assistant_plan_allowed_windows(previous_plan);
      if(windows)
      {
        g_string_append_printf(repair,
                               "\n\nAllowed values for the sliders you used "
                               "(every value must stay inside its window):\n%s",
                               windows);
        g_free(windows);
      }
      dt_assistant_plan_free(previous_plan);
    }
  }

  g_string_append(repair,
                  "\nReturn a corrected JSON object only, with no markdown "
                  "fences and no prose. Keep the changes that were accepted "
                  "and fix only the rejected ones; do not repeat the rejected "
                  "value. Respect the absolute ranges and the maximum deltas "
                  "listed above: if a change was too large, reduce it to at "
                  "most the maximum delta from the current value. If the "
                  "previous answer was invalid JSON, return one complete JSON "
                  "object.");

  char *system = dt_assistant_system_prompt_for_dev(darktable.develop, result->intent);
  dt_print(DT_DEBUG_AI, "[assistant] request %d: starting repair round: %s",
           result->request_id, message ? message : "invalid plan");
  _start_prompt(d, config, system, g_string_free(repair, FALSE),
                g_strdup(result->request), result->intent,
                result->explicit_request, result->auto_refine,
                result->autoapply, result->refine, FALSE, FALSE, TRUE,
                result->exposure_bias_applied,
                result->suggested_exposure_ev);
  _set_status(d, _("Correcting the proposal…"));
  return TRUE;
}

// Keep the conversation useful without anchoring the next answer on the full
// previous JSON plan. Only the intent and a short result summary are retained.
static char *_plan_history_summary(const dt_assistant_plan_t *plan)
{
  if(!plan) return g_strdup(_("No change proposed."));

  GString *out = g_string_new(NULL);
  if(plan->summary && plan->summary[0])
    g_string_append_printf(out, "%s", plan->summary);
  else
    g_string_append(out, _("Plan proposed."));

  if(plan->changes && plan->changes->len)
  {
    g_string_append(out, " ");
    for(guint i = 0; i < plan->changes->len; i++)
    {
      const dt_assistant_change_t *change = g_ptr_array_index(plan->changes, i);
      if(i) g_string_append(out, ", ");
      g_string_append_printf(out, "%s.%s=%.3g", change->operation, change->param,
                             change->proposed);
    }
  }
  else
    g_string_append_printf(out, " %s", _("No slider change."));
  return g_string_free(out, FALSE);
}

static void _refresh_change_current(dt_assistant_plan_t *plan)
{
  if(!plan || !plan->changes) return;
  for(guint i = 0; i < plan->changes->len; i++)
  {
    dt_assistant_change_t *change = g_ptr_array_index(plan->changes, i);
    float current = 0.0f;
    if(dt_assistant_module_float(change->operation, change->param, &current))
      change->current = current;
  }
}

static void _present_plan(dt_lib_ai_assistant_t *d,
                          dt_assistant_plan_t *plan,
                          dt_assistant_result_t *result,
                          const gboolean no_scope_change,
                          const gboolean applied,
                          const char *applied_status)
{
  const dt_imgid_t journal_imgid
    = (darktable.develop
       && dt_is_valid_imgid(darktable.develop->image_storage.id))
        ? darktable.develop->image_storage.id
        : NO_IMGID;

  if(applied && plan && plan->changes && plan->changes->len > 0
     && dt_is_valid_imgid(journal_imgid))
  {
    char *conditions = _journal_conditions(journal_imgid);
    dt_assistant_journal_context_t ctx = _journal_ctx(
      "darkroom", NULL, NULL, FALSE, conditions, "assistant", NULL);
    const double duration
      = result && result->started_us > 0
          ? (double)(g_get_monotonic_time() - result->started_us) / 1e6
          : 0.0;
    dt_assistant_journal_record_ex(
      journal_imgid, "darkroom", DT_ASSISTANT_OUTCOME_APPLIED, plan, &ctx, NULL,
      duration, NULL);
    g_free(conditions);
  }

  if(applied)
  {
    for(guint i = 0; i < plan->changes->len; i++)
    {
      dt_assistant_change_t *change = g_ptr_array_index(plan->changes, i);
      change->apply = FALSE;
    }
  }

  _journal_pending_plan_ignored(d, "replaced");
  _clear_plan(d);
  d->plan = plan;
  d->plan_imgid = journal_imgid;
  d->applied = applied;
  _populate_plan(d);

  if(result->vision)
    _log_append(d, _("Vision diagnosis and local mapper."));
  else if(result->local)
    _log_append(d, _("Local suggestion (no model)."));

  if(plan->summary && plan->summary[0])
  {
    char *line = g_strdup_printf(_("Assistant: %s"), plan->summary);
    _log_append(d, line);
    g_free(line);
  }
  if(plan->changes->len == 0 && no_scope_change)
    _log_append(d, _("No change in the requested scope."));
  else if(plan->changes->len == 0)
    _log_append(d, _("No change proposed."));

  if(plan->changes->len > 0)
  {
    if(applied)
      _set_status(d, applied_status ? applied_status : _("Changes applied."));
    else
    {
      guint to_enable = 0;
      for(guint i = 0; i < plan->changes->len; i++)
      {
        dt_assistant_change_t *change = g_ptr_array_index(plan->changes, i);
        if(change->will_enable) to_enable++;
      }
      char *message;
      if(result->vision)
        message = g_strdup_printf(_("Vision plan: %u changes."),
                                  plan->changes->len);
      else if(result->local)
        message = g_strdup_printf(_("Local suggestion: %u changes (no model)."),
                                  plan->changes->len);
      else
        message = g_strdup_printf(
          _("Plan ready: %u changes, %u module(s) to enable."),
          plan->changes->len, to_enable);
      _set_status(d, message);
      g_free(message);
    }
  }
  else if(no_scope_change)
    _set_status(d, _("No change in the requested scope."));
  else
    _set_status(d, _("No change proposed."));

  if(result->request)
  {
    char *summary = _plan_history_summary(plan);
    dt_print(DT_DEBUG_AI, "[assistant] request %d: accepted, keeping a summary "
             "in the conversation history (%u turn(s))",
             result->request_id, d->history ? d->history->len + 1 : 1);
    _history_append(d, result->request, summary);
    g_free(summary);
  }
  _update_buttons(d);
  _result_free(result);
}

static char *_build_refine_prompt(const dt_assistant_result_t *result,
                                  const char *provisional)
{
  GString *prompt = g_string_new(result->prompt);
  g_string_append_printf(
    prompt,
    "\n\nRefinement pass. The attached preview and the appended image "
    "statistics show the result of this provisional plan:\n%s\n\n"
    "Return only the additional corrections needed after the provisional "
    "plan, relative to the current provisional values. Do not repeat "
    "unchanged sliders. If you adjust a slider that is already in the "
    "provisional plan, give its final absolute target value. Do not reset "
    "sliders to their original values just because the preview looks "
    "acceptable. Return an empty changes array only if no further "
    "correction is useful. Do not add out-of-scope changes.",
    provisional ? provisional : "");

  if(fabsf(result->exposure_bias_applied) > 0.01f)
    g_string_append_printf(
      prompt,
      "\nThe provisional plan already includes the configured exposure bias "
      "of %+.1f EV. Do not reset or cancel that bias unless the user "
      "explicitly asks to change exposure.",
      result->exposure_bias_applied);
  return g_string_free(prompt, FALSE);
}

static char *_refine_prompt_for_result(const dt_assistant_result_t *result,
                                       const char *provisional)
{
  if(result->vision)
    return g_strdup(_("Refine the provisional render. Keep the first plan if "
                      "nothing remains."));
  return _build_refine_prompt(result, provisional);
}

static gboolean _present_autoapply_refine_fallback(
  dt_lib_ai_assistant_t *d,
  dt_assistant_result_t *result,
  const char *status)
{
  if(!d->refine_base_plan) return FALSE;
  dt_assistant_plan_t *plan = d->refine_base_plan;
  d->refine_base_plan = NULL;
  _present_plan(d, plan, result, FALSE, TRUE, status);
  return TRUE;
}

static gboolean _result_idle(gpointer data)
{
  dt_assistant_result_t *result = (dt_assistant_result_t *)data;
  if(g_atomic_int_get(&result->abandoned))
  {
    _result_free(result);
    return G_SOURCE_REMOVE;
  }

  dt_print(DT_DEBUG_AI, "[assistant] request %d: done in %.2f s",
           result->request_id,
           (double)(g_get_monotonic_time() - result->started_us) / 1000000.0);

  dt_lib_ai_assistant_t *d = result->panel;
  if(!d || d->pending != result || d->request_id != result->request_id)
  {
    _result_free(result);
    return G_SOURCE_REMOVE;
  }

  d->pending = NULL;
  d->busy = FALSE;
  if(d->worker)
  {
    g_thread_unref(d->worker);
    d->worker = NULL;
  }

  if(result->vision_rejected)
    _disable_send_image(
      d, _("Preview image rejected by this model; sending previews is now "
           "disabled."));

  if(g_atomic_int_get(&result->cancel))
  {
    if(result->autoapply && result->refine
       && _present_autoapply_refine_fallback(
            d, result, _("Auto-applied: step 1; refinement cancelled.")))
      return G_SOURCE_REMOVE;
    if(!result->autoapply) _restore_refine_on_failure(d, result);
    _set_status(d, _("Request cancelled."));
    _log_append(d, _("Request cancelled."));
    _update_buttons(d);
    _result_free(result);
    return G_SOURCE_REMOVE;
  }

  if(result->image_note)
    _log_append(d, result->image_note);

  _set_diagnosis(d, result->diagnosis);
  if(result->vision_error)
    _disable_send_image(d, result->vision_error);

  if(result->error)
  {
    dt_print(DT_DEBUG_AI, "[assistant] request %d failed: %s", result->request_id,
             result->error);
    if(result->autoapply && result->refine)
    {
      _log_append(d, result->error);
      if(_present_autoapply_refine_fallback(
           d, result, _("Auto-applied: step 1; refinement failed.")))
        return G_SOURCE_REMOVE;
    }
    if(result->refine && !result->autoapply && d->refine_base_plan)
    {
      char *restore_error = NULL;
      _restore_refine_preview(d, &restore_error);
      g_free(restore_error);
      dt_assistant_plan_t *base = d->refine_base_plan;
      d->refine_base_plan = NULL;
      const char *note = _("Refinement failed; keeping the first plan.");
      _log_append(d, result->error);
      _log_append(d, note);
      _present_plan(d, base, result, FALSE, FALSE, note);
      return G_SOURCE_REMOVE;
    }
    if(!result->autoapply) _restore_refine_on_failure(d, result);
    _set_status(d, _("Assistant error."));
    _log_append(d, result->error);
    _update_buttons(d);
    _result_free(result);
    return G_SOURCE_REMOVE;
  }

  char *parse_error = NULL;
  dt_assistant_plan_t *plan = dt_assistant_plan_parse(result->text, &parse_error);
  if(!plan)
  {
    dt_print(DT_DEBUG_AI, "[assistant] request %d: response could not be parsed: %s",
             result->request_id, parse_error ? parse_error : "invalid JSON");
    if(_retry_after_error(d, result,
                          parse_error ? parse_error : _("invalid response")))
    {
      g_free(parse_error);
      _result_free(result);
      return G_SOURCE_REMOVE;
    }
    if(result->autoapply && result->refine)
    {
      _log_append(d, parse_error ? parse_error : _("invalid response"));
      if(_present_autoapply_refine_fallback(
           d, result, _("Auto-applied: step 1; refinement failed.")))
        return G_SOURCE_REMOVE;
    }
    if(!result->autoapply) _restore_refine_on_failure(d, result);
    _set_status(d, _("Assistant returned an unusable response."));
    _log_append(d, parse_error ? parse_error : _("invalid response"));
    g_free(parse_error);
    _update_buttons(d);
    _result_free(result);
    return G_SOURCE_REMOVE;
  }

  char *sanitize_error = NULL;
  const guint dropped = dt_assistant_plan_sanitize(plan, &sanitize_error);
  if(dropped > 0)
  {
    char *line = g_strdup_printf(_("Ignored invalid proposal: %s"),
                                 sanitize_error ? sanitize_error
                                                : _("unknown slider"));
    _log_append(d, line);
    g_free(line);

    if(plan->changes->len == 0)
    {
      const gboolean retried
        = _retry_after_error(d, result,
                             sanitize_error ? sanitize_error
                                            : _("invalid slider"));
      g_free(sanitize_error);
      if(retried)
      {
        dt_assistant_plan_free(plan);
        _result_free(result);
        return G_SOURCE_REMOVE;
      }
    }
    else
      g_free(sanitize_error);
  }

  // An explicit user request wins over the image statistics: drop changes
  // that belong to another topic before simplifying or validating the plan.
  gboolean no_scope_change = FALSE;
  if(result->intent)
  {
    char *scope_note = NULL;
    const guint out_of_scope
      = dt_assistant_plan_limit_to_intent(plan, result->intent, &scope_note);
    if(out_of_scope > 0)
    {
      dt_print(DT_DEBUG_AI,
               "[assistant] request %d: dropped %u out-of-scope change(s): %s",
               result->request_id, out_of_scope,
               scope_note ? scope_note : "no detail");
      char *line = g_strdup_printf(_("Ignored out-of-scope change: %s"),
                                   scope_note ? scope_note : "");
      _log_append(d, line);
      g_free(line);

      if(plan->changes->len == 0)
      {
        no_scope_change = TRUE;
        const gboolean retried
          = _retry_after_error(d, result,
                               scope_note ? scope_note
                                          : _("no change in the requested scope"));
        if(retried)
        {
          g_free(scope_note);
          dt_assistant_plan_free(plan);
          _result_free(result);
          return G_SOURCE_REMOVE;
        }
      }
    }
    g_free(scope_note);
  }

  // Simplify instead of rejecting: drop duplicates, cap the plan and keep a
  // single preferred tone mapper before validation sees it.
  dt_print(DT_DEBUG_AI, "[assistant] request %d: %u change(s) after sanitizing (%u dropped)",
           result->request_id, plan->changes->len, dropped);
  char *trim_note = NULL;
  const guint trimmed = dt_assistant_plan_trim(plan, &trim_note);
  if(trimmed > 0 && trim_note)
  {
    gboolean retried = FALSE;
    if(plan->changes->len == 0)
      retried = _retry_after_error(d, result, trim_note);

    if(retried)
    {
      g_free(trim_note);
      dt_assistant_plan_free(plan);
      _result_free(result);
      return G_SOURCE_REMOVE;
    }

    char *line = g_strdup_printf(_("Simplified proposal: %s"), trim_note);
    _log_append(d, line);
    g_free(line);
    g_free(trim_note);
  }
  else
    g_free(trim_note);

  // Validate first: range and delta mistakes are reported back to the model
  // instead of being silently clamped. Clamping only runs as a fallback when
  // no repair round trip is left.
  char *validate_error = NULL;
  if(!dt_assistant_plan_validate(plan, &validate_error))
  {
    dt_print(DT_DEBUG_AI, "[assistant] request %d: validation failed: %s",
             result->request_id, validate_error ? validate_error : "invalid plan");
    if(_retry_after_error(d, result,
                          validate_error ? validate_error : _("invalid plan")))
    {
      g_free(validate_error);
      dt_assistant_plan_free(plan);
      _result_free(result);
      return G_SOURCE_REMOVE;
    }

    g_free(validate_error);
    validate_error = NULL;

    char *limit_note = NULL;
    if(dt_assistant_plan_clamp_values(plan, &limit_note) > 0)
    {
      char *line = g_strdup_printf(_("Safety-limited proposal: %s"),
                                   limit_note ? limit_note : "");
      _log_append(d, line);
      g_free(line);
    }
    g_free(limit_note);

    if(!dt_assistant_plan_validate(plan, &validate_error))
    {
      if(result->autoapply && result->refine)
      {
        _log_append(d, validate_error ? validate_error : _("invalid plan"));
        g_free(validate_error);
        dt_assistant_plan_free(plan);
        if(_present_autoapply_refine_fallback(
             d, result, _("Auto-applied: step 1; refinement failed.")))
          return G_SOURCE_REMOVE;
        _update_buttons(d);
        _result_free(result);
        return G_SOURCE_REMOVE;
      }
      _restore_refine_on_failure(d, result);
      _set_status(d, _("Assistant proposed an invalid change."));
      _log_append(d, validate_error ? validate_error : _("invalid plan"));
      g_free(validate_error);
      dt_assistant_plan_free(plan);
      _update_buttons(d);
      _result_free(result);
      return G_SOURCE_REMOVE;
    }
  }
  else
  {
    // valid as proposed: only drop changes that would not move anything
    char *limit_note = NULL;
    dt_assistant_plan_clamp_values(plan, &limit_note);
    g_free(limit_note);
  }

  if(!result->refine
     && result->exposure_bias_applied != 0.0f
     && (!result->explicit_request
         || (result->intent & DT_ASSISTANT_INTENT_EXPOSURE)))
    dt_assistant_plan_add_exposure_adjustment(plan, result->suggested_exposure_ev);
  else if(!result->refine && result->exposure_bias_applied != 0.0f
          && result->explicit_request)
    dt_print(DT_DEBUG_AI,
             "[assistant] request %d: exposure bias not added because the "
             "request does not mention exposure",
             result->request_id);

  // Autoapply refinement: step 1 is already in the history. Apply the delta as
  // a second, distinct history step on top of it, sharing the same snapshot.
  if(result->autoapply && result->refine)
  {
    char *step_error = NULL;
    gboolean applied = FALSE;
    if(plan->changes->len > 0 && d->apply_session)
      applied = dt_assistant_apply_session_step(d->apply_session, plan,
                                                &step_error);
    if(applied)
    {
      if(d->refine_base_plan)
      {
        dt_assistant_plan_merge(d->refine_base_plan, plan);
        dt_assistant_plan_free(plan);
        plan = d->refine_base_plan;
        d->refine_base_plan = NULL;
      }
      no_scope_change = FALSE;
      _present_plan(d, plan, result, FALSE, TRUE,
                    _("Auto-applied: step 1 + refinement."));
      return G_SOURCE_REMOVE;
    }

    dt_print(DT_DEBUG_AI,
             "[assistant] request %d: refinement step not applied: %s",
             result->request_id,
             step_error ? step_error : "no additional change");
    g_free(step_error);
    if(d->refine_base_plan)
    {
      dt_assistant_plan_free(plan);
      plan = d->refine_base_plan;
      d->refine_base_plan = NULL;
    }
    _present_plan(d, plan, result, FALSE, TRUE,
                  _("Auto-applied: step 1; refinement not applied."));
    return G_SOURCE_REMOVE;
  }

  // Autoapply initial plan: apply and keep it in the history. The optional
  // refinement then runs on the applied preview and produces step 2.
  if(result->autoapply && !result->refine && plan->changes->len > 0)
  {
    const gboolean reused_session = d->apply_session != NULL;
    dt_assistant_apply_session_t *new_session
      = reused_session ? d->apply_session : dt_assistant_apply_session_new();
    char *apply_error = NULL;
    if(!dt_assistant_apply_session_step(new_session, plan, &apply_error))
    {
      dt_print(DT_DEBUG_AI,
               "[assistant] request %d: autoapply step 1 failed: %s",
               result->request_id,
               apply_error ? apply_error : "unknown error");
      _log_append(d, apply_error ? apply_error : _("could not apply the plan"));
      g_free(apply_error);
      if(!reused_session) dt_assistant_apply_session_free(new_session);
      _present_plan(d, plan, result, no_scope_change, FALSE, NULL);
      return G_SOURCE_REMOVE;
    }
    g_free(apply_error);
    d->apply_session = new_session;

    if(result->auto_refine && plan->changes->len > 0)
    {
      dt_assistant_config_t refine_config = dt_assistant_config_load();
      char *config_reason = NULL;
      if(dt_assistant_config_is_ready(&refine_config, &config_reason))
      {
        char *provisional = _clip_utf8(result->text, 4000);
        char *refine_prompt = _refine_prompt_for_result(result, provisional);
        g_free(provisional);

        if(d->refine_base_plan) dt_assistant_plan_free(d->refine_base_plan);
        d->refine_base_plan = plan;
        char *system = dt_assistant_system_prompt_for_dev(darktable.develop, result->intent);
        _start_prompt(d, refine_config, system, refine_prompt,
                      g_strdup(result->request), result->intent,
                      result->explicit_request, FALSE, TRUE, TRUE, FALSE, TRUE,
                      FALSE, result->exposure_bias_applied,
                      result->suggested_exposure_ev);
        if(d->pending)
        {
          d->applied = TRUE;
          _set_status(d, _("Auto-applied step 1; refining…"));
          _result_free(result);
          return G_SOURCE_REMOVE;
        }
        // Could not start: keep step 1 and show it.
        d->refine_base_plan = NULL;
        _present_plan(d, plan, result, FALSE, TRUE,
                      _("Auto-applied: step 1."));
        return G_SOURCE_REMOVE;
      }
      g_free(config_reason);
      dt_assistant_config_clear(&refine_config);
    }

    _present_plan(d, plan, result, no_scope_change, TRUE,
                  _("Auto-applied: step 1."));
    return G_SOURCE_REMOVE;
  }

  // The refinement pass ran against a provisional edit. Restore the original
  // history before showing its plan, then revalidate against the restored
  // slider values.
  if(result->refine)
  {
    char *restore_error = NULL;
    if(!_restore_refine_preview(d, &restore_error))
    {
      _set_status(d, _("Could not restore the original preview. Use Revert."));
      _log_append(d, restore_error ? restore_error : _("unknown error"));
      g_free(restore_error);
      if(d->refine_revert)
      {
        if(d->revert) dt_assistant_revert_free(d->revert);
        d->revert = d->refine_revert;
        d->refine_revert = NULL;
        d->applied = TRUE;
      }
      dt_assistant_plan_free(plan);
      if(d->refine_base_plan)
      {
        dt_assistant_plan_free(d->refine_base_plan);
        d->refine_base_plan = NULL;
      }
      _update_buttons(d);
      _result_free(result);
      return G_SOURCE_REMOVE;
    }
    g_free(restore_error);
    _refresh_change_current(plan);

    if(d->refine_base_plan)
    {
      if(plan->changes->len == 0)
      {
        dt_assistant_plan_free(plan);
        plan = d->refine_base_plan;
        d->refine_base_plan = NULL;
        no_scope_change = FALSE;
        _log_append(d, _("No further refinement; keeping the first plan."));
      }
      else
      {
        dt_assistant_plan_t *merged
          = dt_assistant_plan_copy(d->refine_base_plan);
        dt_assistant_plan_merge(merged, plan);
        dt_assistant_plan_free(plan);
        plan = merged;
        no_scope_change = FALSE;
        _log_append(d, _("Merged the refinement into the first plan."));
      }
    }

    // The merged plan can exceed the change/module caps if the refinement
    // added new sliders; simplify and validate again.
    char *merged_trim = NULL;
    const guint merged_trimmed = dt_assistant_plan_trim(plan, &merged_trim);
    if(merged_trimmed > 0 && merged_trim)
    {
      char *line = g_strdup_printf(_("Simplified refined proposal: %s"),
                                   merged_trim);
      _log_append(d, line);
      g_free(line);
    }
    g_free(merged_trim);

    char *refined_error = NULL;
    if(!dt_assistant_plan_validate(plan, &refined_error))
    {
      g_free(refined_error);
      refined_error = NULL;
      char *limit_note = NULL;
      dt_assistant_plan_clamp_values(plan, &limit_note);
      if(limit_note)
      {
        char *line = g_strdup_printf(_("Safety-limited refined proposal: %s"),
                                     limit_note);
        _log_append(d, line);
        g_free(line);
      }
      g_free(limit_note);
      if(!dt_assistant_plan_validate(plan, &refined_error))
      {
        dt_assistant_plan_free(plan);
        if(d->refine_base_plan)
        {
          plan = d->refine_base_plan;
          d->refine_base_plan = NULL;
          _log_append(d, _("Refinement failed; keeping the first plan."));
          _refresh_change_current(plan);
        }
        else
        {
          _set_status(d, _("The refined proposal was not applicable."));
          _log_append(d, refined_error ? refined_error : _("invalid plan"));
          g_free(refined_error);
          _update_buttons(d);
          _result_free(result);
          return G_SOURCE_REMOVE;
        }
      }
    }
    g_free(refined_error);
    if(d->refine_base_plan)
    {
      dt_assistant_plan_free(d->refine_base_plan);
      d->refine_base_plan = NULL;
    }
  }

  // One optional visual refinement pass: apply the first plan provisionally,
  // capture the new preview in the worker, then restore the original history.
  if(result->auto_refine && !result->refine && plan->changes->len > 0)
  {
    dt_assistant_config_t refine_config = dt_assistant_config_load();
    char *config_reason = NULL;
    if(dt_assistant_config_is_ready(&refine_config, &config_reason))
    {
      GPtrArray *refine_revert = NULL;
      char *apply_error = NULL;
      if(dt_assistant_apply(plan, &refine_revert, &apply_error))
      {
        char *provisional = _clip_utf8(result->text, 4000);
        char *refine_prompt = _refine_prompt_for_result(result, provisional);
        g_free(provisional);

        if(d->refine_base_plan) dt_assistant_plan_free(d->refine_base_plan);
        d->refine_base_plan = plan;
        d->refine_revert = refine_revert;
        char *system = dt_assistant_system_prompt_for_dev(darktable.develop, result->intent);
        _start_prompt(d, refine_config, system, refine_prompt,
                      g_strdup(result->request), result->intent,
                      result->explicit_request, FALSE, FALSE, TRUE, FALSE, TRUE,
                      FALSE, result->exposure_bias_applied,
                      result->suggested_exposure_ev);
        if(d->pending)
        {
          _set_status(d, _("Refining on the provisional preview…"));
          _result_free(result);
          return G_SOURCE_REMOVE;
        }
        // _start_prompt could not start (should not happen here): undo.
        d->refine_base_plan = NULL;
        char *restore_error = NULL;
        if(!_restore_refine_preview(d, &restore_error))
          dt_print(DT_DEBUG_ALWAYS,
                   "[assistant] could not restore the refinement preview: %s",
                   restore_error ? restore_error : "unknown error");
        g_free(restore_error);
      }
      else
      {
        dt_print(DT_DEBUG_AI,
                 "[assistant] request %d: refinement apply failed: %s",
                 result->request_id,
                 apply_error ? apply_error : "unknown error");
        g_free(apply_error);
        dt_assistant_config_clear(&refine_config);
      }
      g_free(config_reason);
    }
    else
    {
      dt_print(DT_DEBUG_AI,
               "[assistant] request %d: refinement skipped: %s",
               result->request_id,
               config_reason ? config_reason : "assistant not configured");
      g_free(config_reason);
      dt_assistant_config_clear(&refine_config);
    }
  }

  _present_plan(d, plan, result, no_scope_change, FALSE, NULL);
  return G_SOURCE_REMOVE;
}

static void _worker_free(dt_assistant_worker_t *worker)
{
  if(!worker) return;
  dt_assistant_config_clear(&worker->config);
  g_free(worker->system_prompt);
  g_free(worker->user_prompt);
  g_free(worker->request);
  g_free(worker);
}

static char *_empty_plan_json(void)
{
  return g_strdup("{\"summary\":\"No change proposed.\",\"changes\":[]}");
}

static gpointer _worker_thread(gpointer data)
{
  dt_assistant_worker_t *worker = (dt_assistant_worker_t *)data;
  dt_assistant_result_t *result = worker->result;

  if(g_atomic_int_get(&result->abandoned))
  {
    _worker_free(worker);
    _result_free(result);
    return NULL;
  }

  char *stats = NULL;
  char *stats_error = NULL;
  const gint64 request_started_us = g_get_monotonic_time();
  double stats_s = 0.0, preview_s = 0.0, llm_s = 0.0;
  if(worker->with_stats)
  {
    const gint64 stage_us = g_get_monotonic_time();
    stats = dt_assistant_stats_build(worker->imgid, worker->exposure_bias,
                                     &stats_error);
    stats_s += (double)(g_get_monotonic_time() - stage_us) / 1e6;
    if(stats)
    {
      float bias_applied = 0.0f;
      float suggested_ev = 0.0f;
      if(dt_assistant_stats_get_exposure(stats, &bias_applied, &suggested_ev))
      {
        result->exposure_bias_applied = bias_applied;
        result->suggested_exposure_ev = suggested_ev;
      }
    }
  }

  if(g_atomic_int_get(&result->abandoned))
  {
    g_free(stats);
    g_free(stats_error);
    _worker_free(worker);
    _result_free(result);
    return NULL;
  }

  // Without a preview, the assistant is local and deterministic: the fast
  // path is the only decision maker.
  if(!worker->config.send_image)
  {
    char *plan = stats
                   ? dt_assistant_candidates_json_for_image(
                       worker->imgid, stats, result->intent, NULL)
                   : NULL;
    if(plan)
    {
      result->text = plan;
      result->local = TRUE;
    }
    else if(!stats)
      result->error = stats_error ? g_strdup(stats_error)
                                  : g_strdup(_("could not compute image statistics"));
    else
      result->text = _empty_plan_json();

    result->auto_refine = FALSE;
    result->prompt = g_strdup(worker->user_prompt);
    result->request = worker->request;
    worker->request = NULL;
    g_free(stats);
    g_free(stats_error);
    _worker_free(worker);

    if(g_atomic_int_get(&result->abandoned))
    {
      _result_free(result);
      return NULL;
    }
    g_idle_add(_result_idle, result);
    return NULL;
  }

  // Vision path: the model describes the image, the C mapper chooses the
  // bounded slider values.
  char *vision_error = NULL;
  char *preview = NULL;
  dt_assistant_diagnosis_t *diagnosis = NULL;
  char *plan = NULL;

  if(!stats)
  {
    result->error = stats_error ? g_strdup(stats_error)
                                : g_strdup(_("could not compute image statistics"));
  }
  else if(!dt_assistant_model_supports_vision(&worker->config, &vision_error))
  {
    // vision_error is already set by the capability check
  }
  else
  {
    char *preview_error = NULL;
    const gint64 preview_us = g_get_monotonic_time();
    preview = dt_assistant_preview_build(worker->imgid,
                                         DT_ASSISTANT_PREVIEW_DIM,
                                         &preview_error);
    preview_s += (double)(g_get_monotonic_time() - preview_us) / 1e6;
    if(!preview)
      vision_error = preview_error ? g_strdup(preview_error)
                                   : g_strdup(_("preview image unavailable"));
    else
      dt_print(DT_DEBUG_AI, "[assistant] preview: %d px, %zu base64 bytes",
               DT_ASSISTANT_PREVIEW_DIM, strlen(preview));
    g_free(preview_error);
  }

  if(preview && !vision_error && !g_atomic_int_get(&result->cancel))
  {
    const gint64 llm_started_us = g_get_monotonic_time();
    char *system = dt_assistant_diagnosis_system_prompt();
    char *prompt = result->refine
                     ? dt_assistant_diagnosis_refine_prompt(worker->request,
                                                            stats)
                     : dt_assistant_diagnosis_user_prompt(worker->request,
                                                          stats);
    char *text = dt_assistant_chat_json(&worker->config, system, prompt,
                                        preview, &result->cancel,
                                        &vision_error);
    llm_s += (double)(g_get_monotonic_time() - llm_started_us) / 1e6;
    g_free(system);
    g_free(prompt);

    if(text)
    {
      char *parse_error = NULL;
      diagnosis = dt_assistant_diagnosis_parse(text, &parse_error);
      if(!diagnosis)
      {
        g_free(vision_error);
        vision_error = parse_error ? parse_error
                                   : g_strdup(_("invalid diagnosis"));
      }
    }
    g_free(text);
  }

  if(diagnosis)
  {
    result->diagnosis = dt_assistant_diagnosis_summary(diagnosis);
    plan = result->refine
             ? dt_assistant_candidates_json_for_image_with_diagnosis_refine(
                 worker->imgid, stats, diagnosis, result->intent, NULL)
             : dt_assistant_candidates_json_for_image_with_diagnosis(
                 worker->imgid, stats, diagnosis, result->intent, NULL);
    result->text = plan ? plan : _empty_plan_json();
    result->local = TRUE;
    result->vision = TRUE;
  }

  dt_assistant_diagnosis_free(diagnosis);

  if(!result->text && !result->error
     && !g_atomic_int_get(&result->cancel))
  {
    // A technical failure in the vision path must not leave the user without
    // a result. Use the fast path, report the failure and turn the preview
    // off so the next request does not hit the same wall.
    char *candidate = stats
                        ? dt_assistant_candidates_json_for_image(
                            worker->imgid, stats, result->intent, NULL)
                        : NULL;
    result->text = candidate ? candidate : _empty_plan_json();
    result->local = TRUE;
    result->auto_refine = FALSE;
    result->vision_error = vision_error
                             ? g_strdup(vision_error)
                             : g_strdup(_("vision analysis failed"));
    result->disable_send_image = TRUE;
  }
  else
    g_free(vision_error);

  g_free(preview);
  g_free(stats);
  g_free(stats_error);

  result->prompt = g_strdup(worker->user_prompt);
  result->request = worker->request;
  worker->request = NULL;
  _worker_free(worker);

  dt_print(DT_DEBUG_AI,
           "[assistant] request %d timings: total=%.3fs stats=%.3fs "
           "preview=%.3fs llm=%.3fs local=%d vision=%d",
           result->request_id,
           (double)(g_get_monotonic_time() - request_started_us) / 1e6,
           stats_s, preview_s, llm_s, result->local ? 1 : 0,
           result->vision ? 1 : 0);

  if(g_atomic_int_get(&result->abandoned))
  {
    _result_free(result);
    return NULL;
  }

  g_idle_add(_result_idle, result);
  return NULL;
}

static int _auto_3dcf_mode(void)
{
  const char *value = dt_conf_get_string_const(DT_ASSISTANT_CONF_AUTO_3DCF_MODE);
  if(!g_strcmp0(value, "contrasty")) return 0;
  if(!g_strcmp0(value, "soft")) return 2;
  return 1;
}

static const char *_auto_3dcf_mode_name(const int mode)
{
  return mode == 0 ? "contrasty" : mode == 2 ? "soft" : "neutral";
}

static gboolean _auto_3dcf_visible(void)
{
  if(!dt_assistant_catalog_is_allowed("3dcf")) return FALSE;
  // In the lighttable the batch applies the option per image, once the image
  // has been loaded: the darkroom module list is stale there.
  if(dt_view_get_current() == DT_VIEW_LIGHTTABLE) return TRUE;
  dt_iop_module_t *module = dt_workflow_find_module("3dcf");
  return module && module->enabled;
}

// Drop the revert snapshot of the last darkroom auto 3DCF. The batch-style
// path creates it headless, so the panel only keeps the raw ids.
static void _auto_3dcf_forget(dt_lib_ai_assistant_t *d)
{
  if(d->auto_3dcf_snap > 0 && dt_is_valid_imgid(d->auto_3dcf_imgid))
    dt_history_snapshot_clear(d->auto_3dcf_imgid, d->auto_3dcf_snap);
  d->auto_3dcf_snap = 0;
  d->auto_3dcf_history_end = 0;
  d->auto_3dcf_imgid = NO_IMGID;
}

static void _start_pending_request(dt_lib_ai_assistant_t *d)
{
  char *text = d->pending_text;
  const gboolean analyze = d->pending_analyze;
  d->pending_text = NULL;
  d->pending_analyze = FALSE;
  _start_request_now(d, text, analyze);
  g_free(text);
}

typedef gboolean (*auto_3dcf_set_look_fn)(dt_iop_module_t *, int);

static auto_3dcf_set_look_fn _auto_3dcf_set_look_symbol(void)
{
  dt_iop_module_t *module = dt_workflow_find_module("3dcf");
  if(!module || !module->module) return NULL;
  gpointer symbol = NULL;
  if(!g_module_symbol(module->module, "dt_iop_3dcf_set_look", &symbol))
    return NULL;
  return (auto_3dcf_set_look_fn)symbol;
}

static gboolean _apply_auto_3dcf_look(void)
{
  if(!dt_conf_get_bool(DT_ASSISTANT_CONF_AUTO_3DCF_LOOK)
     || !_auto_3dcf_visible()
     || !darktable.develop
     || !dt_is_valid_imgid(darktable.develop->image_storage.id))
    return FALSE;

  dt_iop_module_t *module = dt_workflow_find_module("3dcf");
  if(!module || !module->enabled) return FALSE;

  auto_3dcf_set_look_fn set = _auto_3dcf_set_look_symbol();
  if(!set) return FALSE;

  const int look = dt_conf_get_int(DT_ASSISTANT_CONF_AUTO_3DCF_LOOK_VALUE);
  if(!set(module, look)) return FALSE;

  dt_dev_add_history_item(darktable.develop, module, TRUE);
  if(module->gui_data) dt_iop_gui_update(module);
  dt_print(DT_DEBUG_AI, "[assistant] 3DCF look applied (look=%d)", look);
  return TRUE;
}

static gboolean _start_auto_3dcf(dt_lib_ai_assistant_t *d,
                                 const char *user_text,
                                 const gboolean analyze)
{
  if(!dt_conf_get_bool(DT_ASSISTANT_CONF_AUTO_3DCF)
     || !_auto_3dcf_visible()
     || !darktable.develop
     || !dt_is_valid_imgid(darktable.develop->image_storage.id))
    return FALSE;

  dt_develop_t *dev = darktable.develop;
  const dt_imgid_t imgid = dev->image_storage.id;
  const int mode = _auto_3dcf_mode();

  // The batch path samples through a headless copy loaded from the database,
  // so the edits made in the live view must be written before it runs.
  dt_dev_write_history(dev);

  dt_assistant_auto_config_t config = { 0 };
  config.auto_3dcf = TRUE;
  config.auto_3dcf_mode = mode;
  config.auto_3dcf_look = dt_conf_get_bool(DT_ASSISTANT_CONF_AUTO_3DCF_LOOK);
  config.auto_3dcf_look_value
    = dt_conf_get_int(DT_ASSISTANT_CONF_AUTO_3DCF_LOOK_VALUE);

  int snap_id = 0;
  int history_end = 0;
  char *apply_error = NULL;
  const guint applied = dt_assistant_auto_apply_3dcf_image(
    imgid, &config, &snap_id, &history_end, &apply_error);
  if(!applied)
  {
    dt_print(DT_DEBUG_AI, "[assistant] 3DCF auto-adjust skipped: %s",
             apply_error ? apply_error : "no change");
    g_free(apply_error);
    return FALSE;
  }
  g_free(apply_error);

  // Pull the new history item into the live view. dt_dev_reload_history_items()
  // reads the database and leaves dev->history_end at the new value; the
  // history_end returned with the snapshot is the pre-change one, so it must
  // only be used by the revert, never to bound the live history.
  dt_dev_undo_start_record(dev);
  dt_dev_reload_history_items(dev);
  dt_dev_pixelpipe_rebuild(dev);
  dt_ioppr_resync_modules_order(dev);
  dt_dev_modulegroups_set(dev, dt_dev_modulegroups_get(dev));
  dt_image_update_final_size(imgid);
  dt_dev_write_history(dev);
  dt_dev_undo_end_record(dev);
  dt_control_queue_redraw_center();

  _auto_3dcf_forget(d);
  d->auto_3dcf_snap = snap_id;
  d->auto_3dcf_history_end = history_end;
  d->auto_3dcf_imgid = imgid;

  dt_print(DT_DEBUG_AI, "[assistant] 3DCF auto-adjust applied (mode=%s)",
           _auto_3dcf_mode_name(mode));

  g_free(d->pending_text);
  d->pending_text = g_strdup(user_text ? user_text : "");
  d->pending_analyze = analyze;
  _start_pending_request(d);
  return TRUE;
}

static gboolean _start_auto_3dcf_look_only(dt_lib_ai_assistant_t *d)
{
  if(!dt_conf_get_bool(DT_ASSISTANT_CONF_AUTO_3DCF_LOOK)
     || !_auto_3dcf_visible())
    return FALSE;

  // keep the previous revert scope until the look actually changes. The new
  // session is only kept when a history item is written.
  dt_assistant_apply_session_t *previous = d->apply_session;
  d->apply_session = dt_assistant_apply_session_new();
  char *snapshot_error = NULL;
  if(!dt_assistant_apply_session_begin(d->apply_session, &snapshot_error))
  {
    dt_print(DT_DEBUG_AI, "[assistant] 3DCF look skipped: %s",
             snapshot_error ? snapshot_error : "no snapshot");
    g_free(snapshot_error);
    dt_assistant_apply_session_free(d->apply_session);
    d->apply_session = previous;
    return FALSE;
  }
  g_free(snapshot_error);

  if(!_apply_auto_3dcf_look())
  {
    dt_assistant_apply_session_free(d->apply_session);
    d->apply_session = previous;
    return FALSE;
  }

  if(previous) dt_assistant_apply_session_free(previous);
  return TRUE;
}

typedef gboolean (*agx_auto_request_fn)(dt_iop_module_t *,
                                        gboolean,
                                        gboolean,
                                        void (*)(gpointer),
                                        gpointer);
typedef void (*agx_auto_cancel_fn)(dt_iop_module_t *);

static agx_auto_request_fn _agx_auto_symbol(void)
{
  dt_iop_module_t *module = dt_workflow_find_module("agx");
  if(!module || !module->module) return NULL;
  gpointer symbol = NULL;
  if(!g_module_symbol(module->module, "dt_iop_agx_request_auto", &symbol))
    return NULL;
  return (agx_auto_request_fn)symbol;
}

static void _agx_cancel_request(void)
{
  dt_iop_module_t *module = dt_workflow_find_module("agx");
  if(!module || !module->module) return;
  gpointer symbol = NULL;
  if(g_module_symbol(module->module, "dt_iop_agx_cancel_auto", &symbol)
     && symbol)
    ((agx_auto_cancel_fn)symbol)(module);
}

static void _agx_ctx_unref(dt_assistant_agx_ctx_t *ctx)
{
  if(!ctx) return;
  if(--ctx->refs <= 0) g_free(ctx);
}

static void _auto_agx_cancel(dt_lib_ai_assistant_t *d)
{
  if(d->auto_agx_running) _agx_cancel_request();
  if(d->auto_agx_timeout)
  {
    g_source_remove(d->auto_agx_timeout);
    d->auto_agx_timeout = 0;
  }
  d->auto_agx_generation++;
  d->auto_agx_running = FALSE;
  if(d->auto_agx_ctx)
  {
    d->auto_agx_ctx->panel = NULL;
    g_free(d->auto_agx_ctx);
    d->auto_agx_ctx = NULL;
  }
  g_free(d->pending_text);
  d->pending_text = NULL;
  d->pending_analyze = FALSE;
}

static void _auto_agx_done(gpointer user_data)
{
  dt_assistant_agx_ctx_t *ctx = user_data;
  if(!ctx) return;
  dt_lib_ai_assistant_t *d = ctx->panel;
  if(d && d->auto_agx_running
     && ctx->generation == d->auto_agx_generation)
  {
    if(d->auto_agx_timeout)
    {
      g_source_remove(d->auto_agx_timeout);
      d->auto_agx_timeout = 0;
    }
    d->auto_agx_running = FALSE;
    d->auto_agx_imgid = ctx->imgid;
    if(ctx->levels) d->auto_agx_done_mask |= 1u;
    if(ctx->pivot) d->auto_agx_done_mask |= 2u;
    if(d->auto_agx_ctx == ctx)
    {
      d->auto_agx_ctx = NULL;
      _agx_ctx_unref(ctx);
    }
    _start_pending_request(d);
  }
  else if(d && d->auto_agx_ctx == ctx)
  {
    d->auto_agx_ctx = NULL;
    _agx_ctx_unref(ctx);
  }
  _agx_ctx_unref(ctx);
}

static gboolean _auto_agx_timeout_cb(gpointer user_data)
{
  dt_lib_ai_assistant_t *d = user_data;
  d->auto_agx_timeout = 0;
  if(!d->auto_agx_running) return G_SOURCE_REMOVE;

  dt_print(DT_DEBUG_AI, "[assistant] AGX auto-adjust timed out; continuing");
  _agx_cancel_request();
  d->auto_agx_running = FALSE;
  d->auto_agx_generation++;
  if(d->auto_agx_ctx)
  {
    d->auto_agx_ctx->panel = NULL;
    g_free(d->auto_agx_ctx);
    d->auto_agx_ctx = NULL;
  }
  _start_pending_request(d);
  return G_SOURCE_REMOVE;
}

static gboolean _auto_agx_visible(void)
{
  if(!dt_assistant_catalog_is_allowed("agx")) return FALSE;
  // See _auto_3dcf_visible(): the batch checks each image once loaded.
  if(dt_view_get_current() == DT_VIEW_LIGHTTABLE) return TRUE;
  dt_iop_module_t *module = dt_workflow_find_module("agx");
  return module && module->enabled;
}

static gboolean _start_auto_agx(dt_lib_ai_assistant_t *d,
                                const char *user_text,
                                const gboolean analyze)
{
  const gboolean want_levels = dt_conf_get_bool(DT_ASSISTANT_CONF_AUTO_AGX_LEVELS);
  const gboolean want_pivot = dt_conf_get_bool(DT_ASSISTANT_CONF_AUTO_AGX_PIVOT);
  if((!want_levels && !want_pivot)
     || !_auto_agx_visible()
     || !darktable.develop
     || !dt_is_valid_imgid(darktable.develop->image_storage.id))
    return FALSE;

  const dt_imgid_t imgid = darktable.develop->image_storage.id;
  const guint done = (d->auto_agx_imgid == imgid) ? d->auto_agx_done_mask : 0;
  const gboolean run_levels = want_levels && !(done & 1u);
  const gboolean run_pivot = want_pivot && !(done & 2u);
  if(!run_levels && !run_pivot) return FALSE;

  agx_auto_request_fn request = _agx_auto_symbol();
  if(!request) return FALSE;

  if(d->apply_session) dt_assistant_apply_session_free(d->apply_session);
  d->apply_session = dt_assistant_apply_session_new();
  char *snapshot_error = NULL;
  if(!dt_assistant_apply_session_begin(d->apply_session, &snapshot_error))
  {
    dt_print(DT_DEBUG_AI, "[assistant] AGX auto-adjust skipped: %s",
             snapshot_error ? snapshot_error : "no snapshot");
    g_free(snapshot_error);
    dt_assistant_apply_session_free(d->apply_session);
    d->apply_session = NULL;
    return FALSE;
  }
  g_free(snapshot_error);
  const gboolean look_applied = _apply_auto_3dcf_look();

  g_free(d->pending_text);
  d->pending_text = g_strdup(user_text ? user_text : "");
  d->pending_analyze = analyze;

  dt_assistant_agx_ctx_t *ctx = g_new0(dt_assistant_agx_ctx_t, 1);
  ctx->panel = d;
  ctx->imgid = imgid;
  ctx->generation = ++d->auto_agx_generation;
  ctx->refs = 2;
  ctx->levels = run_levels;
  ctx->pivot = run_pivot;
  d->auto_agx_ctx = ctx;
  d->auto_agx_running = TRUE;
  d->auto_agx_timeout = g_timeout_add(5000, _auto_agx_timeout_cb, d);

  dt_print(DT_DEBUG_AI,
           "[assistant] AGX auto-adjust requested (levels=%s pivot=%s)",
           run_levels ? "yes" : "no", run_pivot ? "yes" : "no");
  if(!request(dt_workflow_find_module("agx"), run_levels, run_pivot,
              _auto_agx_done, ctx))
  {
    _auto_agx_cancel(d);
    if(!look_applied)
    {
      dt_assistant_apply_session_free(d->apply_session);
      d->apply_session = NULL;
    }
    return FALSE;
  }

  _set_status(d, _("Auto-adjusting AGX…"));
  _update_buttons(d);
  return TRUE;
}

static void _start_request(dt_lib_ai_assistant_t *d,
                           const char *user_text,
                           const gboolean analyze)
{
  if(d->busy || d->pending || d->auto_agx_running)
    return;
  // Only one automatic tone-mapper per image: 3DCF wins over AGX. Log the
  // conflict so the user can see why their AGX settings were ignored.
  if(dt_conf_get_bool(DT_ASSISTANT_CONF_AUTO_3DCF)
     && (dt_conf_get_bool(DT_ASSISTANT_CONF_AUTO_AGX_LEVELS)
         || dt_conf_get_bool(DT_ASSISTANT_CONF_AUTO_AGX_PIVOT)))
    dt_print(DT_DEBUG_AI,
             "[assistant] both 3DCF and AGX auto-adjust requested; "
             "3DCF takes priority");
  if(_start_auto_3dcf(d, user_text, analyze)) return;
  if(_start_auto_agx(d, user_text, analyze)) return;
  _start_auto_3dcf_look_only(d);
  _start_request_now(d, user_text, analyze);
}

static void _start_request_now(dt_lib_ai_assistant_t *d,
                               const char *user_text,
                               const gboolean analyze)
{
  if(d->busy || d->pending) return;

  _set_diagnosis(d, NULL);

  if(!dt_assistant_is_enabled())
  {
    _set_status(d, _("the assistant is disabled."));
    return;
  }

  if(!darktable.develop || !dt_is_valid_imgid(darktable.develop->image_storage.id))
  {
    _set_status(d, _("Open an image in the darkroom."));
    return;
  }

  dt_assistant_config_t config = dt_assistant_config_load();
  char *reason = NULL;
  if(!dt_assistant_config_is_ready(&config, &reason))
  {
    char *message = g_strdup_printf(_("Assistant not configured: %s"),
                                    reason ? reason : _("check preferences"));
    _set_status(d, message);
    _log_append(d, message);
    g_free(message);
    g_free(reason);
    dt_assistant_config_clear(&config);
    return;
  }
  g_free(reason);

  char *context_error = NULL;
  char *context = dt_assistant_context_build(&context_error);
  if(!context)
  {
    _set_status(d, _("Could not read the current image settings."));
    _log_append(d, context_error ? context_error : _("unknown error"));
    g_free(context_error);
    dt_assistant_config_clear(&config);
    return;
  }

  const gboolean explicit_request = user_text && user_text[0];
  const char *request
    = explicit_request
          ? user_text
          : (analyze
                 ? _("Analyze the current settings and propose up to 5 conservative "
                     "slider adjustments for a first pass. Return JSON only.")
                 : _("Propose a conservative first-pass slider adjustment. "
                     "Return JSON only."));
  const guint intent = explicit_request
                         ? dt_assistant_request_intent(request)
                         : DT_ASSISTANT_INTENT_NONE;
  char *scope = dt_assistant_intent_prompt(intent, explicit_request);

  const gchar *const *languages = g_get_language_names();
  const char *language = (languages && languages[0]) ? languages[0] : "en";
  char *history = _history_prompt(d);
  char *user_prompt
    = g_strdup_printf("User interface language: %s\n\n%s%s"
                      "User request:\n%s\n\n"
                      "Image context (JSON):\n%s",
                      language, history ? history : "", scope ? scope : "",
                      request, context);
  g_free(history);
  g_free(scope);
  g_free(context);

  char *system_prompt = dt_assistant_system_prompt_for_dev(darktable.develop,
                                                           intent);
  const gboolean auto_refine = dt_conf_get_bool(DT_ASSISTANT_CONF_AUTO_REFINE);
  const gboolean autoapply = dt_conf_get_bool(DT_ASSISTANT_CONF_AUTOAPPLY);
  _start_prompt(d, config, system_prompt, user_prompt, g_strdup(request),
                intent, explicit_request, auto_refine, autoapply, FALSE,
                FALSE, TRUE, FALSE, 0.0f, 0.0f);
}

static void _start_prompt(dt_lib_ai_assistant_t *d,
                          dt_assistant_config_t config,
                          char *system_prompt,
                          char *user_prompt,
                          char *request,
                          const guint intent,
                          const gboolean explicit_request,
                          const gboolean auto_refine,
                          const gboolean autoapply,
                          const gboolean refine,
                          const gboolean use_candidates,
                          const gboolean with_stats,
                          const gboolean retry,
                          const float exposure_bias_applied,
                          const float suggested_exposure_ev)
{
  if(d->busy || d->pending)
  {
    dt_assistant_config_clear(&config);
    g_free(system_prompt);
    g_free(user_prompt);
    g_free(request);
    return;
  }

  dt_assistant_result_t *result = g_new0(dt_assistant_result_t, 1);
  result->panel = d;
  result->request_id = ++d->request_id;
  result->intent = intent;
  result->explicit_request = explicit_request;
  result->auto_refine = auto_refine;
  result->autoapply = autoapply;
  result->refine = refine;
  result->retry = retry;
  result->started_us = g_get_monotonic_time();
  result->exposure_bias_applied = exposure_bias_applied;
  result->suggested_exposure_ev = suggested_exposure_ev;

  char *request_preview = _clip_utf8(request, 300);
  dt_print(DT_DEBUG_AI,
           "[assistant] request %d: model='%s' history=%u "
           "intent=0x%x explicit=%s auto_refine=%s refine=%s user='%s' "
           "system=%zu bytes prompt=%zu bytes",
           result->request_id, config.model ? config.model : "",
           d->history ? d->history->len : 0, intent,
           explicit_request ? "yes" : "no", auto_refine ? "yes" : "no",
           refine ? "yes" : "no", request_preview,
           system_prompt ? strlen(system_prompt) : 0,
           user_prompt ? strlen(user_prompt) : 0);
  g_free(request_preview);

  // The worker exports through the database history while the darkroom keeps
  // the live state in memory. Flush it first, from the GUI thread, so the
  // statistics, the preview and the auto 3DCF input describe what the user
  // currently sees on screen.
  if(with_stats && dt_view_get_current() == DT_VIEW_DARKROOM
     && darktable.develop && darktable.develop->image_storage.id > 0)
    dt_dev_write_history(darktable.develop);

  dt_assistant_worker_t *worker = g_new0(dt_assistant_worker_t, 1);
  worker->result = result;
  worker->config = config;
  worker->system_prompt = system_prompt;
  worker->user_prompt = user_prompt;
  worker->request = request;
  worker->imgid = darktable.develop->image_storage.id;
  worker->with_stats = with_stats;
  worker->use_candidates = use_candidates;
  worker->exposure_bias
    = CLAMP(dt_conf_get_float(DT_ASSISTANT_CONF_EXPOSURE_BIAS), -2.0f, 2.0f);

  _journal_pending_plan_ignored(d, "superseded");
  _clear_plan(d);
  d->busy = TRUE;
  d->pending = result;
  d->worker = g_thread_new("ai-assistant", _worker_thread, worker);
  _set_status(d, _("Analyzing…"));
  _update_buttons(d);
}

static void _send_clicked(GtkButton *button, gpointer user_data);

static void _analyze_clicked(GtkButton *button, gpointer user_data)
{
  (void)button;
  dt_lib_module_t *self = (dt_lib_module_t *)user_data;
  dt_lib_ai_assistant_t *d = (dt_lib_ai_assistant_t *)self->data;

  /* If the photographer typed a request, Analyze must honour it. */
  const char *text = gtk_entry_get_text(GTK_ENTRY(d->entry));
  if(text && text[0])
  {
    _send_clicked(NULL, user_data);
    return;
  }
  _start_request(d, NULL, TRUE);
}

static void _send_clicked(GtkButton *button, gpointer user_data)
{
  (void)button;
  dt_lib_module_t *self = (dt_lib_module_t *)user_data;
  dt_lib_ai_assistant_t *d = (dt_lib_ai_assistant_t *)self->data;

  // In the lighttable the entry only holds the batch instruction; Enter must
  // not start a darkroom request against whatever image is still loaded there.
  if(dt_view_get_current() == DT_VIEW_LIGHTTABLE) return;

  char *text = g_strdup(gtk_entry_get_text(GTK_ENTRY(d->entry)));
  if(!text || !text[0])
  {
    g_free(text);
    return;
  }

  char *line = g_strdup_printf(_("You: %s"), text);
  _log_append(d, line);
  g_free(line);
  gtk_entry_set_text(GTK_ENTRY(d->entry), "");
  _start_request(d, text, FALSE);
  g_free(text);
}

static void _entry_activated(GtkEntry *entry, gpointer user_data)
{
  (void)entry;
  _send_clicked(NULL, user_data);
}

static void _apply_clicked(GtkButton *button, gpointer user_data)
{
  (void)button;
  dt_lib_module_t *self = (dt_lib_module_t *)user_data;
  dt_lib_ai_assistant_t *d = (dt_lib_ai_assistant_t *)self->data;

  if(!dt_assistant_is_enabled())
  {
    _set_status(d, _("the assistant is disabled."));
    return;
  }

  if(!d->plan || _selected_changes(d) == 0) return;

  for(guint i = 0;
      i < d->plan->changes->len && i < d->plan_checks->len; i++)
  {
    dt_assistant_change_t *change = g_ptr_array_index(d->plan->changes, i);
    GtkWidget *check = g_ptr_array_index(d->plan_checks, i);
    change->apply = gtk_toggle_button_get_active(GTK_TOGGLE_BUTTON(check));
  }

  GPtrArray *new_revert = NULL;
  char *error = NULL;
  const gboolean uses_session
    = dt_assistant_apply_session_has_changes(d->apply_session);
  if(uses_session)
  {
    if(!dt_assistant_apply_session_step(d->apply_session, d->plan, &error))
    {
      _set_status(d, _("Could not apply the changes."));
      _log_append(d, error ? error : _("unknown error"));
      g_free(error);
      return;
    }
  }
  else if(!dt_assistant_apply(d->plan, &new_revert, &error))
  {
    _set_status(d, _("Could not apply the changes."));
    _log_append(d, error ? error : _("unknown error"));
    g_free(error);
    return;
  }
  g_free(error);

  if(!uses_session)
  {
    if(d->revert) dt_assistant_revert_free(d->revert);
    d->revert = new_revert;
  }
  d->applied = TRUE;

  // Observation only: the journal records what was kept, never the file name.
  const dt_imgid_t applied_imgid
    = (darktable.develop
       && dt_is_valid_imgid(darktable.develop->image_storage.id))
        ? darktable.develop->image_storage.id
        : d->plan_imgid;
  if(dt_is_valid_imgid(applied_imgid))
  {
    char *conditions = _journal_conditions(applied_imgid);
    dt_assistant_journal_context_t ctx = _journal_ctx(
      "darkroom", NULL, NULL, FALSE, conditions, "assistant", NULL);
    dt_assistant_journal_record_ex(applied_imgid, "darkroom",
                                   DT_ASSISTANT_OUTCOME_APPLIED, d->plan, &ctx,
                                   NULL, 0.0, NULL);
    g_free(conditions);
  }

  // Show without ambiguity that the proposal has been consumed: clear every
  // tick and grey the rows out. Revert stays the only action on this plan.
  for(guint i = 0;
      i < d->plan->changes->len && i < d->plan_checks->len; i++)
  {
    dt_assistant_change_t *change = g_ptr_array_index(d->plan->changes, i);
    GtkWidget *check = g_ptr_array_index(d->plan_checks, i);
    change->apply = FALSE;
    gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(check), FALSE);
    gtk_widget_set_sensitive(check, FALSE);
  }
  if(d->plan_grid) gtk_widget_set_sensitive(d->plan_grid, FALSE);

  _log_append(d, _("Changes applied. Proposals cleared."));
  _set_status(d, _("Changes applied. Proposals cleared; use Revert to undo."));
  _update_buttons(d);
}

static void _revert_clicked(GtkButton *button, gpointer user_data)
{
  (void)button;
  dt_lib_module_t *self = (dt_lib_module_t *)user_data;
  dt_lib_ai_assistant_t *d = (dt_lib_ai_assistant_t *)self->data;

  // The auto 3DCF branch reverts a stored image id, the others the live one.
  dt_imgid_t reverted_imgid
    = (darktable.develop && dt_is_valid_imgid(darktable.develop->image_storage.id))
        ? darktable.develop->image_storage.id
        : NO_IMGID;

  char *error = NULL;
  if(d->auto_3dcf_snap > 0)
  {
    if(!dt_assistant_revert_image(d->auto_3dcf_imgid, d->auto_3dcf_snap,
                                  d->auto_3dcf_history_end, &error))
    {
      _set_status(d, _("Could not revert the changes."));
      _log_append(d, error ? error : _("unknown error"));
      g_free(error);
      return;
    }
    g_free(error);
    // _revert_snapshot() already cleared the database snapshot.
    reverted_imgid = d->auto_3dcf_imgid;
    d->auto_3dcf_snap = 0;
    d->auto_3dcf_history_end = 0;
    d->auto_3dcf_imgid = NO_IMGID;
  }
  else if(dt_assistant_apply_session_has_changes(d->apply_session))
  {
    if(!dt_assistant_apply_session_revert(d->apply_session, &error))
    {
      _set_status(d, _("Could not revert the changes."));
      _log_append(d, error ? error : _("unknown error"));
      g_free(error);
      return;
    }
    g_free(error);
    dt_assistant_apply_session_free(d->apply_session);
    d->apply_session = NULL;
  }
  else if(d->revert)
  {
    if(!dt_assistant_revert(d->revert, &error))
    {
      _set_status(d, _("Could not revert the changes."));
      _log_append(d, error ? error : _("unknown error"));
      g_free(error);
      return;
    }
    g_free(error);
    dt_assistant_revert_free(d->revert);
    d->revert = NULL;
  }
  else
    return;
  _clear_plan(d);
  if(dt_is_valid_imgid(reverted_imgid))
  {
    char *conditions = _journal_conditions(reverted_imgid);
    dt_assistant_journal_context_t ctx = _journal_ctx(
      "darkroom", NULL, NULL, FALSE, conditions, "user", NULL);
    dt_assistant_journal_record_ex(reverted_imgid, "darkroom",
                                   DT_ASSISTANT_OUTCOME_REVERTED, NULL, &ctx,
                                   NULL, 0.0, NULL);
    g_free(conditions);
  }
  _log_append(d, _("Changes reverted."));
  _set_status(d, _("Changes reverted."));
  _update_buttons(d);
}

static void _stop_clicked(GtkButton *button, gpointer user_data)
{
  (void)button;
  dt_lib_module_t *self = (dt_lib_module_t *)user_data;
  dt_lib_ai_assistant_t *d = (dt_lib_ai_assistant_t *)self->data;

  if(d->batch)
  {
    g_atomic_int_set(&d->batch->cancel, 1);
    _set_status(d, _("Stopping batch…"));
    return;
  }
  if(d->auto_agx_running)
  {
    _auto_agx_cancel(d);
    _set_status(d, _("AGX auto levels cancelled."));
    _update_buttons(d);
    return;
  }
  if(d->pending)
  {
    g_atomic_int_set(&d->pending->cancel, 1);
    _set_status(d, _("Stopping…"));
  }
}

// A change is "strong" when it moves a slider by at least half of the delta
// the catalog allows for that parameter. Such corrections are worth a review.
static gboolean _plan_has_strong_change(const dt_assistant_plan_t *plan)
{
  if(!plan || !plan->changes) return FALSE;
  for(guint i = 0; i < plan->changes->len; i++)
  {
    const dt_assistant_change_t *change
      = g_ptr_array_index(plan->changes, i);
    const dt_assistant_catalog_module_t *module
      = dt_assistant_catalog_get(change->operation);
    const dt_assistant_catalog_param_t *param
      = module ? dt_assistant_catalog_param(module, change->param) : NULL;
    if(!param || param->max_delta <= 0.0f) continue;
    if(fabsf(change->proposed - change->current)
       >= 0.5f * param->max_delta)
      return TRUE;
  }
  return FALSE;
}

static void _batch_item_free(gpointer data)
{
  dt_assistant_batch_item_t *item = data;
  if(!item) return;
  if(item->applied && item->snap_id > 0 && dt_is_valid_imgid(item->imgid))
    dt_history_snapshot_clear(item->imgid, item->snap_id);
  g_free(item->note);
  g_free(item);
}

static void _batch_unref(struct dt_assistant_batch_t *batch)
{
  if(!batch) return;
  if(!g_atomic_int_dec_and_test(&batch->refs)) return;
  g_list_free(batch->images);
  g_free(batch->request);
  dt_assistant_config_clear(&batch->config);
  dt_assistant_job_free(batch->job);
  g_list_free(batch->pretreated);
  g_free(batch->diagnosis);
  if(batch->results) g_ptr_array_free(batch->results, TRUE);
  g_free(batch);
}

static gboolean _batch_disable_send_image_idle(gpointer data)
{
  struct dt_assistant_batch_t *batch = data;
  dt_lib_ai_assistant_t *d = batch->panel;
  if(d)
    _disable_send_image(
      d, _("Preview image rejected by this model; sending previews is now "
           "disabled."));
  _batch_unref(batch);
  return G_SOURCE_REMOVE;
}

static void _batch_disable_send_image(struct dt_assistant_batch_t *batch)
{
  g_atomic_int_inc(&batch->refs);
  if(!g_idle_add(_batch_disable_send_image_idle, batch))
    _batch_unref(batch);
}

static gboolean _batch_progress_idle(gpointer data)
{
  struct dt_assistant_batch_t *batch = data;
  dt_lib_ai_assistant_t *d = batch->panel;
  if(d)
  {
    char *eta = NULL;
    if(batch->current > 1 && batch->total > batch->current)
    {
      const double elapsed
        = (double)(g_get_monotonic_time() - batch->started_us) / 1000000.0;
      const double per_image = elapsed / (double)batch->current;
      const guint minutes
        = (guint)ceil(per_image * (double)(batch->total - batch->current)
                      / 60.0);
      eta = minutes > 0
              ? g_strdup_printf(_("about %u min remaining"), minutes)
              : g_strdup(_("less than a minute remaining"));
    }

    char *msg;
    if(batch->series)
      msg = eta
              ? g_strdup_printf(_("Group batch %u/%u: image %d, %s"),
                                batch->current, batch->total,
                                batch->current_imgid, eta)
              : g_strdup_printf(_("Group batch %u/%u: image %d"),
                                batch->current, batch->total,
                                batch->current_imgid);
    else
      msg = eta
              ? g_strdup_printf(_("Batch %u/%u: image %d, %s"),
                                batch->current, batch->total,
                                batch->current_imgid, eta)
              : g_strdup_printf(_("Batch %u/%u: image %d"),
                                batch->current, batch->total,
                                batch->current_imgid);
    _set_status(d, msg);
    g_free(msg);
    g_free(eta);
    _set_diagnosis(d, batch->diagnosis);
    _update_buttons(d);
  }
  return G_SOURCE_REMOVE;
}

// The panel report lists what the user still has to look at: failures and the
// applied images whose correction is strong or whose plan was built without a
// diagnosis. Capped, so a 500-image batch cannot flood the panel.
#define BATCH_REPORT_MAX 12

// One report line for an image that wants a review, or NULL.
static char *_batch_exception_text(const dt_assistant_batch_item_t *item,
                                   const gboolean is_failed)
{
  if(is_failed)
    return g_strdup_printf(_("Batch image %d: %s"), item->imgid, item->note);
  if(item->strong && item->low_confidence)
    return g_strdup_printf(_("Batch image %d: strong correction, plan built "
                             "without a diagnosis"),
                           item->imgid);
  if(item->strong)
    return g_strdup_printf(_("Batch image %d: strong correction"),
                           item->imgid);
  return g_strdup_printf(_("Batch image %d: plan built without a diagnosis"),
                         item->imgid);
}

static gboolean _batch_done_idle(gpointer data)
{
  struct dt_assistant_batch_t *batch = data;
  dt_lib_ai_assistant_t *d = batch->panel;
  if(d)
  {
    guint applied = 0;
    guint failed = 0;
    guint unchanged = 0;
    guint strong = 0;
    guint low_confidence = 0;
    guint exceptions = 0;
    guint listed = 0;
    for(guint i = 0; i < batch->results->len; i++)
    {
      const dt_assistant_batch_item_t *item
        = g_ptr_array_index(batch->results, i);
      const gboolean is_failed
        = (item->outcome == DT_ASSISTANT_OUTCOME_FAILED);

      if(item->applied) applied++;
      else if(is_failed) failed++;
      else unchanged++;

      if(item->applied && item->strong) strong++;
      if(item->applied && item->low_confidence) low_confidence++;

      if(!is_failed
         && !(item->applied && (item->strong || item->low_confidence)))
        continue;
      exceptions++;
      if(listed >= BATCH_REPORT_MAX) continue;
      listed++;
      char *line = _batch_exception_text(item, is_failed);
      _log_append(d, line);
      g_free(line);
    }
    if(d->batch_revert) g_ptr_array_free(d->batch_revert, TRUE);
    d->batch_revert = batch->results;
    batch->results = NULL;
    d->batch = NULL;

    if(batch->pretreated)
    {
      dt_tag_attach_string_list("assistant|pretreated", batch->pretreated,
                                FALSE);
      dt_colorlabels_set_labels(batch->pretreated,
                                1 << DT_COLORLABELS_YELLOW, FALSE, FALSE);
      // A stable, untranslated preset name so repeated batches update the same
      // "Prétraité" collection preset whatever the interface language.
      dt_lib_collect_add_tag_preset("Assistant: pretreated",
                                    "assistant|pretreated");
      char *line = g_strdup_printf(
        _("Tagged and labeled %u applied image(s) with assistant|pretreated."),
        g_list_length(batch->pretreated));
      _log_append(d, line);
      g_free(line);
    }

    // Counts first, then the bounded list above: the user sees at a glance how
    // much needs a review, and the list names the first few.
    char *review = g_strdup_printf(
      _("%u strong correction(s), %u low-confidence image(s) to review."),
      strong, low_confidence);
    _log_append(d, review);
    g_free(review);
    if(exceptions > listed)
    {
      char *more = g_strdup_printf(_("%u more image(s) to review."),
                                   exceptions - listed);
      _log_append(d, more);
      g_free(more);
    }

    char *msg;
    if(batch->series)
      msg = g_strdup_printf(
        _("Group batch finished: %u applied, %u failed, %u unchanged, "
          "%u groups, %u processed."),
        applied, failed, unchanged, batch->groups, batch->current);
    else
      msg = g_strdup_printf(
        _("Batch finished: %u applied, %u failed, %u unchanged, %u processed."),
        applied, failed, unchanged, batch->current);
    _set_status(d, msg);
    _log_append(d, msg);
    g_free(msg);
    _update_buttons(d);
    _batch_unref(batch); // panel reference
  }
  _batch_unref(batch); // worker reference
  return G_SOURCE_REMOVE;
}

// Current value of every parameter a plan touches, keyed "<operation>|<param>".
// The group plan holds absolute values computed on the reference image, so
// these maps let the series path read it as a delta (from the reference) and
// apply that delta to each target image's own settings.
static const char *_plan_string_member(JsonObject *object, const char *key)
{
  if(!object || !key || !json_object_has_member(object, key)) return NULL;
  JsonNode *node = json_object_get_member(object, key);
  if(!node || !JSON_NODE_HOLDS_VALUE(node)) return NULL;
  if(json_node_get_value_type(node) != G_TYPE_STRING) return NULL;
  return json_node_get_string(node);
}

static char *_plan_current_json(const char *plan_json, dt_develop_t *dev)
{
  if(!plan_json || !dev) return NULL;

  JsonParser *parser = json_parser_new();
  if(!json_parser_load_from_data(parser, plan_json, -1, NULL))
  {
    g_object_unref(parser);
    return NULL;
  }

  char *result = NULL;
  JsonNode *root = json_parser_get_root(parser);
  if(root && JSON_NODE_HOLDS_OBJECT(root))
  {
    JsonObject *object = json_node_get_object(root);
    if(json_object_has_member(object, "changes")
       && JSON_NODE_HOLDS_ARRAY(json_object_get_member(object, "changes")))
    {
      JsonObject *out = json_object_new();
      JsonArray *changes = json_object_get_array_member(object, "changes");
      for(guint i = 0; i < json_array_get_length(changes); i++)
      {
        JsonObject *change = json_array_get_object_element(changes, i);
        if(!change) continue;
        const char *operation = _plan_string_member(change, "operation");
        const char *param = _plan_string_member(change, "param");
        if(!operation || !param) continue;

        float value = 0.0f;
        if(!dt_assistant_module_float_for_dev(dev, operation, param, &value))
          continue;
        char *key = g_strdup_printf("%s|%s", operation, param);
        json_object_set_double_member(out, key, value);
        g_free(key);
      }

      if(json_object_get_size(out) > 0)
      {
        JsonNode *node = json_node_new(JSON_NODE_OBJECT);
        json_node_take_object(node, out);
        JsonGenerator *generator = json_generator_new();
        json_generator_set_root(generator, node);
        result = json_generator_to_data(generator, NULL);
        g_object_unref(generator);
        json_node_free(node);
      }
      else json_object_unref(out);
    }
  }

  g_object_unref(parser);
  return result;
}

static const char *_batch_default_request(void)
{  return _("Analyze the current settings and propose up to 5 conservative "
           "slider adjustments for a first pass. Return JSON only.");
}

static gpointer _batch_thread(gpointer data)
{
  struct dt_assistant_batch_t *batch = data;
  const gboolean explicit_request = batch->request && batch->request[0];
  const char *request = explicit_request ? batch->request
                                         : _batch_default_request();
  const guint intent = batch->intent;
  gboolean vision_ok = batch->send_image;
  char *vision_error = NULL;

  if(vision_ok
     && !dt_assistant_model_supports_vision(&batch->config, &vision_error))
  {
    dt_print(DT_DEBUG_AI, "[assistant] batch: vision unavailable: %s",
             vision_error ? vision_error : "unknown error");
    batch->send_image = FALSE;
    vision_ok = FALSE;
    _batch_disable_send_image(batch);
    g_free(vision_error);
    vision_error = NULL;
  }

  for(GList *l = batch->images; l && !g_atomic_int_get(&batch->cancel);
      l = g_list_next(l))
  {
    const dt_imgid_t imgid = GPOINTER_TO_INT(l->data);
    dt_assistant_batch_item_t *item = g_new0(dt_assistant_batch_item_t, 1);
    item->imgid = imgid;
    batch->current++;
    batch->current_imgid = imgid;
    g_idle_add(_batch_progress_idle, batch);

    // Per-image stage timings, logged once at the end of the iteration so a
    // bench run gets one CSV-ready line per image.
    const gint64 item_started_us = g_get_monotonic_time();
    double auto_s = 0.0, load_s = 0.0, stats_s = 0.0, llm_s = 0.0;
    double parse_s = 0.0, apply_s = 0.0;
    gboolean plan_rejected = FALSE, plan_apply_failed = FALSE;

    int snap_id = 0;
    int history_end = 0;
    guint auto_applied = 0;
    if(!g_atomic_int_get(&batch->cancel))
    {
      char *auto_error = NULL;
      const gint64 stage_us = g_get_monotonic_time();
      auto_applied = dt_assistant_auto_apply_image(
        imgid, &batch->auto_cfg, &snap_id, &history_end, &auto_error);
      auto_s += (double)(g_get_monotonic_time() - stage_us) / 1e6;
      if(auto_error)
      {
        dt_print(DT_DEBUG_AI, "[assistant] batch %d: auto 3DCF/AGX skipped: %s",
                 imgid, auto_error);
        g_free(auto_error);
      }
    }

    dt_develop_t dev;
    const gint64 load_us = g_get_monotonic_time();
    dt_dev_init(&dev, FALSE);
    dt_dev_load_image(&dev, imgid);
    dt_dev_pop_history_items_ext(&dev, dev.history_end);
    load_s += (double)(g_get_monotonic_time() - load_us) / 1e6;

    char *stats_error = NULL;
    const gint64 stats_us = g_get_monotonic_time();
    char *stats = dt_assistant_stats_build(imgid, batch->exposure_bias,
                                           &stats_error);
    stats_s += (double)(g_get_monotonic_time() - stats_us) / 1e6;
    dt_assistant_plan_t *plan = NULL;
    char *plan_parse_error = NULL;
    const char *source = "none";

    if(stats && batch->send_image && vision_ok
       && !g_atomic_int_get(&batch->cancel))
    {
      char *plan_json = NULL;
      char *diagnosis = NULL;
      char *vision_plan_error = NULL;
      const gint64 llm_us = g_get_monotonic_time();
      const gboolean vision_done
        = dt_assistant_vision_plan(&batch->config, imgid, stats, request,
                                   FALSE, FALSE, &batch->cancel, &plan_json,
                                   &diagnosis, &vision_plan_error);
      llm_s += (double)(g_get_monotonic_time() - llm_us) / 1e6;
      if(vision_done)
      {
        const gint64 parse_us_first = g_get_monotonic_time();
        plan = dt_assistant_plan_parse(plan_json, &plan_parse_error);
        parse_s += (double)(g_get_monotonic_time() - parse_us_first) / 1e6;
        source = "model";
        if(!plan)
          dt_print(DT_DEBUG_AI,
                   "[assistant] batch %d: model plan could not be parsed: %s",
                   imgid, plan_parse_error ? plan_parse_error : "invalid JSON");
        if(diagnosis)
        {
          g_free(batch->diagnosis);
          batch->diagnosis = g_strdup(diagnosis);
          g_free(diagnosis);
        }
      }
      else
      {
        const gboolean rejected
          = dt_assistant_error_is_vision_rejected(vision_plan_error);
        dt_print(DT_DEBUG_AI, "[assistant] batch %d: vision failed: %s",
                 imgid,
                 vision_plan_error ? vision_plan_error : "unknown error");
        g_free(vision_plan_error);
        if(rejected)
        {
          batch->send_image = FALSE;
          vision_ok = FALSE;
          _batch_disable_send_image(batch);
        }
      }
      g_free(plan_json);
    }

    if(!plan && stats)
    {
      char *json = dt_assistant_candidates_json_for_dev(&dev, stats, intent,
                                                        NULL);
      if(json)
      {
        g_free(plan_parse_error);
        const gint64 parse_us_second = g_get_monotonic_time();
        plan = dt_assistant_plan_parse(json, &plan_parse_error);
        parse_s += (double)(g_get_monotonic_time() - parse_us_second) / 1e6;
        source = "fast path";
        if(!plan)
          dt_print(DT_DEBUG_AI,
                   "[assistant] batch %d: fast-path plan could not be parsed: "
                   "%s", imgid,
                   plan_parse_error ? plan_parse_error : "invalid JSON");
        g_free(json);
      }
    }

    if(plan)
    {
      dt_assistant_plan_sanitize(plan, NULL);
      if(intent) dt_assistant_plan_limit_to_intent(plan, intent, NULL);
      dt_assistant_plan_clamp_values_for_dev(&dev, plan, NULL);

      char *validate_error = NULL;
      if(!dt_assistant_plan_validate_for_dev(&dev, plan, &validate_error))
      {
        dt_print(DT_DEBUG_AI, "[assistant] batch %d: invalid plan: %s", imgid,
                 validate_error ? validate_error : "invalid plan");
        item->note = validate_error ? validate_error
                                    : g_strdup(_("invalid plan"));
        dt_assistant_plan_free(plan);
        plan = NULL;
      }
    }

    // Optional visual refinement: apply the plan provisionally, describe what
    // remains, merge the correction, restore, then apply the final plan with
    // the original auto snapshot.
    const char *refined_from = source;
    dt_assistant_plan_t *refine_base = NULL;
    if(plan && batch->auto_refine && vision_ok
       && plan->changes->len > 0 && !g_atomic_int_get(&batch->cancel))
    {
      refine_base = dt_assistant_plan_copy(plan);
      int prov_snap = 0;
      int prov_hist = 0;
      char *prov_error = NULL;
      if(dt_assistant_apply_plan_to_image(imgid, plan, &prov_snap, &prov_hist,
                                          &prov_error))
      {
        char *provstats = dt_assistant_stats_build(
          imgid, batch->exposure_bias, NULL);
        char *refine_json = NULL;
        char *refine_diagnosis = NULL;
        char *refine_error = NULL;
        if(provstats
           && dt_assistant_vision_plan(&batch->config, imgid, provstats,
                                       request, TRUE, FALSE, &batch->cancel,
                                       &refine_json, &refine_diagnosis,
                                       &refine_error))
        {
          char *delta_error = NULL;
          dt_assistant_plan_t *delta
            = dt_assistant_plan_parse(refine_json, &delta_error);
          if(!delta)
            dt_print(DT_DEBUG_AI,
                     "[assistant] batch %d: refinement plan could not be "
                     "parsed: %s", imgid,
                     delta_error ? delta_error : "invalid JSON");
          g_free(delta_error);
          if(delta)
          {
            if(delta->changes->len > 0)
            {
              dt_assistant_plan_t *merged
                = dt_assistant_plan_copy(plan);
              dt_assistant_plan_merge(merged, delta);
              dt_assistant_plan_free(plan);
              plan = merged;
              source = "model+refine";
            }
            dt_assistant_plan_free(delta);
          }
          if(refine_diagnosis)
          {
            dt_print(DT_DEBUG_AI, "[assistant] batch %d refine: %s", imgid,
                     refine_diagnosis);
            g_free(refine_diagnosis);
          }
        }
        else
        {
          const gboolean rejected
            = dt_assistant_error_is_vision_rejected(refine_error);
          dt_print(DT_DEBUG_AI, "[assistant] batch %d: refine failed: %s",
                   imgid, refine_error ? refine_error : "unknown error");
          g_free(refine_error);
          if(rejected)
          {
            batch->send_image = FALSE;
            vision_ok = FALSE;
            _batch_disable_send_image(batch);
          }
        }
        g_free(provstats);
        g_free(refine_json);

        char *revert_error = NULL;
        if(!dt_assistant_revert_image(imgid, prov_snap, prov_hist,
                                      &revert_error))
        {
          dt_print(DT_DEBUG_AI,
                   "[assistant] batch %d: could not restore provisional plan: "
                   "%s", imgid, revert_error ? revert_error : "unknown error");
          g_free(revert_error);
        }
      }
      else
      {
        dt_print(DT_DEBUG_AI,
                 "[assistant] batch %d: provisional plan failed: %s", imgid,
                 prov_error ? prov_error : "unknown error");
        g_free(prov_error);
      }
    }

    // the refinement merges a second plan into the first one. Trim and clamp
    // again so the merged result keeps the five-change budget and stays
    // relative to the image state that the final apply starts from.
    if(plan)
    {
      char *trim_note = NULL;
      if(dt_assistant_plan_trim_for_dev(&dev, plan, &trim_note) > 0)
        dt_print(DT_DEBUG_AI, "[assistant] batch %d: trimmed plan: %s", imgid,
                 trim_note ? trim_note : "no detail");
      g_free(trim_note);
      dt_assistant_plan_clamp_values_for_dev(&dev, plan, NULL);

      char *validate_error = NULL;
      if(!dt_assistant_plan_validate_for_dev(&dev, plan, &validate_error))
      {
        dt_print(DT_DEBUG_AI,
                 "[assistant] batch %d: invalid merged plan: %s", imgid,
                 validate_error ? validate_error : "invalid plan");
        dt_assistant_plan_free(plan);
        if(refine_base)
        {
          g_free(validate_error);
          plan = refine_base;
          refine_base = NULL;
          source = refined_from;
          g_free(item->note);
          item->note = NULL;
          dt_print(DT_DEBUG_AI,
                   "[assistant] batch %d: kept the first plan after an "
                   "invalid refinement",
                   imgid);
        }
        else
        {
          item->note = validate_error ? validate_error
                                      : g_strdup(_("invalid plan"));
          plan = NULL;
          plan_rejected = TRUE;
        }
      }
    }
    if(refine_base) dt_assistant_plan_free(refine_base);

    dt_print(DT_DEBUG_AI, "[assistant] batch %d: plan from %s", imgid, source);
    if(plan)
    {
      char *plan_log = dt_assistant_plan_to_json(plan);
      dt_print(DT_DEBUG_AI, "[assistant] batch %d final plan: %s", imgid,
               plan_log ? plan_log : "(unserializable)");
      g_free(plan_log);
    }

    gboolean plan_applied = FALSE;
    if(plan && plan->changes->len > 0
       && !g_atomic_int_get(&batch->cancel))
    {
      char *apply_error = NULL;
      const gint64 apply_us = g_get_monotonic_time();
      const gboolean applied_ok
        = dt_assistant_apply_plan_to_image(imgid, plan, &snap_id, &history_end,
                                           &apply_error);
      apply_s += (double)(g_get_monotonic_time() - apply_us) / 1e6;
      if(applied_ok)
        plan_applied = TRUE;
      else
      {
        plan_apply_failed = TRUE;
        item->note = apply_error ? apply_error
                                 : g_strdup(_("could not apply the plan"));
      }
    }
    else if(!auto_applied && !item->note)
      item->note = plan_parse_error
                     ? g_strdup_printf(_("the proposed plan could not be "
                                         "read: %s"), plan_parse_error)
                     : g_strdup(stats ? _("no change proposed")
                                      : _("image statistics unavailable"));

    if(!plan_applied && auto_applied)
    {
      item->applied = TRUE;
      item->snap_id = snap_id;
      item->history_end = history_end;
    }
    else if(plan_applied)
    {
      item->applied = TRUE;
      item->snap_id = snap_id;
      item->history_end = history_end;
    }

    if(plan) item->strong = _plan_has_strong_change(plan);
    item->low_confidence = g_strcmp0(source, "model") != 0;

    if(item->applied)
      batch->pretreated = g_list_prepend(batch->pretreated,
                                         GINT_TO_POINTER(imgid));

    dt_print(DT_DEBUG_AI,
             "[assistant] batch %d timings: total=%.3fs auto=%.3fs "
             "load=%.3fs stats=%.3fs llm=%.3fs parse=%.3fs apply=%.3fs "
             "src=%s applied=%d",
             imgid, (double)(g_get_monotonic_time() - item_started_us) / 1e6,
             auto_s, load_s, stats_s, llm_s, parse_s, apply_s, source,
             item->applied ? 1 : 0);

    item->outcome
      = item->applied ? DT_ASSISTANT_OUTCOME_APPLIED
      : (plan_apply_failed || !stats) ? DT_ASSISTANT_OUTCOME_FAILED
      : (plan_rejected || plan_parse_error) ? DT_ASSISTANT_OUTCOME_REJECTED
      : DT_ASSISTANT_OUTCOME_NO_CHANGE;
    const char *journal_reason
      = item->outcome == DT_ASSISTANT_OUTCOME_APPLIED ? NULL
      : (plan_apply_failed ? "apply_failed"
         : !stats ? "stats_unavailable"
         : (plan_rejected || plan_parse_error) ? "plan_rejected"
         : "no_change_proposed");
    const gboolean auto_only = auto_applied && !plan_applied;
    char *conditions = _journal_conditions(imgid);
    dt_assistant_journal_context_t ctx = _journal_ctx(
      "batch", batch->job ? batch->job->id : NULL, NULL, FALSE, conditions,
      "assistant", journal_reason);
    dt_assistant_journal_record_ex(
      imgid, auto_only ? "auto" : source, item->outcome,
      auto_only ? NULL : plan, &ctx, item->note,
      (double)(g_get_monotonic_time() - item_started_us) / 1e6, NULL);
    g_free(conditions);

    dt_assistant_plan_free(plan);
    g_free(plan_parse_error);
    g_free(stats);
    g_free(stats_error);
    dt_dev_cleanup(&dev);
    g_ptr_array_add(batch->results, item);
  }

  g_idle_add(_batch_done_idle, batch);
  return NULL;
}

static gpointer _series_thread(gpointer data)
{
  struct dt_assistant_batch_t *batch = data;
  const gboolean explicit_request = batch->request && batch->request[0];
  const char *request = explicit_request ? batch->request
                                         : _batch_default_request();
  const guint intent = batch->intent;
  gboolean vision_ok = batch->send_image;
  char *vision_error = NULL;

  if(vision_ok
     && !dt_assistant_model_supports_vision(&batch->config, &vision_error))
  {
    dt_print(DT_DEBUG_AI, "[assistant] series: vision unavailable: %s",
             vision_error ? vision_error : "unknown error");
    batch->send_image = FALSE;
    vision_ok = FALSE;
    _batch_disable_send_image(batch);
    g_free(vision_error);
    vision_error = NULL;
  }

  char *error = NULL;
  GPtrArray *items = dt_assistant_series_items_from_images(batch->images,
                                                           &error);
  if(!items)
  {
    dt_print(DT_DEBUG_AI, "[assistant] series: no items: %s",
             error ? error : "unknown error");
    g_free(error);
    g_idle_add(_batch_done_idle, batch);
    return NULL;
  }

  GPtrArray *groups = dt_assistant_series_group(items, &error);
  g_ptr_array_free(items, TRUE);
  if(!groups)
  {
    dt_print(DT_DEBUG_AI, "[assistant] series: grouping failed: %s",
             error ? error : "unknown error");
    g_free(error);
    g_idle_add(_batch_done_idle, batch);
    return NULL;
  }
  g_free(error);

  batch->groups = groups->len;
  if(!batch->job) batch->job = dt_assistant_job_new(batch->images);
  if(batch->job) dt_assistant_job_save(batch->job, NULL, NULL);

  for(guint g = 0; g < groups->len && !g_atomic_int_get(&batch->cancel); g++)
  {
    const dt_assistant_series_group_t *group
      = g_ptr_array_index(groups, g);
    const dt_imgid_t refid = group->reference;
    const char *job_id = batch->job ? batch->job->id : NULL;
    char *group_id = _journal_group_id(job_id, refid);

    char *base_json = NULL;
    char *refstats = NULL;
    const char *source = "none";
    int ref_snap = 0;
    int ref_hist = 0;
    gboolean ref_auto = FALSE;
    char *ref_current_json = NULL;

    if(dt_is_valid_imgid(refid))
    {
      char *auto_error = NULL;
      const guint auto_applied
        = dt_assistant_auto_apply_image(refid, &batch->auto_cfg, &ref_snap,
                                        &ref_hist, &auto_error);
      ref_auto = auto_applied > 0;
      if(auto_error)
      {
        dt_print(DT_DEBUG_AI, "[assistant] series %d: auto skipped: %s",
                 refid, auto_error);
        g_free(auto_error);
      }

      dt_develop_t refdev;
      dt_dev_init(&refdev, FALSE);
      dt_dev_load_image(&refdev, refid);
      dt_dev_pop_history_items_ext(&refdev, refdev.history_end);

      refstats = dt_assistant_stats_build(refid, batch->exposure_bias, NULL);
      if(vision_ok && refstats)
      {
        char *diagnosis = NULL;
        char *vision_plan_error = NULL;
        if(dt_assistant_vision_plan(&batch->config, refid, refstats, request,
                                    FALSE, FALSE, &batch->cancel, &base_json,
                                    &diagnosis, &vision_plan_error))
        {
          source = "model";
          if(diagnosis)
          {
            dt_print(DT_DEBUG_AI,
                     "[assistant] series group %u reference %d diagnosis: %s",
                     g + 1, refid, diagnosis);
            g_free(batch->diagnosis);
            batch->diagnosis = g_strdup(diagnosis);
            g_free(diagnosis);
          }
        }
        else
        {
          const gboolean rejected
            = dt_assistant_error_is_vision_rejected(vision_plan_error);
          dt_print(DT_DEBUG_AI,
                   "[assistant] series group %u reference %d: vision failed: %s",
                   g + 1, refid,
                   vision_plan_error ? vision_plan_error : "unknown error");
          g_free(vision_plan_error);
          if(rejected)
          {
            batch->send_image = FALSE;
            vision_ok = FALSE;
            _batch_disable_send_image(batch);
          }
        }
      }

      if(!base_json && refstats)
      {
        base_json = dt_assistant_candidates_json_for_dev(&refdev, refstats,
                                                         intent, NULL);
        if(base_json) source = "fast path";
      }

      // Optional group refinement: apply the group plan to the reference
      // provisionally, describe what remains, merge, then restore.
      if(base_json && batch->auto_refine && vision_ok
         && !g_atomic_int_get(&batch->cancel))
      {
        char *base_parse_error = NULL;
        dt_assistant_plan_t *base_plan
          = dt_assistant_plan_parse(base_json, &base_parse_error);
        if(!base_plan)
          dt_print(DT_DEBUG_AI,
                   "[assistant] series group %u: plan could not be parsed: "
                   "%s", g + 1,
                   base_parse_error ? base_parse_error : "invalid JSON");
        g_free(base_parse_error);
        if(base_plan && base_plan->changes->len > 0)
        {
          int prov_snap = 0;
          int prov_hist = 0;
          char *prov_error = NULL;
          if(dt_assistant_apply_plan_to_image(refid, base_plan, &prov_snap,
                                              &prov_hist, &prov_error))
          {
            char *provstats = dt_assistant_stats_build(
              refid, batch->exposure_bias, NULL);
            char *refine_json = NULL;
            char *refine_diagnosis = NULL;
            char *refine_error = NULL;
            if(provstats
               && dt_assistant_vision_plan(&batch->config, refid, provstats,
                                           request, TRUE, FALSE,
                                           &batch->cancel, &refine_json,
                                           &refine_diagnosis, &refine_error))
            {
              if(refine_diagnosis)
              {
                dt_print(DT_DEBUG_AI,
                         "[assistant] series group %u refine: %s",
                         g + 1, refine_diagnosis);
                g_free(refine_diagnosis);
              }

              char *delta_error = NULL;
              dt_assistant_plan_t *delta
                = dt_assistant_plan_parse(refine_json, &delta_error);
              if(!delta)
                dt_print(DT_DEBUG_AI,
                         "[assistant] series group %u: refinement plan could "
                         "not be parsed: %s", g + 1,
                         delta_error ? delta_error : "invalid JSON");
              g_free(delta_error);
              if(delta)
              {
                if(delta->changes->len > 0)
                {
                  dt_assistant_plan_t *merged
                    = dt_assistant_plan_copy(base_plan);
                  dt_assistant_plan_merge(merged, delta);
                  char *merged_json = dt_assistant_plan_to_json(merged);
                  if(merged_json)
                  {
                    g_free(base_json);
                    base_json = merged_json;
                    source = "model+refine";
                  }
                  dt_assistant_plan_free(merged);
                }
                else
                  dt_print(DT_DEBUG_AI,
                           "[assistant] series group %u: no further refinement",
                           g + 1);
                dt_assistant_plan_free(delta);
              }
              g_free(refine_json);
            }
            else
            {
              const gboolean rejected
                = dt_assistant_error_is_vision_rejected(refine_error);
              dt_print(DT_DEBUG_AI,
                       "[assistant] series group %u: refine failed: %s",
                       g + 1, refine_error ? refine_error : "unknown error");
              g_free(refine_error);
              if(rejected)
              {
                batch->send_image = FALSE;
                vision_ok = FALSE;
                _batch_disable_send_image(batch);
              }
            }
            g_free(provstats);

            char *revert_error = NULL;
            if(!dt_assistant_revert_image(refid, prov_snap, prov_hist,
                                          &revert_error))
            {
              dt_print(DT_DEBUG_AI,
                       "[assistant] series %d: could not restore provisional "
                       "plan: %s",
                       refid, revert_error ? revert_error : "unknown error");
              g_free(revert_error);
            }
          }
          else
          {
            dt_print(DT_DEBUG_AI,
                     "[assistant] series %d: provisional plan failed: %s",
                     refid, prov_error ? prov_error : "unknown error");
            g_free(prov_error);
          }
        }
        dt_assistant_plan_free(base_plan);
      }

      // The group plan holds absolute values computed on this reference. Keep
      // what each of them is relative to, so the plan can be read as an
      // offset on every other image instead of an absolute setting.
      if(base_json) ref_current_json = _plan_current_json(base_json, &refdev);

      dt_dev_cleanup(&refdev);
    }

    dt_print(DT_DEBUG_AI,
             "[assistant] series group %u/%u: %u image(s), reference %d, "
             "plan from %s",
             g + 1, groups->len, group->items->len, refid, source);
    if(base_json)
      dt_print(DT_DEBUG_AI, "[assistant] series group %u final plan: %s",
               g + 1, base_json);

    if(!base_json)
    {
      if(g_atomic_int_get(&batch->cancel))
      {
        g_free(refstats);
        g_free(group_id);
        break;
      }
      if(ref_auto)
      {
        char *revert_error = NULL;
        if(!dt_assistant_revert_image(refid, ref_snap, ref_hist,
                                      &revert_error))
          dt_print(DT_DEBUG_AI,
                   "[assistant] series %d: could not undo auto: %s", refid,
                   revert_error ? revert_error : "unknown error");
        g_free(revert_error);
      }
      for(guint i = 0; i < group->items->len; i++)
      {
        const dt_assistant_series_item_t *item
          = g_ptr_array_index(group->items, i);
        dt_assistant_batch_item_t *result
          = g_new0(dt_assistant_batch_item_t, 1);
        result->imgid = item->imgid;
        result->note = g_strdup(_("no group plan"));
        result->low_confidence = TRUE;
        result->outcome = DT_ASSISTANT_OUTCOME_FAILED;
        char *conditions = dt_assistant_series_condition_key_values(
          item->camera, item->lens, item->iso, item->luma_p50);
        dt_assistant_journal_context_t ctx = _journal_ctx(
          "group", job_id, group_id, item->imgid == refid, conditions,
          "assistant", "no_group_plan");
        dt_assistant_journal_record_ex(item->imgid, source,
                                       DT_ASSISTANT_OUTCOME_FAILED, NULL, &ctx,
                                       result->note, 0.0, NULL);
        g_free(conditions);
        g_ptr_array_add(batch->results, result);

        batch->current++;
        batch->current_imgid = item->imgid;
        g_idle_add(_batch_progress_idle, batch);
        if(batch->job)
        {
          dt_assistant_job_mark(batch->job, item->imgid,
                                DT_ASSISTANT_JOB_SKIPPED, _("no group plan"));
          dt_assistant_job_set_report(batch->job, item->imgid, "skipped",
                                      "no_group_plan");
        }
      }
      g_free(refstats);
      g_free(group_id);
      continue;
    }

    for(guint i = 0; i < group->items->len
                   && !g_atomic_int_get(&batch->cancel); i++)
    {
      const dt_assistant_series_item_t *item
        = g_ptr_array_index(group->items, i);
      const dt_imgid_t imgid = item->imgid;
      const gint64 item_started_us = g_get_monotonic_time();

      batch->current++;
      batch->current_imgid = imgid;
      g_idle_add(_batch_progress_idle, batch);

      dt_assistant_batch_item_t *result
        = g_new0(dt_assistant_batch_item_t, 1);
      result->imgid = imgid;

      int snap_id = 0;
      int history_end = 0;
      gboolean auto_applied = FALSE;
      if(imgid == refid)
      {
        snap_id = ref_snap;
        history_end = ref_hist;
        auto_applied = ref_auto;
      }
      else
      {
        char *auto_error = NULL;
        auto_applied
          = dt_assistant_auto_apply_image(imgid, &batch->auto_cfg, &snap_id,
                                          &history_end, &auto_error) > 0;
        if(auto_error)
        {
          dt_print(DT_DEBUG_AI, "[assistant] series %d: auto skipped: %s",
                   imgid, auto_error);
          g_free(auto_error);
        }
      }

      dt_develop_t dev;
      dt_dev_init(&dev, FALSE);
      dt_dev_load_image(&dev, imgid);
      dt_dev_pop_history_items_ext(&dev, dev.history_end);

      char *stats = dt_assistant_stats_build(imgid, batch->exposure_bias, NULL);
      char *plan_json = stats
                          ? dt_assistant_series_offset_json(base_json, stats,
                                                            refstats, NULL)
                          : NULL;
      // Read the group plan as an offset from the reference, then apply that
      // offset to this image's own values, so it keeps its own base.
      char *rebased_json = NULL;
      if(plan_json)
      {
        char *image_current_json = _plan_current_json(base_json, &dev);
        rebased_json = dt_assistant_series_rebase_json(
          plan_json, ref_current_json, image_current_json, NULL);
        g_free(image_current_json);
      }
      g_free(plan_json);
      dt_assistant_plan_t *plan
        = rebased_json ? dt_assistant_plan_parse(rebased_json, &result->note)
                       : NULL;
      if(plan) result->strong = _plan_has_strong_change(plan);
      result->low_confidence = g_strcmp0(source, "model") != 0;

      gboolean applied = FALSE;
      gboolean plan_applied = FALSE;
      gboolean skipped = FALSE;
      const char *outcome = NULL;
      const char *reason = NULL;
      if(plan)
      {
        dt_assistant_plan_sanitize(plan, NULL);
        if(intent) dt_assistant_plan_limit_to_intent(plan, intent, NULL);

        char *trim_note = NULL;
        if(dt_assistant_plan_trim_for_dev(&dev, plan, &trim_note) > 0)
          dt_print(DT_DEBUG_AI, "[assistant] series %d: trimmed plan: %s",
                   imgid, trim_note ? trim_note : "no detail");
        g_free(trim_note);
        dt_assistant_plan_clamp_values_for_dev(&dev, plan, NULL);

        char *validate_error = NULL;
        if(!dt_assistant_plan_validate_for_dev(&dev, plan, &validate_error))
        {
          result->note = validate_error ? validate_error
                                        : g_strdup(_("invalid group plan"));
          outcome = "rejected";
          reason = "plan_invalid";
        }
        else if(plan->changes->len == 0)
        {
          result->note = g_strdup(_("no change proposed"));
          skipped = TRUE;
          outcome = "no_change";
          reason = "no_change_proposed";
        }
        else
        {
          char *apply_error = NULL;
          if(dt_assistant_apply_plan_to_image(imgid, plan, &snap_id,
                                              &history_end, &apply_error))
          {
            result->applied = TRUE;
            result->snap_id = snap_id;
            result->history_end = history_end;
            applied = TRUE;
            plan_applied = TRUE;
            outcome = "applied";
          }
          else
          {
            result->note = apply_error ? apply_error
                                       : g_strdup(_("could not apply the plan"));
            outcome = "failed";
            reason = "apply_failed";
          }
        }
      }
      else
      {
        if(!result->note)
          result->note = g_strdup(stats ? _("could not build the plan")
                                        : _("image statistics unavailable"));
        outcome = "failed";
        reason = plan_json ? "plan_unreadable"
                           : (stats ? "no_plan" : "stats_unavailable");
      }

      // An auto 3DCF/AGX step is still a treatment and must be revertable.
      if(!applied && auto_applied)
      {
        result->applied = TRUE;
        result->snap_id = snap_id;
        result->history_end = history_end;
        applied = TRUE;
      }

      if(result->applied)
      {
        outcome = "applied";
        reason = NULL;
      }

      // Map the stable outcome code to the enum used by the end-of-batch
      // report, so the panel classifies failures without touching any
      // translated string.
      result->outcome
        = !g_strcmp0(outcome, "applied") ? DT_ASSISTANT_OUTCOME_APPLIED
        : !g_strcmp0(outcome, "failed") ? DT_ASSISTANT_OUTCOME_FAILED
        : !g_strcmp0(outcome, "rejected") ? DT_ASSISTANT_OUTCOME_REJECTED
        : DT_ASSISTANT_OUTCOME_NO_CHANGE;

      if(result->applied)
        batch->pretreated = g_list_prepend(batch->pretreated,
                                           GINT_TO_POINTER(imgid));

      const gboolean auto_only = auto_applied && !plan_applied;
      char *conditions = dt_assistant_series_condition_key_values(
        item->camera, item->lens, item->iso, item->luma_p50);
      dt_assistant_journal_context_t ctx = _journal_ctx(
        "group", job_id, group_id, imgid == refid, conditions, "assistant",
        reason);
      dt_assistant_journal_record_ex(
        imgid, auto_only ? "auto" : source, result->outcome,
        auto_only ? NULL : plan, &ctx, result->note,
        (double)(g_get_monotonic_time() - item_started_us) / 1e6, NULL);
      g_free(conditions);
      if(plan) dt_assistant_plan_free(plan);

      g_free(rebased_json);
      g_free(stats);
      dt_dev_cleanup(&dev);
      g_ptr_array_add(batch->results, result);

      if(batch->job)
        dt_assistant_job_mark(batch->job, imgid,
                              applied ? DT_ASSISTANT_JOB_DONE
                                      : (skipped ? DT_ASSISTANT_JOB_SKIPPED
                                                 : DT_ASSISTANT_JOB_FAILED),
                              result->note);
      if(batch->job)
        dt_assistant_job_set_flags(batch->job, imgid, result->strong,
                                   result->low_confidence);
      if(batch->job)
        dt_assistant_job_set_report(batch->job, imgid, outcome, reason);
      if(batch->job)
        dt_assistant_job_set_revert(batch->job, imgid,
                                    result->applied ? result->history_end
                                                    : -1,
                                    result->applied ? result->snap_id : 0);
      if(batch->job) dt_assistant_job_save(batch->job, NULL, NULL);
    }

    g_free(ref_current_json);
    g_free(base_json);
    g_free(refstats);
    g_free(group_id);
  }

  if(batch->job) dt_assistant_job_save(batch->job, NULL, NULL);
  g_ptr_array_free(groups, TRUE);
  g_idle_add(_batch_done_idle, batch);
  return NULL;
}

static void _resume_clear(dt_lib_ai_assistant_t *d)
{
  if(d->resume_job) dt_assistant_job_free(d->resume_job);
  d->resume_job = NULL;
  if(d->resume_button) gtk_widget_set_visible(d->resume_button, FALSE);
}

static void _start_series_batch(dt_lib_module_t *self, GList *images,
                                guint total, dt_assistant_job_t *job)
{
  dt_lib_ai_assistant_t *d = (dt_lib_ai_assistant_t *)self->data;

  struct dt_assistant_batch_t *batch = g_new0(struct dt_assistant_batch_t, 1);
  batch->panel = d;
  batch->images = images;
  batch->total = total;
  batch->series = TRUE;
  batch->job = job;  // NULL for a fresh run, the loaded job for a resume
  batch->request = g_strdup(gtk_entry_get_text(GTK_ENTRY(d->entry)));
  const gboolean explicit_request = batch->request && batch->request[0];
  const char *request = explicit_request ? batch->request
                                         : _batch_default_request();
  batch->intent = explicit_request ? dt_assistant_request_intent(request) : 0;
  batch->config = dt_assistant_config_load();
  batch->send_image = batch->config.send_image;
  batch->auto_refine
    = dt_conf_get_bool(DT_ASSISTANT_CONF_AUTO_REFINE) && batch->send_image;
  batch->exposure_bias
    = CLAMP(dt_conf_get_float(DT_ASSISTANT_CONF_EXPOSURE_BIAS), -2.0f, 2.0f);
  batch->auto_cfg.auto_3dcf = dt_conf_get_bool(DT_ASSISTANT_CONF_AUTO_3DCF);
  batch->auto_cfg.auto_3dcf_mode = _auto_3dcf_mode();
  batch->auto_cfg.auto_3dcf_look
    = dt_conf_get_bool(DT_ASSISTANT_CONF_AUTO_3DCF_LOOK);
  batch->auto_cfg.auto_3dcf_look_value
    = dt_conf_get_int(DT_ASSISTANT_CONF_AUTO_3DCF_LOOK_VALUE);
  batch->auto_cfg.auto_agx_levels
    = dt_conf_get_bool(DT_ASSISTANT_CONF_AUTO_AGX_LEVELS);
  batch->auto_cfg.auto_agx_pivot
    = dt_conf_get_bool(DT_ASSISTANT_CONF_AUTO_AGX_PIVOT);
  batch->results = g_ptr_array_new_with_free_func(_batch_item_free);
  batch->refs = 2;
  batch->started_us = g_get_monotonic_time();
  d->batch = batch;
  _set_status(d, job ? _("resuming the interrupted group batch…")
                     : _("starting group pre-processing…"));
  _update_buttons(d);
  GThread *thread = g_thread_new("ai-assistant-series", _series_thread, batch);
  g_thread_unref(thread);
}

static void _series_clicked(GtkButton *button, gpointer user_data)
{
  (void)button;
  dt_lib_module_t *self = (dt_lib_module_t *)user_data;
  dt_lib_ai_assistant_t *d = (dt_lib_ai_assistant_t *)self->data;
  if(!dt_assistant_is_enabled())
  {
    _set_status(d, _("the assistant is disabled."));
    return;
  }
  if(!dt_conf_get_bool(DT_ASSISTANT_CONF_BATCH_ENABLED)) return;
  if(d->batch || d->busy || d->pending) return;
  if(dt_view_get_current() != DT_VIEW_LIGHTTABLE) return;

  GList *selection = dt_selection_get_list(darktable.selection, TRUE, TRUE);
  if(!selection)
  {
    _log_append(d, _("No images selected."));
    return;
  }

  const guint selected = g_list_length(selection);
  const int configured_max = dt_conf_get_int(DT_ASSISTANT_CONF_BATCH_MAX);
  const guint max_images = (guint)CLAMP(configured_max, 1, 1000);
  GList *images = NULL;
  guint total = 0;
  for(GList *l = selection; l && total < max_images; l = g_list_next(l))
  {
    images = g_list_append(images, l->data);
    total++;
  }
  g_list_free(selection);
  if(!images) return;

  if(total < selected)
  {
    char *line = g_strdup_printf(
      _("%u images selected; only the first %u will be processed."), selected,
      total);
    _log_append(d, line);
    g_free(line);
  }

  _resume_clear(d);
  _start_series_batch(self, images, total, NULL);
}

static void _resume_set_button(dt_lib_ai_assistant_t *d)
{
  if(!d->resume_button) return;
  if(!d->resume_job)
  {
    gtk_widget_set_visible(d->resume_button, FALSE);
    return;
  }
  guint done = 0, total = 0;
  dt_assistant_job_progress(d->resume_job, &done, &total);
  char *label = g_strdup_printf(_("Resume (%u/%u)"), done, total);
  gtk_button_set_label(GTK_BUTTON(d->resume_button), label);
  g_free(label);
  gtk_widget_set_visible(d->resume_button, TRUE);
}

static void _resume_clicked(GtkButton *button, gpointer user_data)
{
  (void)button;
  dt_lib_module_t *self = (dt_lib_module_t *)user_data;
  dt_lib_ai_assistant_t *d = (dt_lib_ai_assistant_t *)self->data;
  if(!d->resume_job) return;
  if(!dt_assistant_is_enabled())
  {
    _set_status(d, _("the assistant is disabled."));
    return;
  }
  if(!dt_conf_get_bool(DT_ASSISTANT_CONF_BATCH_ENABLED)) return;
  if(d->batch || d->busy || d->pending) return;
  if(dt_view_get_current() != DT_VIEW_LIGHTTABLE) return;

  GList *images = NULL;
  guint total = 0;
  for(guint i = 0; i < d->resume_job->items->len; i++)
  {
    const dt_assistant_job_item_t *item
      = g_ptr_array_index(d->resume_job->items, i);
    if(item->state == DT_ASSISTANT_JOB_PENDING && dt_image_exists(item->imgid))
    {
      images = g_list_append(images, GINT_TO_POINTER(item->imgid));
      total++;
    }
  }
  if(!images)
  {
    _resume_clear(d);
    _set_status(d, _("Nothing left to resume in the last batch."));
    return;
  }

  dt_assistant_job_t *job = d->resume_job;
  d->resume_job = NULL;
  if(d->resume_button) gtk_widget_set_visible(d->resume_button, FALSE);
  _start_series_batch(self, images, total, job);
}

// Loads the newest job file at panel start. Images already done are skipped,
// failed images are queued again, and removed images are marked skipped so the
// progress counters stay truthful.
static void _resume_probe(dt_lib_ai_assistant_t *d)
{
  if(d->resume_job) return;
  char *path = dt_assistant_job_latest_path();
  if(!path) return;

  char *error = NULL;
  dt_assistant_job_t *job = dt_assistant_job_load(path, &error);
  if(!job)
  {
    dt_print(DT_DEBUG_AI, "[assistant] resume: %s: %s", path,
             error ? error : "unreadable job");
    g_free(error);
    g_free(path);
    return;
  }
  g_free(path);
  error = NULL;

  for(guint i = 0; i < job->items->len; i++)
  {
    const dt_assistant_job_item_t *item = g_ptr_array_index(job->items, i);
    if(item->state == DT_ASSISTANT_JOB_FAILED)
    {
      dt_assistant_job_mark(job, item->imgid, DT_ASSISTANT_JOB_PENDING, NULL);
      dt_assistant_job_set_report(job, item->imgid, NULL, NULL);
    }
    else if(item->state == DT_ASSISTANT_JOB_PENDING
            && !dt_image_exists(item->imgid))
    {
      dt_assistant_job_mark(job, item->imgid, DT_ASSISTANT_JOB_SKIPPED,
                            _("image no longer in the library"));
      dt_assistant_job_set_report(job, item->imgid, "skipped", "image_missing");
    }
  }

  GList *pending = dt_assistant_job_pending_images(job);
  const guint remaining = g_list_length(pending);
  g_list_free(pending);

  // An interrupted batch may already have applied images before the stop.
  // Their in-memory snapshots are gone after a restart, but the job records
  // the pre-apply history length, so "Revert last batch" can still undo them
  // by truncating the history. Only rebuild this for an interrupted job (there
  // is still work to resume): a fully finished batch keeps its same-session
  // revert, and reviving an old revert days later could discard edits made
  // since.
  if(remaining > 0 && d->batch_revert && d->batch_revert->len == 0)
  {
    guint revertable = 0;
    for(guint i = 0; i < job->items->len; i++)
    {
      const dt_assistant_job_item_t *item = g_ptr_array_index(job->items, i);
      if(!item->outcome || g_strcmp0(item->outcome, "applied") != 0) continue;
      if(item->history_end < 0) continue;
      dt_assistant_batch_item_t *entry
        = g_new0(dt_assistant_batch_item_t, 1);
      entry->imgid = item->imgid;
      entry->applied = TRUE;
      entry->history_end = item->history_end;
      entry->snap_id = 0;  // the memory snapshot did not survive the restart
      g_ptr_array_add(d->batch_revert, entry);
      revertable++;
    }
    if(revertable > 0)
    {
      char *revert_line = g_strdup_printf(
        _("%u applied image(s) from the interrupted batch can be reverted."),
        revertable);
      _log_append(d, revert_line);
      g_free(revert_line);
    }
  }

  if(remaining == 0)
  {
    dt_assistant_job_free(job);
    return;
  }

  dt_assistant_job_save(job, job->path, NULL);
  d->resume_job = job;
  _resume_set_button(d);
  char *line = g_strdup_printf(
    _("The last group batch was interrupted; %u image(s) can be resumed."),
    remaining);
  _log_append(d, line);
  g_free(line);
}

static void _batch_clicked(GtkButton *button, gpointer user_data)
{
  (void)button;
  dt_lib_module_t *self = (dt_lib_module_t *)user_data;
  dt_lib_ai_assistant_t *d = (dt_lib_ai_assistant_t *)self->data;
  if(!dt_assistant_is_enabled())
  {
    _set_status(d, _("the assistant is disabled."));
    return;
  }
  if(d->batch || d->busy || d->pending) return;
  if(dt_view_get_current() != DT_VIEW_LIGHTTABLE) return;

  GList *selection = dt_selection_get_list(darktable.selection, TRUE, TRUE);
  if(!selection)
  {
    _log_append(d, _("No images selected."));
    return;
  }

  const guint selected = g_list_length(selection);
  const int configured_max = dt_conf_get_int(DT_ASSISTANT_CONF_BATCH_MAX);
  const guint max_images = (guint)CLAMP(configured_max, 1, 1000);
  GList *images = NULL;
  guint total = 0;
  for(GList *l = selection; l && total < max_images; l = g_list_next(l))
  {
    images = g_list_append(images, l->data);
    total++;
  }
  g_list_free(selection);
  if(!images) return;

  if(total < selected)
  {
    char *line = g_strdup_printf(
      _("%u images selected; only the first %u will be processed."), selected,
      total);
    _log_append(d, line);
    g_free(line);
  }

  struct dt_assistant_batch_t *batch = g_new0(struct dt_assistant_batch_t, 1);
  batch->panel = d;
  batch->images = images;
  batch->total = total;
  batch->request = g_strdup(gtk_entry_get_text(GTK_ENTRY(d->entry)));
  const gboolean explicit_request = batch->request && batch->request[0];
  const char *request = explicit_request ? batch->request : _batch_default_request();
  batch->intent = explicit_request ? dt_assistant_request_intent(request) : 0;
  batch->config = dt_assistant_config_load();
  batch->send_image = batch->config.send_image;
  batch->auto_refine
    = dt_conf_get_bool(DT_ASSISTANT_CONF_AUTO_REFINE) && batch->send_image;
  batch->exposure_bias
    = CLAMP(dt_conf_get_float(DT_ASSISTANT_CONF_EXPOSURE_BIAS), -2.0f, 2.0f);
  batch->auto_cfg.auto_3dcf = dt_conf_get_bool(DT_ASSISTANT_CONF_AUTO_3DCF);
  batch->auto_cfg.auto_3dcf_mode = _auto_3dcf_mode();
  batch->auto_cfg.auto_3dcf_look
    = dt_conf_get_bool(DT_ASSISTANT_CONF_AUTO_3DCF_LOOK);
  batch->auto_cfg.auto_3dcf_look_value
    = dt_conf_get_int(DT_ASSISTANT_CONF_AUTO_3DCF_LOOK_VALUE);
  batch->auto_cfg.auto_agx_levels
    = dt_conf_get_bool(DT_ASSISTANT_CONF_AUTO_AGX_LEVELS);
  batch->auto_cfg.auto_agx_pivot
    = dt_conf_get_bool(DT_ASSISTANT_CONF_AUTO_AGX_PIVOT);
  batch->results = g_ptr_array_new_with_free_func(_batch_item_free);
  batch->refs = 2;
  batch->started_us = g_get_monotonic_time();
  d->batch = batch;
  _set_status(d, _("Starting batch…"));
  _update_buttons(d);
  GThread *thread = g_thread_new("ai-assistant-batch", _batch_thread, batch);
  g_thread_unref(thread);
}

static void _batch_revert_clicked(GtkButton *button, gpointer user_data)
{
  (void)button;
  dt_lib_module_t *self = (dt_lib_module_t *)user_data;
  dt_lib_ai_assistant_t *d = (dt_lib_ai_assistant_t *)self->data;
  if(!d->batch_revert || d->batch_revert->len == 0) return;

  guint reverted = 0;
  for(gint i = (gint)d->batch_revert->len - 1; i >= 0; i--)
  {
    const dt_assistant_batch_item_t *item
      = g_ptr_array_index(d->batch_revert, i);
    // Durable entries loaded from a job carry snap_id = 0 (the memory
    // snapshot died with the previous process) but a valid history_end; the
    // revert call falls back to a truncation for those.
    if(!item->applied || (item->snap_id <= 0 && item->history_end < 0))
    {
      g_ptr_array_remove_index(d->batch_revert, i);
      continue;
    }
    char *error = NULL;
    if(dt_assistant_revert_image(item->imgid, item->snap_id,
                                 item->history_end, &error))
    {
      char *conditions = _journal_conditions(item->imgid);
      dt_assistant_journal_context_t ctx = _journal_ctx(
        "batch", NULL, NULL, FALSE, conditions, "user", NULL);
      dt_assistant_journal_record_ex(item->imgid, "batch revert",
                                     DT_ASSISTANT_OUTCOME_REVERTED, NULL, &ctx,
                                     NULL, 0.0, NULL);
      g_free(conditions);
      g_ptr_array_remove_index(d->batch_revert, i);
      reverted++;
    }
    else if(error)
    {
      _log_append(d, error);
      g_free(error);
    }
  }
  char *msg = g_strdup_printf(_("Batch reverted: %u image(s)."), reverted);
  _set_status(d, msg);
  _log_append(d, msg);
  g_free(msg);
  if(d->batch_revert->len > 0)
    _log_append(d, _("Some images could not be reverted; click Revert last "
                     "batch again to retry."));
  _update_buttons(d);
}

static void _settings_clicked(GtkButton *button, gpointer user_data)
{
  (void)button;
  (void)user_data;
  dt_gui_preferences_show_page("assistant");
}

static void _view_changed_callback(gpointer instance, dt_view_t *old_view,
                                   dt_view_t *new_view, gpointer user_data)
{
  (void)instance;
  (void)old_view;
  (void)new_view;
  dt_lib_module_t *self = (dt_lib_module_t *)user_data;
  dt_lib_ai_assistant_t *d = (dt_lib_ai_assistant_t *)self->data;
  if(!d) return;
  _update_3dcf_widgets(d);
  _update_agx_widgets(d);
  _update_buttons(d);
  _update_idle_status(d);
  _update_panel_visibility(self, d);
}

static void _image_changed_callback(gpointer instance, gpointer user_data)
{
  (void)instance;
  dt_lib_module_t *self = (dt_lib_module_t *)user_data;
  dt_lib_ai_assistant_t *d = (dt_lib_ai_assistant_t *)self->data;

  _auto_3dcf_forget(d);
  _auto_agx_cancel(d);
  d->auto_agx_imgid = NO_IMGID;
  d->auto_agx_done_mask = 0;
  _abandon_pending(d);
  _journal_pending_plan_ignored(d, "image_changed");
  _clear_plan(d);
  if(d->revert)
  {
    dt_assistant_revert_free(d->revert);
    d->revert = NULL;
  }
  if(d->apply_session)
  {
    dt_assistant_apply_session_free(d->apply_session);
    d->apply_session = NULL;
  }
  _update_3dcf_widgets(d);
  _update_agx_widgets(d);
  // The conversation refers to the previous photo's context: start fresh.
  _history_clear(d);
  _log_clear(d);
  _update_buttons(d);
  _update_idle_status(d);
}

static void _history_changed_callback(gpointer instance, gpointer user_data)
{
  (void)instance;
  dt_lib_module_t *self = (dt_lib_module_t *)user_data;
  dt_lib_ai_assistant_t *d = (dt_lib_ai_assistant_t *)self->data;
  _update_3dcf_widgets(d);
  _update_agx_widgets(d);
}

static void _update_send_image_widget(dt_lib_ai_assistant_t *d)
{
  dt_assistant_config_t config = dt_assistant_config_load();
  d->send_image_available = TRUE;
  gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(d->send_image),
                               config.send_image);
  gtk_widget_set_sensitive(d->send_image, !d->batch);
  gtk_widget_set_tooltip_text(
    d->send_image,
    _("Use a vision model: send a 1280 px JPEG preview of the current "
      "render. The model describes the scene and a local mapper turns that "
      "diagnosis into a bounded plan. When off, only the local fast path is "
      "used. The preview has no metadata and goes only to the configured "
      "local endpoint."));
  dt_assistant_config_clear(&config);
}

static void _new_chat_clicked(GtkButton *button, gpointer user_data)
{
  (void)button;
  dt_lib_module_t *self = (dt_lib_module_t *)user_data;
  dt_lib_ai_assistant_t *d = (dt_lib_ai_assistant_t *)self->data;

  if(d->busy) return;
  _history_clear(d);
  _log_clear(d);
  _set_diagnosis(d, NULL);
  _set_status(d, _("New conversation."));
  _update_buttons(d);
}

static void _send_image_toggled(GtkToggleButton *button, gpointer user_data)
{
  dt_lib_module_t *self = (dt_lib_module_t *)user_data;
  dt_lib_ai_assistant_t *d = self ? (dt_lib_ai_assistant_t *)self->data : NULL;
  dt_conf_set_bool(DT_ASSISTANT_CONF_SEND_IMAGE,
                   gtk_toggle_button_get_active(button));
  if(d) _update_buttons(d);
}

static void _autoapply_toggled(GtkToggleButton *button, gpointer user_data)
{
  (void)user_data;
  dt_conf_set_bool(DT_ASSISTANT_CONF_AUTOAPPLY,
                   gtk_toggle_button_get_active(button));
}

static void _auto_refine_toggled(GtkToggleButton *button, gpointer user_data)
{
  (void)user_data;
  dt_conf_set_bool(DT_ASSISTANT_CONF_AUTO_REFINE,
                   gtk_toggle_button_get_active(button));
}

static void _auto_3dcf_toggled(GtkToggleButton *button, gpointer user_data)
{
  (void)user_data;
  dt_conf_set_bool(DT_ASSISTANT_CONF_AUTO_3DCF,
                   gtk_toggle_button_get_active(button));
}

static void _auto_3dcf_mode_changed(GtkComboBox *combo, gpointer user_data)
{
  (void)user_data;
  static const char *const modes[] = { "contrasty", "neutral", "soft" };
  const int index = gtk_combo_box_get_active(combo);
  dt_conf_set_string(DT_ASSISTANT_CONF_AUTO_3DCF_MODE,
                     modes[CLAMP(index, 0, 2)]);
}

static void _populate_3dcf_look_combo(dt_lib_ai_assistant_t *d)
{
  if(!d->auto_3dcf_look_combo) return;

  dt_iop_module_so_t *so = dt_iop_get_module_so("3dcf");
  dt_introspection_field_t *field
    = (so && so->get_f) ? so->get_f("color_look") : NULL;
  if(!field || field->header.type != DT_INTROSPECTION_TYPE_ENUM)
  {
    gtk_widget_set_visible(d->auto_3dcf_look, FALSE);
    gtk_widget_set_visible(d->auto_3dcf_look_combo, FALSE);
    return;
  }

  for(dt_introspection_type_enum_tuple_t *it = field->Enum.values;
      it->name; it++)
  {
    char id[16];
    snprintf(id, sizeof(id), "%d", it->value);
    const char *label = (it->description && it->description[0])
                          ? _(it->description) : it->name;
    gtk_combo_box_text_append(GTK_COMBO_BOX_TEXT(d->auto_3dcf_look_combo),
                              id, label);
  }

  char id[16];
  snprintf(id, sizeof(id), "%d",
           dt_conf_get_int(DT_ASSISTANT_CONF_AUTO_3DCF_LOOK_VALUE));
  if(!gtk_combo_box_set_active_id(GTK_COMBO_BOX(d->auto_3dcf_look_combo), id))
    gtk_combo_box_set_active(GTK_COMBO_BOX(d->auto_3dcf_look_combo), 1);
}

static void _auto_3dcf_look_toggled(GtkToggleButton *button, gpointer user_data)
{
  (void)user_data;
  dt_conf_set_bool(DT_ASSISTANT_CONF_AUTO_3DCF_LOOK,
                   gtk_toggle_button_get_active(button));
}

static void _auto_3dcf_look_changed(GtkComboBox *combo, gpointer user_data)
{
  (void)user_data;
  const char *id = gtk_combo_box_get_active_id(combo);
  if(id)
    dt_conf_set_int(DT_ASSISTANT_CONF_AUTO_3DCF_LOOK_VALUE,
                    (int)g_ascii_strtoll(id, NULL, 10));
}

static void _update_3dcf_widgets(dt_lib_ai_assistant_t *d)
{
  const gboolean visible = _auto_3dcf_visible();
  if(d->auto_3dcf_box) gtk_widget_set_visible(d->auto_3dcf_box, visible);
}

static void _auto_agx_levels_toggled(GtkToggleButton *button,
                                     gpointer user_data)
{
  dt_lib_module_t *self = (dt_lib_module_t *)user_data;
  dt_lib_ai_assistant_t *d = (dt_lib_ai_assistant_t *)self->data;
  dt_conf_set_bool(DT_ASSISTANT_CONF_AUTO_AGX_LEVELS,
                   gtk_toggle_button_get_active(button));
  if(d) d->auto_agx_done_mask &= ~1u;
}

static void _auto_agx_pivot_toggled(GtkToggleButton *button,
                                    gpointer user_data)
{
  dt_lib_module_t *self = (dt_lib_module_t *)user_data;
  dt_lib_ai_assistant_t *d = (dt_lib_ai_assistant_t *)self->data;
  dt_conf_set_bool(DT_ASSISTANT_CONF_AUTO_AGX_PIVOT,
                   gtk_toggle_button_get_active(button));
  if(d) d->auto_agx_done_mask &= ~2u;
}

static void _update_agx_widgets(dt_lib_ai_assistant_t *d)
{
  const gboolean visible = _auto_agx_visible();
  if(d->auto_agx_levels) gtk_widget_set_visible(d->auto_agx_levels, visible);
  if(d->auto_agx_pivot) gtk_widget_set_visible(d->auto_agx_pivot, visible);
}

static void _update_panel_visibility(dt_lib_module_t *self,
                                     dt_lib_ai_assistant_t *d)
{
  if(!self || !d) return;
  GtkWidget *panel = self->expander ? self->expander : self->widget;
  if(!panel) return;

  const gboolean darkroom = dt_view_get_current() == DT_VIEW_DARKROOM;
  const gboolean allowed
    = dt_assistant_is_enabled()
      && (!darkroom
          || dt_conf_get_bool(DT_ASSISTANT_CONF_DARKROOM_ENABLED));
  if(allowed)
    gtk_widget_show(panel);
  else
    gtk_widget_hide(panel);
}

static void _send_image_prefs_changed(gpointer instance, dt_lib_module_t *self)
{
  (void)instance;
  dt_lib_ai_assistant_t *d = (dt_lib_ai_assistant_t *)self->data;
  if(!d) return;

  if(!dt_assistant_is_enabled())
  {
    if(d->batch) g_atomic_int_set(&d->batch->cancel, 1);
    if(d->auto_agx_running) _auto_agx_cancel(d);
    _abandon_pending(d);
    _update_panel_visibility(self, d);
    return;
  }

  _update_panel_visibility(self, d);

  _update_send_image_widget(d);
  _update_3dcf_widgets(d);
  _update_agx_widgets(d);
  _update_buttons(d);
}

void gui_init(dt_lib_module_t *self)
{
  if(!dt_assistant_is_enabled()) return;

  dt_lib_ai_assistant_t *d = g_new0(dt_lib_ai_assistant_t, 1);
  self->data = d;
  _history_clear(d);
  d->batch_revert = g_ptr_array_new_with_free_func(_batch_item_free);

  GtkWidget *box = dt_gui_vbox();
  self->widget = box;

  d->status = gtk_label_new("");
  gtk_label_set_line_wrap(GTK_LABEL(d->status), TRUE);
  gtk_label_set_max_width_chars(GTK_LABEL(d->status), 40);
  gtk_label_set_xalign(GTK_LABEL(d->status), 0.0f);
  dt_gui_box_add(box, d->status);

  d->diagnosis = gtk_label_new("");
  gtk_label_set_line_wrap(GTK_LABEL(d->diagnosis), TRUE);
  gtk_label_set_max_width_chars(GTK_LABEL(d->diagnosis), 40);
  gtk_label_set_xalign(GTK_LABEL(d->diagnosis), 0.0f);
  gtk_label_set_selectable(GTK_LABEL(d->diagnosis), TRUE);
  gtk_widget_set_no_show_all(d->diagnosis, TRUE);
  gtk_widget_set_visible(d->diagnosis, FALSE);
  dt_gui_box_add(box, d->diagnosis);

  d->log_text = g_string_new(NULL);
  d->log_label = gtk_label_new("");
  gtk_label_set_line_wrap(GTK_LABEL(d->log_label), TRUE);
  gtk_label_set_max_width_chars(GTK_LABEL(d->log_label), 40);
  gtk_label_set_xalign(GTK_LABEL(d->log_label), 0.0f);
  gtk_label_set_yalign(GTK_LABEL(d->log_label), 0.0f);
  gtk_label_set_selectable(GTK_LABEL(d->log_label), TRUE);
  dt_gui_box_add(box, d->log_label);

  d->plan_grid = gtk_grid_new();
  gtk_grid_set_row_spacing(GTK_GRID(d->plan_grid), DT_PIXEL_APPLY_DPI(2));
  gtk_grid_set_column_spacing(GTK_GRID(d->plan_grid), DT_PIXEL_APPLY_DPI(6));
  dt_gui_box_add(box, d->plan_grid);
  d->plan_checks = g_ptr_array_new();

  GtkWidget *buttons = dt_gui_hbox();
  d->analyze_button = gtk_button_new_with_label(_("Analyze"));
  d->apply_button = gtk_button_new_with_label(_("Apply"));
  d->revert_button = gtk_button_new_with_label(_("Revert"));
  d->stop_button = gtk_button_new_with_label(_("Stop"));
  d->settings_button = gtk_button_new_with_label(_("Settings"));
  d->new_chat_button = gtk_button_new_with_label(_("New chat"));
  gtk_widget_set_tooltip_text(
    d->new_chat_button,
    _("Forget the previous exchanges and start a fresh conversation."));
  dt_gui_box_add(buttons, d->analyze_button, d->apply_button,
                 d->revert_button, d->stop_button, d->new_chat_button);
  dt_gui_box_add(box, buttons);

  GtkWidget *chat_box = dt_gui_hbox();
  d->entry = gtk_entry_new();
  gtk_widget_set_hexpand(d->entry, TRUE);
  gtk_entry_set_placeholder_text(GTK_ENTRY(d->entry),
                                 _("Ask for a first-pass adjustment…"));
  d->send_button = gtk_button_new_with_label(_("Send"));
  dt_gui_box_add(chat_box, d->entry, d->send_button);
  dt_gui_box_add(box, chat_box);

  d->send_image = gtk_check_button_new_with_label(_("send preview image"));
  dt_gui_box_add(box, d->send_image);

  d->autoapply = gtk_check_button_new_with_label(_("autoapply plans"));
  gtk_widget_set_tooltip_text(
    d->autoapply,
    _("Apply each valid plan immediately. The first plan and its refinement "
      "become separate history steps sharing one Revert."));
  gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(d->autoapply),
                               dt_conf_get_bool(DT_ASSISTANT_CONF_AUTOAPPLY));
  g_signal_connect(d->autoapply, "toggled", G_CALLBACK(_autoapply_toggled), self);
  dt_gui_box_add(box, d->autoapply);

  d->auto_refine = gtk_check_button_new_with_label(_("auto-refine plans"));
  gtk_widget_set_tooltip_text(
    d->auto_refine,
    _("Run a second diagnosis on the provisional preview and keep the first "
      "plan if nothing remains. Requires the preview image."));
  gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(d->auto_refine),
                               dt_conf_get_bool(DT_ASSISTANT_CONF_AUTO_REFINE));
  g_signal_connect(d->auto_refine, "toggled",
                   G_CALLBACK(_auto_refine_toggled), self);
  dt_gui_box_add(box, d->auto_refine);

  d->auto_3dcf_box = dt_gui_vbox();
  GtkWidget *auto_3dcf_row = dt_gui_hbox();
  d->auto_3dcf
    = gtk_check_button_new_with_label(_("auto-adjust 3DCF before preview"));
  gtk_widget_set_tooltip_text(
    d->auto_3dcf,
    _("Apply 3DCF's automatic tone adjustment once per image, before the "
      "preview and statistics are sent to the assistant. In the lighttable "
      "batch it runs on every selected image that has 3DCF enabled."));
  gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(d->auto_3dcf),
                               dt_conf_get_bool(DT_ASSISTANT_CONF_AUTO_3DCF));
  g_signal_connect(d->auto_3dcf, "toggled", G_CALLBACK(_auto_3dcf_toggled), self);
  dt_gui_box_add(auto_3dcf_row, d->auto_3dcf);

  d->auto_3dcf_mode = gtk_combo_box_text_new();
  gtk_combo_box_text_append_text(GTK_COMBO_BOX_TEXT(d->auto_3dcf_mode),
                                 _("contrasty"));
  gtk_combo_box_text_append_text(GTK_COMBO_BOX_TEXT(d->auto_3dcf_mode),
                                 _("neutral"));
  gtk_combo_box_text_append_text(GTK_COMBO_BOX_TEXT(d->auto_3dcf_mode),
                                 _("soft"));
  gtk_combo_box_set_active(GTK_COMBO_BOX(d->auto_3dcf_mode), _auto_3dcf_mode());
  g_signal_connect(d->auto_3dcf_mode, "changed",
                   G_CALLBACK(_auto_3dcf_mode_changed), self);
  dt_gui_box_add(auto_3dcf_row, d->auto_3dcf_mode);
  dt_gui_box_add(d->auto_3dcf_box, auto_3dcf_row);

  GtkWidget *auto_3dcf_look_row = dt_gui_hbox();
  d->auto_3dcf_look
    = gtk_check_button_new_with_label(_("auto 3DCF look"));
  gtk_widget_set_tooltip_text(
    d->auto_3dcf_look,
    _("apply the selected 3DCF color look once per image, before the preview "
      "and statistics are sent to the assistant. The module must be enabled. "
      "In the lighttable batch it runs on every selected image that has 3DCF "
      "enabled."));
  gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(d->auto_3dcf_look),
                               dt_conf_get_bool(DT_ASSISTANT_CONF_AUTO_3DCF_LOOK));
  g_signal_connect(d->auto_3dcf_look, "toggled",
                   G_CALLBACK(_auto_3dcf_look_toggled), self);
  dt_gui_box_add(auto_3dcf_look_row, d->auto_3dcf_look);

  d->auto_3dcf_look_combo = gtk_combo_box_text_new();
  _populate_3dcf_look_combo(d);
  g_signal_connect(d->auto_3dcf_look_combo, "changed",
                   G_CALLBACK(_auto_3dcf_look_changed), self);
  dt_gui_box_add(auto_3dcf_look_row, d->auto_3dcf_look_combo);
  dt_gui_box_add(d->auto_3dcf_box, auto_3dcf_look_row);
  dt_gui_box_add(box, d->auto_3dcf_box);

  GtkWidget *agx_auto_box = dt_gui_vbox();
  d->auto_agx_levels
    = gtk_check_button_new_with_label(_("AGX auto levels"));
  gtk_widget_set_tooltip_text(
    d->auto_agx_levels,
    _("Use AGX's 'read exposure from metadata and exposure module' action to "
      "set the black and white input levels before the preview. In the "
      "lighttable batch it runs on every selected image that has AGX enabled."));
  gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(d->auto_agx_levels),
                               dt_conf_get_bool(DT_ASSISTANT_CONF_AUTO_AGX_LEVELS));
  g_signal_connect(d->auto_agx_levels, "toggled",
                   G_CALLBACK(_auto_agx_levels_toggled), self);
  dt_gui_box_add(agx_auto_box, d->auto_agx_levels);

  d->auto_agx_pivot
    = gtk_check_button_new_with_label(_("AGX auto pivot target output"));
  gtk_widget_set_tooltip_text(
    d->auto_agx_pivot,
    _("Use AGX's pivot target output picker: set the pivot from the sampled "
      "or whole-image average luminance and adjust its output accordingly, "
      "without a separate pivot relative exposure step. In the lighttable "
      "batch it runs on every selected image that has AGX enabled."));
  gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(d->auto_agx_pivot),
                               dt_conf_get_bool(DT_ASSISTANT_CONF_AUTO_AGX_PIVOT));
  g_signal_connect(d->auto_agx_pivot, "toggled",
                   G_CALLBACK(_auto_agx_pivot_toggled), self);
  dt_gui_box_add(agx_auto_box, d->auto_agx_pivot);
  dt_gui_box_add(box, agx_auto_box);

  GtkWidget *batch_box = dt_gui_hbox();
  d->batch_box = batch_box;
  d->series_button = gtk_button_new_with_label(_("Group pre-processing"));
  gtk_widget_set_tooltip_text(
    d->series_button,
    _("Plan once per capture group, apply bounded per-image offsets, and tag "
      "the applied images with assistant|pretreated. The maximum number of "
      "images is set in Preferences > Assistant."));
  g_signal_connect(d->series_button, "clicked",
                   G_CALLBACK(_series_clicked), self);
  d->batch_button = gtk_button_new_with_label(_("Batch pre-processing"));
  gtk_widget_set_tooltip_text(
    d->batch_button,
    _("Pre-process the current lighttable selection. The maximum "
      "number of images per batch is set in Preferences > Assistant."));
  d->batch_revert_button = gtk_button_new_with_label(_("Revert"));
  d->batch_stop_button = gtk_button_new_with_label(_("Stop"));
  gtk_widget_set_tooltip_text(
    d->batch_stop_button,
    _("Stop the running batch. The image being processed finishes, then the "
      "remaining images are skipped; applied images stay revertable."));
  g_signal_connect(d->batch_button, "clicked", G_CALLBACK(_batch_clicked), self);
  g_signal_connect(d->batch_revert_button, "clicked",
                   G_CALLBACK(_batch_revert_clicked), self);
  g_signal_connect(d->batch_stop_button, "clicked",
                   G_CALLBACK(_stop_clicked), self);
  d->resume_button = gtk_button_new_with_label(_("Resume"));
  gtk_widget_set_tooltip_text(
    d->resume_button,
    _("Resume the interrupted group batch: images already processed are "
      "skipped."));
  g_signal_connect(d->resume_button, "clicked",
                   G_CALLBACK(_resume_clicked), self);
  dt_gui_box_add(batch_box, d->resume_button, d->series_button, d->batch_button,
                 d->batch_revert_button, d->batch_stop_button);
  dt_gui_box_add(box, batch_box);
  gtk_widget_set_visible(d->series_button,
                         dt_conf_get_bool(DT_ASSISTANT_CONF_BATCH_ENABLED));

  dt_gui_box_add(box, d->settings_button);

  g_signal_connect(d->analyze_button, "clicked", G_CALLBACK(_analyze_clicked), self);
  g_signal_connect(d->send_button, "clicked", G_CALLBACK(_send_clicked), self);
  g_signal_connect(d->entry, "activate", G_CALLBACK(_entry_activated), self);
  g_signal_connect(d->apply_button, "clicked", G_CALLBACK(_apply_clicked), self);
  g_signal_connect(d->revert_button, "clicked", G_CALLBACK(_revert_clicked), self);
  g_signal_connect(d->stop_button, "clicked", G_CALLBACK(_stop_clicked), self);
  g_signal_connect(d->settings_button, "clicked", G_CALLBACK(_settings_clicked), self);
  g_signal_connect(d->new_chat_button, "clicked", G_CALLBACK(_new_chat_clicked), self);
  g_signal_connect(d->send_image, "toggled", G_CALLBACK(_send_image_toggled), self);

  _update_send_image_widget(d);

  gtk_widget_show_all(self->widget);
  gtk_widget_set_no_show_all(self->widget, TRUE);

  DT_CONTROL_SIGNAL_HANDLE(DT_SIGNAL_DEVELOP_IMAGE_CHANGED, _image_changed_callback);
  DT_CONTROL_SIGNAL_HANDLE(DT_SIGNAL_DEVELOP_HISTORY_CHANGE, _history_changed_callback);
  DT_CONTROL_SIGNAL_HANDLE(DT_SIGNAL_PREFERENCES_CHANGE, _send_image_prefs_changed);
  DT_CONTROL_SIGNAL_HANDLE(DT_SIGNAL_VIEWMANAGER_VIEW_CHANGED, _view_changed_callback);

  _resume_probe(d);
  _update_3dcf_widgets(d);
  _update_agx_widgets(d);
  _update_buttons(d);
  _update_idle_status(d);
}

void gui_update(dt_lib_module_t *self)
{
  dt_lib_ai_assistant_t *d = (dt_lib_ai_assistant_t *)self->data;
  if(!d) return;

  _update_3dcf_widgets(d);
  _update_agx_widgets(d);
  _update_buttons(d);
  _update_idle_status(d);
}

void gui_cleanup(dt_lib_module_t *self)
{
  dt_lib_ai_assistant_t *d = (dt_lib_ai_assistant_t *)self->data;
  if(!d) return;

  _auto_3dcf_forget(d);
  _auto_agx_cancel(d);
  if(d->resume_job)
  {
    dt_assistant_job_free(d->resume_job);
    d->resume_job = NULL;
  }
  _abandon_pending(d);
  _clear_plan(d);
  if(d->revert)
  {
    dt_assistant_revert_free(d->revert);
    d->revert = NULL;
  }
  if(d->apply_session)
  {
    dt_assistant_apply_session_free(d->apply_session);
    d->apply_session = NULL;
  }

  if(d->batch)
  {
    d->batch->panel = NULL;
    g_atomic_int_set(&d->batch->cancel, 1);
    _batch_unref(d->batch);
    d->batch = NULL;
  }
  if(d->batch_revert) g_ptr_array_free(d->batch_revert, TRUE);

  if(d->history) g_ptr_array_free(d->history, TRUE);
  if(d->log_text) g_string_free(d->log_text, TRUE);
  if(d->plan_checks) g_ptr_array_free(d->plan_checks, FALSE);
  g_free(d);
  self->data = NULL;
}

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on

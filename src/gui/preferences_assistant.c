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

#include "gui/preferences_assistant.h"

#include "bauhaus/bauhaus.h"
#include "common/assistant/assistant_catalog.h"
#include "common/assistant/assistant_journal.h"
#include "common/assistant/assistant_provider.h"
#include "common/darktable.h"
#include "control/conf.h"
#include "develop/imageop.h"
#include "gui/gtk.h"

#include <gtk/gtk.h>
#include <string.h>

typedef struct _detect_ctx_t _detect_ctx_t;

typedef struct
{
  GtkWidget *dialog;
  GtkWidget *enable;
  GtkWidget *enable_note;
  GtkWidget *settings_box;
  GtkWidget *provider_note;
  GtkWidget *local_system;
  GtkWidget *endpoint;
  GtkWidget *model;
  GtkWidget *model_status;
  GtkWidget *detect;
  GtkWidget *send_image;
  GtkWidget *modules_view;
  GtkListStore *modules_store;
  GtkWidget *module_combo;
  GtkWidget *module_add;
  GtkWidget *module_remove;
  GtkWidget *module_reset;
  GtkWidget *modules_status;
  GtkWidget *exposure_bias;
  GtkWidget *batch_enabled;
  GtkWidget *darkroom_enabled;
  GtkWidget *tone_texture;
  GtkWidget *tone_mapper;
  GtkWidget *color;
  GtkWidget *detail;
  GtkWidget *verify;
  gboolean populating;
  gboolean detect_running;
  gboolean *restart_required;
  _detect_ctx_t *detect_ctx;
  GPtrArray *servers;
} dt_prefs_assistant_data_t;

struct _detect_ctx_t
{
  dt_prefs_assistant_data_t *data;
  gint refs;
  char *endpoint;
  char *previous_endpoint;
  gboolean verify;
  gboolean scan;
  GPtrArray *servers;
  gboolean cancelled;
  GPtrArray *models;
  char *error;
};

enum
{
  MOD_NAME,
  MOD_ROLE,
  MOD_OP,
  MOD_COLS
};

static void _ack_toggled(GtkToggleButton *button, gpointer user_data);
static void _add_warning_label(GtkWidget *box, const char *text);
static void _update_local_note(dt_prefs_assistant_data_t *data);

static GtkEntry *_model_entry(dt_prefs_assistant_data_t *data)
{
  return GTK_ENTRY(gtk_bin_get_child(GTK_BIN(data->model)));
}

static const char *_model_text(dt_prefs_assistant_data_t *data)
{
  return gtk_entry_get_text(_model_entry(data));
}

static void _set_model_text(dt_prefs_assistant_data_t *data, const char *text)
{
  data->populating = TRUE;
  gtk_entry_set_text(_model_entry(data), text ? text : "");
  data->populating = FALSE;
}

static gboolean _models_contain(GPtrArray *models, const char *name)
{
  if(!models || !name) return FALSE;
  for(guint i = 0; i < models->len; i++)
    if(!g_strcmp0(g_ptr_array_index(models, i), name)) return TRUE;
  return FALSE;
}

static gboolean _store_has_op(dt_prefs_assistant_data_t *data, const char *operation)
{
  GtkTreeIter iter;
  gboolean valid = gtk_tree_model_get_iter_first(GTK_TREE_MODEL(data->modules_store), &iter);
  while(valid)
  {
    char *row_op = NULL;
    gtk_tree_model_get(GTK_TREE_MODEL(data->modules_store), &iter, MOD_OP, &row_op, -1);
    const gboolean found = !g_strcmp0(row_op, operation);
    g_free(row_op);
    if(found) return TRUE;
    valid = gtk_tree_model_iter_next(GTK_TREE_MODEL(data->modules_store), &iter);
  }
  return FALSE;
}

static const char *_module_label(const dt_assistant_catalog_module_t *module)
{
  if(module)
  {
    dt_iop_module_so_t *so = dt_iop_get_module_so(module->operation);
    if(so)
    {
      const char *name = so->name();
      if(name && name[0]) return name;
    }
  }
  return module ? module->name : "";
}

static const dt_assistant_catalog_module_t *_catalog_by_name(const char *name)
{
  const GPtrArray *modules = dt_assistant_catalog_modules();
  for(guint i = 0; i < modules->len; i++)
  {
    dt_assistant_catalog_module_t *module = g_ptr_array_index(modules, i);
    if(!g_strcmp0(module->name, name)
       || !g_strcmp0(_module_label(module), name))
      return module;
  }
  return NULL;
}

static const char *_role_label(const char *role)
{
  if(!g_strcmp0(role, "tone")) return _("tone");
  if(!g_strcmp0(role, "color")) return _("color");
  if(!g_strcmp0(role, "detail")) return _("detail");
  if(!g_strcmp0(role, "tone_mapper")) return _("tone mapper");
  if(!g_strcmp0(role, "tone_texture")) return _("tone & texture");
  return role;
}

static void _refresh_available_modules(dt_prefs_assistant_data_t *data)
{
  gtk_combo_box_text_remove_all(GTK_COMBO_BOX_TEXT(data->module_combo));
  const GPtrArray *modules = dt_assistant_catalog_modules();
  int available = 0;
  for(guint i = 0; i < modules->len; i++)
  {
    dt_assistant_catalog_module_t *module = g_ptr_array_index(modules, i);
    if(_store_has_op(data, module->operation)) continue;
    gtk_combo_box_text_append_text(GTK_COMBO_BOX_TEXT(data->module_combo),
                                   _module_label(module));
    available++;
  }
  gtk_widget_set_sensitive(data->module_add, available > 0);
  if(available > 0)
    gtk_combo_box_set_active(GTK_COMBO_BOX(data->module_combo), 0);

  const int count = gtk_tree_model_iter_n_children(GTK_TREE_MODEL(data->modules_store), NULL);
  char *status = g_strdup_printf(_("%d module(s) allowed"), count);
  gtk_label_set_text(GTK_LABEL(data->modules_status), status);
  g_free(status);
}

static void _save_modules_from_store(dt_prefs_assistant_data_t *data)
{
  GString *list = g_string_new(NULL);
  GtkTreeIter iter;
  gboolean valid = gtk_tree_model_get_iter_first(GTK_TREE_MODEL(data->modules_store), &iter);
  while(valid)
  {
    char *op = NULL;
    gtk_tree_model_get(GTK_TREE_MODEL(data->modules_store), &iter, MOD_OP, &op, -1);
    if(op && op[0])
    {
      if(list->len > 0) g_string_append_c(list, '|');
      g_string_append(list, op);
    }
    g_free(op);
    valid = gtk_tree_model_iter_next(GTK_TREE_MODEL(data->modules_store), &iter);
  }
  dt_assistant_allowed_set_string(list->len > 0 ? list->str : "none");
  g_string_free(list, TRUE);
}

static void _populate_modules_store(dt_prefs_assistant_data_t *data)
{
  gtk_list_store_clear(data->modules_store);
  GPtrArray *ops = dt_assistant_allowed_ops();
  for(guint i = 0; i < ops->len; i++)
  {
    const char *op = g_ptr_array_index(ops, i);
    const dt_assistant_catalog_module_t *module = dt_assistant_catalog_get(op);
    if(!module) continue;
    GtkTreeIter iter;
    gtk_list_store_append(data->modules_store, &iter);
    gtk_list_store_set(data->modules_store, &iter,
                       MOD_NAME, _module_label(module),
                       MOD_ROLE, _role_label(module->role),
                       MOD_OP, module->operation,
                       -1);
  }
  g_ptr_array_free(ops, TRUE);
  _refresh_available_modules(data);
}

static void _add_module_clicked(GtkButton *button, gpointer user_data)
{
  (void)button;
  dt_prefs_assistant_data_t *data = user_data;
  char *name = gtk_combo_box_text_get_active_text(GTK_COMBO_BOX_TEXT(data->module_combo));
  if(!name) return;
  const dt_assistant_catalog_module_t *module = _catalog_by_name(name);
  g_free(name);
  if(!module || _store_has_op(data, module->operation)) return;

  GtkTreeIter iter;
  gtk_list_store_append(data->modules_store, &iter);
  gtk_list_store_set(data->modules_store, &iter,
                     MOD_NAME, _module_label(module),
                     MOD_ROLE, _role_label(module->role),
                     MOD_OP, module->operation,
                     -1);
  _save_modules_from_store(data);
  _refresh_available_modules(data);
}

static void _remove_module_clicked(GtkButton *button, gpointer user_data)
{
  (void)button;
  dt_prefs_assistant_data_t *data = user_data;
  GtkTreeSelection *selection = gtk_tree_view_get_selection(GTK_TREE_VIEW(data->modules_view));
  GtkTreeModel *model = NULL;
  GtkTreeIter iter;
  if(gtk_tree_selection_get_selected(selection, &model, &iter))
  {
    gtk_list_store_remove(data->modules_store, &iter);
    _save_modules_from_store(data);
    _refresh_available_modules(data);
  }
}

static void _reset_modules_clicked(GtkButton *button, gpointer user_data)
{
  (void)button;
  dt_prefs_assistant_data_t *data = user_data;
  char *defaults = dt_assistant_catalog_default_allowed();
  dt_assistant_allowed_set_string(defaults);
  g_free(defaults);
  _populate_modules_store(data);
}

static void _module_selection_changed(GtkTreeSelection *selection, gpointer user_data)
{
  dt_prefs_assistant_data_t *data = user_data;
  gtk_widget_set_sensitive(data->module_remove,
                           gtk_tree_selection_get_selected(selection, NULL, NULL));
}

typedef struct
{
  const char *conf_key;
  const char *const *values;
  int count;
} dt_role_pref_t;

static const char *const _tone_mapper_values[] = {
  "auto", "3dcf", "aces20", "agx", "filmicrgb", "sigmoid"
};
static const char *const _color_values[] = {
  "auto", "colorbalancergb", "colorharmonizer", "primaries"
};
static const char *const _detail_values[] = {
  "auto", "diffuse", "sharpen"
};

static const dt_role_pref_t _tone_mapper_pref = {
  DT_ASSISTANT_CONF_TONE_MAPPER, _tone_mapper_values, 6
};
static const dt_role_pref_t _color_pref = {
  DT_ASSISTANT_CONF_COLOR, _color_values, 4
};
static const dt_role_pref_t _detail_pref = {
  DT_ASSISTANT_CONF_DETAIL, _detail_values, 3
};

static void _role_pref_changed(GtkWidget *widget, gpointer user_data)
{
  const dt_role_pref_t *pref = user_data;
  int index = gtk_combo_box_get_active(GTK_COMBO_BOX(widget));
  if(index < 0 || index >= pref->count) index = 0;
  dt_conf_set_string(pref->conf_key, pref->values[index]);
}

static void _role_combo_set(GtkComboBoxText *combo,
                            const char *const *values,
                            int count,
                            const char *conf_key)
{
  const char *value = dt_conf_get_string_const(conf_key);
  int index = 0;
  for(int i = 0; i < count; i++)
  {
    if(!g_strcmp0(value, values[i]))
    {
      index = i;
      break;
    }
  }
  gtk_combo_box_set_active(GTK_COMBO_BOX(combo), index);
}

static void _exposure_bias_changed(GtkSpinButton *spin, gpointer user_data)
{
  (void)user_data;
  dt_conf_set_float(DT_ASSISTANT_CONF_EXPOSURE_BIAS,
                    gtk_spin_button_get_value(spin));
}

static void _tone_texture_changed(GtkWidget *widget, gpointer user_data)
{
  (void)user_data;
  const int index = gtk_combo_box_get_active(GTK_COMBO_BOX(widget));
  const char *value = index == 1 ? "toneequal" : index == 2 ? "auto" : "contrast";
  dt_conf_set_string(DT_ASSISTANT_CONF_TONE_TEXTURE, value);
}

static void _endpoint_changed(GtkEditable *editable, gpointer user_data)
{
  (void)editable;
  dt_prefs_assistant_data_t *data = (dt_prefs_assistant_data_t *)user_data;
  if(data->populating) return;
  dt_conf_set_string(DT_ASSISTANT_CONF_ENDPOINT,
                     gtk_entry_get_text(GTK_ENTRY(data->endpoint)));
  gtk_label_set_text(GTK_LABEL(data->model_status),
                     _("Endpoint changed. Click detect to list models, or type a model."));
}

static void _model_changed(GtkEditable *editable, gpointer user_data)
{
  (void)editable;
  dt_prefs_assistant_data_t *data = (dt_prefs_assistant_data_t *)user_data;
  if(data->populating) return;
  dt_conf_set_string(DT_ASSISTANT_CONF_MODEL, _model_text(data));
}

static void _update_local_note(dt_prefs_assistant_data_t *data)
{
  gtk_label_set_text(GTK_LABEL(data->provider_note),
                     _("Local model server only. Use Ollama, LM Studio, vLLM or "
                       "llama.cpp at a loopback or private LAN address; the "
                       "endpoint must end in /api/chat or /v1/chat/completions. "
                       "For vision, a small model such as gemma3:4b is "
                       "recommended and fits in about 6 GB of VRAM. Cloud models "
                       "are not listed and are rejected."));
}

static void _batch_max_changed(GtkSpinButton *spin, gpointer user_data)
{
  (void)user_data;
  dt_conf_set_int(DT_ASSISTANT_CONF_BATCH_MAX,
                  (int)gtk_spin_button_get_value(spin));
}

static void _batch_enabled_toggled(GtkToggleButton *button, gpointer user_data)
{
  (void)user_data;
  dt_conf_set_bool(DT_ASSISTANT_CONF_BATCH_ENABLED,
                   gtk_toggle_button_get_active(button));
}

static void _darkroom_enabled_toggled(GtkToggleButton *button,
                                      gpointer user_data)
{
  (void)user_data;
  dt_conf_set_bool(DT_ASSISTANT_CONF_DARKROOM_ENABLED,
                   gtk_toggle_button_get_active(button));
}

static void _send_image_toggled(GtkToggleButton *button, gpointer user_data)
{
  (void)user_data;
  dt_conf_set_bool(DT_ASSISTANT_CONF_SEND_IMAGE,
                   gtk_toggle_button_get_active(button));
}

static void _journal_toggled(GtkToggleButton *button, gpointer user_data)
{
  (void)user_data;
  dt_conf_set_bool(DT_ASSISTANT_CONF_JOURNAL,
                   gtk_toggle_button_get_active(button));
}

static void _journal_clear_clicked(GtkButton *button, gpointer user_data)
{
  (void)user_data;
  const guint removed = dt_assistant_journal_clear();
  char *label = g_strdup_printf(_("journal cleared (%u file(s))"), removed);
  gtk_button_set_label(button, label);
  g_free(label);
}

static void _detect_ctx_unref(_detect_ctx_t *ctx)
{
  if(!ctx) return;
  if(--ctx->refs > 0) return;
  if(ctx->models) g_ptr_array_free(ctx->models, TRUE);
  if(ctx->servers) g_ptr_array_free(ctx->servers, TRUE);
  g_free(ctx->error);
  g_free(ctx->endpoint);
  g_free(ctx->previous_endpoint);
  g_free(ctx);
}

static void _prefs_data_free(gpointer ptr)
{
  dt_prefs_assistant_data_t *data = ptr;
  if(data->detect_ctx)
  {
    data->detect_ctx->data = NULL;
    data->detect_ctx->cancelled = TRUE;
    data->detect_ctx = NULL;
  }
  g_free(data);
}

static void _apply_detected_models(dt_prefs_assistant_data_t *data,
                                   GPtrArray *models)
{
  char *current = g_strdup(_model_text(data));

  data->populating = TRUE;
  gtk_combo_box_text_remove_all(GTK_COMBO_BOX_TEXT(data->model));
  for(guint i = 0; i < models->len; i++)
    gtk_combo_box_text_append_text(GTK_COMBO_BOX_TEXT(data->model),
                                   (const char *)g_ptr_array_index(models, i));
  data->populating = FALSE;

  if(models->len == 0)
  {
    gtk_label_set_text(GTK_LABEL(data->model_status),
                       _("No local model returned by Ollama."));
  }
  else
  {
    const gboolean current_listed
      = current && current[0] && _models_contain(models, current);
    if(current && current[0] && !current_listed)
    {
      data->populating = TRUE;
      gtk_combo_box_text_append_text(GTK_COMBO_BOX_TEXT(data->model), current);
      data->populating = FALSE;
    }

    const char *chosen = current && current[0]
                           ? current
                           : (const char *)g_ptr_array_index(models, 0);
    _set_model_text(data, chosen);
    dt_conf_set_string(DT_ASSISTANT_CONF_MODEL, chosen);

    if(current && current[0] && !current_listed)
    {
      char *message
        = g_strdup_printf(_("Detected %u model(s). Kept current model '%s' "
                            "because it is not in the list."),
                          models->len, chosen);
      gtk_label_set_text(GTK_LABEL(data->model_status), message);
      g_free(message);
    }
    else
    {
      char *message = g_strdup_printf(_("Detected %u model(s). Selected '%s'."),
                                      models->len, chosen);
      gtk_label_set_text(GTK_LABEL(data->model_status), message);
      g_free(message);
    }
  }
  g_free(current);
}

static void _show_verify_result(dt_prefs_assistant_data_t *data,
                                const _detect_ctx_t *ctx,
                                const gboolean ok)
{
  GtkWidget *dlg
    = gtk_message_dialog_new(GTK_WINDOW(data->dialog),
                             GTK_DIALOG_MODAL | GTK_DIALOG_DESTROY_WITH_PARENT,
                             ok ? GTK_MESSAGE_INFO : GTK_MESSAGE_WARNING,
                             GTK_BUTTONS_OK,
                             "%s",
                             ok ? _("Configuration looks valid.\n"
                                    "Model listing succeeded.")
                                : (ctx->error ? ctx->error
                                              : _("Could not list models.")));
  gtk_dialog_run(GTK_DIALOG(dlg));
  gtk_widget_destroy(dlg);
}

static void _populate_local_systems(dt_prefs_assistant_data_t *data,
                                    const char *selected)
{
  if(!data->local_system) return;
  data->populating = TRUE;
  gtk_combo_box_text_remove_all(GTK_COMBO_BOX_TEXT(data->local_system));
  int active = -1;
  if(data->servers)
  {
    for(guint i = 0; i < data->servers->len; i++)
    {
      const dt_assistant_local_server_t *server
        = g_ptr_array_index(data->servers, i);
      gtk_combo_box_text_append_text(GTK_COMBO_BOX_TEXT(data->local_system),
                                     server->label);
      if(!g_strcmp0(server->endpoint, selected)) active = (int)i;
    }
  }
  gtk_combo_box_text_append_text(GTK_COMBO_BOX_TEXT(data->local_system),
                                 _("manual endpoint"));
  if(active < 0) active = data->servers ? (int)data->servers->len : 0;
  gtk_combo_box_set_active(GTK_COMBO_BOX(data->local_system), active);
  data->populating = FALSE;
}

static void _set_detection_busy(dt_prefs_assistant_data_t *data,
                                const gboolean busy)
{
  if(data->local_system) gtk_widget_set_sensitive(data->local_system, !busy);
  gtk_widget_set_sensitive(data->endpoint, !busy);
  gtk_widget_set_sensitive(data->model, !busy);
  gtk_widget_set_sensitive(data->detect, !busy);
  if(data->verify) gtk_widget_set_sensitive(data->verify, !busy);
}

static gboolean _model_query_done_idle(gpointer ptr)
{
  _detect_ctx_t *ctx = ptr;
  dt_prefs_assistant_data_t *data = ctx->data;
  const gboolean active = data && !ctx->cancelled && data->detect_ctx == ctx;
  if(active)
  {
    data->detect_ctx = NULL;
    data->detect_running = FALSE;
    if(ctx->scan)
    {
      if(data->servers) g_ptr_array_free(data->servers, TRUE);
      data->servers = ctx->servers;
      ctx->servers = NULL;
      _populate_local_systems(data, ctx->endpoint);
    }

    GPtrArray *models = ctx->models;
    ctx->models = NULL;

    if(models && g_strcmp0(ctx->previous_endpoint, ctx->endpoint))
      _set_model_text(data, "");

    if(models && ctx->endpoint
       && g_strcmp0(gtk_entry_get_text(GTK_ENTRY(data->endpoint)),
                    ctx->endpoint))
    {
      data->populating = TRUE;
      gtk_entry_set_text(GTK_ENTRY(data->endpoint), ctx->endpoint);
      data->populating = FALSE;
      dt_conf_set_string(DT_ASSISTANT_CONF_ENDPOINT, ctx->endpoint);
    }

    if(ctx->verify)
    {
      _show_verify_result(data, ctx, models != NULL);
      if(models) g_ptr_array_free(models, TRUE);
    }
    else if(models)
    {
      _apply_detected_models(data, models);
      g_ptr_array_free(models, TRUE);
    }
    else
      gtk_label_set_text(GTK_LABEL(data->model_status),
                         ctx->error ? ctx->error : _("Could not list models."));
  }
  else if(ctx->models)
    g_ptr_array_free(ctx->models, TRUE);

  if(data) _set_detection_busy(data, FALSE);
  _detect_ctx_unref(ctx);
  return G_SOURCE_REMOVE;
}

static gpointer _model_query_thread(gpointer ptr)
{
  _detect_ctx_t *ctx = ptr;

  if(ctx->scan)
    ctx->servers = dt_assistant_detect_local_servers(NULL);

  const char *target = ctx->endpoint;
  if(ctx->servers && ctx->servers->len)
  {
    gboolean matched = FALSE;
    for(guint i = 0; i < ctx->servers->len; i++)
    {
      const dt_assistant_local_server_t *server
        = g_ptr_array_index(ctx->servers, i);
      if(!g_strcmp0(server->endpoint, target))
      {
        matched = TRUE;
        break;
      }
    }
    if(!matched
       && (!target || !dt_assistant_endpoint_is_allowed(target)
           || !g_strcmp0(target, DT_ASSISTANT_DEFAULT_ENDPOINT)))
    {
      const dt_assistant_local_server_t *first
        = g_ptr_array_index(ctx->servers, 0);
      target = first->endpoint;
    }
  }

  if(!target || !dt_assistant_endpoint_is_allowed(target))
    target = DT_ASSISTANT_DEFAULT_ENDPOINT;

  ctx->models = dt_assistant_list_models(target, &ctx->error);
  if(ctx->models && g_strcmp0(ctx->endpoint, target))
  {
    char *resolved = g_strdup(target);
    g_free(ctx->endpoint);
    ctx->endpoint = resolved;
  }
  else if(ctx->servers && ctx->servers->len == 0)
  {
    g_free(ctx->error);
    ctx->error = g_strdup(_("No local model server found. Start Ollama, LM Studio, "
                            "vLLM or llama.cpp, then click detect again."));
  }

  g_idle_add(_model_query_done_idle, ctx);
  _detect_ctx_unref(ctx); // worker reference
  return NULL;
}

static void _start_model_query(dt_prefs_assistant_data_t *data,
                               const gboolean verify,
                               const gboolean scan)
{
  if(data->detect_running) return;
  if(!dt_assistant_is_enabled())
  {
    gtk_label_set_text(GTK_LABEL(data->model_status),
                       _("enable the assistant first."));
    return;
  }

  char *endpoint = g_strdup(gtk_entry_get_text(GTK_ENTRY(data->endpoint)));
  if(!dt_assistant_endpoint_is_allowed(endpoint))
  {
    g_free(endpoint);
    endpoint = g_strdup(DT_ASSISTANT_DEFAULT_ENDPOINT);
  }

  dt_assistant_config_t config = dt_assistant_config_load();
  g_free(config.endpoint);
  config.endpoint = g_strdup(endpoint);
  g_free(config.model);
  config.model = g_strdup(_model_text(data));

  char *reason = NULL;
  if(verify && !dt_assistant_config_is_ready(&config, &reason))
  {
    GtkWidget *dlg
      = gtk_message_dialog_new(GTK_WINDOW(data->dialog),
                               GTK_DIALOG_MODAL | GTK_DIALOG_DESTROY_WITH_PARENT,
                               GTK_MESSAGE_WARNING, GTK_BUTTONS_OK, "%s",
                               reason ? reason : _("Configuration is incomplete."));
    gtk_dialog_run(GTK_DIALOG(dlg));
    gtk_widget_destroy(dlg);
    g_free(reason);
    g_free(endpoint);
    dt_assistant_config_clear(&config);
    return;
  }
  g_free(reason);

  _detect_ctx_t *ctx = g_new0(_detect_ctx_t, 1);
  ctx->data = data;
  ctx->refs = 2;
  ctx->endpoint = endpoint;
  ctx->previous_endpoint
    = g_strdup(gtk_entry_get_text(GTK_ENTRY(data->endpoint)));
  ctx->verify = verify;
  ctx->scan = scan;
  dt_assistant_config_clear(&config);

  data->detect_ctx = ctx;
  data->detect_running = TRUE;
  gtk_label_set_text(GTK_LABEL(data->model_status),
                     verify ? _("Verifying configuration…")
                            : (scan ? _("Searching for local model servers…")
                                    : _("Detecting models…")));
  _set_detection_busy(data, TRUE);

  GThread *thread = g_thread_new("ai-assistant-models", _model_query_thread,
                                 ctx);
  g_thread_unref(thread);
}

static void _detect_clicked(GtkButton *button, gpointer user_data)
{
  (void)button;
  _start_model_query((dt_prefs_assistant_data_t *)user_data, FALSE, TRUE);
}

static void _local_system_changed(GtkComboBox *combo, gpointer user_data)
{
  dt_prefs_assistant_data_t *data = (dt_prefs_assistant_data_t *)user_data;
  if(data->populating) return;

  const int index = gtk_combo_box_get_active(combo);
  if(index < 0 || !data->servers || index >= (int)data->servers->len)
    return; // manual endpoint: let the user edit the entry

  const dt_assistant_local_server_t *server
    = g_ptr_array_index(data->servers, index);
  data->populating = TRUE;
  gtk_entry_set_text(GTK_ENTRY(data->endpoint), server->endpoint);
  _set_model_text(data, "");
  data->populating = FALSE;
  dt_conf_set_string(DT_ASSISTANT_CONF_ENDPOINT, server->endpoint);
  _start_model_query(data, FALSE, FALSE);
}

static void _verify_clicked(GtkButton *button, gpointer user_data)
{
  (void)button;
  _start_model_query((dt_prefs_assistant_data_t *)user_data, TRUE, TRUE);
}

static void _ack_toggled(GtkToggleButton *button, gpointer user_data)
{
  gtk_widget_set_sensitive(GTK_WIDGET(user_data),
                           gtk_toggle_button_get_active(button));
}

static void _add_warning_label(GtkWidget *box, const char *text)
{
  GtkWidget *label = gtk_label_new(text);
  gtk_label_set_line_wrap(GTK_LABEL(label), TRUE);
  gtk_label_set_max_width_chars(GTK_LABEL(label), 80);
  gtk_label_set_xalign(GTK_LABEL(label), 0.0f);
  gtk_widget_set_halign(label, GTK_ALIGN_START);
  dt_gui_box_add(box, label);
}

static gboolean _show_activation_dialog(dt_prefs_assistant_data_t *data)
{
  GtkWidget *dialog
    = gtk_dialog_new_with_buttons(_("enable the local assistant"),
                                  GTK_WINDOW(data->dialog),
                                  GTK_DIALOG_MODAL | GTK_DIALOG_DESTROY_WITH_PARENT,
                                  _("_cancel"), GTK_RESPONSE_CANCEL,
                                  _("_enable"), GTK_RESPONSE_ACCEPT, NULL);
  GtkWidget *content = gtk_dialog_get_content_area(GTK_DIALOG(dialog));
  GtkWidget *box = dt_gui_vbox();
  gtk_container_set_border_width(GTK_CONTAINER(box), DT_PIXEL_APPLY_DPI(8));
  gtk_container_add(GTK_CONTAINER(content), box);

  _add_warning_label(box,
                     _("the assistant is optional and runs entirely on your "
                       "computer. it talks only to the local model server you "
                       "choose (ollama, lm studio, vllm or llama.cpp); your "
                       "photos and requests never go to the internet."));
  _add_warning_label(box,
                     _("by default it shares only text and numbers: camera and "
                       "lens details, slider values, image statistics and your "
                       "request. file names, gps coordinates, serial numbers and "
                       "the original file are never sent."));
  _add_warning_label(box,
                     _("the preview image is optional and off by default. if you "
                       "enable it, a 1280 px jpeg stays on your machine, or on "
                       "your private network if you use a lan server."));
  _add_warning_label(box,
                     _("no account, no api key and no subscription. suggestions "
                       "can be wrong, so review them before applying."));
  _add_warning_label(box,
                     _("you can disable the assistant at any time from "
                       "preferences."));

  GtkWidget *ack
    = gtk_check_button_new_with_label(
        _("i understand these points and want to enable the local assistant"));
  dt_gui_box_add(box, ack);

  GtkWidget *accept
    = gtk_dialog_get_widget_for_response(GTK_DIALOG(dialog), GTK_RESPONSE_ACCEPT);
  gtk_widget_set_sensitive(accept, FALSE);
  g_signal_connect(G_OBJECT(ack), "toggled", G_CALLBACK(_ack_toggled), accept);

  gtk_widget_show_all(dialog);
  const gboolean accepted
    = gtk_dialog_run(GTK_DIALOG(dialog)) == GTK_RESPONSE_ACCEPT
      && gtk_toggle_button_get_active(GTK_TOGGLE_BUTTON(ack));
  gtk_widget_destroy(dialog);
  return accepted;
}

static void _update_enable_note(dt_prefs_assistant_data_t *data)
{
  if(!data->enable_note) return;

  if(dt_assistant_is_enabled())
    gtk_label_set_text(GTK_LABEL(data->enable_note),
                       _("the assistant is enabled. restart libre-dt-lab if the "
                         "panel is not visible in darkroom or lighttable."));
  else
    gtk_label_set_text(GTK_LABEL(data->enable_note),
                       _("the assistant is disabled and hidden from darkroom and "
                         "lighttable. enable it to configure the local model."));
}

static void _set_controls_sensitive(dt_prefs_assistant_data_t *data,
                                    const gboolean sensitive)
{
  if(data->settings_box) gtk_widget_set_sensitive(data->settings_box, sensitive);
}

static void _enable_toggled(GtkToggleButton *button, gpointer user_data)
{
  dt_prefs_assistant_data_t *data = (dt_prefs_assistant_data_t *)user_data;
  if(data->populating) return;

  const gboolean want = gtk_toggle_button_get_active(button);
  if(want && !_show_activation_dialog(data))
  {
    dt_assistant_set_enabled(FALSE);
    data->populating = TRUE;
    gtk_toggle_button_set_active(button, FALSE);
    data->populating = FALSE;
    _set_controls_sensitive(data, FALSE);
    _update_enable_note(data);
    return;
  }

  if(want)
  {
    dt_assistant_accept_consent();
    dt_assistant_set_enabled(TRUE);
    dt_conf_set_bool(DT_ASSISTANT_CONF_SEND_IMAGE, FALSE);
    if(data->send_image)
    {
      data->populating = TRUE;
      gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(data->send_image), FALSE);
      data->populating = FALSE;
    }

  }
  else
  {
    dt_assistant_set_enabled(FALSE);
    dt_conf_set_bool(DT_ASSISTANT_CONF_SEND_IMAGE, FALSE);
    if(data->send_image)
    {
      data->populating = TRUE;
      gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(data->send_image), FALSE);
      data->populating = FALSE;
    }
  }

  if(data->restart_required) *data->restart_required = TRUE;
  _set_controls_sensitive(data, want);
  _update_enable_note(data);
  if(want) _start_model_query(data, FALSE, TRUE);
}

void init_tab_assistant(GtkWidget *dialog, GtkWidget *stack,
                        gboolean *restart_required)
{
  dt_prefs_assistant_data_t *data = g_new0(dt_prefs_assistant_data_t, 1);
  data->dialog = dialog;
  data->restart_required = restart_required;

  GtkWidget *main_box = dt_gui_vbox();
  g_object_set_data_full(G_OBJECT(main_box), "assistant-prefs", data,
                          _prefs_data_free);

  _add_warning_label(main_box,
                     _("experimental: the conversational assistant is a "
                       "preview; its suggestions and the module list may "
                       "change."));

  data->enable
    = gtk_check_button_new_with_label(_("enable assistant"));
  gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(data->enable),
                               dt_assistant_is_enabled());
  g_signal_connect(G_OBJECT(data->enable), "toggled",
                   G_CALLBACK(_enable_toggled), data);
  dt_gui_box_add(main_box, data->enable);

  data->enable_note = gtk_label_new("");
  gtk_label_set_line_wrap(GTK_LABEL(data->enable_note), TRUE);
  gtk_label_set_max_width_chars(GTK_LABEL(data->enable_note), 80);
  gtk_label_set_xalign(GTK_LABEL(data->enable_note), 0.0f);
  dt_gui_box_add(main_box, data->enable_note);

  GtkWidget *settings_box = dt_gui_vbox();
  data->settings_box = settings_box;
  dt_gui_box_add(main_box, settings_box);

  GtkWidget *grid = gtk_grid_new();
  gtk_grid_set_row_spacing(GTK_GRID(grid), DT_PIXEL_APPLY_DPI(4));
  gtk_grid_set_column_spacing(GTK_GRID(grid), DT_PIXEL_APPLY_DPI(8));
  dt_gui_box_add(settings_box, grid);

  int row = 0;
  GtkWidget *section = gtk_label_new(_("Assistant"));
  GtkWidget *section_box = dt_gui_hbox(section);
  gtk_widget_set_name(section_box, "pref_section");
  gtk_grid_attach(GTK_GRID(grid), section_box, 0, row++, 3, 1);

  GtkWidget *local_label = gtk_label_new(_("local system"));
  gtk_widget_set_halign(local_label, GTK_ALIGN_START);
  data->local_system = gtk_combo_box_text_new();
  gtk_combo_box_text_append_text(GTK_COMBO_BOX_TEXT(data->local_system),
                                 _("manual endpoint"));
  gtk_widget_set_tooltip_text(
    data->local_system,
    _("detected local model servers. choose one, or type an endpoint below."));
  gtk_grid_attach(GTK_GRID(grid), local_label, 0, row, 1, 1);
  gtk_grid_attach(GTK_GRID(grid), data->local_system, 1, row++, 2, 1);

  GtkWidget *endpoint_label = gtk_label_new(_("endpoint"));
  gtk_widget_set_halign(endpoint_label, GTK_ALIGN_START);
  data->endpoint = gtk_entry_new();
  gtk_grid_attach(GTK_GRID(grid), endpoint_label, 0, row, 1, 1);
  gtk_grid_attach(GTK_GRID(grid), data->endpoint, 1, row++, 2, 1);

  data->provider_note = gtk_label_new("");
  gtk_label_set_line_wrap(GTK_LABEL(data->provider_note), TRUE);
  gtk_label_set_xalign(GTK_LABEL(data->provider_note), 0.0f);
  gtk_grid_attach(GTK_GRID(grid), data->provider_note, 1, row++, 2, 1);

  GtkWidget *model_label = gtk_label_new(_("model"));
  gtk_widget_set_halign(model_label, GTK_ALIGN_START);
  data->model = gtk_combo_box_text_new_with_entry();
  gtk_widget_set_hexpand(data->model, TRUE);
  gtk_entry_set_placeholder_text(_model_entry(data), _("e.g. llama3.1:8b"));
  data->detect = gtk_button_new_with_label(_("detect"));
  GtkWidget *model_box = dt_gui_hbox(data->model, data->detect);
  gtk_grid_attach(GTK_GRID(grid), model_label, 0, row, 1, 1);
  gtk_grid_attach(GTK_GRID(grid), model_box, 1, row++, 2, 1);

  data->model_status = gtk_label_new("");
  gtk_label_set_line_wrap(GTK_LABEL(data->model_status), TRUE);
  gtk_label_set_xalign(GTK_LABEL(data->model_status), 0.0f);
  gtk_grid_attach(GTK_GRID(grid), data->model_status, 1, row++, 2, 1);

  data->verify = gtk_button_new_with_label(_("verify configuration"));
  gtk_grid_attach(GTK_GRID(grid), data->verify, 1, row++, 2, 1);

  data->send_image
    = gtk_check_button_new_with_label(_("send preview image"));
  gtk_widget_set_tooltip_text(
    data->send_image,
    _("Use a vision model: send a 1280 px JPEG preview of the current "
      "render. The model describes the scene and a local mapper turns that "
      "diagnosis into a bounded plan. When off, only the local fast path is "
      "used. The preview has no metadata and goes only to the configured "
      "local endpoint."));
  gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(data->send_image),
                               dt_conf_get_bool(DT_ASSISTANT_CONF_SEND_IMAGE));
  g_signal_connect(data->send_image, "toggled",
                   G_CALLBACK(_send_image_toggled), data);
  gtk_grid_attach(GTK_GRID(grid), data->send_image, 1, row++, 2, 1);

  GtkWidget *eb_label = gtk_label_new(_("exposure bias (EV)"));
  gtk_widget_set_halign(eb_label, GTK_ALIGN_START);
  data->exposure_bias = gtk_spin_button_new_with_range(-2.0, 2.0, 0.1);
  gtk_spin_button_set_digits(GTK_SPIN_BUTTON(data->exposure_bias), 1);
  gtk_spin_button_set_value(GTK_SPIN_BUTTON(data->exposure_bias),
                            dt_conf_get_float(DT_ASSISTANT_CONF_EXPOSURE_BIAS));
  gtk_widget_set_tooltip_text(
    data->exposure_bias,
    _("Added to the assistant's exposure suggestion when highlights allow. "
      "0.0 is neutral; the base suggestion still reacts to the image."));
  g_signal_connect(data->exposure_bias, "value-changed",
                   G_CALLBACK(_exposure_bias_changed), data);
  gtk_grid_attach(GTK_GRID(grid), eb_label, 0, row, 1, 1);
  gtk_grid_attach(GTK_GRID(grid), data->exposure_bias, 1, row++, 2, 1);

  GtkWidget *batch_max_label = gtk_label_new(_("maximum images per batch"));
  gtk_widget_set_halign(batch_max_label, GTK_ALIGN_START);
  GtkWidget *batch_max = gtk_spin_button_new_with_range(1.0, 1000.0, 1.0);
  gtk_spin_button_set_digits(GTK_SPIN_BUTTON(batch_max), 0);
  gtk_spin_button_set_value(GTK_SPIN_BUTTON(batch_max),
                            dt_conf_get_int(DT_ASSISTANT_CONF_BATCH_MAX));
  gtk_widget_set_tooltip_text(
    batch_max,
    _("Maximum number of selected images processed by one batch. Each image "
      "costs one assistant request, or two with auto-refine."));
  g_signal_connect(batch_max, "value-changed",
                   G_CALLBACK(_batch_max_changed), data);
  gtk_grid_attach(GTK_GRID(grid), batch_max_label, 0, row, 1, 1);
  gtk_grid_attach(GTK_GRID(grid), batch_max, 1, row++, 2, 1);

  data->batch_enabled
    = gtk_check_button_new_with_label(_("enable group pre-processing"));
  gtk_widget_set_tooltip_text(
    data->batch_enabled,
    _("Show the group pre-processing button in the lighttable assistant "
      "panel. It plans once per capture group and applies bounded per-image "
      "offsets."));
  gtk_toggle_button_set_active(
    GTK_TOGGLE_BUTTON(data->batch_enabled),
    dt_conf_get_bool(DT_ASSISTANT_CONF_BATCH_ENABLED));
  g_signal_connect(data->batch_enabled, "toggled",
                   G_CALLBACK(_batch_enabled_toggled), data);
  gtk_grid_attach(GTK_GRID(grid), data->batch_enabled, 1, row++, 2, 1);

  data->darkroom_enabled
    = gtk_check_button_new_with_label(_("show the assistant in the darkroom"));
  gtk_widget_set_tooltip_text(
    data->darkroom_enabled,
    _("Show the assistant panel in the darkroom. When off, the panel is only "
      "available in the lighttable, where the batch work happens."));
  gtk_toggle_button_set_active(
    GTK_TOGGLE_BUTTON(data->darkroom_enabled),
    dt_conf_get_bool(DT_ASSISTANT_CONF_DARKROOM_ENABLED));
  g_signal_connect(data->darkroom_enabled, "toggled",
                   G_CALLBACK(_darkroom_enabled_toggled), data);
  gtk_grid_attach(GTK_GRID(grid), data->darkroom_enabled, 1, row++, 2, 1);

  GtkWidget *journal
    = gtk_check_button_new_with_label(_("keep a local journal of the decisions"));
  gtk_widget_set_tooltip_text(
    journal,
    _("Write one JSON line per assistant decision to feedback.jsonl in the "
      "cache directory: timestamp, a short hash of the image, the proposed "
      "changes and the outcome. No file name, folder, GPS coordinate or "
      "metadata is written, and nothing is read back."));
  gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(journal),
                               dt_conf_get_bool(DT_ASSISTANT_CONF_JOURNAL));
  g_signal_connect(journal, "toggled", G_CALLBACK(_journal_toggled), data);
  gtk_grid_attach(GTK_GRID(grid), journal, 1, row++, 2, 1);

  GtkWidget *journal_clear = gtk_button_new_with_label(_("clear the journal"));
  gtk_widget_set_tooltip_text(
    journal_clear,
    _("Remove feedback.jsonl and its rotated copy from the cache directory."));
  g_signal_connect(journal_clear, "clicked",
                   G_CALLBACK(_journal_clear_clicked), data);
  gtk_grid_attach(GTK_GRID(grid), journal_clear, 1, row++, 2, 1);

  GtkWidget *modules_box = dt_gui_vbox();
  GtkWidget *modules_section = gtk_label_new(_("assistant modules"));
  GtkWidget *modules_section_box = dt_gui_hbox(modules_section);
  gtk_widget_set_name(modules_section_box, "pref_section");
  gtk_widget_set_halign(modules_section, GTK_ALIGN_START);
  dt_gui_box_add(modules_box, modules_section_box);

  GtkWidget *modules_note
    = gtk_label_new(_("The assistant can only use these modules. It may activate "
                      "inactive modules from this list."));
  gtk_label_set_line_wrap(GTK_LABEL(modules_note), TRUE);
  gtk_label_set_xalign(GTK_LABEL(modules_note), 0.0f);
  dt_gui_box_add(modules_box, modules_note);

  data->modules_store = gtk_list_store_new(MOD_COLS, G_TYPE_STRING, G_TYPE_STRING,
                                           G_TYPE_STRING);
  data->modules_view = gtk_tree_view_new_with_model(GTK_TREE_MODEL(data->modules_store));
  g_object_unref(data->modules_store);
  gtk_tree_view_set_headers_visible(GTK_TREE_VIEW(data->modules_view), TRUE);
  gtk_tree_view_set_enable_search(GTK_TREE_VIEW(data->modules_view), FALSE);

  GtkCellRenderer *module_text = gtk_cell_renderer_text_new();
  GtkTreeViewColumn *module_col
    = gtk_tree_view_column_new_with_attributes(_("module"), module_text,
                                               "text", MOD_NAME, NULL);
  gtk_tree_view_column_set_expand(module_col, TRUE);
  gtk_tree_view_append_column(GTK_TREE_VIEW(data->modules_view), module_col);

  GtkCellRenderer *role_text = gtk_cell_renderer_text_new();
  GtkTreeViewColumn *role_col
    = gtk_tree_view_column_new_with_attributes(_("role"), role_text,
                                               "text", MOD_ROLE, NULL);
  gtk_tree_view_append_column(GTK_TREE_VIEW(data->modules_view), role_col);

  GtkWidget *modules_scroll = gtk_scrolled_window_new(NULL, NULL);
  gtk_scrolled_window_set_policy(GTK_SCROLLED_WINDOW(modules_scroll),
                                 GTK_POLICY_AUTOMATIC, GTK_POLICY_AUTOMATIC);
  gtk_scrolled_window_set_min_content_height(GTK_SCROLLED_WINDOW(modules_scroll),
                                              DT_PIXEL_APPLY_DPI(160));
  gtk_container_add(GTK_CONTAINER(modules_scroll), data->modules_view);
  dt_gui_box_add(modules_box, modules_scroll);

  data->module_combo = gtk_combo_box_text_new();
  gtk_widget_set_hexpand(data->module_combo, TRUE);
  data->module_add = gtk_button_new_with_label(_("add"));
  data->module_remove = gtk_button_new_with_label(_("remove"));
  data->module_reset = gtk_button_new_with_label(_("reset"));
  GtkWidget *module_controls
    = dt_gui_hbox(data->module_combo, data->module_add, data->module_remove,
                  data->module_reset);
  dt_gui_box_add(modules_box, module_controls);

  data->modules_status = gtk_label_new("");
  gtk_label_set_xalign(GTK_LABEL(data->modules_status), 0.0f);
  dt_gui_box_add(modules_box, data->modules_status);

  gtk_grid_attach(GTK_GRID(grid), modules_box, 0, row++, 3, 1);

  g_signal_connect(data->module_add, "clicked",
                   G_CALLBACK(_add_module_clicked), data);
  g_signal_connect(data->module_remove, "clicked",
                   G_CALLBACK(_remove_module_clicked), data);
  g_signal_connect(data->module_reset, "clicked",
                   G_CALLBACK(_reset_modules_clicked), data);
  GtkTreeSelection *modules_selection
    = gtk_tree_view_get_selection(GTK_TREE_VIEW(data->modules_view));
  g_signal_connect(modules_selection, "changed",
                   G_CALLBACK(_module_selection_changed), data);
  _populate_modules_store(data);
  gtk_widget_set_sensitive(data->module_remove, FALSE);

  GtkWidget *tt_label = gtk_label_new(_("tone & texture preference"));
  gtk_widget_set_halign(tt_label, GTK_ALIGN_START);
  data->tone_texture = gtk_combo_box_text_new();
  gtk_combo_box_text_append_text(GTK_COMBO_BOX_TEXT(data->tone_texture),
                                 _("Tone & Texture"));
  gtk_combo_box_text_append_text(GTK_COMBO_BOX_TEXT(data->tone_texture),
                                 _("Tone Equalizer"));
  gtk_combo_box_text_append_text(GTK_COMBO_BOX_TEXT(data->tone_texture),
                                 _("Automatic"));
  const char *tt_value
    = dt_conf_get_string_const(DT_ASSISTANT_CONF_TONE_TEXTURE);
  const int tt_index = !g_strcmp0(tt_value, "toneequal") ? 1
                       : !g_strcmp0(tt_value, "auto")     ? 2
                                                          : 0;
  gtk_combo_box_set_active(GTK_COMBO_BOX(data->tone_texture), tt_index);
  g_signal_connect(data->tone_texture, "changed",
                   G_CALLBACK(_tone_texture_changed), data);
  gtk_grid_attach(GTK_GRID(grid), tt_label, 0, row, 1, 1);
  gtk_grid_attach(GTK_GRID(grid), data->tone_texture, 1, row++, 2, 1);

  GtkWidget *tm_label = gtk_label_new(_("tone mapper preference"));
  gtk_widget_set_halign(tm_label, GTK_ALIGN_START);
  data->tone_mapper = gtk_combo_box_text_new();
  gtk_combo_box_text_append_text(GTK_COMBO_BOX_TEXT(data->tone_mapper),
                                 _("default"));
  gtk_combo_box_text_append_text(GTK_COMBO_BOX_TEXT(data->tone_mapper),
                                 "3DCF");
  gtk_combo_box_text_append_text(GTK_COMBO_BOX_TEXT(data->tone_mapper),
                                 "ACES 2.0");
  gtk_combo_box_text_append_text(GTK_COMBO_BOX_TEXT(data->tone_mapper),
                                 "AgX");
  gtk_combo_box_text_append_text(GTK_COMBO_BOX_TEXT(data->tone_mapper),
                                 "Filmic RGB");
  gtk_combo_box_text_append_text(GTK_COMBO_BOX_TEXT(data->tone_mapper),
                                 "Sigmoid");
  _role_combo_set(GTK_COMBO_BOX_TEXT(data->tone_mapper),
                  _tone_mapper_values, 6, DT_ASSISTANT_CONF_TONE_MAPPER);
  g_signal_connect(data->tone_mapper, "changed",
                   G_CALLBACK(_role_pref_changed), (gpointer)&_tone_mapper_pref);
  gtk_grid_attach(GTK_GRID(grid), tm_label, 0, row, 1, 1);
  gtk_grid_attach(GTK_GRID(grid), data->tone_mapper, 1, row++, 2, 1);

  GtkWidget *color_label = gtk_label_new(_("color preference"));
  gtk_widget_set_halign(color_label, GTK_ALIGN_START);
  data->color = gtk_combo_box_text_new();
  gtk_combo_box_text_append_text(GTK_COMBO_BOX_TEXT(data->color),
                                 _("automatic"));
  gtk_combo_box_text_append_text(GTK_COMBO_BOX_TEXT(data->color),
                                 "Color Balance RGB");
  gtk_combo_box_text_append_text(GTK_COMBO_BOX_TEXT(data->color),
                                 "Color Harmonizer");
  gtk_combo_box_text_append_text(GTK_COMBO_BOX_TEXT(data->color),
                                 "RGB Primaries");
  _role_combo_set(GTK_COMBO_BOX_TEXT(data->color),
                  _color_values, 4, DT_ASSISTANT_CONF_COLOR);
  g_signal_connect(data->color, "changed",
                   G_CALLBACK(_role_pref_changed), (gpointer)&_color_pref);
  gtk_grid_attach(GTK_GRID(grid), color_label, 0, row, 1, 1);
  gtk_grid_attach(GTK_GRID(grid), data->color, 1, row++, 2, 1);

  GtkWidget *detail_label = gtk_label_new(_("detail preference"));
  gtk_widget_set_halign(detail_label, GTK_ALIGN_START);
  data->detail = gtk_combo_box_text_new();
  gtk_combo_box_text_append_text(GTK_COMBO_BOX_TEXT(data->detail),
                                 _("automatic"));
  gtk_combo_box_text_append_text(GTK_COMBO_BOX_TEXT(data->detail),
                                 "Diffuse or Sharpen");
  gtk_combo_box_text_append_text(GTK_COMBO_BOX_TEXT(data->detail),
                                 "Sharpen");
  _role_combo_set(GTK_COMBO_BOX_TEXT(data->detail),
                  _detail_values, 3, DT_ASSISTANT_CONF_DETAIL);
  g_signal_connect(data->detail, "changed",
                   G_CALLBACK(_role_pref_changed), (gpointer)&_detail_pref);
  gtk_grid_attach(GTK_GRID(grid), detail_label, 0, row, 1, 1);
  gtk_grid_attach(GTK_GRID(grid), data->detail, 1, row++, 2, 1);

  GtkWidget *privacy
    = gtk_label_new(_("By default no image is sent. If 'send preview image' is "
                      "enabled, a 1280 px JPEG of the current render without "
                      "metadata is sent to the configured Ollama endpoint. It may contain "
                      "faces, people, documents, screens or location clues. A "
                      "vision-capable model is required; otherwise the request "
                      "falls back to text-only."));
  gtk_label_set_line_wrap(GTK_LABEL(privacy), TRUE);
  gtk_label_set_xalign(GTK_LABEL(privacy), 0.0f);
  gtk_grid_attach(GTK_GRID(grid), privacy, 0, row++, 3, 1);

  GtkWidget *privacy_link = gtk_link_button_new_with_label(
    "https://github.com/Christian-Bouhon/libre-dt-lab/blob/main/docs/privacy-policy.md",
    _("privacy policy"));
  gtk_widget_set_halign(privacy_link, GTK_ALIGN_START);
  gtk_grid_attach(GTK_GRID(grid), privacy_link, 0, row++, 3, 1);

  dt_assistant_config_t config = dt_assistant_config_load();
  data->populating = TRUE;
  gtk_entry_set_text(GTK_ENTRY(data->endpoint),
                     config.endpoint ? config.endpoint : "");
  _set_model_text(data, config.model);
  data->populating = FALSE;
  dt_assistant_config_clear(&config);

  g_signal_connect(data->local_system, "changed",
                   G_CALLBACK(_local_system_changed), data);
  g_signal_connect(data->endpoint, "changed",
                   G_CALLBACK(_endpoint_changed), data);
  g_signal_connect(_model_entry(data), "changed",
                   G_CALLBACK(_model_changed), data);
  g_signal_connect(data->detect, "clicked",
                   G_CALLBACK(_detect_clicked), data);
  g_signal_connect(data->verify, "clicked", G_CALLBACK(_verify_clicked), data);

  _update_local_note(data);
  _set_controls_sensitive(data, dt_assistant_is_enabled());
  _update_enable_note(data);

  // search for a local Ollama server as soon as the tab is usable
  if(dt_assistant_is_enabled()) _start_model_query(data, FALSE, TRUE);

  GtkWidget *scroll = gtk_scrolled_window_new(NULL, NULL);
  gtk_scrolled_window_set_policy(GTK_SCROLLED_WINDOW(scroll),
                                 GTK_POLICY_AUTOMATIC, GTK_POLICY_AUTOMATIC);
  gtk_container_add(GTK_CONTAINER(scroll), main_box);
  gtk_stack_add_titled(GTK_STACK(stack), scroll, "assistant",
                       _("Assistant"));
}

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on

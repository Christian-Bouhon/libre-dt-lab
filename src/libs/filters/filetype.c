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

/*
  This file contains the necessary routines to implement a filter for the filtering module
*/

typedef struct _widgets_filetype_t
{
  dt_lib_filtering_rule_t *rule;

  GtkWidget *combo;
} _widgets_filetype_t;

typedef enum _filetype_type_t
{
  _FT_ALL = 0,
  _FT_NON_RAW,
  _FT_SRAW,
  _FT_RAW
} _filetype_type_t;

static const char *_filetype_names[]
    = { N_("all images"), N_("non-raw"), N_("sRaw"), N_("raw"), NULL };

static void _filetype_synchronise(_widgets_filetype_t *source)
{
  _widgets_filetype_t *dest = NULL;
  if(source == source->rule->w_specific_top)
    dest = source->rule->w_specific;
  else
    dest = source->rule->w_specific_top;

  if(dest)
  {
    source->rule->manual_widget_set++;
    const int val = dt_bauhaus_combobox_get(source->combo);
    dt_bauhaus_combobox_set(dest->combo, val);
    source->rule->manual_widget_set--;
  }
}

static void _filetype_decode(const gchar *txt, int *val)
{
  if(!txt || strlen(txt) == 0) return;

  if(!g_strcmp0(txt, "non-raw"))
    *val = _FT_NON_RAW;
  else if(!g_strcmp0(txt, "sRaw"))
    *val = _FT_SRAW;
  else if(!g_strcmp0(txt, "raw"))
    *val = _FT_RAW;
  else
    *val = _FT_ALL;
}

static void _filetype_changed(GtkWidget *widget, gpointer user_data)
{
  _widgets_filetype_t *filetype = (_widgets_filetype_t *)user_data;
  if(filetype->rule->manual_widget_set) return;

  const _filetype_type_t tp = dt_bauhaus_combobox_get(filetype->combo);
  switch(tp)
  {
    case _FT_NON_RAW:
      _rule_set_raw_text(filetype->rule, "non-raw", TRUE);
      break;
    case _FT_SRAW:
      _rule_set_raw_text(filetype->rule, "sRaw", TRUE);
      break;
    case _FT_RAW:
      _rule_set_raw_text(filetype->rule, "raw", TRUE);
      break;
    case _FT_ALL:
      _rule_set_raw_text(filetype->rule, "", TRUE);
      break;
  }
  _filetype_synchronise(filetype);
}

static void _filetype_update_labels(GtkWidget *combo, const int counts[3])
{
  if(!combo) return;
  for(int i = 0; i < 3; i++)
  {
    gchar *item = g_strdup_printf("%s (%d)", _(_filetype_names[i + 1]), counts[i]);
    dt_bauhaus_combobox_set_entry_label(combo, i + 1, item);
    g_free(item);
  }
}

static int _filetype_text_width(GtkWidget *combo, const gchar *text)
{
  PangoLayout *layout = gtk_widget_create_pango_layout(combo, text);
  PangoFontDescription *font = NULL;
  gtk_style_context_get(gtk_widget_get_style_context(combo),
                        gtk_widget_get_state_flags(combo), "font", &font, NULL);
  if(font)
  {
    pango_layout_set_font_description(layout, font);
    pango_font_description_free(font);
  }
  int width = 0, height = 0;
  pango_layout_get_pixel_size(layout, &width, &height);
  g_object_unref(layout);
  return width;
}

static void _filetype_resize_top(GtkWidget *combo, const int val, const int counts[3])
{
  if(!combo) return;

  gchar *selected = val == _FT_ALL
    ? g_strdup(_(_filetype_names[_FT_ALL]))
    : g_strdup_printf("%s (%d)", _(_filetype_names[val]), counts[val - 1]);

  GtkStyleContext *context = gtk_widget_get_style_context(combo);
  const GtkStateFlags state = gtk_widget_get_state_flags(combo);
  GtkBorder padding, margin;
  gtk_style_context_get_padding(context, state, &padding);
  gtk_style_context_get_margin(context, state, &margin);

  int width = _filetype_text_width(combo, selected)
              + padding.left + padding.right + margin.left + margin.right + 8;
  if(darktable.bauhaus) width += (int)darktable.bauhaus->quad_width + 16;

  gtk_widget_set_size_request(combo, MAX(width, 70), -1);
  g_free(selected);
}

static gboolean _filetype_update(dt_lib_filtering_rule_t *rule)
{
  if(!rule->w_specific) return FALSE;
  int val = _FT_ALL;
  _filetype_decode(rule->raw_text, &val);

  rule->manual_widget_set++;
  _widgets_filetype_t *filetype = (_widgets_filetype_t *)rule->w_specific;
  _widgets_filetype_t *filetypetop = (_widgets_filetype_t *)rule->w_specific_top;
  char query[1024] = { 0 };
  // clang-format off
  g_snprintf(query, sizeof(query),
                   "SELECT CASE "
                   "         WHEN (flags & %d) THEN 2"
                   "         WHEN (flags & %d) THEN 1"
                   "         ELSE 0"
                   "       END AS ftype, COUNT(*) AS count"
                   " FROM main.images AS mi"
                   " WHERE %s"
                   " GROUP BY ftype ORDER BY ftype ASC",
                   DT_IMAGE_RAW, DT_IMAGE_S_RAW | DT_IMAGE_LINEAR_DNG, rule->lib->last_where_ext);
  // clang-format on
  int counts[3] = { 0 };
  sqlite3_stmt *stmt;
  DT_DEBUG_SQLITE3_PREPARE_V2(dt_database_get(darktable.db), query, -1, &stmt, NULL);
  while(sqlite3_step(stmt) == SQLITE_ROW)
  {
    const int i = sqlite3_column_int(stmt, 0);
    const int count = sqlite3_column_int(stmt, 1);
    counts[i] = count;
  }
  sqlite3_finalize(stmt);

  _filetype_update_labels(filetype->combo, counts);
  if(filetypetop) _filetype_update_labels(filetypetop->combo, counts);

  dt_bauhaus_combobox_set(filetype->combo, val);
  _filetype_synchronise(filetype);
  if(filetypetop) _filetype_resize_top(filetypetop->combo, val, counts);
  rule->manual_widget_set--;

  return TRUE;
}

static void _filetype_widget_init(dt_lib_filtering_rule_t *rule, const dt_collection_properties_t prop,
                                  const gchar *text, dt_lib_module_t *self, const gboolean top)
{
  _widgets_filetype_t *filetype = g_malloc0(sizeof(_widgets_filetype_t));
  filetype->rule = rule;

  filetype->combo = dt_bauhaus_combobox_new_full(
      DT_ACTION(self), N_("rules"), N_("file type"), _("filter by file type"), 0,
      (GtkCallback)_filetype_changed, filetype, _filetype_names);
  dt_bauhaus_widget_hide_label(filetype->combo);

  if(top)
    gtk_box_pack_start(GTK_BOX(rule->w_special_box_top), filetype->combo, TRUE, TRUE, 0);
  else
    gtk_box_pack_start(GTK_BOX(rule->w_special_box), filetype->combo, TRUE, TRUE, 0);

  if(top)
  {
    dt_gui_add_class(filetype->combo, "dt_quick_filter");
  }

  if(top)
    rule->w_specific_top = filetype;
  else
    rule->w_specific = filetype;
}

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on

/*
    This file is part of darktable,
    Copyright (C) 2011-2026 darktable developers.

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

#include <glib/gi18n.h>
#include <stdint.h>

/* Keep the collect module version in one place: it is used both by the
 * DT_MODULE macro in collect.c and by dt_lib_collect_add_tag_preset(), which
 * lives in the core library so other modules (e.g. ai_assistant) can call it
 * without depending on a plugin-to-plugin symbol. */
#define DT_LIB_COLLECT_MODULE_VERSION 3

#define DT_LIB_COLLECT_MAX_RULES 10
#define DT_LIB_COLLECT_PARAM_STRING_SIZE 256

typedef struct dt_lib_collect_params_rule_t
{
  uint32_t item : 16;
  uint32_t mode : 16;
  char string[DT_LIB_COLLECT_PARAM_STRING_SIZE];
} dt_lib_collect_params_rule_t;

typedef struct dt_lib_collect_params_t
{
  uint32_t rules;
  dt_lib_collect_params_rule_t rule[DT_LIB_COLLECT_MAX_RULES];
} dt_lib_collect_params_t;

typedef enum dt_lib_collect_mode_t
{
  DT_LIB_COLLECT_MODE_AND = 0,
  DT_LIB_COLLECT_MODE_OR,
  DT_LIB_COLLECT_MODE_AND_NOT
} dt_lib_collect_mode_t;

/** Create (or replace) a collection preset filtering on a single tag.
 *  `tag` is the tag name as stored by the tagging module, hierarchy separator
 *  '|' included (e.g. "assistant|pretreated"). The preset name is a stable,
 *  untranslated identifier so repeated calls update the same row whatever the
 *  interface language.
 *
 *  Implemented in the core library (libs/lib.c), not in the collect plugin, so
 *  any module can call it without cross-plugin symbol resolution. */
void dt_lib_collect_add_tag_preset(const char *name, const char *tag);

static const char *dt_month_names[] __attribute__((unused)) =
{
  N_("January"),
  N_("February"),
  N_("March"),
  N_("April"),
  N_("May"),
  N_("June"),
  N_("July"),
  N_("August"),
  N_("September"),
  N_("October"),
  N_("November"),
  N_("December"),
};

static const char *dt_month_short_names[] __attribute__((unused)) =
{
  N_("Jan"),
  N_("Feb"),
  N_("Mar"),
  N_("Apr"),
  NC_("short_month_name", "May"),
  N_("Jun"),
  N_("Jul"),
  N_("Aug"),
  N_("Sep"),
  N_("Oct"),
  N_("Nov"),
  N_("Dec"),
};

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on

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

#include "common/assistant/assistant_actions.h"
#include "common/image.h"

// Local, opt-in journal of assistant decisions: one JSON object per line, so a
// user can see what the assistant proposed and what was kept. Nothing reads it
// back in this release: it is observation only, no learning.
//
// Privacy: a line never contains a file name, a folder, GPS coordinates or any
// metadata. The image is identified by a truncated hash of its imgid, which
// cannot be reversed to a path without the catalogue.

#define DT_ASSISTANT_CONF_JOURNAL "plugins/assistant/journal"
#define DT_ASSISTANT_JOURNAL_SCHEMA 1
#define DT_ASSISTANT_JOURNAL_MAX_BYTES (8 * 1024 * 1024)

typedef enum
{
  DT_ASSISTANT_OUTCOME_APPLIED = 0,
  DT_ASSISTANT_OUTCOME_IGNORED,
  DT_ASSISTANT_OUTCOME_NO_CHANGE,
  DT_ASSISTANT_OUTCOME_REJECTED,
  DT_ASSISTANT_OUTCOME_FAILED,
  DT_ASSISTANT_OUTCOME_REVERTED
} dt_assistant_outcome_t;

// <cachedir>/assistant/feedback.jsonl
char *dt_assistant_journal_default_path(void);

// The user's opt-in switch. Off means record() does nothing at all.
gboolean dt_assistant_journal_enabled(void);

// One JSON object, without a trailing newline. NULL when imgid is invalid.
char *dt_assistant_journal_line(const dt_imgid_t imgid,
                                const char *source,
                                dt_assistant_outcome_t outcome,
                                const dt_assistant_plan_t *plan,
                                const char *note,
                                const double duration_s);

// Append `line` plus a newline, creating the parent directory with 0700. The
// file is rotated to "<path>.1" once it would exceed
// DT_ASSISTANT_JOURNAL_MAX_BYTES, so the journal cannot grow without bound.
gboolean dt_assistant_journal_append(const char *path, const char *line,
                                     char **error);

// Enabled check, path resolution and append in one call: the three call sites
// in the panel use this. Does nothing and returns TRUE when the journal is off.
gboolean dt_assistant_journal_record(const dt_imgid_t imgid,
                                     const char *source,
                                     dt_assistant_outcome_t outcome,
                                     const dt_assistant_plan_t *plan,
                                     const char *note,
                                     const double duration_s,
                                     char **error);

// Remove the journal and its rotated copy. Returns how many files were removed.
guint dt_assistant_journal_clear_at(const char *path);
guint dt_assistant_journal_clear(void);

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on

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

typedef enum
{
  DT_ASSISTANT_JOB_PENDING = 0,
  DT_ASSISTANT_JOB_DONE,
  DT_ASSISTANT_JOB_FAILED,
  DT_ASSISTANT_JOB_SKIPPED
} dt_assistant_job_state_t;

typedef struct
{
  dt_imgid_t imgid;
  dt_assistant_job_state_t state;
  char *note;
} dt_assistant_job_item_t;

typedef struct
{
  char *id;
  char *path;          // NULL until the job is saved or loaded
  guint schema_version;
  gint64 created_us;
  gint64 updated_us;
  GPtrArray *items;    // dt_assistant_job_item_t*
} dt_assistant_job_t;

dt_assistant_job_t *dt_assistant_job_new(const GList *imgids);
void dt_assistant_job_free(dt_assistant_job_t *job);

// Save atomically to `path`, or to the default cache path when `path` is NULL
// and the job has none yet. Updates the job's path and timestamp.
gboolean dt_assistant_job_save(dt_assistant_job_t *job, const char *path,
                               char **error);

// Load a job file. Rejects unknown or newer schema versions.
dt_assistant_job_t *dt_assistant_job_load(const char *path, char **error);

gboolean dt_assistant_job_mark(dt_assistant_job_t *job, dt_imgid_t imgid,
                               dt_assistant_job_state_t state,
                               const char *note);

// First image still pending, or NO_IMGID when the job is complete.
dt_imgid_t dt_assistant_job_next_pending(const dt_assistant_job_t *job);
void dt_assistant_job_progress(const dt_assistant_job_t *job, guint *done,
                               guint *total);

// Default path in the user cache directory, for a job id.
char *dt_assistant_job_default_path(const char *id);

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on

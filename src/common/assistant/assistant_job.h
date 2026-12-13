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
  char *note;               // human-readable, translated: shown in the panel
  char *outcome;            // machine-readable, see below; NULL until evaluated
  char *reason;             // machine-readable cause, NULL when none
  gboolean strong;          // a change close to its maximum allowed delta
  gboolean low_confidence;  // plan built without a vision diagnosis
  // Revert information, recorded when the batch applied to this image.
  // history_end is the durable key: the pre-apply history length, used to
  // truncate the history (DB) when the in-memory snapshot is gone. -1 means
  // "no revert information". snap_id is only usable within the same session
  // (snapshots live in the :memory: DB); it is kept for jobs reloaded by the
  // same process.
  int history_end;          // pre-apply history length, -1 when unknown
  int snap_id;              // in-memory snapshot id, 0 when none
} dt_assistant_job_item_t;

typedef struct
{
  char *id;
  char *path;          // NULL until the job is saved or loaded
  char *catalog_hash;  // module catalogue + allowed list at creation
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

// Outcome and reason are stable English codes, never translated and never
// shown as is, so a job written in one language can still be analysed after a
// language change:
//   outcome: "applied" (a plan changed the image), "no_change" (the plan was
//            empty), "rejected" (the plan was refused), "failed" (apply or
//            statistics failed), "skipped" (the image could not be processed)
//   reason:  "no_group_plan", "image_missing", "stats_unavailable",
//            "no_plan", "plan_unreadable", "plan_invalid",
//            "no_change_proposed", "apply_failed"
// Passing NULL for either clears it. This is the per-image report: state says
// where the queue stands, outcome and reason say what happened.

// Record the per-image report of one image. A no-op when the image is not in
// the job.
gboolean dt_assistant_job_set_report(dt_assistant_job_t *job,
                                     dt_imgid_t imgid, const char *outcome,
                                     const char *reason);

// Record the review flags of one image. A no-op when the image is not in the
// job. Kept separate from dt_assistant_job_mark() so callers that only change
// the state do not need to decide about the flags.
gboolean dt_assistant_job_set_flags(dt_assistant_job_t *job, dt_imgid_t imgid,
                                    gboolean strong,
                                    gboolean low_confidence);

// Record the revert information of one image (pre-apply history length and,
// when still valid, the in-session snapshot id). A no-op when the image is
// not in the job. Pass history_end -1 to clear it.
gboolean dt_assistant_job_set_revert(dt_assistant_job_t *job,
                                     dt_imgid_t imgid,
                                     int history_end,
                                     int snap_id);

// First image still pending, or NO_IMGID when the job is complete.
dt_imgid_t dt_assistant_job_next_pending(const dt_assistant_job_t *job);
void dt_assistant_job_progress(const dt_assistant_job_t *job, guint *done,
                               guint *total);

// Default path in the user cache directory, for a job id.
char *dt_assistant_job_default_path(const char *id);

// Newest job file in the default jobs directory, or NULL when there is none.
// Free with g_free().
char *dt_assistant_job_latest_path(void);

// State of one image, or DT_ASSISTANT_JOB_PENDING when it is not in the job.
dt_assistant_job_state_t dt_assistant_job_state(const dt_assistant_job_t *job,
                                                dt_imgid_t imgid);

// Image ids still pending, in job order. Free with g_list_free().
GList *dt_assistant_job_pending_images(const dt_assistant_job_t *job);

// Hash of the module catalogue and the allowed list. Two runs that would clamp
// values differently produce different hashes, so a job written with another
// catalogue is rejected at load time rather than resumed with wrong bounds.
const char *dt_assistant_job_catalog_hash(void);

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on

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

struct dt_develop_t;

typedef struct
{
  char *operation;
  char *param;
  float current;
  float proposed;
  char *reason;
  gboolean apply;
  gboolean will_enable;
} dt_assistant_change_t;

typedef struct
{
  char *summary;
  GPtrArray *changes;
} dt_assistant_plan_t;

// Bit mask describing what an explicit user request asks for. Zero means no
// recognised scope, so the plan is left untouched.
typedef enum
{
  DT_ASSISTANT_INTENT_NONE = 0,
  DT_ASSISTANT_INTENT_COLOR = 1u << 0,
  DT_ASSISTANT_INTENT_EXPOSURE = 1u << 1,
  DT_ASSISTANT_INTENT_TONALITY = 1u << 2,
  DT_ASSISTANT_INTENT_DETAIL = 1u << 3,
} dt_assistant_intent_t;

char *dt_assistant_system_prompt(guint intent);
char *dt_assistant_system_prompt_for_dev(struct dt_develop_t *dev, guint intent);
guint dt_assistant_request_intent(const char *request);
char *dt_assistant_intent_prompt(guint intent, gboolean explicit_request);
guint dt_assistant_plan_limit_to_intent(dt_assistant_plan_t *plan,
                                        guint intent,
                                        char **note);
gboolean dt_assistant_module_float(const char *operation,
                                   const char *param,
                                   float *value);
gboolean dt_assistant_module_float_for_dev(struct dt_develop_t *dev,
                                           const char *operation,
                                           const char *param,
                                           float *value);
// the tonal engine selected by the tone & texture preference. Automatic uses
// the active module and falls back to Tone & Texture.
const char *dt_assistant_tone_engine_for_dev(struct dt_develop_t *dev);

dt_assistant_plan_t *dt_assistant_plan_parse(const char *json, char **error);
guint dt_assistant_plan_sanitize(dt_assistant_plan_t *plan, char **error);
guint dt_assistant_plan_trim(dt_assistant_plan_t *plan, char **note);
// Same trim/validate rules against an explicit develop copy, for the
// lighttable batch: they must see the target image's modules, not the live
// darkroom image.
guint dt_assistant_plan_trim_for_dev(struct dt_develop_t *dev,
                                     dt_assistant_plan_t *plan,
                                     char **note);
void dt_assistant_plan_merge(dt_assistant_plan_t *base,
                             const dt_assistant_plan_t *delta);
guint dt_assistant_plan_clamp_values(dt_assistant_plan_t *plan, char **note);
guint dt_assistant_plan_clamp_values_for_dev(struct dt_develop_t *dev,
                                             dt_assistant_plan_t *plan,
                                             char **note);
void dt_assistant_plan_free(dt_assistant_plan_t *plan);
dt_assistant_plan_t *dt_assistant_plan_copy(const dt_assistant_plan_t *plan);
char *dt_assistant_plan_to_json(const dt_assistant_plan_t *plan);
gboolean dt_assistant_plan_validate(dt_assistant_plan_t *plan, char **error);
gboolean dt_assistant_plan_validate_for_dev(struct dt_develop_t *dev,
                                            dt_assistant_plan_t *plan,
                                            char **error);
char *dt_assistant_plan_allowed_windows(dt_assistant_plan_t *plan);
gboolean dt_assistant_plan_add_exposure_adjustment(dt_assistant_plan_t *plan,
                                                   float exposure_ev);
gboolean dt_assistant_plan_add_exposure_adjustment_for_dev(
  struct dt_develop_t *dev,
  dt_assistant_plan_t *plan,
  float exposure_ev);
// Deterministic batch fallback: read the bias/suggestion from the stats JSON
// and add the exposure change when it is allowed for this request.
gboolean dt_assistant_plan_add_exposure_from_stats(
  struct dt_develop_t *dev,
  dt_assistant_plan_t *plan,
  const char *stats_json,
  gboolean explicit_request,
  guint intent);

gboolean dt_assistant_apply(dt_assistant_plan_t *plan,
                            GPtrArray **revert,
                            char **error);

typedef struct dt_assistant_apply_session_t dt_assistant_apply_session_t;

dt_assistant_apply_session_t *dt_assistant_apply_session_new(void);
gboolean dt_assistant_apply_session_begin(dt_assistant_apply_session_t *session,
                                          char **error);
gboolean dt_assistant_apply_session_step(dt_assistant_apply_session_t *session,
                                         dt_assistant_plan_t *plan,
                                         char **error);
gboolean dt_assistant_apply_session_revert(dt_assistant_apply_session_t *session,
                                           char **error);
gboolean dt_assistant_apply_session_has_changes(
  const dt_assistant_apply_session_t *session);
void dt_assistant_apply_session_free(dt_assistant_apply_session_t *session);

gboolean dt_assistant_revert(GPtrArray *revert, char **error);
void dt_assistant_revert_free(GPtrArray *revert);

// Headless per-image apply used by the lighttable batch. On input *snap_id is
// 0 to create a snapshot, or a snapshot id returned by an earlier step (or by
// dt_assistant_auto_apply_image()) to reuse it. The caller owns the snapshot
// and can restore it with dt_assistant_revert_image().
gboolean dt_assistant_apply_plan_to_image(const dt_imgid_t imgid,
                                          dt_assistant_plan_t *plan,
                                          int *snap_id,
                                          int *history_end,
                                          char **error);

// Apply the configured auto 3DCF/AGX steps directly to the image, reusing or
// creating the snapshot passed in *snap_id. Returns the number of modules
// changed (0 when the options are off or the modules are not enabled).
typedef struct
{
  gboolean auto_3dcf;
  int auto_3dcf_mode;
  gboolean auto_3dcf_look;
  int auto_3dcf_look_value;
  gboolean auto_agx_levels;
  gboolean auto_agx_pivot;
} dt_assistant_auto_config_t;

guint dt_assistant_auto_apply_image(const dt_imgid_t imgid,
                                    const dt_assistant_auto_config_t *config,
                                    int *snap_id,
                                    int *history_end,
                                    char **error);

// Auto 3DCF alone, through the same headless path as the lighttable batch (a
// `prem:` sample of the module input, the configured mode, policy B with the
// upstream exposure). The darkroom uses it so both views compute the same
// numbers. Returns 1 when the module changed, 0 otherwise.
guint dt_assistant_auto_apply_3dcf_image(
  const dt_imgid_t imgid,
  const dt_assistant_auto_config_t *config,
  int *snap_id,
  int *history_end,
  char **error);
gboolean dt_assistant_revert_image(const dt_imgid_t imgid,
                                   int snap_id,
                                   int history_end,
                                   char **error);

// Durable revert: truncate the image history back to `history_end` in the
// database. Use this when the in-memory snapshot is no longer available, e.g.
// after a restart. `history_end` is the pre-apply history length recorded in
// the job (-1 means "no revert information").
gboolean dt_assistant_revert_history(const dt_imgid_t imgid,
                                     int history_end,
                                     char **error);

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on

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
  Headless bench harness for the assistant batch path.

  It runs the same stages as _batch_thread() in src/libs/ai_assistant.c, in the
  same order and with the same public entry points: automatic 3DCF/AGX, image
  load, statistics, vision plan, deterministic fast path, plan sanitising and
  apply. It then prints one CSV line per image, so a campaign can be attributed
  (which stage costs what) instead of only totalled.

  This is NOT a unit test and is not registered with ctest: it needs a real
  catalogue, the source images on disk and, for the vision stage, a running
  model server. It also writes history, tags and labels through the normal
  assistant functions, so it MUST run on a copy of the catalogue.

  Every call below goes through a local dt_develop_t (dt_dev_init(&dev, FALSE))
  or through a function that builds one internally, so no GTK and no darkroom
  view are required. `load_data` stays FALSE in dt_init(), like src/cltest:
  the real catalogue comes from --library, and data.db (presets, styles, tags)
  is attached in memory, so nothing is written outside the catalogue copy.

  Usage:
    export DT_BENCH_IDS=/tmp/bench/ids.txt     # one imgid per line (required)
    export DT_BENCH_CSV=/tmp/bench/run.csv     # default: stdout
    export DT_BENCH_REQUEST="..."              # default: the lighttable default
    export DT_BENCH_LIMIT=50                   # default: all
    export DT_BENCH_VISION=0                   # skip the model stage
    export DT_BENCH_APPLY=0                    # plan without writing history
    export DT_BENCH_AUTO=0                     # skip auto 3DCF/AGX
    ./build/bin/tests/unittests/assistant/bench_assistant \
      --configdir /tmp/bench --library /tmp/bench/library.db -d ai

  The same stages are also logged by the application itself under -d ai
  ("[assistant] batch <imgid> timings: ..."), but only inside a real batch run.
*/

#include "common/darktable.h"

#include "common/assistant/assistant_actions.h"
#include "common/assistant/assistant_candidates.h"
#include "common/assistant/assistant_catalog.h"
#include "common/assistant/assistant_provider.h"
#include "common/assistant/assistant_stats.h"
#include "common/assistant/assistant_vision.h"
#include "control/conf.h"
#include "develop/develop.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct
{
  dt_assistant_config_t config;
  dt_assistant_auto_config_t auto_cfg;
  const char *request;
  guint intent;
  gboolean auto_steps;
  gboolean vision;
  gboolean apply;
  float exposure_bias;
} dt_bench_t;

static double _since(const gint64 started_us)
{
  return (double)(g_get_monotonic_time() - started_us) / 1e6;
}

/* Locale-independent number for the CSV: the bench runs under the user's
   locale, where printf("%f") would emit a comma and break the columns. */
static void _num(char *buffer, const gsize size, const double value)
{
  g_ascii_formatd(buffer, size, "%.3f", value);
}

/* Mirrors _auto_3dcf_mode() in src/libs/ai_assistant.c: keep both in sync. */
static int _auto_3dcf_mode(void)
{
  const char *value = dt_conf_get_string_const(DT_ASSISTANT_CONF_AUTO_3DCF_MODE);
  if(!g_strcmp0(value, "contrasty")) return 0;
  if(!g_strcmp0(value, "soft")) return 2;
  return 1;
}

/* Mirrors _batch_default_request() in src/libs/ai_assistant.c. */
static const char *_default_request(void)
{
  return _("Analyze the current settings and propose up to 5 conservative "
           "slider adjustments for a first pass. Return JSON only.");
}

static gboolean _env_flag(const char *name, const gboolean fallback)
{
  const char *value = g_getenv(name);
  if(!value || !*value) return fallback;
  return !g_strcmp0(value, "1") || !g_strcmp0(value, "true")
         || !g_strcmp0(value, "yes");
}

/* One image, stage by stage: the same order as _batch_thread(). */
static void _bench_image(const dt_imgid_t imgid, const dt_bench_t *bench,
                         FILE *out)
{
  const gint64 item_started_us = g_get_monotonic_time();
  double auto_s = 0.0, load_s = 0.0, stats_s = 0.0;
  double llm_s = 0.0, parse_s = 0.0, apply_s = 0.0;
  const char *source = "-";
  char *note = NULL;
  int snap_id = 0;
  int history_end = 0;
  guint auto_applied = 0;
  gboolean applied = FALSE;

  if(bench->auto_steps)
  {
    char *auto_error = NULL;
    const gint64 stage_us = g_get_monotonic_time();
    auto_applied = dt_assistant_auto_apply_image(imgid, &bench->auto_cfg,
                                                 &snap_id, &history_end,
                                                 &auto_error);
    auto_s = _since(stage_us);
    if(auto_error)
    {
      note = g_strdup(auto_error);
      g_free(auto_error);
    }
  }

  // The fast path needs the target image's modules, so the dev copy must exist
  // before the plan is built, exactly like the batch.
  dt_develop_t dev;
  const gint64 load_us = g_get_monotonic_time();
  dt_dev_init(&dev, FALSE);
  dt_dev_load_image(&dev, imgid);
  dt_dev_pop_history_items_ext(&dev, dev.history_end);
  load_s = _since(load_us);

  char *stats_error = NULL;
  const gint64 stats_us = g_get_monotonic_time();
  char *stats = dt_assistant_stats_build(imgid, bench->exposure_bias,
                                         &stats_error);
  stats_s = _since(stats_us);

  dt_assistant_plan_t *plan = NULL;
  char *plan_parse_error = NULL;

  if(!stats && !note)
    note = stats_error ? g_strdup(stats_error) : g_strdup("no statistics");

  if(stats && bench->vision)
  {
    char *plan_json = NULL;
    char *diagnosis = NULL;
    char *vision_error = NULL;
    const gint64 llm_us = g_get_monotonic_time();
    const gboolean vision_done
      = dt_assistant_vision_plan(&bench->config, imgid, stats, bench->request,
                                 FALSE, FALSE, NULL, &plan_json, &diagnosis,
                                 &vision_error);
    llm_s = _since(llm_us);
    if(vision_done)
    {
      const gint64 parse_us = g_get_monotonic_time();
      plan = dt_assistant_plan_parse(plan_json, &plan_parse_error);
      parse_s += _since(parse_us);
      source = "model";
    }
    else if(!note)
      note = vision_error ? g_strdup(vision_error)
                          : g_strdup("vision stage failed");
    g_free(vision_error);
    g_free(plan_json);
    g_free(diagnosis);
  }

  if(!plan && stats)
  {
    char *json = dt_assistant_candidates_json_for_dev(&dev, stats,
                                                      bench->intent, NULL);
    if(json)
    {
      const gint64 parse_us = g_get_monotonic_time();
      plan = dt_assistant_plan_parse(json, &plan_parse_error);
      parse_s += _since(parse_us);
      source = "fast path";
    }
    g_free(json);
  }

  if(plan)
  {
    dt_assistant_plan_sanitize(plan, NULL);
    if(bench->intent)
      dt_assistant_plan_limit_to_intent(plan, bench->intent, NULL);
    dt_assistant_plan_clamp_values_for_dev(&dev, plan, NULL);

    char *validate_error = NULL;
    if(!dt_assistant_plan_validate_for_dev(&dev, plan, &validate_error))
    {
      if(!note)
        note = validate_error ? g_strdup(validate_error)
                              : g_strdup("invalid plan");
      g_free(validate_error);
      dt_assistant_plan_free(plan);
      plan = NULL;
      source = "invalid";
    }
  }

  if(plan && bench->apply)
  {
    char *apply_error = NULL;
    const gint64 apply_us = g_get_monotonic_time();
    applied = dt_assistant_apply_plan_to_image(imgid, plan, &snap_id,
                                               &history_end, &apply_error);
    apply_s = _since(apply_us);
    if(!applied && !note)
      note = apply_error ? g_strdup(apply_error) : g_strdup("apply failed");
    g_free(apply_error);
  }
  else if(plan && !bench->apply)
    source = "planned";

  if(!plan && !strcmp(source, "-") && !note)
    note = plan_parse_error ? g_strdup(plan_parse_error)
                            : g_strdup("no plan");

  char total_c[G_ASCII_DTOSTR_BUF_SIZE], auto_c[G_ASCII_DTOSTR_BUF_SIZE];
  char load_c[G_ASCII_DTOSTR_BUF_SIZE], stats_c[G_ASCII_DTOSTR_BUF_SIZE];
  char llm_c[G_ASCII_DTOSTR_BUF_SIZE], parse_c[G_ASCII_DTOSTR_BUF_SIZE];
  char apply_c[G_ASCII_DTOSTR_BUF_SIZE];
  _num(total_c, sizeof(total_c), _since(item_started_us));
  _num(auto_c, sizeof(auto_c), auto_s);
  _num(load_c, sizeof(load_c), load_s);
  _num(stats_c, sizeof(stats_c), stats_s);
  _num(llm_c, sizeof(llm_c), llm_s);
  _num(parse_c, sizeof(parse_c), parse_s);
  _num(apply_c, sizeof(apply_c), apply_s);

  fprintf(out, "%d,%s,%s,%s,%s,%s,%s,%s,%s,%d,%u,\"%s\"\n",
          imgid, total_c, auto_c, load_c, stats_c, llm_c, parse_c, apply_c,
          source, applied ? 1 : 0, auto_applied, note ? note : "");

  g_free(note);
  dt_assistant_plan_free(plan);
  g_free(plan_parse_error);
  g_free(stats);
  g_free(stats_error);
  dt_dev_cleanup(&dev);
}

int main(int argc, char *argv[])
{
  int result = 1;

  if(dt_init(argc, argv, FALSE, FALSE, NULL)) goto end;

  const char *ids_path = g_getenv("DT_BENCH_IDS");
  if(!ids_path || !*ids_path)
  {
    fprintf(stderr, "bench_assistant: DT_BENCH_IDS is not set\n");
    dt_cleanup();
    goto end;
  }

  char *contents = NULL;
  gsize length = 0;
  if(!g_file_get_contents(ids_path, &contents, &length, NULL))
  {
    fprintf(stderr, "bench_assistant: cannot read %s\n", ids_path);
    dt_cleanup();
    goto end;
  }

  const char *csv_path = g_getenv("DT_BENCH_CSV");
  FILE *out = stdout;
  if(csv_path && *csv_path)
  {
    out = g_fopen(csv_path, "w");
    if(!out)
    {
      fprintf(stderr, "bench_assistant: cannot write %s\n", csv_path);
      g_free(contents);
      dt_cleanup();
      goto end;
    }
  }

  dt_bench_t bench = { 0 };
  bench.config = dt_assistant_config_load();
  bench.auto_steps = _env_flag("DT_BENCH_AUTO", TRUE);
  bench.vision = _env_flag("DT_BENCH_VISION", bench.config.send_image);
  bench.apply = _env_flag("DT_BENCH_APPLY", TRUE);
  const char *request = g_getenv("DT_BENCH_REQUEST");
  bench.request = (request && *request) ? request : _default_request();
  bench.intent = dt_assistant_request_intent(bench.request);
  bench.exposure_bias = CLAMP(dt_conf_get_float(DT_ASSISTANT_CONF_EXPOSURE_BIAS),
                              -2.0f, 2.0f);
  bench.auto_cfg.auto_3dcf = dt_conf_get_bool(DT_ASSISTANT_CONF_AUTO_3DCF);
  bench.auto_cfg.auto_3dcf_mode = _auto_3dcf_mode();
  bench.auto_cfg.auto_3dcf_look = dt_conf_get_bool(DT_ASSISTANT_CONF_AUTO_3DCF_LOOK);
  bench.auto_cfg.auto_3dcf_look_value
    = dt_conf_get_int(DT_ASSISTANT_CONF_AUTO_3DCF_LOOK_VALUE);
  bench.auto_cfg.auto_agx_levels = dt_conf_get_bool(DT_ASSISTANT_CONF_AUTO_AGX_LEVELS);
  bench.auto_cfg.auto_agx_pivot = dt_conf_get_bool(DT_ASSISTANT_CONF_AUTO_AGX_PIVOT);

  const char *limit_env = g_getenv("DT_BENCH_LIMIT");
  const int limit = (limit_env && *limit_env) ? atoi(limit_env) : 0;

  fprintf(out, "imgid,total_s,auto_s,load_s,stats_s,llm_s,parse_s,apply_s,"
               "src,applied,auto_applied,note\n");

  int done = 0;
  int failed = 0;
  const gint64 run_started_us = g_get_monotonic_time();

  for(char *cursor = contents; cursor && *cursor;)
  {
    while(*cursor == ' ' || *cursor == '\t' || *cursor == '\n'
          || *cursor == '\r' || *cursor == ',')
      cursor++;
    if(!*cursor) break;

    char *end = NULL;
    const long value = strtol(cursor, &end, 10);
    if(end == cursor) break;
    cursor = end;

    const dt_imgid_t imgid = (dt_imgid_t)value;
    if(!dt_is_valid_imgid(imgid)) continue;
    if(limit > 0 && done >= limit) break;

    _bench_image(imgid, &bench, out);
    done++;
  }

  const double total = _since(run_started_us);
  fprintf(stderr, "bench_assistant: %d image(s) in %.1f s (%.2f s/image), "
                  "vision=%d apply=%d auto=%d\n",
          done, total, done ? total / (double)done : 0.0, bench.vision ? 1 : 0,
          bench.apply ? 1 : 0, bench.auto_steps ? 1 : 0);
  (void)failed;

  if(out != stdout) fclose(out);
  dt_assistant_config_clear(&bench.config);
  g_free(contents);
  dt_cleanup();
  result = 0;

end:
  return result;
}

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on

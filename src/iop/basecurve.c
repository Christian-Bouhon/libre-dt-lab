/*
    This file is part of darktable,
    Copyright (C) 2010-2026 darktable developers
    Libre DT-lab Edition (C) 2026 Christian Bouhon.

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

    ---------------------------------------------------------------------------
    Acknowledgments and Technical References (Libre DT-lab):

    This basecurve module has been extended to include advanced color volume 
    and tone management. Our thanks to the following works:

    - Oklab color space : Björn Ottosson (2020), A perceptual color space for image processing
      https://bottosson.github.io/posts/oklab/
        
    - ACES tonal curve : approximation (Modes 1, 2 & 3) : Stephen Hill / BakingLab, RRTAndODTFit approximation
      https://github.com/TheRealMJP/BakingLab/blob/master/BakingLab/ACES.hlsl
        
    - ACES 1.0 tonal curve : approximation (Mode 1 : Kinematic) : Krzysztof Narkowicz (2016), ACES Filmic Tone Mapping Curve 
      https://knarkowicz.wordpress.com/2016/01/06/aces-filmic-tone-mapping-curve/
        
    - JzAzBz (used in the Kinematic and Dynamic modes of the same module) : Muhammad Safdar et al. (2017), Perceptually uniform color space for image signals including high dynamic range and wide gamut , Optics Express 
      https://opg.optica.org/oe/fulltext.cfm?uri=oe-25-13-15131
        
    - Gamut compression & OpenDRT (source of inspiration for the vector norm and pre-tonescale Brilliance) : Jed Smith 
      https://github.com/jedypod/gamut-compress
      https://github.com/jedypod/open-display-transform
    ---------------------------------------------------------------------------
*/

#include "bauhaus/bauhaus.h"
#include "common/colorspaces_inline_conversions.h"
#include "common/debug.h"
#include "common/imagebuf.h"
#include "common/image.h"
#include "common/math.h"
#include "common/opencl.h"
#include "common/rgb_norms.h"
#include "control/control.h"
#include "develop/develop.h"
#include "develop/imageop.h"
#include "develop/imageop_math.h"
#include "develop/imageop_gui.h"
#include "develop/tiling.h"
#include "dtgtk/drawingarea.h"
#include "gui/draw.h"
#include "gui/gtk.h"
#include "gui/presets.h"
#include "gui/accelerators.h"
#include "develop/preview_data.h"
#include "iop/iop_api.h"
#include "imageio/imageio_common.h"
#include <regex.h>
#include <assert.h>
#include <gtk/gtk.h>
#include <inttypes.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#define DT_GUI_CURVE_EDITOR_INSET DT_PIXEL_APPLY_DPI(5)
#define DT_IOP_TONECURVE_RES 256
#define MAXNODES 20

#define ACES_EXPOSURE_ADJUST 2.0f
#define EXPOSURE_BOOST_EV    0.25f
#define ROLLOFF_THRESHOLD 0.80f

DT_MODULE_INTROSPECTION(13, dt_iop_basecurve_params_t)

typedef struct dt_iop_basecurve_node_t
{
  float x; // $MIN: 0.0 $MAX: 1.0
  float y; // $MIN: 0.0 $MAX: 1.0
} dt_iop_basecurve_node_t;

typedef struct dt_iop_basecurve_params_t
{
  // three curves (c, ., .) with max number of nodes
  // the other two are reserved, maybe we'll have cam rgb at some point.
  dt_iop_basecurve_node_t basecurve[3][MAXNODES];
  int basecurve_nodes[3]; // $MIN: 0 $MAX: MAXNODES $DEFAULT: 0
  int basecurve_type[3];  // $MIN: 0 $MAX: MONOTONE_HERMITE $DEFAULT: MONOTONE_HERMITE
  int exposure_fusion;    // number of exposure fusion steps $DEFAULT: 0 $DESCRIPTION: "fusion"
  float exposure_stops;   // number of stops between fusion images $MIN: 0.01 $MAX: 4.0 $DEFAULT: 1.0 $DESCRIPTION: "exposure shift"
  float exposure_bias;    // whether to do exposure-fusion with over or under-exposure $MIN: -1.0 $MAX: 1.0 $DEFAULT: 1.0 $DESCRIPTION: "exposure bias"
  dt_iop_rgb_norms_t preserve_colors; /* $DEFAULT: DT_RGB_NORM_LUMINANCE $DESCRIPTION: "preserve colors" */
  int workflow_mode;      // $DEFAULT: 2
  float shadow_lift;      // $MIN: 0.0 $MAX: 2.0 $DEFAULT: 1.0 $DESCRIPTION: "shadow correction"
  float highlight_gain;   // $MIN: 0.0 $MAX: 2.0 $DEFAULT: 1.0 $DESCRIPTION: "highlight gain"
  float ucs_saturation_balance; // $MIN: -0.75 $MAX: 0.75 $DEFAULT: 0.2 $DESCRIPTION: "balance saturation ucs"
  float saturation_boost; // $MIN: -1.0 $MAX: 1.0 $DEFAULT: 0.0 $DESCRIPTION: "saturation boost ucs"
  float gamut_strength;   // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 0.0 $DESCRIPTION: "gamut compression"
  float highlight_corr;   // $MIN: -1.0 $MAX: 1.0 $DEFAULT: 0.0 $DESCRIPTION: "highlight hue/sat"
  int color_space;       // $DEFAULT: 2 $DESCRIPTION: "color space"
  int color_look;         // $DEFAULT: 0 $DESCRIPTION: "color look style"
  float look_opacity;     // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 1.0 $DESCRIPTION: "look opacity"
  float use_rolloff;      // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 1.0 $DESCRIPTION: "highlight roll-off"
  float contrast_brilliance_power; // $MIN: 0.75 $MAX: 1.25 $DEFAULT: 1.0 $DESCRIPTION: "contrast"
  float purity_boost;  // $MIN: -0.5 $MAX: 1.0 $DEFAULT: 0.0 $DESCRIPTION: "purity boost"
  float gamut_threshold_c; // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 0.15 $DESCRIPTION: "threshold cyan"
  float gamut_threshold_m; // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 0.15 $DESCRIPTION: "threshold magenta"
  float gamut_threshold_y; // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 0.15 $DESCRIPTION: "threshold yellow"
  float gamut_limit_c;     // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 0.20 $DESCRIPTION: "limit cyan"
  float gamut_limit_m;     // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 0.30 $DESCRIPTION: "limit magenta"
  float gamut_limit_y;     // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 0.20 $DESCRIPTION: "limit yellow"
} dt_iop_basecurve_params_t;

static const float color_looks[11][9] = {
  {1.000f, 0.000f, 0.000f,  0.000f, 1.000f, 0.000f,  0.000f, 0.000f, 1.000f}, // 1. neutral
  {1.076f, -0.047f, -0.058f, -0.014f, 1.044f, -0.052f, -0.105f, 0.049f, 1.076f}, // 2. natural look
  {1.029f, -0.023f, -0.002f, -0.008f, 1.008f, 0.007f, -0.074f, 0.046f, 1.010f}, // 3. portrait
  {1.074f, -0.054f, -0.071f, 0.006f, 1.009f, -0.059f, -0.103f, 0.060f, 1.086f}, // 4. vibrant
  {1.084f, -0.006f, -0.093f, -0.074f, 1.008f, 0.060f, -0.011f, 0.005f, 1.024f}, // 5. nature
  {1.218f, -0.119f, -0.099f, 0.007f, 1.076f, -0.069f, -0.192f, 0.048f, 1.154f}, // 6. blue sky
  {1.050f, 0.020f, -0.010f, -0.020f, 1.020f, 0.000f, -0.010f, -0.020f, 1.030f}, // 7. soft warm
  {1.082f, -0.051f, -0.047f, -0.020f, 1.052f, -0.045f, 0.103f, 0.042f, 1.073f}, // 8. soft
  {0.980f, -0.010f, -0.010f,  0.000f, 1.050f, -0.020f,  0.020f, 0.010f, 1.100f}, // 9. deep cool
  {1.020f, -0.010f, -0.010f, -0.030f, 1.040f, -0.010f, 0.000f, -0.030f, 1.030f}, // 10. authentic cinema
  {1.067f, -0.049f, -0.031f, -0.017f, 1.033f, -0.026f, -0.088f, 0.042f, 1.055f}  // 11. bright atmosphere
};

int legacy_params(dt_iop_module_t *self,
                  const void *const old_params,
                  const int old_version,
                  void **new_params,
                  int32_t *new_params_size,
                  int *new_version)
{
  typedef struct dt_iop_basecurve_params_v6_t
  {
    // three curves (c, ., .) with max number of nodes
    // the other two are reserved, maybe we'll have cam rgb at some point.
    dt_iop_basecurve_node_t basecurve[3][MAXNODES];
    int basecurve_nodes[3];
    int basecurve_type[3];
    int exposure_fusion;
    float exposure_stops;
    float exposure_bias;
    dt_iop_rgb_norms_t preserve_colors;
  } dt_iop_basecurve_params_v6_t;

 if(old_version == 1)
  {
    typedef struct dt_iop_basecurve_params_v1_t
    {
      float tonecurve_x[6], tonecurve_y[6];
      int tonecurve_preset;
    } dt_iop_basecurve_params_v1_t;

    const dt_iop_basecurve_params_v1_t *o = (dt_iop_basecurve_params_v1_t *)old_params;
    dt_iop_basecurve_params_v6_t *n = malloc(sizeof(dt_iop_basecurve_params_v6_t));

    // start with a fresh copy of default parameters
    // unfortunately default_params aren't inited at this stage.
    *n = (dt_iop_basecurve_params_v6_t)
      { {
          { { 0.0, 0.0 }, { 1.0, 1.0 } },
        },
        { 2, 3, 3 },
        { MONOTONE_HERMITE, MONOTONE_HERMITE, MONOTONE_HERMITE } , 0, 1};

    for(int k = 0; k < 6; k++) n->basecurve[0][k].x = o->tonecurve_x[k];
    for(int k = 0; k < 6; k++) n->basecurve[0][k].y = o->tonecurve_y[k];
    n->basecurve_nodes[0] = 6;
    n->basecurve_type[0] = CUBIC_SPLINE;
    n->exposure_fusion = 0;
    n->exposure_stops = 1;
    n->exposure_bias = 1.0;
    n->preserve_colors = DT_RGB_NORM_NONE;

    *new_params = n;
    *new_params_size = sizeof(dt_iop_basecurve_params_v6_t);
    *new_version = 6;
    return 0;
  }
  if(old_version == 2)
  {
    typedef struct dt_iop_basecurve_params_v2_t
    {
      // three curves (c, ., .) with max number of nodes
      // the other two are reserved, maybe we'll have cam rgb at some point.
      dt_iop_basecurve_node_t basecurve[3][MAXNODES];
      int basecurve_nodes[3];
      int basecurve_type[3];
    } dt_iop_basecurve_params_v2_t;

    dt_iop_basecurve_params_v2_t *o = (dt_iop_basecurve_params_v2_t *)old_params;
    dt_iop_basecurve_params_v6_t *n = malloc(sizeof(dt_iop_basecurve_params_v6_t));

    memcpy(n, o, sizeof(dt_iop_basecurve_params_v2_t));
    n->exposure_fusion = 0;
    n->exposure_stops = 1;
    n->exposure_bias = 1.0;
    n->preserve_colors = DT_RGB_NORM_NONE;

    *new_params = n;
    *new_params_size = sizeof(dt_iop_basecurve_params_v6_t);
    *new_version = 6;
    return 0;
  }
  if(old_version == 3)
  {
    typedef struct dt_iop_basecurve_params_v3_t
    {
      // three curves (c, ., .) with max number of nodes
      // the other two are reserved, maybe we'll have cam rgb at some point.
      dt_iop_basecurve_node_t basecurve[3][MAXNODES];
      int basecurve_nodes[3];
      int basecurve_type[3];
      int exposure_fusion;  // number of exposure fusion steps
      float exposure_stops; // number of stops between fusion images
    } dt_iop_basecurve_params_v3_t;

    dt_iop_basecurve_params_v3_t *o = (dt_iop_basecurve_params_v3_t *)old_params;
    dt_iop_basecurve_params_v6_t *n = malloc(sizeof(dt_iop_basecurve_params_v6_t));
    memcpy(n, o, sizeof(dt_iop_basecurve_params_v3_t));
    n->exposure_stops =
      (o->exposure_fusion == 0 && o->exposure_stops == 0) ? 1.0f : o->exposure_stops;
    n->exposure_bias = 1.0;
    n->preserve_colors = DT_RGB_NORM_NONE;

    *new_params = n;
    *new_params_size = sizeof(dt_iop_basecurve_params_v6_t);
    *new_version = 6;
    return 0;
  }
  if(old_version == 4)
  {
    // same as v3 but semantics/defaults changed
    typedef struct dt_iop_basecurve_params_v4_t
    {
      // three curves (c, ., .) with max number of nodes
      // the other two are reserved, maybe we'll have cam rgb at some point.
      dt_iop_basecurve_node_t basecurve[3][MAXNODES];
      int basecurve_nodes[3];
      int basecurve_type[3];
      int exposure_fusion;  // number of exposure fusion steps
      float exposure_stops; // number of stops between fusion images
    } dt_iop_basecurve_params_v4_t;

    dt_iop_basecurve_params_v4_t *o = (dt_iop_basecurve_params_v4_t *)old_params;
    dt_iop_basecurve_params_v6_t *n = malloc(sizeof(dt_iop_basecurve_params_v6_t));

    memcpy(n, o, sizeof(dt_iop_basecurve_params_v4_t));
    n->exposure_bias = 1.0;
    n->preserve_colors = DT_RGB_NORM_NONE;

    *new_params = n;
    *new_params_size = sizeof(dt_iop_basecurve_params_v6_t);
    *new_version = 6;
    return 0;
  }
  if(old_version == 5)
  {
    typedef struct dt_iop_basecurve_params_v5_t
    {
      // three curves (c, ., .) with max number of nodes
      // the other two are reserved, maybe we'll have cam rgb at some point.
      dt_iop_basecurve_node_t basecurve[3][MAXNODES];
      int basecurve_nodes[3];
      int basecurve_type[3];
      int exposure_fusion;    // number of exposure fusion steps
      float exposure_stops;   // number of stops between fusion images
      float exposure_bias;    // whether to do exposure-fusion with over or under-exposure
    } dt_iop_basecurve_params_v5_t;

    dt_iop_basecurve_params_v5_t *o = (dt_iop_basecurve_params_v5_t *)old_params;
    dt_iop_basecurve_params_v6_t *n = malloc(sizeof(dt_iop_basecurve_params_v6_t));
    memcpy(n, o, sizeof(dt_iop_basecurve_params_v5_t));
    n->preserve_colors = DT_RGB_NORM_NONE;

    *new_params = n;
    *new_params_size = sizeof(dt_iop_basecurve_params_v6_t);
    *new_version = 6;
    return 0;
  }
  if(old_version == 6)
  {
    const dt_iop_basecurve_params_v6_t *o = (dt_iop_basecurve_params_v6_t *)old_params;
    dt_iop_basecurve_params_t *n = calloc(1, sizeof(dt_iop_basecurve_params_t));
    memcpy(n, o, sizeof(dt_iop_basecurve_params_v6_t));
    n->workflow_mode = 0;
    n->shadow_lift = 1.0f;
    n->highlight_gain = 1.0f;
    n->ucs_saturation_balance = 0.0f;
    n->gamut_strength = 0.0f;
    n->highlight_corr = 0.0f;
    n->color_space = 2;
    n->color_look = 0;
    n->look_opacity = 1.0f;

    *new_params = n;
    *new_params_size = sizeof(dt_iop_basecurve_params_t);
    *new_version = 7;
    return 0;
  }
  if(old_version == 7)
  {
    typedef struct dt_iop_basecurve_params_v7_t
    {
      dt_iop_basecurve_node_t basecurve[3][MAXNODES];
      int basecurve_nodes[3];
      int basecurve_type[3];
      int exposure_fusion;
      float exposure_stops;
      float exposure_bias;
      dt_iop_rgb_norms_t preserve_colors;
      int workflow_mode;
      float shadow_lift;
      float highlight_gain;
      float ucs_saturation_balance;
      float gamut_strength;
      float highlight_corr;
      int color_space;
      int color_look;
      float look_opacity;
    } dt_iop_basecurve_params_v7_t;
    const dt_iop_basecurve_params_v7_t *o = (dt_iop_basecurve_params_v7_t *)old_params;
    dt_iop_basecurve_params_t *n = calloc(1, sizeof(dt_iop_basecurve_params_t));
    // v7 has no saturation_boost: copy the common prefix and map the tail
    // field by field, or everything from gamut_strength on shifts one slot.
    memcpy(n, o, offsetof(dt_iop_basecurve_params_v7_t, gamut_strength));
    // Consolidated migration from v7 to v9
    // (v8 exists as a separate path below for the v8->10 transition)
    n->saturation_boost = 0.0f; // saturation boost default (neutral)
    n->gamut_strength = o->gamut_strength;
    n->highlight_corr = o->highlight_corr;
    n->color_space = o->color_space;
    n->color_look = o->color_look;
    n->look_opacity = o->look_opacity;
    n->use_rolloff = 0.0f;      // highlight roll-off default dosage (0%)
    *new_params = n;
    *new_params_size = sizeof(dt_iop_basecurve_params_t);
    *new_version = 9;
    return 0;
  }
  if(old_version == 8)
  {
    typedef struct dt_iop_basecurve_params_v8_t
    {
      dt_iop_basecurve_node_t basecurve[3][MAXNODES];
      int basecurve_nodes[3];
      int basecurve_type[3];
      int exposure_fusion;
      float exposure_stops;
      float exposure_bias;
      dt_iop_rgb_norms_t preserve_colors;
      int workflow_mode;
      float shadow_lift;
      float highlight_gain;
      float ucs_saturation_balance;
      float saturation_boost;
      float gamut_strength;
      float highlight_corr;
      int color_space;
      int color_look;
      float look_opacity;
      float use_rolloff;
    } dt_iop_basecurve_params_v8_t;

    const dt_iop_basecurve_params_v8_t *o = (dt_iop_basecurve_params_v8_t *)old_params;
    dt_iop_basecurve_params_t *n = calloc(1, sizeof(dt_iop_basecurve_params_t));
    memcpy(n, o, sizeof(dt_iop_basecurve_params_v8_t));
    n->contrast_brilliance_power = 1.0f;

    *new_params = n;
    *new_params_size = sizeof(dt_iop_basecurve_params_t);
    *new_version = 10;
    return 0;
  }
  if(old_version == 9)
  {
    typedef struct dt_iop_basecurve_params_v9_t
    {
      dt_iop_basecurve_node_t basecurve[3][MAXNODES];
      int basecurve_nodes[3];
      int basecurve_type[3];
      int exposure_fusion;
      float exposure_stops;
      float exposure_bias;
      dt_iop_rgb_norms_t preserve_colors;
      int workflow_mode;
      float shadow_lift;
      float highlight_gain;
      float ucs_saturation_balance;
      float saturation_boost;
      float gamut_strength;
      float highlight_corr;
      int color_space;
      int color_look;
      float look_opacity;
      float use_rolloff;
    } dt_iop_basecurve_params_v9_t;

    const dt_iop_basecurve_params_v9_t *o = (dt_iop_basecurve_params_v9_t *)old_params;
    dt_iop_basecurve_params_t *n = calloc(1, sizeof(dt_iop_basecurve_params_t));
    memcpy(n, o, sizeof(dt_iop_basecurve_params_v9_t));
    n->contrast_brilliance_power = 1.0f;
    n->purity_boost = 0.0f;
    *new_params = n;
    *new_params_size = sizeof(dt_iop_basecurve_params_t);
    *new_version = 10;
    return 0;
  }
  if(old_version == 10)
  {
    typedef struct dt_iop_basecurve_params_v10_t
    {
      dt_iop_basecurve_node_t basecurve[3][MAXNODES];
      int basecurve_nodes[3];
      int basecurve_type[3];
      int exposure_fusion;
      float exposure_stops;
      float exposure_bias;
      dt_iop_rgb_norms_t preserve_colors;
      int workflow_mode;
      float shadow_lift;
      float highlight_gain;
      float ucs_saturation_balance;
      float saturation_boost;
      float gamut_strength;
      float highlight_corr;
      int color_space;
      int color_look;
      float look_opacity;
      float use_rolloff;
      float contrast_brilliance_power;
      float purity_boost;
    } dt_iop_basecurve_params_v10_t;

    const dt_iop_basecurve_params_v10_t *o = (dt_iop_basecurve_params_v10_t *)old_params;
    dt_iop_basecurve_params_t *n = calloc(1, sizeof(dt_iop_basecurve_params_t));
    memcpy(n, o, sizeof(dt_iop_basecurve_params_v10_t));
    n->gamut_threshold_c = 0.15f;
    n->gamut_threshold_m = 0.15f;
    n->gamut_threshold_y = 0.15f;
    n->gamut_limit_c = 0.20f;
    n->gamut_limit_m = 0.30f;
    n->gamut_limit_y = 0.20f;
    *new_params = n;
    *new_params_size = sizeof(dt_iop_basecurve_params_t);
    *new_version = 11;
    return 0;
  }
  if(old_version == 11)
  {
    const dt_iop_basecurve_params_t *o = (dt_iop_basecurve_params_t *)old_params;
    dt_iop_basecurve_params_t *n = calloc(1, sizeof(dt_iop_basecurve_params_t));
    memcpy(n, o, sizeof(dt_iop_basecurve_params_t));
    n->gamut_threshold_c = 0.15f;
    n->gamut_threshold_m = 0.15f;
    n->gamut_threshold_y = 0.15f;
    n->gamut_limit_c = 0.20f;
    n->gamut_limit_m = 0.30f;
    n->gamut_limit_y = 0.20f;
    *new_params = n;
    *new_params_size = sizeof(dt_iop_basecurve_params_t);
    *new_version = 12;
    return 0;
  }
  if(old_version == 12)
  {
    const dt_iop_basecurve_params_t *o = (const dt_iop_basecurve_params_t *)old_params;
    dt_iop_basecurve_params_t *n = calloc(1, sizeof(dt_iop_basecurve_params_t));
    memcpy(n, o, sizeof(dt_iop_basecurve_params_t));
    const int nlooks = (int)(sizeof(color_looks) / sizeof(color_looks[0]));
    if(o->color_look < 0 || o->color_look >= nlooks)
    {
      // blobs migrated from v7 by older builds were shifted one slot from
      // gamut_strength on: recover the tail from the shifted values.
      int color_space = 2;
      float look_opacity = 1.0f;
      memcpy(&color_space, &o->highlight_corr, sizeof(int));
      memcpy(&look_opacity, &o->color_look, sizeof(float));
      n->color_look = (o->color_space >= 0 && o->color_space < nlooks) ? o->color_space : 0;
      n->color_space = (color_space >= 0 && color_space <= 2) ? color_space : 2;
      n->look_opacity = (look_opacity >= 0.0f && look_opacity <= 1.0f) ? look_opacity : 1.0f;
      n->highlight_corr = (o->gamut_strength >= -1.0f && o->gamut_strength <= 1.0f)
                            ? o->gamut_strength : 0.0f;
      n->gamut_strength = 0.0f;
      n->saturation_boost = 0.0f;
    }
    *new_params = n;
    *new_params_size = sizeof(dt_iop_basecurve_params_t);
    *new_version = 13;
    return 0;
  }
  return 1;
}

typedef struct dt_iop_basecurve_gui_data_t
{
  dt_draw_curve_t *minmax_curve; // curve for gui to draw
  int minmax_curve_type, minmax_curve_nodes;
  GtkDrawingArea *area;
  GtkWidget *fusion, *exposure_step, *exposure_bias, *shadow_lift, *highlight_gain;
  GtkWidget *node_x_slider, *node_y_slider;
  GtkWidget *node_sliders_box;    // container for node sliders, hidden by default
  GtkWidget *btn_toggle_sliders;  // pencil button in graph overlay to toggle sliders
  gboolean   node_sliders_visible; // current visibility state
  GtkWidget *cmb_preserve_colors;
  GtkWidget *workflow_mode;
  GtkWidget *default_workflow;
  double mouse_x, mouse_y;
  int selected;
  int last_selected;
  float draw_ys[DT_IOP_TONECURVE_RES];
  float loglogscale;
  GtkWidget *logbase;
  GtkWidget *ucs_saturation_balance;
  GtkWidget *saturation_boost;
  GtkWidget *use_rolloff;
  GtkWidget *contrast_brilliance_power;
  GtkWidget *gamut_strength;
  GtkWidget *highlight_corr;
  GtkWidget *color_space;
  GtkWidget *color_look;
  GtkWidget *look_opacity;
  GtkWidget *purity_boost;
  GtkWidget *gamut_threshold_c, *gamut_threshold_m, *gamut_threshold_y;
  GtkWidget *gamut_limit_c, *gamut_limit_m, *gamut_limit_y;
  dt_gui_collapsible_section_t gamut_section;
  int last_workflow_mode;
  gboolean look_selected_first_time;
  gboolean in_gui_update; // TRUE while gui_update is running, prevents slider callbacks from adding spurious history
  GtkWidget *colorpicker;
  dt_preview_data_t pd;
  GtkWidget *hover_toggle;
  gboolean hover_editing;
  gboolean cursor_valid;
  gboolean reprocess_pending;
  float cursor_abscissa;
  float cursor_pos_x, cursor_pos_y;
} dt_iop_basecurve_gui_data_t;

typedef struct basecurve_preset_t
{
  const char *name;
  const char *maker;
  const char *model;
  int iso_min;
  float iso_max;
  dt_iop_basecurve_params_t params;
  int filter;
} basecurve_preset_t;

#define m CUBIC_SPLINE

static const basecurve_preset_t basecurve_camera_presets[] = {
  // copy paste your measured basecurve line at the top here, like so (note the exif data and the last 1):
  // clang-format off

  // nikon d750 by Edouard Gomez
  {"Nikon D750", "NIKON CORPORATION", "NIKON D750", 0, FLT_MAX, {{{{0.000000, 0.000000}, {0.018124, 0.026126}, {0.143357, 0.370145}, {0.330116, 0.730507}, {0.457952, 0.853462}, {0.734950, 0.965061}, {0.904758, 0.985699}, {1.000000, 1.000000}}}, {8}, {m}, 0, 0, 0, DT_RGB_NORM_LUMINANCE}, 1},
  // contributed by Stefan Kauerauf
  {"Nikon D5100", "NIKON CORPORATION", "NIKON D5100", 0, FLT_MAX, {{{{0.000000, 0.000000}, {0.001113, 0.000506}, {0.002842, 0.001338}, {0.005461, 0.002470}, {0.011381, 0.006099}, {0.013303, 0.007758}, {0.034638, 0.041119}, {0.044441, 0.063882}, {0.070338, 0.139639}, {0.096068, 0.210915}, {0.137693, 0.310295}, {0.206041, 0.432674}, {0.255508, 0.504447}, {0.302770, 0.569576}, {0.425625, 0.726755}, {0.554526, 0.839541}, {0.621216, 0.882839}, {0.702662, 0.927072}, {0.897426, 0.990984}, {1.000000, 1.000000}}}, {20}, {m}, 0, 0, 0, DT_RGB_NORM_LUMINANCE}, 1},
  // nikon d7000 by Edouard Gomez
  {"Nikon D7000", "NIKON CORPORATION", "NIKON D7000", 0, FLT_MAX, {{{{0.000000, 0.000000}, {0.001943, 0.003040}, {0.019814, 0.028810}, {0.080784, 0.210476}, {0.145700, 0.383873}, {0.295961, 0.654041}, {0.651915, 0.952819}, {1.000000, 1.000000}}}, {8}, {m}, 0, 0, 0, DT_RGB_NORM_LUMINANCE}, 1},
  // nikon d7200 standard by Ralf Brown (firmware 1.00)
  {"Nikon D7200", "NIKON CORPORATION", "NIKON D7200", 0, FLT_MAX, {{{{0.000000, 0.000000}, {0.001604, 0.001334}, {0.007401, 0.005237}, {0.009474, 0.006890}, {0.017348, 0.017176}, {0.032782, 0.044336}, {0.048033, 0.086548}, {0.075803, 0.168331}, {0.109539, 0.273539}, {0.137373, 0.364645}, {0.231651, 0.597511}, {0.323797, 0.736475}, {0.383796, 0.805797}, {0.462284, 0.872247}, {0.549844, 0.918328}, {0.678855, 0.962361}, {0.817445, 0.990406}, {1.000000, 1.000000}}}, {18}, {m}, 0, 0, 0, DT_RGB_NORM_LUMINANCE}, 1},
  // nikon d7500 by Anders Bennehag (firmware C 1.00, LD 2.016)
  {"NIKON D7500", "NIKON CORPORATION", "NIKON D7500", 0, FLT_MAX, {{{{0.000000, 0.000000}, {0.000892, 0.001062}, {0.002280, 0.001768}, {0.013983, 0.011368}, {0.032597, 0.044700}, {0.050065, 0.097131}, {0.084129, 0.219954}, {0.120975, 0.336806}, {0.170730, 0.473752}, {0.258677, 0.647113}, {0.409997, 0.827417}, {0.499979, 0.889468}, {0.615564, 0.941960}, {0.665272, 0.957736}, {0.832126, 0.991968}, {1.000000, 1.000000}}}, {16}, {m}, 0, 0, 0, DT_RGB_NORM_LUMINANCE}, 1},
  // sony rx100m2 by Günther R.
  { "Sony DSC-RX100M2", "SONY", "DSC-RX100M2", 0, FLT_MAX, { { { { 0.000000, 0.000000 }, { 0.015106, 0.008116 }, { 0.070077, 0.093725 }, { 0.107484, 0.170723 }, { 0.191528, 0.341093 }, { 0.257996, 0.458453 }, { 0.305381, 0.537267 }, { 0.326367, 0.569257 }, { 0.448067, 0.723742 }, { 0.509627, 0.777966 }, { 0.676751, 0.898797 }, { 1.000000, 1.000000 } } }, { 12 }, { m } , 0, 0, 0, DT_RGB_NORM_LUMINANCE}, 1 },
  // contributed by matthias bodenbinder
  { "Canon EOS 6D", "Canon", "Canon EOS 6D", 0, FLT_MAX, { { { { 0.000000, 0.002917 }, { 0.000751, 0.001716 }, { 0.006011, 0.004438 }, { 0.020286, 0.021725 }, { 0.048084, 0.085918 }, { 0.093914, 0.233804 }, { 0.162284, 0.431375 }, { 0.257701, 0.629218 }, { 0.384673, 0.800332 }, { 0.547709, 0.917761 }, { 0.751315, 0.988132 }, { 1.000000, 0.999943 } } }, { 12 }, { m } , 0, 0, 0, DT_RGB_NORM_LUMINANCE}, 1 },
  // contributed by Dan Torop
  { "Fujifilm X100S", "Fujifilm", "X100S", 0, FLT_MAX, { { { { 0.000000, 0.000000 }, { 0.009145, 0.007905 }, { 0.026570, 0.032201 }, { 0.131526, 0.289717 }, { 0.175858, 0.395263 }, { 0.350981, 0.696899 }, { 0.614997, 0.959451 }, { 1.000000, 1.000000 } } }, { 8 }, { m } , 0, 0, 0, DT_RGB_NORM_LUMINANCE}, 1 },
  { "Fujifilm X100T", "Fujifilm", "X100T", 0, FLT_MAX, { { { { 0.000000, 0.000000 }, { 0.009145, 0.007905 }, { 0.026570, 0.032201 }, { 0.131526, 0.289717 }, { 0.175858, 0.395263 }, { 0.350981, 0.696899 }, { 0.614997, 0.959451 }, { 1.000000, 1.000000 } } }, { 8 }, { m } , 0, 0, 0, DT_RGB_NORM_LUMINANCE}, 1 },
  // contributed by Johannes Hanika
  { "Canon EOS 5D Mark II", "Canon", "Canon EOS 5D Mark II", 0, FLT_MAX, { { { { 0.000000, 0.000366 }, { 0.006560, 0.003504 }, { 0.027310, 0.029834 }, { 0.045915, 0.070230 }, { 0.206554, 0.539895 }, { 0.442337, 0.872409 }, { 0.673263, 0.971703 }, { 1.000000, 0.999832 } } }, { 8 }, { m } , 0, 0, 0, DT_RGB_NORM_LUMINANCE}, 1 },
  // contributed by chrik5
  { "Pentax K-5", "Pentax", "Pentax K-5", 0, FLT_MAX, { { { { 0.000000, 0.000000 }, { 0.004754, 0.002208 }, { 0.009529, 0.004214 }, { 0.023713, 0.013508 }, { 0.031866, 0.020352 }, { 0.046734, 0.034063 }, { 0.059989, 0.052413 }, { 0.088415, 0.096030 }, { 0.136610, 0.190629 }, { 0.174480, 0.256484 }, { 0.205192, 0.307430 }, { 0.228896, 0.348447 }, { 0.286411, 0.428680 }, { 0.355314, 0.513527 }, { 0.440014, 0.607651 }, { 0.567096, 0.732791 }, { 0.620597, 0.775968 }, { 0.760355, 0.881828 }, { 0.875139, 0.960682 }, { 1.000000, 1.000000 } } }, { 20 }, { m } , 0, 0, 0, DT_RGB_NORM_LUMINANCE}, 1 },
  // contributed by Togan Muftuoglu - ed: slope is too aggressive on shadows
  //{ "Nikon D90", "NIKON", "D90", 0, FLT_MAX, { { { { 0.000000, 0.000000 }, { 0.015520, 0.012248 }, { 0.097950, 0.251013 }, { 0.301515, 0.621951 }, { 0.415513, 0.771384 }, { 0.547326, 0.843079 }, { 0.819769, 0.956678 }, { 1.000000, 1.000000 } } }, { 8 }, { m } }, 0, 1 },
  // contributed by Edouard Gomez
  {"Nikon D90", "NIKON CORPORATION", "NIKON D90", 0, FLT_MAX, {{{{0.000000, 0.000000}, {0.011702, 0.012659}, {0.122918, 0.289973}, {0.153642, 0.342731}, {0.246855, 0.510114}, {0.448958, 0.733820}, {0.666759, 0.894290}, {1.000000, 1.000000}}}, {8}, {m}, 0, 0, 0, DT_RGB_NORM_LUMINANCE}, 1},
  // contributed by Pascal Obry
  { "Nikon D800", "NIKON", "NIKON D800", 0, FLT_MAX, { { { { 0.000000, 0.000000 }, { 0.001773, 0.001936 }, { 0.009671, 0.009693 }, { 0.016754, 0.020617 }, { 0.024884, 0.037309 }, { 0.048174, 0.107768 }, { 0.056932, 0.139532 }, { 0.085504, 0.233303 }, { 0.130378, 0.349747 }, { 0.155476, 0.405445 }, { 0.175245, 0.445918 }, { 0.217657, 0.516873 }, { 0.308475, 0.668608 }, { 0.375381, 0.754058 }, { 0.459858, 0.839909 }, { 0.509567, 0.881543 }, { 0.654394, 0.960877 }, { 0.783380, 0.999161 }, { 0.859310, 1.000000 }, { 1.000000, 1.000000 } } }, { 20 }, { m } , 0, 0, 0, DT_RGB_NORM_LUMINANCE}, 1 },
  // contributed by Lukas Schrangl
  {"Olympus OM-D E-M10 II", "OLYMPUS CORPORATION    ", "E-M10MarkII     ", 0, FLT_MAX, {{{{0.000000, 0.000000}, {0.005707, 0.004764}, {0.018944, 0.024456}, {0.054501, 0.129992}, {0.075665, 0.211873}, {0.119641, 0.365771}, {0.173148, 0.532024}, {0.247979, 0.668989}, {0.357597, 0.780138}, {0.459003, 0.839829}, {0.626844, 0.904426}, {0.769425, 0.948541}, {0.820429, 0.964715}, {1.000000, 1.000000}}}, {14}, {m}, 0, 0, 0, DT_RGB_NORM_LUMINANCE}, 1},
  // clang-format on
};
static const int basecurve_camera_presets_cnt = sizeof(basecurve_camera_presets) / sizeof(basecurve_preset_t);

static const basecurve_preset_t basecurve_presets[] = {
  // clang-format off
  // smoother cubic spline curve
  { N_("cubic spline"),             "", "",                      0, FLT_MAX, { { { { 0.0, 0.0 }, { 1.0, 1.0 }, { 0.0, 0.0 }, { 0.0, 0.0 }, { 0.0, 0.0 }, { 0.0, 0.0 } , { 0.0, 0.0}, { 0.0, 0.0} } }            , { 2 }, { CUBIC_SPLINE }, 0, 0, 0, DT_RGB_NORM_LUMINANCE }, 0 },
  { N_("neutral"),                  "", "",                      0, FLT_MAX, { { { { 0.0, 0.0 }, { 0.005000, 0.002500 }, { 0.150000, 0.300000 }, { 0.400000, 0.700000 }, { 0.750000, 0.950000 }, { 1.000000, 1.000000 } } }, { 6 }, { m }, 0, 0, 0, DT_RGB_NORM_LUMINANCE }, 1 },
  { N_("canon eos like"),           "Canon", "",                 0, FLT_MAX, { { { { 0.0, 0.0 }, { 0.028226, 0.029677 }, { 0.120968, 0.232258 }, { 0.459677, 0.747581 }, { 0.858871, 0.967742 }, { 1.000000, 1.000000 } } }, { 6 }, { m }, 0, 0, 0, DT_RGB_NORM_LUMINANCE }, 0 },
  { N_("canon eos like alternate"), "Canon", "EOS 5D Mark%",     0, FLT_MAX, { { { { 0.0, 0.0 }, { 0.026210, 0.029677 }, { 0.108871, 0.232258 }, { 0.350806, 0.747581 }, { 0.669355, 0.967742 }, { 1.000000, 1.000000 } } }, { 6 }, { m }, 0, 0, 0, DT_RGB_NORM_LUMINANCE }, 0 },
  { N_("nikon like"),               "NIKON", "",                 0, FLT_MAX, { { { { 0.0, 0.0 }, { 0.036290, 0.036532 }, { 0.120968, 0.228226 }, { 0.459677, 0.759678 }, { 0.858871, 0.983468 }, { 1.000000, 1.000000 } } }, { 6 }, { m }, 0, 0, 0, DT_RGB_NORM_LUMINANCE }, 0 },
  { N_("nikon like alternate"),     "NIKON", "%D____%",          0, FLT_MAX, { { { { 0.0, 0.0 }, { 0.012097, 0.007322 }, { 0.072581, 0.130742 }, { 0.310484, 0.729291 }, { 0.611321, 0.951613 }, { 1.000000, 1.000000 } } }, { 6 }, { m }, 0, 0, 0, DT_RGB_NORM_LUMINANCE }, 0 },
  { N_("sony alpha like"),          "SONY", "",                  0, FLT_MAX, { { { { 0.0, 0.0 }, { 0.031949, 0.036532 }, { 0.105431, 0.228226 }, { 0.434505, 0.759678 }, { 0.855738, 0.983468 }, { 1.000000, 1.000000 } } }, { 6 }, { m }, 0, 0, 0, DT_RGB_NORM_LUMINANCE }, 0 },
  { N_("pentax like"),              "PENTAX", "",                0, FLT_MAX, { { { { 0.0, 0.0 }, { 0.032258, 0.024596 }, { 0.120968, 0.166419 }, { 0.205645, 0.328527 }, { 0.604839, 0.790171 }, { 1.000000, 1.000000 } } }, { 6 }, { m }, 0, 0, 0, DT_RGB_NORM_LUMINANCE }, 0 },
  { N_("ricoh like"),               "RICOH", "",                 0, FLT_MAX, { { { { 0.0, 0.0 }, { 0.032259, 0.024596 }, { 0.120968, 0.166419 }, { 0.205645, 0.328527 }, { 0.604839, 0.790171 }, { 1.000000, 1.000000 } } }, { 6 }, { m }, 0, 0, 0, DT_RGB_NORM_LUMINANCE }, 0 },
  { N_("olympus like"),             "OLYMPUS", "",               0, FLT_MAX, { { { { 0.0, 0.0 }, { 0.033962, 0.028226 }, { 0.249057, 0.439516 }, { 0.501887, 0.798387 }, { 0.750943, 0.955645 }, { 1.000000, 1.000000 } } }, { 6 }, { m }, 0, 0, 0, DT_RGB_NORM_LUMINANCE }, 0 },
  { N_("olympus like alternate"),   "OLYMPUS", "E-M%",           0, FLT_MAX, { { { { 0.0, 0.0 }, { 0.012097, 0.010322 }, { 0.072581, 0.167742 }, { 0.310484, 0.711291 }, { 0.645161, 0.956855 }, { 1.000000, 1.000000 } } }, { 6 }, { m }, 0, 0, 0, DT_RGB_NORM_LUMINANCE }, 0 },
  { N_("panasonic like"),           "Panasonic", "",             0, FLT_MAX, { { { { 0.0, 0.0 }, { 0.036290, 0.024596 }, { 0.120968, 0.166419 }, { 0.205645, 0.328527 }, { 0.604839, 0.790171 }, { 1.000000, 1.000000 } } }, { 6 }, { m }, 0, 0, 0, DT_RGB_NORM_LUMINANCE }, 0 },
  { N_("leica like"),               "Leica", "",                 0, FLT_MAX, { { { { 0.0, 0.0 }, { 0.036291, 0.024596 }, { 0.120968, 0.166419 }, { 0.205645, 0.328527 }, { 0.604839, 0.790171 }, { 1.000000, 1.000000 } } }, { 6 }, { m }, 0, 0, 0, DT_RGB_NORM_LUMINANCE }, 0 },
  { N_("kodak easyshare like"),     "EASTMAN KODAK COMPANY", "", 0, FLT_MAX, { { { { 0.0, 0.0 }, { 0.044355, 0.020967 }, { 0.133065, 0.154322 }, { 0.209677, 0.300301 }, { 0.572581, 0.753477 }, { 1.000000, 1.000000 } } }, { 6 }, { m }, 0, 0, 0, DT_RGB_NORM_LUMINANCE }, 0 },
  { N_("konica minolta like"),      "MINOLTA", "",               0, FLT_MAX, { { { { 0.0, 0.0 }, { 0.020161, 0.010322 }, { 0.112903, 0.167742 }, { 0.500000, 0.711291 }, { 0.899194, 0.956855 }, { 1.000000, 1.000000 } } }, { 6 }, { m }, 0, 0, 0, DT_RGB_NORM_LUMINANCE }, 0 },
  { N_("samsung like"),             "SAMSUNG", "",               0, FLT_MAX, { { { { 0.0, 0.0 }, { 0.040323, 0.029677 }, { 0.133065, 0.232258 }, { 0.447581, 0.747581 }, { 0.842742, 0.967742 }, { 1.000000, 1.000000 } } }, { 6 }, { m }, 0, 0, 0, DT_RGB_NORM_LUMINANCE }, 0 },
  { N_("fujifilm like"),            "FUJIFILM", "",              0, FLT_MAX, { { { { 0.0, 0.0 }, { 0.028226, 0.029677 }, { 0.104839, 0.232258 }, { 0.387097, 0.747581 }, { 0.754032, 0.967742 }, { 1.000000, 1.000000 } } }, { 6 }, { m }, 0, 0, 0, DT_RGB_NORM_LUMINANCE }, 0 },
  { N_("nokia like"),               "Nokia", "",                 0, FLT_MAX, { { { { 0.0, 0.0 }, { 0.041825, 0.020161 }, { 0.117871, 0.153226 }, { 0.319392, 0.500000 }, { 0.638783, 0.842742 }, { 1.000000, 1.000000 } } }, { 6 }, { m }, 0, 0, 0, DT_RGB_NORM_LUMINANCE }, 0 },
  // clang-format on
};
#undef m
static const int basecurve_presets_cnt = sizeof(basecurve_presets) / sizeof(basecurve_preset_t);

typedef struct dt_iop_basecurve_data_t
{
  dt_draw_curve_t *curve; // curve for pixelpipe piece and pixel processing
  int basecurve_type;
  int basecurve_nodes;
  float table[0x10000];      // precomputed look-up table for tone curve
  float unbounded_coeffs[3]; // approximation for extrapolation
  int exposure_fusion;
  float exposure_stops;
  float exposure_bias;
  int preserve_colors;
  int workflow_mode;
  float shadow_lift;
  float highlight_gain;
  float ucs_saturation_balance;
  float saturation_boost;
  float gamut_strength;
  float highlight_corr;
  int color_space;
  int color_look;
  float look_opacity;
  float use_rolloff;
  float contrast_brilliance_power;
  float purity_boost;
  float gamut_threshold_c;
  float gamut_threshold_m;
  float gamut_threshold_y;
  float gamut_limit_c;
  float gamut_limit_m;
  float gamut_limit_y;
} dt_iop_basecurve_data_t;

typedef struct dt_iop_basecurve_global_data_t
{
  int kernel_basecurve_lut;
  int kernel_basecurve_zero;
  int kernel_basecurve_legacy_lut;
  int kernel_basecurve_compute_features;
  int kernel_basecurve_blur_h;
  int kernel_basecurve_blur_v;
  int kernel_basecurve_expand;
  int kernel_basecurve_reduce;
  int kernel_basecurve_detail;
  int kernel_basecurve_adjust_features;
  int kernel_basecurve_blend_gaussian;
  int kernel_basecurve_blend_laplacian;
  int kernel_basecurve_normalize;
  int kernel_basecurve_reconstruct;
  int kernel_basecurve_finalize;
  float picked_color[3];
  float picked_color_min[3];
  float picked_color_max[3];
  float picked_output_color[3];
} dt_iop_basecurve_global_data_t;



const char *name()
{
  return _("base curve");
}

const char **description(dt_iop_module_t *self)
{
  return dt_iop_set_description
    (self,
     _("apply a view transform based on personal or camera maker look,\n"
       "for corrective purposes, to prepare images for display"),
     _("corrective"),
     _("linear, RGB, scene-referred"),
     _("linear, non-linear, RGB"),
     _("non-linear, RGB, display-referred"));
}

int default_group()
{
  return IOP_GROUP_BASIC | IOP_GROUP_TECHNICAL;
}

int flags()
{
  return IOP_FLAGS_SUPPORTS_BLENDING | IOP_FLAGS_ALLOW_TILING;
}

dt_iop_colorspace_type_t default_colorspace(dt_iop_module_t *self,
                                            dt_dev_pixelpipe_t *pipe,
                                            dt_dev_pixelpipe_iop_t *piece)
{
  return IOP_CS_RGB;
}

static void set_presets(dt_iop_module_so_t *self,
                        const basecurve_preset_t *presets,
                        const int count,
                        const gboolean camera)
{
  dt_develop_blend_params_t default_blendop_params;
  dt_develop_blend_init_blend_parameters(&default_blendop_params, DEVELOP_BLEND_CS_RGB_DISPLAY);

  // transform presets above to db entries
  for(int k = 0; k < count; k++)
  {
    // disable exposure fusion if not explicitly inited in params struct definition above:
    dt_iop_basecurve_params_t tmp = presets[k].params;
    if(tmp.exposure_fusion == 0 && tmp.exposure_stops == 0.0f)
    {
      tmp.exposure_fusion = 0;
      tmp.exposure_stops = 1.0f;
      tmp.exposure_bias = 1.0f;
    }
    gchar *prefixed_name = camera ? g_strdup(presets[k].name) : g_strdup_printf(BUILTIN_PREFIX "%s", presets[k].name);
    // add the preset.
    dt_gui_presets_add_with_blendop(prefixed_name, self->op, self->version(),
                                    &tmp, sizeof(dt_iop_basecurve_params_t),
                                    &default_blendop_params, TRUE);
    // and restrict it to model, maker, iso, and raw images
    dt_gui_presets_update_mml(prefixed_name, self->op, self->version(),
                              presets[k].maker, presets[k].model, "");
    dt_gui_presets_update_iso(prefixed_name, self->op, self->version(),
                              presets[k].iso_min, presets[k].iso_max);
    dt_gui_presets_update_format(prefixed_name, self->op, self->version(), FOR_RAW);
    // make it auto-apply for matching images:
    dt_gui_presets_update_autoapply(prefixed_name, self->op, self->version(), FALSE);
    // hide all non-matching presets in case the model string is set.
    // When force_autoapply was given always filter (as these are per-camera presets)
    dt_gui_presets_update_filter(prefixed_name,
                                 self->op, self->version(), camera || presets[k].filter);
    g_free(prefixed_name);
  }
}

static gboolean _match(const char *value, const char *pattern)
{
  char *pat = g_strdup(pattern);

  // the pattern is for SQL, replace '%' by '*' and '_' by '.'

  int k=0;
  while(pat[k])
  {
    if(pat[k] == '%')
      pat[k] = '*';
    else if(pat[k] == '_')
      pat[k] = '.';
    k++;
  }

  gboolean res = g_regex_match_simple(pat, value, G_REGEX_CASELESS, G_REGEX_MATCH_ANCHORED);

  g_free(pat);

  return res;
}

static gboolean _check_camera(dt_iop_basecurve_params_t *d,
                              const char *e_maker,
                              const char *e_model,
                              const char *c_maker,
                              const char *c_model,
                              const basecurve_preset_t *presets,
                              const int count)
{
  // in reverse order as the more specific maker/models is after
  // the more generic and we want to match the more specific.
  for(int k = count - 1; k > 0; k--)
  {
    if((_match(e_maker, presets[k].maker)
        && _match(e_model, presets[k].model))
       || (_match(c_maker, presets[k].maker)
           && _match(c_model, presets[k].model)))
    {
      *d = presets[k].params;
      if(d->exposure_fusion == 0 && d->exposure_stops == 0.0f)
      {
        d->exposure_fusion = 0;
        d->exposure_stops = 1.0f;
        d->exposure_bias = 1.0f;
      }
      return TRUE;
    }
  }

  return FALSE;
}

void reload_defaults(dt_iop_module_t *self)
{
  dt_iop_basecurve_params_t *const d = self->default_params;

  *d = basecurve_presets[0].params;

  if(self->multi_priority == 0)
  {
    const dt_image_t *const image = &(self->dev->image_storage);

    self->default_enabled = FALSE;

    gboolean FOUND = FALSE;

    // first check for camera specific basecurve if needed

    const gboolean autoapply_percamera =
      dt_conf_get_bool("plugins/darkroom/basecurve/auto_apply_percamera_presets");

    if(autoapply_percamera)
    {
      FOUND = _check_camera(d,
                            image->exif_maker, image->exif_model,
                            image->camera_maker, image->camera_alias,
                            basecurve_camera_presets, basecurve_camera_presets_cnt);
    }

    if(!FOUND)
    {
      // then check for default base curve for the camera

      FOUND = _check_camera(d,
                            image->exif_maker, image->exif_model,
                            image->camera_maker, image->camera_alias,
                            basecurve_presets, basecurve_presets_cnt);
    }
  }
  else
  {
    // set to neutral (cubic-spline) for all other instances
    *d = basecurve_presets[0].params;
    d->exposure_fusion = 0;
    d->exposure_stops = 1.0f;
    d->exposure_bias = 1.0f;
  }

  d->color_space = 2;
  d->contrast_brilliance_power = 1.0f;
  d->gamut_threshold_c = 0.15f;
  d->gamut_threshold_m = 0.15f;
  d->gamut_threshold_y = 0.15f;
  d->gamut_limit_c = 0.20f;
  d->gamut_limit_m = 0.30f;
  d->gamut_limit_y = 0.20f;

  if(!dt_is_display_referred())
  {
    int def_work = dt_conf_get_int("plugins/darkroom/basecurve/default_workflow");
    if(!dt_conf_key_exists("plugins/darkroom/basecurve/default_workflow") || def_work < 1)
      def_work = 3;
    d->workflow_mode = def_work;
    // Forcer 0.0f si le mode par défaut est le mode 3, sinon 1.0f
    d->shadow_lift = (d->workflow_mode == 3) ? 0.0f : 1.0f;
    d->highlight_gain = 1.0f;
    d->ucs_saturation_balance = 0.2f;
    d->saturation_boost = 0.0f;
    d->color_look = 0;
    d->look_opacity = 1.0f;

    d->basecurve_nodes[0] = 3;
    d->basecurve_type[0] = CUBIC_SPLINE;
    d->basecurve[0][0].x = 0.0f; d->basecurve[0][0].y = 0.0f;
    d->basecurve[0][1].x = 0.5f; d->basecurve[0][1].y = 0.5f;
    d->basecurve[0][2].x = 1.0f; d->basecurve[0][2].y = 1.0f;
    d->use_rolloff = 0;
  }
  else
  {
    d->color_look = 0;
    d->look_opacity = 1.0f;
  }
}

void init_presets(dt_iop_module_so_t *self)
{
  // sql begin
  dt_database_start_transaction(darktable.db);

  set_presets(self, basecurve_presets, basecurve_presets_cnt, FALSE);
  set_presets(self, basecurve_camera_presets, basecurve_camera_presets_cnt, TRUE);

  // sql commit
  dt_database_release_transaction(darktable.db);

  // auto-applied display-referred default
  self->pref_based_presets = TRUE;

  const gboolean is_display_referred = dt_is_display_referred();
  const gboolean is_basecurve_scene_referred = dt_conf_is_equal("plugins/darkroom/workflow", "scene-referred (basecurve)");

  if(is_basecurve_scene_referred)
  {
    dt_gui_presets_add_generic
      (_("scene-referred default"), self->op, self->version(),
       NULL, 0,
       TRUE, DEVELOP_BLEND_CS_RGB_DISPLAY);

    dt_gui_presets_update_format(BUILTIN_PRESET("scene-referred default"), self->op,
                                 self->version(), FOR_RAW);

    dt_gui_presets_update_autoapply(BUILTIN_PRESET("scene-referred default"),
                                    self->op, self->version(), TRUE);
  }

  if(is_display_referred)
  {
    dt_gui_presets_add_generic
      (_("display-referred default"), self->op, self->version(),
       NULL, 0,
       TRUE, DEVELOP_BLEND_CS_RGB_DISPLAY);

    dt_gui_presets_update_format(BUILTIN_PRESET("display-referred default"), self->op,
                                 self->version(), FOR_RAW);

    dt_gui_presets_update_autoapply(BUILTIN_PRESET("display-referred default"),
                                    self->op, self->version(), TRUE);
  }
}

static float exposure_increment(float stops, int e, float fusion, float bias)
{
  float offset = stops * fusion * (bias - 1.0f) / 2.0f;
  return powf(2.0f, stops * e + offset);
}

/* ---- preview-data service: under-cursor pixel buffer ---- */
/* Copies the module input RGBA pixel (RGB channels only) into the shared
 * preview buffer used by the hover+scroll adjustment. */

static void _basecurve_fill_cb(void *const user_data,
                               float *const buf,
                               const size_t npixels)
{
  const float *const src = (const float *)user_data;
  DT_OMP_FOR()
  for(size_t k = 0; k < npixels / 3; k++)
  {
    buf[k * 3 + 0] = src[k * 4 + 0]; // R
    buf[k * 3 + 1] = src[k * 4 + 1]; // G
    buf[k * 3 + 2] = src[k * 4 + 2]; // B
  }
}

/* in_mask_editing — while a drawn mask is being edited the canvas is busy
 * and we must not hijack the cursor. */
static inline gboolean in_mask_editing(dt_iop_module_t *self)
{
  const dt_develop_t *const dev = self->dev;
  return dev->form_gui && dev->form_visible;
}

/* Curve value at abscissa x, rebuilt from the GUI params exactly like
 * commit_params() / dt_iop_basecurve_draw() do.  Clamped to [0,1]. */
static float _basecurve_curve_value(dt_iop_module_t *self, const float x)
{
  dt_iop_basecurve_params_t *p = self->params;
  if(!p) return x;

  const int ch = 0;
  const int nodes = p->basecurve_nodes[ch];
  if(nodes < 1) return x;

  dt_draw_curve_t *curve = dt_draw_curve_new(0.0f, 1.0f, p->basecurve_type[ch]);
  for(int k = 0; k < nodes; k++)
    (void)dt_draw_curve_add_point(curve, p->basecurve[ch][k].x, p->basecurve[ch][k].y);

  float value;
  const float xm = p->basecurve[ch][nodes - 1].x;
  if(xm <= 0.0f || x < xm)
    value = dt_draw_curve_calc_value(curve, x);
  else
  {
    // unbounded extrapolation on the right, as commit_params() does
    float unbounded_coeffs[3];
    const float xr[4] = { 0.7f * xm, 0.8f * xm, 0.9f * xm, 1.0f * xm };
    const float yr[4] = { dt_draw_curve_calc_value(curve, xr[0]),
                          dt_draw_curve_calc_value(curve, xr[1]),
                          dt_draw_curve_calc_value(curve, xr[2]),
                          dt_draw_curve_calc_value(curve, xr[3]) };
    dt_iop_estimate_exp(xr, yr, 4, unbounded_coeffs);
    value = dt_iop_eval_exp(unbounded_coeffs, x);
  }

  dt_draw_curve_destroy(curve);
  return CLAMP(value, 0.0f, 1.0f);
}

#ifdef HAVE_OPENCL
static
int gauss_blur_cl(dt_iop_module_t *self,
                  dt_dev_pixelpipe_iop_t *piece,
                  cl_mem dev_in,
                  cl_mem dev_out,
                  cl_mem dev_tmp,
                  const int width,
                  const int height)
{
  dt_iop_basecurve_global_data_t *gd = self->global_data;

  cl_int err = DT_OPENCL_DEFAULT_ERROR;
  const int devid = piece->pipe->devid;

  //horizontal blur
  err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_basecurve_blur_h, width, height,
    CLARG(dev_in), CLARG(dev_tmp), CLARG(width), CLARG(height));
  if(err != CL_SUCCESS) return FALSE;

  // vertical blur
  err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_basecurve_blur_v, width, height,
    CLARG(dev_tmp), CLARG(dev_out), CLARG(width), CLARG(height));
  if(err != CL_SUCCESS) return FALSE;

  return TRUE;
}

static
int gauss_expand_cl(dt_iop_module_t *self,
                    dt_dev_pixelpipe_iop_t *piece,
                    cl_mem dev_in,
                    cl_mem dev_out,
                    cl_mem dev_tmp,
                    const int width,
                    const int height)
{
  dt_iop_basecurve_global_data_t *gd = self->global_data;

  cl_int err = DT_OPENCL_DEFAULT_ERROR;
  const int devid = piece->pipe->devid;

  err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_basecurve_expand, width, height,
    CLARG(dev_in), CLARG(dev_out), CLARG(width), CLARG(height));
  if(err != CL_SUCCESS) return FALSE;

  return gauss_blur_cl(self, piece, dev_out, dev_out, dev_tmp, width, height);
}


static
int gauss_reduce_cl(dt_iop_module_t *self,
                    dt_dev_pixelpipe_iop_t *piece,
                    cl_mem dev_in,
                    cl_mem dev_coarse,
                    cl_mem dev_detail,
                    cl_mem dev_tmp1,
                    cl_mem dev_tmp2,
                    const int width,
                    const int height)
{
  dt_iop_basecurve_global_data_t *gd = self->global_data;

  cl_int err = DT_OPENCL_DEFAULT_ERROR;
  const int devid = piece->pipe->devid;

  {
    if(!gauss_blur_cl(self, piece, dev_in, dev_tmp1, dev_tmp2, width, height))
      return FALSE;

    const int cw = (width - 1) / 2 + 1;
    const int ch = (height - 1) / 2 + 1;

    err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_basecurve_reduce, cw, ch,
      CLARG(dev_tmp1), CLARG(dev_coarse), CLARG(cw), CLARG(ch));
    if(err != CL_SUCCESS) return FALSE;
  }

  if(dev_detail != NULL)
  {
    if(!gauss_expand_cl(self, piece, dev_coarse, dev_tmp1, dev_tmp2, width, height))
      return FALSE;

    err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_basecurve_detail, width, height,
      CLARG(dev_in), CLARG(dev_tmp1), CLARG(dev_detail), CLARG(width), CLARG(height));
    if(err != CL_SUCCESS) return FALSE;
  }

  return TRUE;
}

static
int process_cl_fusion(dt_iop_module_t *self,
                      dt_dev_pixelpipe_iop_t *piece,
                      cl_mem dev_in,
                      cl_mem dev_out,
                      const dt_iop_roi_t *const roi_in,
                      const dt_iop_roi_t *const roi_out)
{
  dt_iop_basecurve_data_t *d = piece->data;
  dt_iop_basecurve_global_data_t *gd = self->global_data;
  const dt_iop_order_iccprofile_info_t *const work_profile =
    dt_ioppr_get_iop_work_profile_info(piece->module, piece->module->dev->iop);

  cl_int err = DT_OPENCL_DEFAULT_ERROR;

  const int num_levels_max = 8;
  const int devid = piece->pipe->devid;
  const int width = roi_in->width;
  const int height = roi_in->height;
  const int rad = MIN(width, (int)ceilf(256 * roi_in->scale / piece->iscale));

  cl_mem dev_profile_info = NULL;
  cl_mem dev_profile_lut = NULL;
  dt_colorspaces_iccprofile_info_cl_t *profile_info_cl;
  cl_float *profile_lut_cl = NULL;

  cl_mem *dev_col = calloc(num_levels_max, sizeof(cl_mem));
  cl_mem *dev_comb = calloc(num_levels_max, sizeof(cl_mem));
  if(!dev_col || !dev_comb) goto error;

  cl_mem dev_tmp1 = NULL;
  cl_mem dev_tmp2 = NULL;
  cl_mem dev_m = NULL;
  cl_mem dev_coeffs = NULL;

  // Prepare Color Look matrix (9 floats packed into float16 for OpenCL)
  float look_mat_buf[16] = {0.0f};
  for(int i=0; i<9; i++) look_mat_buf[i] = color_looks[d->color_look][i];
  const float alpha = 0.6f;

  const int use_work_profile = (work_profile == NULL) ? 0 : 1;
  const int preserve_colors = d->preserve_colors;

  err = dt_ioppr_build_iccprofile_params_cl(work_profile, devid, &profile_info_cl, &profile_lut_cl,
                                            &dev_profile_info, &dev_profile_lut);
  if(err != CL_SUCCESS) goto error;

  int num_levels = num_levels_max;

  err = CL_MEM_OBJECT_ALLOCATION_FAILURE;
  dev_tmp1 = dt_opencl_alloc_device(devid, width, height, sizeof(float) * 4);
  if(dev_tmp1 == NULL) goto error;

  dev_tmp2 = dt_opencl_alloc_device(devid, width, height, sizeof(float) * 4);
  if(dev_tmp2 == NULL) goto error;

  // allocate buffers for wavelet transform and blending
  for(int k = 0, step = 1, w = width, h = height; k < num_levels; k++)
  {
    // coarsest step is some % of image width.
    dev_col[k] = dt_opencl_alloc_device(devid, w, h, sizeof(float) * 4);
    if(dev_col[k] == NULL) goto error;

    dev_comb[k] = dt_opencl_alloc_device(devid, w, h, sizeof(float) * 4);
    if(dev_comb[k] == NULL) goto error;

    err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_basecurve_zero, w, h,
      CLARG(dev_comb[k]), CLARG(w), CLARG(h));
    if(err != CL_SUCCESS) goto error;

    w = (w - 1) / 2 + 1;
    h = (h - 1) / 2 + 1;
    step *= 2;

    if(step > rad || w < 4 || h < 4)
    {
      num_levels = k + 1;
      break;
    }
  }

  dev_m = dt_opencl_copy_host_to_image(devid, d->table, 256, 256, sizeof(float));
  if(dev_m == NULL) goto error;

  dev_coeffs = dt_opencl_copy_host_to_device_constant(devid, sizeof(float) * 3, d->unbounded_coeffs);
  if(dev_coeffs == NULL) goto error;


  for(int e = 0; e < d->exposure_fusion + 1; e++)
  {
    {
      const float mul = exposure_increment(d->exposure_stops, e, d->exposure_fusion, d->exposure_bias);

      if(d->preserve_colors == DT_RGB_NORM_NONE)
      {
        err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_basecurve_legacy_lut, width, height,
                                               CLARG(dev_in), CLARG(dev_tmp1), CLARG(width), CLARG(height),
                                               CLARGFLOAT(mul), CLARG(dev_m), CLARG(dev_coeffs));
        if(err != CL_SUCCESS) goto error;
      }
      else
      {
        err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_basecurve_lut, width, height, CLARG(dev_in),
                                               CLARG(dev_tmp1), CLARG(width), CLARG(height), CLARGFLOAT(mul),
                                               CLARG(dev_m), CLARG(dev_coeffs), CLARG(preserve_colors),
                                               CLARG(dev_profile_info), CLARG(dev_profile_lut), CLARG(use_work_profile));
        if(err != CL_SUCCESS) goto error;
      }

      err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_basecurve_compute_features, width, height,
                                             CLARG(dev_tmp1), CLARG(dev_col[0]), CLARG(width), CLARG(height));
      if(err != CL_SUCCESS) goto error;
    }

    // create gaussian pyramid of color buffer
    if(!gauss_reduce_cl(self, piece, dev_col[0], dev_col[1], dev_out, dev_tmp1, dev_tmp2, width, height))
      goto error;

    // adjust features
    {
      err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_basecurve_adjust_features, width, height,
        CLARG(dev_col[0]), CLARG(dev_out), CLARG(dev_tmp1), CLARG(width), CLARG(height));
      if(err != CL_SUCCESS) goto error;

      size_t origin[] = { 0, 0 };
      size_t region[] = { width, height };
      err = dt_opencl_enqueue_copy_image(devid, dev_tmp1, dev_col[0], origin, origin, region);
      if(err != CL_SUCCESS) goto error;
    }

    for(int k = 1, w = width, h = height; k < num_levels; k++)
    {
      if(!gauss_reduce_cl(self, piece, dev_col[k-1], dev_col[k], NULL, dev_tmp1, dev_tmp2, w, h))
        goto error;

      w = (w - 1) / 2 + 1;
      h = (h - 1) / 2 + 1;
    }

    // update pyramid coarse to fine
    for(int k = num_levels - 1; k >= 0; k--)
    {
      int w = width;
      int h = height;

      for(int i = 0; i < k; i++)
      {
        w = (w - 1) / 2 + 1;
        h = (h - 1) / 2 + 1;
      }

      // dev_col[k+1] -> dev_tmp2[k]
      if(k != num_levels - 1)
        if(!gauss_expand_cl(self, piece, dev_col[k+1], dev_tmp2, dev_tmp1, w, h))
          goto error;

      // blend images into output pyramid
      if(k == num_levels - 1)
      {
        // blend gaussian base
        err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_basecurve_blend_gaussian, w, h,
          CLARG(dev_comb[k]), CLARG(dev_col[k]), CLARG(dev_tmp1), CLARG(w), CLARG(h));
        if(err != CL_SUCCESS) goto error;

        size_t origin[] = { 0, 0 };
        size_t region[] = { w, h };
        err = dt_opencl_enqueue_copy_image(devid, dev_tmp1, dev_comb[k], origin, origin, region);
        if(err != CL_SUCCESS) goto error;
      }
      else
      {
        // blend laplacian
        err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_basecurve_blend_laplacian, w, h,
          CLARG(dev_comb[k]), CLARG(dev_col[k]), CLARG(dev_tmp2), CLARG(dev_tmp1), CLARG(w), CLARG(h));
        if(err != CL_SUCCESS) goto error;

        size_t origin[] = { 0, 0 };
        size_t region[] = { w, h };
        err = dt_opencl_enqueue_copy_image(devid, dev_tmp1, dev_comb[k], origin, origin, region);
        if(err != CL_SUCCESS) goto error;
      }
    }
  }

  // normalize and reconstruct output pyramid buffer coarse to fine
  for(int k = num_levels - 1; k >= 0; k--)
  {
    int w = width;
    int h = height;

    for(int i = 0; i < k; i++)
    {
      w = (w - 1) / 2 + 1;
      h = (h - 1) / 2 + 1;
    }

    {
      // normalize both gaussian base and laplacian
      err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_basecurve_normalize, w, h,
        CLARG(dev_comb[k]), CLARG(dev_tmp1), CLARG(w), CLARG(h));
      if(err != CL_SUCCESS) goto error;

      // dev_tmp1[k] -> dev_comb[k]
      size_t origin[] = { 0, 0 };
      size_t region[] = { w, h };
      err = dt_opencl_enqueue_copy_image(devid, dev_tmp1, dev_comb[k], origin, origin, region);
      if(err != CL_SUCCESS) goto error;
    }

    if(k < num_levels - 1)
    {
      // reconstruct output image

      // dev_comb[k+1] -> dev_tmp1
      if(!gauss_expand_cl(self, piece, dev_comb[k+1], dev_tmp1, dev_tmp2, w, h))
        goto error;

      // dev_comb[k] + dev_tmp1 -> dev_tmp2
      err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_basecurve_reconstruct, w, h,
        CLARG(dev_comb[k]), CLARG(dev_tmp1), CLARG(dev_tmp2), CLARG(w), CLARG(h));
      if(err != CL_SUCCESS) goto error;

      // dev_tmp2 -> dev_comb[k]
      size_t origin[] = { 0, 0 };
      size_t region[] = { w, h };
      err = dt_opencl_enqueue_copy_image(devid, dev_tmp2, dev_comb[k], origin, origin, region);
      if(err != CL_SUCCESS) goto error;
    }
  }

  // copy output buffer
  // Apply shadow_lift and tone mapping here if needed
  err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_basecurve_finalize, width, height,
      CLARG(dev_in), CLARG(dev_comb[0]), CLARG(dev_out), CLARG(width), CLARG(height), CLARG(d->workflow_mode),
      CLARGFLOAT(d->use_rolloff), CLARGFLOAT(d->shadow_lift), CLARGFLOAT(d->highlight_gain), CLARGFLOAT(d->contrast_brilliance_power),
      CLARGFLOAT(d->saturation_boost), CLARGFLOAT(d->ucs_saturation_balance),
      CLARGFLOAT(d->gamut_strength), CLARGFLOAT(d->purity_boost), CLARGFLOAT(d->highlight_corr),
      CLARGFLOAT(d->gamut_threshold_c), CLARGFLOAT(d->gamut_threshold_m), CLARGFLOAT(d->gamut_threshold_y),
      CLARGFLOAT(d->gamut_limit_c), CLARGFLOAT(d->gamut_limit_m), CLARGFLOAT(d->gamut_limit_y),
      CLARG(d->color_space), CLARGFLOAT(d->look_opacity),
      CLARG(look_mat_buf), CLARGFLOAT(alpha), CLARG(dev_profile_info), CLARG(use_work_profile));

error:
  for(int k = 0; k < num_levels_max; k++)
  {
    dt_opencl_release_mem_object(dev_col[k]);
    dt_opencl_release_mem_object(dev_comb[k]);
  }
  dt_ioppr_free_iccprofile_params_cl(&profile_info_cl, &profile_lut_cl, &dev_profile_info, &dev_profile_lut);
  dt_opencl_release_mem_object(dev_m);
  dt_opencl_release_mem_object(dev_coeffs);
  dt_opencl_release_mem_object(dev_tmp1);
  dt_opencl_release_mem_object(dev_tmp2);
  free(dev_comb);
  free(dev_col);
  return err;
}

static
int process_cl_lut(dt_iop_module_t *self,
                   dt_dev_pixelpipe_iop_t *piece,
                   cl_mem dev_in,
                   cl_mem dev_out,
                   const dt_iop_roi_t *const roi_in,
                   const dt_iop_roi_t *const roi_out)
{
  dt_iop_basecurve_data_t *d = piece->data;
  dt_iop_basecurve_global_data_t *gd = self->global_data;
  const dt_iop_order_iccprofile_info_t *const work_profile =
    dt_ioppr_get_iop_work_profile_info(piece->module, piece->module->dev->iop);

  cl_mem dev_m = NULL;
  cl_mem dev_coeffs = NULL;
  cl_int err = DT_OPENCL_DEFAULT_ERROR;
  cl_mem dev_tmp = NULL;

  cl_mem dev_profile_info = NULL;
  cl_mem dev_profile_lut = NULL;
  dt_colorspaces_iccprofile_info_cl_t *profile_info_cl;
  cl_float *profile_lut_cl = NULL;

  const int use_work_profile = (work_profile == NULL) ? 0 : 1;
  const int devid = piece->pipe->devid;
  const int width = roi_in->width;
  const int height = roi_in->height;
  const int preserve_colors = d->preserve_colors;

  const float mul = 1.0f;

  dev_m = dt_opencl_copy_host_to_image(devid, d->table, 256, 256, sizeof(float));
  if(dev_m == NULL) goto error;

  err = dt_ioppr_build_iccprofile_params_cl(work_profile, devid, &profile_info_cl, &profile_lut_cl,
                                            &dev_profile_info, &dev_profile_lut);
  if(err != CL_SUCCESS) goto error;

  dev_coeffs = dt_opencl_copy_host_to_device_constant(devid, sizeof(float) * 3, d->unbounded_coeffs);

  if(dev_coeffs == NULL) goto error;

  cl_mem dev_dest = dev_out;

  float look_mat_buf[16] = {0.0f};
  for(int i=0; i<9; i++) look_mat_buf[i] = color_looks[d->color_look][i];
  const float alpha = 0.6f;

  if(d->workflow_mode > 0 || d->color_look > 0)
  {
    dev_tmp = dt_opencl_alloc_device(devid, width, height, sizeof(float) * 4);
    if(dev_tmp == NULL) goto error;
    dev_dest = dev_tmp;
  }

  // read data/kernels/basecurve.cl for a description of "legacy" vs current
  // Conditional is moved outside of the OpenCL operations for performance.
  if(d->preserve_colors == DT_RGB_NORM_NONE)
  {
    err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_basecurve_legacy_lut, width, height, CLARG(dev_in),
                                           CLARG(dev_dest), CLARG(width), CLARG(height), CLARGFLOAT(mul), CLARG(dev_m),
                                           CLARG(dev_coeffs));
  }
  else
  {
    //FIXME:  There are still conditionals on d->preserve_colors within this flow that could impact performance
    err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_basecurve_lut, width, height, CLARG(dev_in),
                                           CLARG(dev_dest), CLARG(width), CLARG(height), CLARGFLOAT(mul), CLARG(dev_m),
                                           CLARG(dev_coeffs), CLARG(preserve_colors), CLARG(dev_profile_info),
                                           CLARG(dev_profile_lut), CLARG(use_work_profile));
  }

  if(d->workflow_mode > 0 || d->color_look > 0)
  {
    err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_basecurve_finalize, width, height,
        CLARG(dev_in), CLARG(dev_tmp), CLARG(dev_out), CLARG(width), CLARG(height), CLARG(d->workflow_mode),
      CLARGFLOAT(d->use_rolloff), CLARGFLOAT(d->shadow_lift), CLARGFLOAT(d->highlight_gain), CLARGFLOAT(d->contrast_brilliance_power),
      CLARGFLOAT(d->saturation_boost), CLARGFLOAT(d->ucs_saturation_balance),
        CLARGFLOAT(d->gamut_strength), CLARGFLOAT(d->purity_boost), CLARGFLOAT(d->highlight_corr),
        CLARGFLOAT(d->gamut_threshold_c), CLARGFLOAT(d->gamut_threshold_m), CLARGFLOAT(d->gamut_threshold_y),
        CLARGFLOAT(d->gamut_limit_c), CLARGFLOAT(d->gamut_limit_m), CLARGFLOAT(d->gamut_limit_y),
        CLARG(d->color_space),
        CLARGFLOAT(d->look_opacity), CLARG(look_mat_buf), CLARGFLOAT(alpha), CLARG(dev_profile_info), CLARG(use_work_profile));
    if(err != CL_SUCCESS) goto error;
  }

  if(err == CL_SUCCESS && self->gui_data && dt_pipe_is_preview(piece->pipe))
  {
    dt_iop_basecurve_gui_data_t *g = self->gui_data;
    if(g->hover_editing)
    {
      const size_t npixels = (size_t)width * height;
      const size_t px_sz = 4 * npixels * sizeof(float);
      float *host_pixout = dt_alloc_align_float(4 * npixels);
      if(host_pixout)
      {
        cl_int read_err = dt_opencl_read_buffer_from_device(devid, host_pixout, dev_in, 0, px_sz, TRUE);
        if(read_err == CL_SUCCESS)
          dt_preview_data_store(&g->pd, width, height, piece, _basecurve_fill_cb, (void *)host_pixout);
        dt_free_align(host_pixout);
      }
    }
  }

error:
  dt_opencl_release_mem_object(dev_tmp);
  dt_opencl_release_mem_object(dev_m);
  dt_opencl_release_mem_object(dev_coeffs);
  dt_ioppr_free_iccprofile_params_cl(&profile_info_cl, &profile_lut_cl, &dev_profile_info, &dev_profile_lut);
  return err;
}

int process_cl(dt_iop_module_t *self,
               dt_dev_pixelpipe_iop_t *piece,
               cl_mem dev_in, cl_mem dev_out,
               const dt_iop_roi_t *const roi_in,
               const dt_iop_roi_t *const roi_out)
{
  dt_iop_basecurve_data_t *d = piece->data;

  if(d->exposure_fusion)
    return process_cl_fusion(self, piece, dev_in, dev_out, roi_in, roi_out);
  else
    return process_cl_lut(self, piece, dev_in, dev_out, roi_in, roi_out);
}

#endif

void tiling_callback(dt_iop_module_t *self,
                     dt_dev_pixelpipe_iop_t *piece,
                     const dt_iop_roi_t *roi_in,
                     const dt_iop_roi_t *roi_out,
                     dt_develop_tiling_t *tiling)
{
  dt_iop_basecurve_data_t *const d = piece->data;

  if(d->exposure_fusion)
  {
    const int rad = MIN(roi_in->width, (int)ceilf(256 * roi_in->scale / piece->iscale));

    tiling->factor = 6.666f;                 // in + out + col[] + comb[] + 2*tmp
    tiling->maxbuf = 1.0f;
    tiling->overhead = 0;
    tiling->align = 1;
    tiling->overlap = rad;
  }
  else
  {
    tiling->factor = 2.0f;                   // in + out
    tiling->maxbuf = 1.0f;
    tiling->overhead = 0;
    tiling->align = 1;
    tiling->overlap = 0;
  }
}
/*
  Narkowicz (2016) rational approximation of the ACES RRT+ODT curve for sRGB output.
  Widely used in real-time rendering for its simplicity and visual quality.
  Does NOT implement the full ACES pipeline (no color space transform, no D60 whitepoint).
  Reference: https://knarkowicz.wordpress.com/2016/01/06/aces-filmic-tone-mapping-curve/
*/
static inline float _aces_tone_map(const float x)
{
  const float a = 2.51f;
  const float b = 0.03f;
  const float c = 2.43f;
  const float d = 0.59f;
  const float e = 0.14f;

  return CLAMP((x * (a * x + b)) / (x * (c * x + d) + e), 0.0f, 1.0f);
}
/* 
   Stephen Hill / BakingLab rational approximation of the ACES RRT+ODT pipeline.
   Coefficients fitted to the full ACES Reference Rendering Transform + Output Device Transform.
   More accurate than the Narkowicz 2016 fit, with a softer shoulder and better color handling.
   Ref: https://github.com/TheRealMJP/BakingLab/blob/master/BakingLab/ACES.hlsl
   NOTE: Does NOT implement the full ACES pipeline (no AP1 color space transform,
   no D60 whitepoint). Used here as a luminance-only tone curve. 
*/
static inline float ACES_RRT_ODT_tonemap(const float x)
{
  const float a = 0.0245786f;
  const float b = 0.000090537f;
  const float c = 0.983729f;
  const float d = 0.4329510f;
  const float e = 0.238081f;

  return CLAMP((x * (x + a) - b) / (x * (c * x + d) + e), 0.0f, 1.0f);
}

// See comments of opencl version in data/kernels/basecurve.cl for description of the meaning of "legacy"
static inline void apply_legacy_curve(
    const float *const in,
    float *const out,
    const int width,
    const int height,
    const float mul,
    const float *const table,
    const float *const unbounded_coeffs)
{
  const size_t npixels = (size_t)width * height;
  DT_OMP_FOR()
  for(size_t k = 0; k < 4*npixels; k += 4)
  {
    for(int i = 0; i < 3; i++)
    {
      float f = in[k+i] * mul;

      float val;
      // use base curve for values < 1, else use extrapolation.
      if(f < 1.0f)
        val = fmaxf(table[CLAMP((int)(f * 0x10000ul), 0, 0xffff)], 0.f);
      else
        val = fmaxf(dt_iop_eval_exp(unbounded_coeffs, f), 0.f);

      out[k+i] = val;
    }
    out[k+3] = in[k+3];
  }
}

// See description of the equivalent OpenCL function in data/kernels/basecurve.cl
static inline void apply_curve(
    const float *const in,
    float *const out,
    const int width,
    const int height,
    const int preserve_colors,
    const float mul,
    const float *const table,
    const float *const unbounded_coeffs,
    const dt_iop_order_iccprofile_info_t *const work_profile)
{
  const size_t npixels = (size_t)width * height;
  DT_OMP_FOR()
  for(size_t k = 0; k < 4*npixels; k += 4)
  {
    float ratio = 1.f;
    // FIXME: Determine if we can get rid of the conditionals within this function in some way to improve performance.
    // However, solving this one is much harder than the conditional for legacy vs. current
    const float lum = mul * dt_rgb_norm(in+k, preserve_colors, work_profile);
    if(lum > 0.f)
    {
      const float curve_lum = (lum < 1.0f)
        ? table[CLAMP((int)(lum * 0x10000ul), 0, 0xffff)]
        : dt_iop_eval_exp(unbounded_coeffs, lum);

      ratio = mul * curve_lum / lum;
    }
    for(size_t c = 0; c < 3; c++)
    {
      out[k+c] = fmaxf(ratio * in[k+c], 0.f);
    }
    out[k+3] = in[k+3];
  }
}

static inline void compute_features(
    float *const col,
    const int wd,
    const int ht)
{
  // features are product of
  // 1) well exposedness
  // 2) saturation
  // 3) local contrast (handled in laplacian form later)
  const size_t npixels = (size_t)wd * ht;
  DT_OMP_FOR()
  for(size_t x = 0; x < 4*npixels; x += 4)
  {
    const float max = MAX(col[x], MAX(col[x+1], col[x+2]));
    const float min = MIN(col[x], MIN(col[x+1], col[x+2]));
    const float sat = .1f + .1f*(max-min)/MAX(1e-4f, max);

    const float c = 0.54f;
    float v = fabsf(col[x]-c);
    v = MAX(fabsf(col[x+1]-c), v);
    v = MAX(fabsf(col[x+2]-c), v);
    const float var = 0.5;
    const float exp = .2f + dt_fast_expf(-v*v/(var*var));
    col[x+3] = sat * exp;
  }
}

static inline void gauss_blur(
    const float *const input,
    float *const output,
    const size_t wd,
    const size_t ht)
{
  const float w[5] = { 1.f / 16.f, 4.f / 16.f, 6.f / 16.f, 4.f / 16.f, 1.f / 16.f };
  float *tmp = dt_alloc_align_float((size_t)4 * wd * ht);
  dt_iop_image_fill(tmp, 0.0f, wd, ht, 4);
  const int iwd = (int)wd;
  const int iht = (int)ht;
  DT_OMP_FOR()
  for(int j = 0; j < iht; j++)
  { // horizontal pass
    for(int i = 0; i < iwd; i++)
      for(int ii = -2; ii <= 2; ii++)
      {
        const int col = MIN(MAX(-i - ii, i + ii), iwd - (i + ii - iwd + 1));
        for_four_channels(c)
          tmp[4 * (j * iwd + i) + c] += input[4 * (j * iwd + col) + c] * w[ii + 2];
      }
  }
  dt_iop_image_fill(output, 0.0f, wd, ht, 4);
  DT_OMP_FOR()
  for(int i = 0; i < iwd; i++)
  { // vertical pass
    for(int j = 0; j < iht; j++)
      for(int jj = -2; jj <= 2; jj++)
      {
        const int row = MIN(MAX(-j - jj, j + jj), iht - (j + jj - iht + 1));
        for_four_channels(c)
          output[4 * (j * iwd + i) + c] += tmp[4 * (row * iwd + i) + c] * w[jj + 2];
      }
  }
  dt_free_align(tmp);
}

static inline void gauss_expand(
    const float *const input, // coarse input
    float *const fine,        // upsampled, blurry output
    const size_t wd,          // fine res
    const size_t ht)
{
  const size_t cw = (wd-1)/2+1;
  // fill numbers in even pixels, zero odd ones
  dt_iop_image_fill(fine, 0.0f, wd, ht, 4);
  DT_OMP_FOR(collapse(2))
  for(int j=0;j<ht;j+=2)
    for(int i=0;i<wd;i+=2)
      for_four_channels(c)
        fine[4*(j*wd+i)+c] = 4.0f * input[4*(j/2*cw + i/2)+c];

  // convolve with same kernel weights mul by 4:
  gauss_blur(fine, fine, wd, ht);
}

// XXX FIXME: we'll need to pad up the image to get a good boundary condition!
// XXX FIXME: downsampling will not result in an energy conserving pattern (every 4 pixels one sample)
// XXX FIXME: neither will a mirror boundary condition (mirrors in subsampled values at random density)
// TODO: copy laplacian code from local laplacian filters, it's faster.
static inline void gauss_reduce(
    const float *const input, // fine input buffer
    float *const coarse,      // coarse scale, blurred input buf
    float *const detail,      // detail/laplacian, fine scale, or 0
    const size_t wd,
    const size_t ht)
{
  // blur, store only coarse res
  const size_t cw = (wd-1)/2+1, ch = (ht-1)/2+1;

  float *blurred = dt_alloc_align_float((size_t)4 * wd * ht);
  if(blurred)
  {
    gauss_blur(input, blurred, wd, ht);
  }
  else
  {
    blurred = (float*)input;
    dt_print(DT_DEBUG_ALWAYS,"[basecurve] gauss_reduce out of memory, skipping blurring");
  }
  for(size_t j=0;j<ch;j++)
    for(size_t i=0;i<cw;i++)
      for_four_channels(c)
        coarse[4*(j*cw+i)+c] = blurred[4*(2*j*wd+2*i)+c];
  if(blurred != input)
    dt_free_align(blurred);

  if(detail)
  {
    // compute laplacian/details: expand coarse buffer into detail
    // buffer subtract expanded buffer from input in place
    gauss_expand(coarse, detail, wd, ht);
    for(size_t k=0;k<wd*ht*4;k++)
      detail[k] = input[k] - detail[k];
  }
}
// --- OKLAB CONVERSIONS FOR C (CPU) ---
static inline void rgb_to_oklab_cpu(const float rgb[3], float lab[3])
{
  float l = 0.4122214708f * rgb[0] + 0.5363325363f * rgb[1] + 0.0514459929f * rgb[2];
  float m = 0.2119034982f * rgb[0] + 0.6806995451f * rgb[1] + 0.1073969566f * rgb[2];
  float s = 0.0883024619f * rgb[0] + 0.2817188376f * rgb[1] + 0.6299787005f * rgb[2];

  float l_ = cbrtf(fmaxf(l, 0.0f));
  float m_ = cbrtf(fmaxf(m, 0.0f));
  float s_ = cbrtf(fmaxf(s, 0.0f));

  lab[0] = 0.2104542553f * l_ + 0.7936177850f * m_ - 0.0040720403f * s_;
  lab[1] = 1.9779984951f * l_ - 2.4285922050f * m_ + 0.4505937099f * s_;
  lab[2] = 0.0259040371f * l_ + 0.7827717662f * m_ - 0.8086757660f * s_;
}

static inline void oklab_to_rgb_cpu(const float lab[3], float rgb[3])
{
  float l_ = lab[0] + 0.3963377774f * lab[1] + 0.2158037573f * lab[2];
  float m_ = lab[0] - 0.1055613458f * lab[1] - 0.0638541728f * lab[2];
  float s_ = lab[0] - 0.0894841775f * lab[1] - 1.2914855480f * lab[2];

  float l = l_ * l_ * l_, m = m_ * m_ * m_, s = s_ * s_ * s_;

  rgb[0] = +4.0767416621f * l - 3.3077115913f * m + 0.2309699292f * s;
  rgb[1] = -1.2684380046f * l + 2.6097574011f * m - 0.3413193965f * s;
  rgb[2] = -0.0041960863f * l - 0.7034186147f * m + 1.7076147010f * s;
}

static void apply_postprocess(float *rgb, dt_iop_basecurve_data_t *const d,
                              const dt_iop_order_iccprofile_info_t *const work_profile,
                              const gboolean has_work_profile,
                              const float r_coeff_lum, const float g_coeff_lum, const float b_coeff_lum)
{
  float *const out = rgb;
  const float *const mat = (d->color_look > 0) ? color_looks[d->color_look] : NULL;

  float r = out[0];
  float g = out[1];
  float b = out[2];

  r = fmaxf(-1e6f, fminf(r, 1e6f));
  g = fmaxf(-1e6f, fminf(g, 1e6f));
  b = fmaxf(-1e6f, fminf(b, 1e6f));

  if(mat)
  {
    const float tr = r * mat[0] + g * mat[1] + b * mat[2];
    const float tg = r * mat[3] + g * mat[4] + b * mat[5];
    const float tb = r * mat[6] + g * mat[7] + b * mat[8];

    out[0] = r * (1.0f - d->look_opacity) + tr * d->look_opacity;
    out[1] = g * (1.0f - d->look_opacity) + tg * d->look_opacity;
    out[2] = b * (1.0f - d->look_opacity) + tb * d->look_opacity;

    out[0] = fmaxf(out[0], 0.0f);
    out[1] = fmaxf(out[1], 0.0f);
    out[2] = fmaxf(out[2], 0.0f);

    r = out[0];
    g = out[1];
    b = out[2];
  }

  if(d->highlight_gain != 1.0f && d->workflow_mode != 3)
  {
    r *= d->highlight_gain;
    g *= d->highlight_gain;
    b *= d->highlight_gain;
  }
  if(d->shadow_lift != 1.0f && d->workflow_mode != 3)
  {
    r = (r > 0.0f) ? powf(r, d->shadow_lift) : r;
    g = (g > 0.0f) ? powf(g, d->shadow_lift) : g;
    b = (b > 0.0f) ? powf(b, d->shadow_lift) : b;
  }

  dt_aligned_pixel_t xyz = { 0 };
  float y_in, y_out, gain;

  if(has_work_profile)
  {
    dt_aligned_pixel_t pix = { r, g, b, 0.0f };
    dt_apply_transposed_color_matrix(pix, work_profile->matrix_in_transposed, xyz);
    y_in = xyz[1];
  }
  else
  {
    y_in = r_coeff_lum * r + g_coeff_lum * g + b_coeff_lum * b;
  }
  y_out = y_in;

  if(d->workflow_mode == 1 || d->workflow_mode == 2)
  {
    if(!has_work_profile)
    {
      xyz[0] = 0.636958f * r + 0.144617f * g + 0.168881f * b;
      xyz[1] = y_in;
      xyz[2] = 0.000000f * r + 0.028073f * g + 1.060985f * b;
    }
    for(int i = 0; i < 3; i++) xyz[i] = fmaxf(xyz[i], 0.0f);

    float xyz_scaled[4] = { xyz[0] * 400.0f, xyz[1] * 400.0f, xyz[2] * 400.0f, 0.0f };
    float jab[4] = { 0 };
    dt_XYZ_2_JzAzBz(xyz_scaled, jab);

    const float L = fminf(fmaxf(jab[0], 0.0f), 1.0f);
    const float alpha = 0.6f;
    const float k_scale = 1.0f + alpha * L * L;
    const float x_scaled = y_in / k_scale;

    if(d->workflow_mode == 1)
      y_out = _aces_tone_map(x_scaled * exp2f(EXPOSURE_BOOST_EV)) * k_scale;
    else
      y_out = ACES_RRT_ODT_tonemap(x_scaled * ACES_EXPOSURE_ADJUST * exp2f(EXPOSURE_BOOST_EV)) * k_scale;
  }
  else if(d->workflow_mode == 3)
  {
    float rgb_tmp[3] = { r, g, b };
    float lab[3];
    rgb_to_oklab_cpu(rgb_tmp, lab);

    // 1. Balance Saturation UCS
    const float L_ok = lab[0];
    const float mask_ok = 1.0f / (1.0f + expf((L_ok - 0.5f) * 10.0f));
    const float weight_ok = 2.0f * mask_ok - 1.0f;
    const float mid_weight = 1.0f - weight_ok * weight_ok * (0.7f + 0.3f * L_ok);

    float chroma = hypotf(lab[1], lab[2]);
    const float vibrance_weight = fmaxf(0.0f, 1.0f - chroma * 2.5f);
    const float sat_mult = (1.0f + d->saturation_boost * mid_weight * vibrance_weight) * 
                           (1.0f + d->ucs_saturation_balance * (weight_ok * weight_ok * weight_ok));
    lab[1] *= sat_mult;
    lab[2] *= sat_mult;

    // 2. Compression dynamique du Chroma (Gamut Safety)
    float chroma_sat = hypotf(lab[1], lab[2]);
    const float max_chroma_at_L = fmaxf(0.01f, 0.32f * (1.0f - fmaxf(0.0f, L_ok - 0.2f)));
    const float knee_sat = fminf(0.30f, max_chroma_at_L * 0.75f);
    const float knee_slope = 2.0f;

    if(chroma_sat > knee_sat && chroma_sat > 1e-6f)
    {
      const float excess = chroma_sat - knee_sat;
      const float compressed = knee_sat + excess / (1.0f + knee_slope * excess);
      const float scale = compressed / chroma_sat;
      lab[1] *= scale;
      lab[2] *= scale;
    }

    // 3. OpenDRT-style Vector Norm & Purity Compression
    const float L_achromatic = lab[0];
    chroma = hypotf(lab[1], lab[2]);

    float V_norm = sqrtf(L_achromatic * L_achromatic + chroma * chroma);
    float purity = (V_norm > 1e-6f) ? (chroma / V_norm) : 0.0f;

    const float p_thresh = 0.5f;
    float purity_comp = (purity > p_thresh) ? p_thresh + (purity - p_thresh) / (1.0f + 0.2f * (purity - p_thresh)) : purity;

    // --- APPLICATION DIRECTE DES CURSEURS ---
    // A. Puissance / Contraste Brilliance
    float V_orig = (d->contrast_brilliance_power != 1.0f && d->contrast_brilliance_power > 0.0f) 
                   ? powf(fmaxf(0.0f, V_norm), d->contrast_brilliance_power) 
                   : fmaxf(0.0f, V_norm);

    // B. Gain Hautes Lumières & compensation de pureté
    V_orig *= (d->highlight_gain + 1.189f) * (1.0f - 0.5f * purity);

    // C. Relevé d'ombres / Shadow Lift (forcé à 0.0f en Mode 3 via gui_changed)
    if(d->shadow_lift != 0.0f)
    {
      V_orig = powf(V_orig, d->shadow_lift);
    }
    
    // D. Tonemapping ACES
    float V_new = ACES_RRT_ODT_tonemap(V_orig);

    // 4. Highlight Hue Sat (Saturation Gate)
    float compression = (V_norm > 1e-4f) ? (V_new / V_norm) : 1.0f;
    float gate_power = 0.5f * (1.0f - d->highlight_corr);
    float saturation_gate = CLAMP(powf(compression, gate_power), 0.0f, 1.0f);

    // Reconstitution de L et Chroma
    lab[0] = V_new * sqrtf(fmaxf(0.0f, 1.0f - purity_comp * purity_comp));
    float chroma_scale = (V_new * purity_comp * saturation_gate) / fmaxf(chroma, 1e-6f);
    lab[1] *= chroma_scale;
    lab[2] *= chroma_scale;

    oklab_to_rgb_cpu(lab, out);

    // 5. Détail preservation: blend L* original dans L* compressé (25%)
    lab[0] = lab[0] * 0.75f + L_achromatic * 0.25f;

    oklab_to_rgb_cpu(lab, out);

    // 6. Désaturation progressive vers le blanc (Path to White)
    if(V_new > 0.85f)
    {
      const float hl_t = CLAMP((V_new - 0.85f) / 0.15f, 0.0f, 1.0f);
      const float hl_desat = hl_t * hl_t * (3.0f - 2.0f * hl_t);
      out[0] = out[0] * (1.0f - hl_desat) + 1.0f * hl_desat;
      out[1] = out[1] * (1.0f - hl_desat) + 1.0f * hl_desat;
      out[2] = out[2] * (1.0f - hl_desat) + 1.0f * hl_desat;
    }

    y_out = lab[0];
    r = out[0]; g = out[1]; b = out[2];
  }

  gain = y_out / fmaxf(y_in, 1e-6f);
  if(d->workflow_mode != 3) {
    r *= gain;
    g *= gain;
    b *= gain;
  }

  if(d->use_rolloff > 0.0f)
  {
    const float threshold = 0.80f;
    if(y_out > threshold)
    {
      float factor = (y_out - threshold) / (1.0f - threshold);
      factor = CLAMP(factor, 0.0f, 1.0f) * d->use_rolloff;
      const float blend_target = (d->workflow_mode == 3) ? 1.0f : y_out;
      r = r * (1.0f - factor) + blend_target * factor;
      g = g * (1.0f - factor) + blend_target * factor;
      b = b * (1.0f - factor) + blend_target * factor;
    }
  }

  if(d->ucs_saturation_balance != 0.0f || d->gamut_strength > 0.0f || d->highlight_corr != 0.0f)
  {
    if(has_work_profile)
    {
      dt_aligned_pixel_t pix = { r, g, b, 0.0f };
      dt_apply_transposed_color_matrix(pix, work_profile->matrix_in_transposed, xyz);
    }
    else
    {
      xyz[0] = 0.636958f * r + 0.144617f * g + 0.168881f * b;
      xyz[1] = r_coeff_lum * r + g_coeff_lum * g + b_coeff_lum * b;
      xyz[2] = 0.000000f * r + 0.028073f * g + 1.060985f * b;
    }

    for(int i = 0; i < 3; i++) xyz[i] = fmaxf(xyz[i], 0.0f);

    float jab[4];
    float xyz_scaled[4];
    for(int i = 0; i < 3; i++) xyz_scaled[i] = xyz[i] * 400.0f;
    dt_XYZ_2_JzAzBz(xyz_scaled, jab);

    int modified = 0;

    if((d->ucs_saturation_balance != 0.0f || d->saturation_boost != 0.0f) && d->workflow_mode != 3)
    {
      const float chroma = fmaxf(fmaxf(r, g), b) - fminf(fminf(r, g), b);
      const float effective_saturation = d->ucs_saturation_balance * fminf(chroma * 2.0f, 1.0f);

      if(d->ucs_saturation_balance != 0.0f)
      {
        const float Y_ucs = xyz[1];
        const float L_ucs = powf(fmaxf(Y_ucs, 0.0f), 0.5f);
        const float fulcrum = 0.65f;
        const float n = (L_ucs - fulcrum) / fulcrum;
        const float mask_shadow = 1.0f / (1.0f + expf(n * 4.0f));
        
        float sat_adjust = effective_saturation * (2.0f * mask_shadow - 1.0f);
        sat_adjust *= fminf(L_ucs * 4.0f, 1.0f);
        jab[1] *= (1.0f + sat_adjust);
        jab[2] *= (1.0f + sat_adjust);
      }

      if(d->saturation_boost != 0.0f)
      {
        jab[1] *= (1.0f + d->saturation_boost);
        jab[2] *= (1.0f + d->saturation_boost);
      }

      modified = 1;
    }

    if(d->gamut_strength > 0.0f)
    {
      const float Y_gam = xyz[1];
      const float L_gam = powf(fmaxf(Y_gam, 0.0f), 0.5f);
      const float chroma_factor = 1.0f - d->gamut_strength * (0.2f + 0.2f * L_gam);
      jab[1] *= chroma_factor;
      jab[2] *= chroma_factor;
      modified = 1;
    }

    if(d->highlight_corr != 0.0f)
    {
      float hl_mask = CLAMP((jab[0] - 0.22f) / 0.68f, 0.0f, 1.0f);
      if(dt_isnan(hl_mask)) hl_mask = 0.0f;
      if(hl_mask > 0.0f)
      {
        const float desat = 1.0f - (fabsf(d->highlight_corr) * hl_mask * 0.75f);
        jab[1] *= desat;
        jab[2] *= desat;

        const float angle = d->highlight_corr * hl_mask * 1.5f;
        const float ca = cosf(angle);
        const float sa = sinf(angle);
        const float az = jab[1];
        const float bz = jab[2];
        jab[1] = az * ca - bz * sa;
        jab[2] = az * sa + bz * ca;
        modified = 1;
      }
    }

    if(jab[0] > 0.95f)
    {
      const float desat = CLAMP((1.0f - jab[0]) * 20.0f, 0.0f, 1.0f);
      jab[1] *= desat;
      jab[2] *= desat;
      modified = 1;
    }

    if(modified)
    {
      dt_JzAzBz_2_XYZ(jab, xyz_scaled);
      for(int i = 0; i < 3; i++) xyz[i] = xyz_scaled[i] / 400.0f;

      dt_aligned_pixel_t pix_xyz = { xyz[0], xyz[1], xyz[2], 0.0f };
      dt_aligned_pixel_t pix_rgb;
      if(has_work_profile)
      {
        dt_apply_transposed_color_matrix(pix_xyz, work_profile->matrix_out_transposed, pix_rgb);
      }
      else
      {
        pix_rgb[0] =  1.716651f * xyz[0] - 0.355671f * xyz[1] - 0.253366f * xyz[2];
        pix_rgb[1] = -0.666684f * xyz[0] + 1.616481f * xyz[1] + 0.015768f * xyz[2];
        pix_rgb[2] =  0.017640f * xyz[0] - 0.042770f * xyz[1] + 0.942103f * xyz[2];
      }
      r = pix_rgb[0];
      g = pix_rgb[1];
      b = pix_rgb[2];

      float min_val = fminf(r, fminf(g, b));
      if(min_val < 0.0f)
      {
        float lum = r_coeff_lum * r + g_coeff_lum * g + b_coeff_lum * b;
        if(lum > 0.0f)
        {
          float factor = lum / (lum - min_val);
          r = lum + factor * (r - lum);
          g = lum + factor * (g - lum);
          b = lum + factor * (b - lum);
        }
      }
    }
  }

  if(d->gamut_strength > 0.0f)
  {
    const float orig_r = r, orig_g = g, orig_b = b;

    const float th_c = 1.0f - d->gamut_threshold_c;
    const float th_m = 1.0f - d->gamut_threshold_m;
    const float th_y = 1.0f - d->gamut_threshold_y;

    const float lim_c = 1.0f + d->gamut_limit_c;
    const float lim_m = 1.0f + d->gamut_limit_m;
    const float lim_y = 1.0f + d->gamut_limit_y;

    const float s_c = (1.0f - th_c) / sqrtf(fmaxf(1.001f, lim_c) - 1.0f);
    const float s_m = (1.0f - th_m) / sqrtf(fmaxf(1.001f, lim_m) - 1.0f);
    const float s_y = (1.0f - th_y) / sqrtf(fmaxf(1.001f, lim_y) - 1.0f);

    const float ac = fmaxf(r, fmaxf(g, b));

    if(ac > 0.0f)
    {
      const float d_r = (ac - r) / ac;
      const float d_g = (ac - g) / ac;
      const float d_b = (ac - b) / ac;

      float cd_r, cd_g, cd_b;

      if(d_r < th_c)
        cd_r = d_r;
      else
        cd_r = s_c * sqrtf(d_r - th_c + s_c * s_c * 0.25f) - s_c * sqrtf(s_c * s_c * 0.25f) + th_c;

      if(d_g < th_m)
        cd_g = d_g;
      else
        cd_g = s_m * sqrtf(d_g - th_m + s_m * s_m * 0.25f) - s_m * sqrtf(s_m * s_m * 0.25f) + th_m;

      if(d_b < th_y)
        cd_b = d_b;
      else
        cd_b = s_y * sqrtf(d_b - th_y + s_y * s_y * 0.25f) - s_y * sqrtf(s_y * s_y * 0.25f) + th_y;

      float comp_r = ac - cd_r * ac;
      float comp_g = ac - cd_g * ac;
      float comp_b = ac - cd_b * ac;

      float blend = d->gamut_strength;
      r = orig_r * (1.0f - blend) + comp_r * blend;
      g = orig_g * (1.0f - blend) + comp_g * blend;
      b = orig_b * (1.0f - blend) + comp_b * blend;
    }
  }

  if(d->purity_boost != 0.0f)
  {
    const float boost_amount = d->purity_boost * d->gamut_strength; // Curseur purity lié au "gamut_strength"
    const float luma_p = r_coeff_lum * r + g_coeff_lum * g + b_coeff_lum * b;
    r += boost_amount * (r - luma_p);
    g += boost_amount * (g - luma_p);
    b += boost_amount * (b - luma_p);
    if(r < 0.0f || r > 1.0f || g < 0.0f || g > 1.0f || b < 0.0f || b > 1.0f)
    {
      const float t_p = fmaxf(0.0f, fminf(
        (r < 0.0f) ? luma_p / fmaxf(luma_p - r, 1e-6f) : ((r > 1.0f) ? (1.0f - luma_p) / fmaxf(r - luma_p, 1e-6f) : 1.0f),
        fminf(
          (g < 0.0f) ? luma_p / fmaxf(luma_p - g, 1e-6f) : ((g > 1.0f) ? (1.0f - luma_p) / fmaxf(g - luma_p, 1e-6f) : 1.0f),
          (b < 0.0f) ? luma_p / fmaxf(luma_p - b, 1e-6f) : ((b > 1.0f) ? (1.0f - luma_p) / fmaxf(b - luma_p, 1e-6f) : 1.0f)
        )));
      r = luma_p + t_p * (r - luma_p);
      g = luma_p + t_p * (g - luma_p);
      b = luma_p + t_p * (b - luma_p);
    }
  }

  if(d->workflow_mode > 0 && d->saturation_boost != 0.0f)
  {
    const float luma = r_coeff_lum * r + g_coeff_lum * g + b_coeff_lum * b;
    const float prot_r = fmaxf(0.0f, 1.0f - fabsf(r - luma) * 1.5f);
    const float prot_b = fmaxf(0.0f, 1.0f - fabsf(b - luma) * 1.5f);
    r += d->saturation_boost * (r - luma) * prot_r;
    b += d->saturation_boost * (b - luma) * prot_b;
  }

  if(r < 0.0f || r > 1.0f || g < 0.0f || g > 1.0f || b < 0.0f || b > 1.0f)
  {
    const float luma = r_coeff_lum * r + g_coeff_lum * g + b_coeff_lum * b;
    const float target_luma = CLAMP(luma, 0.0f, 1.0f);
    float t = 1.0f;
    if(r < 0.0f) t = fminf(t, target_luma / (target_luma - r));
    if(g < 0.0f) t = fminf(t, target_luma / (target_luma - g));
    if(b < 0.0f) t = fminf(t, target_luma / (target_luma - b));
    if(r > 1.0f) t = fminf(t, (1.0f - target_luma) / (r - target_luma));
    if(g > 1.0f) t = fminf(t, (1.0f - target_luma) / (g - target_luma));
    if(b > 1.0f) t = fminf(t, (1.0f - target_luma) / (b - target_luma));
    t = fmaxf(0.0f, t);
    r = target_luma + t * (r - target_luma);
    g = target_luma + t * (g - target_luma);
    b = target_luma + t * (b - target_luma);
  }

  out[0] = r;
  out[1] = g;
  out[2] = b;
}

static void process_lut(dt_iop_module_t *self,
                        dt_dev_pixelpipe_iop_t *piece,
                        const void *const ivoid,
                        void *const ovoid,
                        const dt_iop_roi_t *const roi_in,
                        const dt_iop_roi_t *const roi_out)
{
  const float *const in = (const float *)ivoid;
  float *const out = (float *)ovoid;
  dt_iop_basecurve_data_t *const d = piece->data;
  const dt_iop_order_iccprofile_info_t *const work_profile = dt_ioppr_get_pipe_current_profile_info(self, piece->pipe);

  const gboolean has_work_profile = (work_profile != NULL) && dt_is_valid_colormatrix(work_profile->matrix_in[0][0]);

  // Coefficients de luminance selon color_space (0=sRGB, 1=AdobeRGB, 2=Rec.2020)
  float r_coeff_lum, g_coeff_lum, b_coeff_lum;
  switch(d->color_space)
  {
    case 0: // sRGB (Rec.709)
      r_coeff_lum = 0.2126f; g_coeff_lum = 0.7152f; b_coeff_lum = 0.0722f;
      break;
    case 1: // AdobeRGB
      r_coeff_lum = 0.2974f; g_coeff_lum = 0.6273f; b_coeff_lum = 0.0753f;
      break;
    default: // Rec.2020 (défaut)
      r_coeff_lum = 0.2627f; g_coeff_lum = 0.6780f; b_coeff_lum = 0.0593f;
      break;
  }

  const size_t wd = roi_in->width, ht = roi_in->height;

  if(d->preserve_colors == DT_RGB_NORM_NONE)
    apply_legacy_curve(in, out, (int)wd, (int)ht, 1.0, d->table, d->unbounded_coeffs);
  else
    apply_curve(in, out, (int)wd, (int)ht, d->preserve_colors, 1.0, d->table, d->unbounded_coeffs, work_profile);

  if(d->color_look > 0 || d->workflow_mode > 0 || d->shadow_lift != 1.0f || d->highlight_gain != 1.0f
     || d->ucs_saturation_balance != 0.0f || d->gamut_strength > 0.0f || d->purity_boost != 0.0f || d->highlight_corr != 0.0f)
  {
    const size_t npixels = (size_t)wd * ht;
    DT_OMP_FOR()
    for(size_t k = 0; k < 4 * npixels; k += 4)
    {
      apply_postprocess(&out[k], d, work_profile, has_work_profile, r_coeff_lum, g_coeff_lum, b_coeff_lum);
    }
  }

  dt_iop_basecurve_gui_data_t *g = self->gui_data;
  if(g && g->hover_editing && dt_pipe_is_preview(piece->pipe))
    dt_preview_data_store(&g->pd, roi_out->width, roi_out->height, piece,
                          _basecurve_fill_cb, (void *)in);
}

static void process_fusion(dt_iop_module_t *self,
                    dt_dev_pixelpipe_iop_t *piece,
                    const void *const ivoid,
                    void *const ovoid,
                    const dt_iop_roi_t *const roi_in,
                    const dt_iop_roi_t *const roi_out)
{
  const float *const in = (const float *)ivoid;
  float *const out = (float *)ovoid;
  dt_iop_basecurve_data_t *const d = piece->data;
  const dt_iop_order_iccprofile_info_t *const work_profile
    = dt_ioppr_get_pipe_current_profile_info(self, piece->pipe);

  const gboolean has_work_profile = (work_profile != NULL) && dt_is_valid_colormatrix(work_profile->matrix_in[0][0]);

  // Coefficients de luminance selon color_space (0=sRGB, 1=AdobeRGB, 2=Rec.2020)
  float r_coeff_lum, g_coeff_lum, b_coeff_lum;
  switch(d->color_space)
  {
    case 0: // sRGB (Rec.709)
      r_coeff_lum = 0.2126f; g_coeff_lum = 0.7152f; b_coeff_lum = 0.0722f;
      break;
    case 1: // AdobeRGB
      r_coeff_lum = 0.2974f; g_coeff_lum = 0.6273f; b_coeff_lum = 0.0753f;
      break;
    default: // Rec.2020 (défaut)
      r_coeff_lum = 0.2627f; g_coeff_lum = 0.6780f; b_coeff_lum = 0.0593f;
      break;
  }

  // allocate temporary buffer for wavelet transform + blending
  const int wd = roi_in->width, ht = roi_in->height;
  int num_levels = 8;
  float **col = calloc(sizeof(float *),num_levels);
  float **comb = calloc(sizeof(float *),num_levels);
  int w = wd, h = ht;
  const int rad = MIN(wd, (int)ceilf(256 * roi_in->scale / piece->iscale));
  int step = 1;
  for(int k = 0; k < num_levels; k++)
  {
    // coarsest step is some % of image width.
    col[k]  = dt_alloc_align_float((size_t)4 * w * h);
    comb[k] = dt_alloc_align_float((size_t)4 * w * h);
    if(!col[k] || !comb[k])
    {
      dt_iop_copy_image_roi(ovoid, ivoid, piece->colors, roi_in, roi_out);
      dt_print(DT_DEBUG_ALWAYS,"[basecurve] process_fusion out of memory, skipping");
      goto cleanup;
    }
    dt_iop_image_fill(comb[k],  0.0f, w, h, 4);
    w = (w - 1) / 2 + 1;
    h = (h - 1) / 2 + 1;
    step *= 2;
    if(step > rad || w < 4 || h < 4)
    {
      num_levels = k + 1;
      break;
    }
  }

  for(int e = 0; e < d->exposure_fusion + 1; e++)
  {
    // for every exposure fusion image:
    // push by some ev, apply base curve:
    if(d->preserve_colors == DT_RGB_NORM_NONE)
      apply_legacy_curve(in, col[0], wd, ht,
                         exposure_increment(d->exposure_stops, e, d->exposure_fusion, d->exposure_bias),
                         d->table, d->unbounded_coeffs);
    else
      apply_curve(in, col[0], wd, ht, d->preserve_colors, exposure_increment(d->exposure_stops, e, d->exposure_fusion, d->exposure_bias),
                  d->table, d->unbounded_coeffs, work_profile);

    // compute features
    compute_features(col[0], wd, ht);

    // create gaussian pyramid of colour buffer
    w = wd;
    h = ht;
    gauss_reduce(col[0], col[1], out, w, h);
    DT_OMP_FOR()
    for(size_t k = 0; k < 4ul * wd * ht; k += 4)
      col[0][k + 3] *= .1f + sqrtf(out[k] * out[k] + out[k + 1] * out[k + 1] + out[k + 2] * out[k + 2]);

// #define DEBUG_VIS2
#ifdef DEBUG_VIS2 // transform weights in channels
    for(size_t k = 0; k < 4ul * w * h; k += 4) col[0][k + e] = col[0][k + 3];
#endif

// #define DEBUG_VIS
#ifdef DEBUG_VIS // DEBUG visualise weight buffer
    for(size_t k = 0; k < 4ul * w * h; k += 4) comb[0][k + e] = col[0][k + 3];
    continue;
#endif

    for(int k = 1; k < num_levels; k++)
    {
      gauss_reduce(col[k - 1], col[k], 0, w, h);
      w = (w - 1) / 2 + 1;
      h = (h - 1) / 2 + 1;
    }

    // update pyramid coarse to fine
    for(int k = num_levels - 1; k >= 0; k--)
    {
      w = wd;
      h = ht;
      for(int i = 0; i < k; i++)
      {
        w = (w - 1) / 2 + 1;
        h = (h - 1) / 2 + 1;
      }
      // abuse output buffer as temporary memory:
      if(k != num_levels - 1)
        gauss_expand(col[k + 1], out, w, h);
      const size_t npixels = (size_t)w * h;
      DT_OMP_FOR()
      for(size_t x = 0; x < 4 * npixels; x += 4)
      {
        // blend images into output pyramid
        if(k == num_levels - 1) // blend gaussian base
        {
        for(int c = 0; c < 3; c++)
          comb[k][x + c] += col[k][x + 3] * col[k][x + c];
        }
        else // laplacian
        {
          for(int c = 0; c < 3; c++)
            comb[k][x + c] += col[k][x + 3] * (col[k][x + c] - out[x + c]);
        }
        comb[k][x + 3] += col[k][x + 3];
      }
    }
  }

  // normalise and reconstruct output pyramid buffer coarse to fine
  for(int k = num_levels - 1; k >= 0; k--)
  {
    w = wd;
    h = ht;
    for(int i = 0; i < k; i++)
    {
      w = (w - 1) / 2 + 1;
      h = (h - 1) / 2 + 1;
    }

    // normalise both gaussian base and laplacians:
    DT_OMP_FOR()
    for(size_t i = 0; i < (size_t)4 * w * h; i += 4)
      if(comb[k][i + 3] > 1e-8f)
        for(int c = 0; c < 3; c++) comb[k][i + c] /= comb[k][i + 3];

    if(k < num_levels - 1)
    { // reconstruct output image
      gauss_expand(comb[k + 1], out, w, h);
      DT_OMP_FOR()
      for(size_t x = 0; x < (size_t)4 * h * w; x += 4)
        {
        for(int c = 0; c < 3; c++)
          comb[k][x + c] += out[x + c];
        }
    }
  }

// copy output buffer
  DT_OMP_FOR()
  for(size_t k = 0; k < (size_t)4 * wd * ht; k += 4)
  {
    float val[3];
    val[0] = fmaxf(comb[0][k + 0], 0.f);
    val[1] = fmaxf(comb[0][k + 1], 0.f);
    val[2] = fmaxf(comb[0][k + 2], 0.f);

    apply_postprocess(val, d, work_profile, has_work_profile, r_coeff_lum, g_coeff_lum, b_coeff_lum);

for(int i = 0; i < 3; i++) out[k + i] = val[i];
    out[k + 3] = in[k + 3]; // pass on 4th channel
  }

  dt_iop_basecurve_gui_data_t *g = self->gui_data;
  if(g && g->hover_editing && dt_pipe_is_preview(piece->pipe))
    dt_preview_data_store(&g->pd, roi_out->width, roi_out->height, piece,
                          _basecurve_fill_cb, (void *)in);

  // free temp buffers
cleanup:
  for(int k = 0; k < num_levels; k++)
  {
    dt_free_align(col[k]);
    dt_free_align(comb[k]);
  }
  free(col);
  free(comb);
}

void process(dt_iop_module_t *self,
             dt_dev_pixelpipe_iop_t *piece,
             const void *const ivoid,
             void *const ovoid,
             const dt_iop_roi_t *const roi_in,
             const dt_iop_roi_t *const roi_out)
{
  dt_iop_basecurve_data_t *const d = piece->data;

  // are we doing exposure fusion?
  if(d->exposure_fusion)
    process_fusion(self, piece, ivoid, ovoid, roi_in, roi_out);
  else
    process_lut(self, piece, ivoid, ovoid, roi_in, roi_out);
}

void commit_params(dt_iop_module_t *self,
                   dt_iop_params_t *p1,
                   dt_dev_pixelpipe_t *pipe,
                   dt_dev_pixelpipe_iop_t *piece)
{
  dt_iop_basecurve_data_t *d = piece->data;
  dt_iop_basecurve_params_t *p = (dt_iop_basecurve_params_t *)p1;

  d->exposure_fusion = p->exposure_fusion;
  d->exposure_stops = p->exposure_stops;
  d->exposure_bias = p->exposure_bias;
  d->preserve_colors = p->preserve_colors;
  d->workflow_mode = p->workflow_mode;
  d->use_rolloff = p->use_rolloff;
  if(p->workflow_mode > 0)
  {
    // Scene-referred: apply all parameters as set by the user.
    // Intentional inversion: slider right (>1.0) -> exponent < 1.0 -> lightens shadows
    d->shadow_lift            = 2.0f - p->shadow_lift;
    d->highlight_gain         = p->highlight_gain;
  d->contrast_brilliance_power       = p->contrast_brilliance_power;
  d->purity_boost                    = p->purity_boost;
  d->gamut_threshold_c       = p->gamut_threshold_c;
  d->gamut_threshold_m       = p->gamut_threshold_m;
  d->gamut_threshold_y       = p->gamut_threshold_y;
  d->gamut_limit_c          = p->gamut_limit_c;
  d->gamut_limit_m          = p->gamut_limit_m;
  d->gamut_limit_y          = p->gamut_limit_y;
    d->ucs_saturation_balance = p->ucs_saturation_balance;
    d->saturation_boost       = p->saturation_boost;
    d->gamut_strength         = p->gamut_strength;
    d->highlight_corr         = p->highlight_corr;
  }
  else
  {
    // Legacy/display mode: neutralize all scene-referred parameters.
    // Camera presets zero-initialize these fields, which would cause
    // highlight_gain=0 (black image) or shadow_lift=2.0 (wrong gamma).
    d->shadow_lift            = 1.0f;
    d->highlight_gain         = 1.0f;
    d->contrast_brilliance_power       = 1.0f;
    d->purity_boost                    = 0.0f;
    d->gamut_threshold_c       = 0.15f;
    d->gamut_threshold_m       = 0.15f;
    d->gamut_threshold_y       = 0.15f;
    d->gamut_limit_c          = 0.20f;
    d->gamut_limit_m          = 0.30f;
    d->gamut_limit_y          = 0.20f;
    d->ucs_saturation_balance = 0.0f;
    d->saturation_boost       = 0.0f;
    d->gamut_strength         = 0.0f;
    d->highlight_corr         = 0.0f;
  }
  d->color_space = p->color_space;
  d->color_look = (p->color_look >= 0
                   && p->color_look < (int)(sizeof(color_looks) / sizeof(color_looks[0])))
                    ? p->color_look : 0;
  d->look_opacity = p->look_opacity;

  const int ch = 0;
  // take care of possible change of curve type or number of nodes (not yet implemented in UI)
  if(d->basecurve_type != p->basecurve_type[ch] || d->basecurve_nodes != p->basecurve_nodes[ch])
  {
    if(d->curve) // catch initial init_pipe case
      dt_draw_curve_destroy(d->curve);
    d->curve = dt_draw_curve_new(0.0, 1.0, p->basecurve_type[ch]);
    d->basecurve_nodes = p->basecurve_nodes[ch];
    d->basecurve_type = p->basecurve_type[ch];
    for(int k = 0; k < p->basecurve_nodes[ch]; k++)
    {
    (void)dt_draw_curve_add_point(d->curve, p->basecurve[ch][k].x, p->basecurve[ch][k].y);
    }
  }
  else
  {
    for(int k = 0; k < p->basecurve_nodes[ch]; k++)
      dt_draw_curve_set_point(d->curve, k, p->basecurve[ch][k].x, p->basecurve[ch][k].y);
  }
  dt_draw_curve_calc_values(d->curve, 0.0f, 1.0f, 0x10000, NULL, d->table);

  // now the extrapolation stuff:
  const float xm = p->basecurve[0][p->basecurve_nodes[0] - 1].x;
  const float x[4] = { 0.7f * xm, 0.8f * xm, 0.9f * xm, 1.0f * xm };
  const float y[4] = { d->table[CLAMP((int)(x[0] * 0x10000ul), 0, 0xffff)],
                       d->table[CLAMP((int)(x[1] * 0x10000ul), 0, 0xffff)],
                       d->table[CLAMP((int)(x[2] * 0x10000ul), 0, 0xffff)],
                       d->table[CLAMP((int)(x[3] * 0x10000ul), 0, 0xffff)] };
  dt_iop_estimate_exp(x, y, 4, d->unbounded_coeffs);
}

void init_pipe(dt_iop_module_t *self,
               dt_dev_pixelpipe_t *pipe,
               dt_dev_pixelpipe_iop_t *piece)
{
  // create part of the pixelpipe
  piece->data = calloc(1, sizeof(dt_iop_basecurve_data_t));
  self->commit_params(self, self->default_params, pipe, piece);
}

void cleanup_pipe(dt_iop_module_t *self,
                  dt_dev_pixelpipe_t *pipe,
                  dt_dev_pixelpipe_iop_t *piece)
{
  // clean up everything again.
  dt_iop_basecurve_data_t *d = piece->data;
  dt_draw_curve_destroy(d->curve);
  free(piece->data);
  piece->data = NULL;
}

static gboolean _get_embedded_thumbnail(dt_iop_module_t *self,
                                        uint8_t **buffer,
                                        int32_t *width,
                                        int32_t *height)
{
  if(!self->dev || !dt_is_valid_imgid(self->dev->image_storage.id))
    return TRUE;

  char filename[PATH_MAX] = { 0 };
  gboolean from_cache = FALSE;
  dt_image_full_path(self->dev->image_storage.id, filename, sizeof(filename), &from_cache);

  if(filename[0] == '\0')
    return TRUE;

  dt_colorspaces_color_profile_type_t color_space = DT_COLORSPACE_NONE;
  if(dt_imageio_large_thumbnail(filename, buffer, width, height, &color_space))
    return TRUE;

  return FALSE;
}

static void _compute_histogram_from_thumbnail(const uint8_t *buffer,
                                               int width, int height,
                                               uint32_t histogram[256])
{
  memset(histogram, 0, sizeof(uint32_t) * 256);

  const size_t num_pixels = (size_t)width * height;
  for(size_t k = 0; k < num_pixels; k++)
  {
    // The thumbnail is encoded in sRGB gamma space (approx 2.2).
    // Linearize values to match the linear domain expected by the basecurve module.
    float r = powf(buffer[k * 4 + 0] / 255.0f, 2.2f);
    float g = powf(buffer[k * 4 + 1] / 255.0f, 2.2f);
    float b = powf(buffer[k * 4 + 2] / 255.0f, 2.2f);
    float y = 0.2126f * r + 0.7152f * g + 0.0722f * b;
    histogram[CLAMP((int)(y * 255.0f), 0, 255)]++;
  }
}

static void _compute_curve_nodes_from_histogram(uint32_t histogram[256],
                                                 dt_iop_basecurve_node_t nodes[7],
                                                 int workflow_mode,
                                                 gboolean high_key)
{
  const int is_scene = (workflow_mode >= 1 && workflow_mode <= 3);

  if(!is_scene)
  {
    // Display mode (0): keep current 5 internal nodes (7 total nodes)
    float input_pcts[5]  = { 0.05f, 0.18f, 0.50f, 0.82f, 0.95f };
    float output_y[5]    = { 0.035f, 0.15f, 0.45f, 0.75f, 0.90f };

    nodes[0].x = 0.0f;
    nodes[0].y = 0.0f;
    nodes[6].x = 1.0f;
    nodes[6].y = 1.0f;

    uint32_t total = 0;
    for(int i = 0; i < 256; i++)
      total += histogram[i];

    if(total == 0)
    {
      for(int p = 0; p < 5; p++)
      {
        nodes[p + 1].x = output_y[p];
        nodes[p + 1].y = output_y[p];
      }
      return;
    }

    if(high_key)
    {
      output_y[0] = 0.21f;
      output_y[1] = 0.40f;
      output_y[2] = 0.63f;
      output_y[3] = 0.80f;
      output_y[4] = 0.85f;
    }

    uint32_t cumsum = 0;
    int node_idx = 0;
    
    for(int i = 0; i < 256 && node_idx < 5; i++)
    {
      cumsum += histogram[i];
      float pct = (float)cumsum / total;

      while(node_idx < 5 && pct >= input_pcts[node_idx])
      {
        float node_force = (workflow_mode == 0) 
                           ? ((node_idx <= 3) ? 0.60f : 0.40f) 
                           : (high_key ? 0.45f : 0.30f);

        float hist_x = (float)i / 255.0f;
        float new_x = output_y[node_idx] + (hist_x - output_y[node_idx]) * node_force;
        
        if(node_idx > 0 && new_x <= nodes[node_idx].x)
          new_x = nodes[node_idx].x + 0.01f;
        else if(node_idx == 0 && new_x <= 0.0f)
          new_x = 0.01f;

        nodes[node_idx + 1].x = fminf(new_x, 0.99f);
        nodes[node_idx + 1].y = output_y[node_idx];
        node_idx++;
      }
    }

    while(node_idx < 5)
    {
      nodes[node_idx + 1].x = nodes[node_idx].x + (1.0f - nodes[node_idx].x) / (6.0f - node_idx);
      nodes[node_idx + 1].y = output_y[node_idx];
      node_idx++;
    }
  }
  else
  {
    // Scene modes (1,2,3): 3 internal nodes (5 total nodes: 0-4)
    float input_pcts[3] = { 0.05f, 0.50f, 0.95f };
    float output_y[3] = { 0.035f, 0.50f, 0.95f };

    // Initialize bounds
    nodes[0].x = 0.0f;
    nodes[0].y = 0.0f;
    nodes[4].x = 1.0f;
    nodes[4].y = 1.0f;

    uint32_t total = 0;
    for(int i = 0; i < 256; i++)
      total += histogram[i];

    if(total == 0)
    {
      for(int p = 0; p < 3; p++)
      {
        nodes[p + 1].x = output_y[p];
        nodes[p + 1].y = output_y[p];
      }
      return;
    }

    if(high_key)
    {
      output_y[0] = 0.20f;
      output_y[1] = 0.70f;
      output_y[2] = 0.96f;
    }

    uint32_t cumsum = 0;
    int node_idx = 0;
    
    for(int i = 0; i < 256 && node_idx < 3; i++)
    {
      cumsum += histogram[i];
      float pct = (float)cumsum / total;

      while(node_idx < 3 && pct >= input_pcts[node_idx])
      {
        float node_force = high_key ? 0.45f : 0.30f;

        float hist_x = (float)i / 255.0f;
        float new_x = output_y[node_idx] + (hist_x - output_y[node_idx]) * node_force;
        
        if(node_idx > 0 && new_x <= nodes[node_idx].x)
          new_x = nodes[node_idx].x + 0.01f;
        else if(node_idx == 0 && new_x <= 0.0f)
          new_x = 0.01f;

        nodes[node_idx + 1].x = fminf(new_x, 0.99f);
        nodes[node_idx + 1].y = output_y[node_idx];
        node_idx++;
      }
    }

    while(node_idx < 3)
    {
      nodes[node_idx + 1].x = nodes[node_idx].x + (1.0f - nodes[node_idx].x) / (4.0f - node_idx);
      nodes[node_idx + 1].y = output_y[node_idx];
      node_idx++;
    }
  }
}

static void _basecurve_compute_common(dt_iop_module_t *self, gboolean high_key)
{
  uint8_t *buffer = NULL;
  int32_t width = 0, height = 0;

  if(_get_embedded_thumbnail(self, &buffer, &width, &height))
  {
    dt_print(DT_DEBUG_ALWAYS, "[basecurve] no embedded thumbnail available\n");
    dt_control_log(_("base curve: no embedded thumbnail found in this raw file"));
    return;
  }

  uint32_t histogram[256];
  _compute_histogram_from_thumbnail(buffer, width, height, histogram);
  dt_free_align(buffer);

  dt_iop_basecurve_params_t *p = self->params; 

  const int is_scene = (p->workflow_mode >= 1 && p->workflow_mode <= 3);
  p->basecurve_nodes[0] = is_scene ? 5 : 7;
  p->basecurve_type[0] = MONOTONE_HERMITE;

  _compute_curve_nodes_from_histogram(histogram, p->basecurve[0], p->workflow_mode, high_key);

  dt_dev_add_history_item_target(darktable.develop, self, TRUE, self->widget);
  
  // Refresh the whole module UI (sliders, curve widget) to reflect the newly computed nodes.
  dt_iop_gui_update(self);

  gtk_widget_queue_draw(GTK_WIDGET(((dt_iop_basecurve_gui_data_t *)self->gui_data)->area));

  dt_print(DT_DEBUG_ALWAYS, "[basecurve] computed curve from embedded thumbnail: %d nodes\n", p->basecurve_nodes[0]);
}

void dt_iop_basecurve_compute_from_thumbnail(dt_iop_module_t *self)
{
  _basecurve_compute_common(self, FALSE);
}

static void _compute_from_thumbnail_callback(GtkWidget *widget, dt_iop_module_t *self)
{
  dt_iop_basecurve_compute_from_thumbnail(self);
}

static void _compute_bright_callback(GtkWidget *widget, dt_iop_module_t *self)
{
  _basecurve_compute_common(self, TRUE);
}

static float eval_grey(float x)
{
  // "log base" is a combined scaling and offset change so that x->[0,1], with
  // the left side of the histogram expanded (slider->right) or not (slider left, linear)
  return x;
}

void color_picker_apply(dt_iop_module_t *self,
                        GtkWidget *picker,
                        dt_dev_pixelpipe_t *pipe)
{
  dt_iop_basecurve_global_data_t *gd = self->global_data;
  for(int k = 0; k < 3; k++)
  {
    gd->picked_color[k] = self->picked_color[k];
    gd->picked_color_min[k] = self->picked_color_min[k];
    gd->picked_color_max[k] = self->picked_color_max[k];
    gd->picked_output_color[k] = self->picked_output_color[k];
  }
  dt_control_queue_redraw_widget(self->widget);
}

void init(dt_iop_module_t *self)
{
  dt_iop_default_init(self);
  dt_iop_basecurve_params_t *d = self->default_params;
  d->basecurve[0][1].x = d->basecurve[0][1].y = 1.0;
  d->basecurve_nodes[0] = 2;
  d->shadow_lift = 1.0f;
  d->highlight_gain = 1.0f;
  d->contrast_brilliance_power = 1.0f;
  d->gamut_threshold_c = 0.15f;
  d->gamut_threshold_m = 0.15f;
  d->gamut_threshold_y = 0.15f;
  d->gamut_limit_c = 0.20f;
  d->gamut_limit_m = 0.30f;
  d->gamut_limit_y = 0.20f;
}

void init_global(dt_iop_module_so_t *self)
{
  const int program = 18; // basecurve.cl, from programs.conf
  dt_iop_basecurve_global_data_t *gd = malloc(sizeof(dt_iop_basecurve_global_data_t));
  self->data = gd;
  gd->kernel_basecurve_lut = dt_opencl_create_kernel(program, "basecurve_lut");
  gd->kernel_basecurve_zero = dt_opencl_create_kernel(program, "basecurve_zero");
  gd->kernel_basecurve_legacy_lut = dt_opencl_create_kernel(program, "basecurve_legacy_lut");
  gd->kernel_basecurve_compute_features = dt_opencl_create_kernel(program, "basecurve_compute_features");
  gd->kernel_basecurve_blur_h = dt_opencl_create_kernel(program, "basecurve_blur_h");
  gd->kernel_basecurve_blur_v = dt_opencl_create_kernel(program, "basecurve_blur_v");
  gd->kernel_basecurve_expand = dt_opencl_create_kernel(program, "basecurve_expand");
  gd->kernel_basecurve_reduce = dt_opencl_create_kernel(program, "basecurve_reduce");
  gd->kernel_basecurve_detail = dt_opencl_create_kernel(program, "basecurve_detail");
  gd->kernel_basecurve_adjust_features = dt_opencl_create_kernel(program, "basecurve_adjust_features");
  gd->kernel_basecurve_blend_gaussian = dt_opencl_create_kernel(program, "basecurve_blend_gaussian");
  gd->kernel_basecurve_blend_laplacian = dt_opencl_create_kernel(program, "basecurve_blend_laplacian");
  gd->kernel_basecurve_normalize = dt_opencl_create_kernel(program, "basecurve_normalize");
  gd->kernel_basecurve_reconstruct = dt_opencl_create_kernel(program, "basecurve_reconstruct");
  gd->kernel_basecurve_finalize = dt_opencl_create_kernel(program, "basecurve_finalize");
  for(int k = 0; k < 3; k++)
  {
    gd->picked_color[k] = 0.0f;
    gd->picked_color_min[k] = 0.0f;
    gd->picked_color_max[k] = 0.0f;
    gd->picked_output_color[k] = 0.0f;
  }
}

void cleanup_global(dt_iop_module_so_t *self)
{
  dt_iop_basecurve_global_data_t *gd = self->data;
  dt_opencl_free_kernel(gd->kernel_basecurve_lut);
  dt_opencl_free_kernel(gd->kernel_basecurve_zero);
  dt_opencl_free_kernel(gd->kernel_basecurve_legacy_lut);
  dt_opencl_free_kernel(gd->kernel_basecurve_compute_features);
  dt_opencl_free_kernel(gd->kernel_basecurve_blur_h);
  dt_opencl_free_kernel(gd->kernel_basecurve_blur_v);
  dt_opencl_free_kernel(gd->kernel_basecurve_expand);
  dt_opencl_free_kernel(gd->kernel_basecurve_reduce);
  dt_opencl_free_kernel(gd->kernel_basecurve_detail);
  dt_opencl_free_kernel(gd->kernel_basecurve_adjust_features);
  dt_opencl_free_kernel(gd->kernel_basecurve_blend_gaussian);
  dt_opencl_free_kernel(gd->kernel_basecurve_blend_laplacian);
  dt_opencl_free_kernel(gd->kernel_basecurve_normalize);
  dt_opencl_free_kernel(gd->kernel_basecurve_reconstruct);
  dt_opencl_free_kernel(gd->kernel_basecurve_finalize);
  free(self->data);
  self->data = NULL;
}

static gboolean dt_iop_basecurve_leave_notify(GtkWidget *widget,
                                              GdkEventCrossing *event,
                                              dt_iop_module_t *self)
{
  dt_iop_basecurve_gui_data_t *g = self->gui_data;
  if(g->selected >= 0)
    g->last_selected = g->selected;
  g->selected = -1;
  gtk_widget_queue_draw(widget);
  return TRUE;
}

static float to_log(const float x, const float base)
{
  if(base > 0.0f)
    return logf(x * base + 1.0f) / logf(base + 1.0f);
  else
    return x;
}

static float to_lin(const float x, const float base)
{
  if(base > 0.0f)
    return (powf(base - 1.0f, x) - 1.0f) / base;
  else
    return x;
}

static gboolean dt_iop_basecurve_draw(GtkWidget *widget, cairo_t *crf, dt_iop_module_t *self)
{
  dt_iop_basecurve_gui_data_t *g = self->gui_data;
  dt_iop_basecurve_params_t *p = self->params;

  int nodes = p->basecurve_nodes[0];
  dt_iop_basecurve_node_t *basecurve = p->basecurve[0];
  if(g->minmax_curve_type != p->basecurve_type[0] || g->minmax_curve_nodes != p->basecurve_nodes[0])
  {
    dt_draw_curve_destroy(g->minmax_curve);
    g->minmax_curve = dt_draw_curve_new(0.0, 1.0, p->basecurve_type[0]);
    g->minmax_curve_nodes = p->basecurve_nodes[0];
    g->minmax_curve_type = p->basecurve_type[0];
    for(int k = 0; k < p->basecurve_nodes[0]; k++)
      (void)dt_draw_curve_add_point(g->minmax_curve, p->basecurve[0][k].x, p->basecurve[0][k].y);
  }
  else
  {
    for(int k = 0; k < p->basecurve_nodes[0]; k++)
      dt_draw_curve_set_point(g->minmax_curve, k, p->basecurve[0][k].x, p->basecurve[0][k].y);
  }
  dt_draw_curve_t *minmax_curve = g->minmax_curve;
  dt_draw_curve_calc_values(minmax_curve, 0.0, 1.0, DT_IOP_TONECURVE_RES, NULL, g->draw_ys);

  float unbounded_coeffs[3];
  const float xm = basecurve[nodes - 1].x;
  {
    const float x[4] = { 0.7f * xm, 0.8f * xm, 0.9f * xm, 1.0f * xm };
    const float y[4] = { g->draw_ys[CLAMP((int)(x[0] * DT_IOP_TONECURVE_RES), 0, DT_IOP_TONECURVE_RES - 1)],
                         g->draw_ys[CLAMP((int)(x[1] * DT_IOP_TONECURVE_RES), 0, DT_IOP_TONECURVE_RES - 1)],
                         g->draw_ys[CLAMP((int)(x[2] * DT_IOP_TONECURVE_RES), 0, DT_IOP_TONECURVE_RES - 1)],
                         g->draw_ys[CLAMP((int)(x[3] * DT_IOP_TONECURVE_RES), 0, DT_IOP_TONECURVE_RES - 1)] };
    dt_iop_estimate_exp(x, y, 4, unbounded_coeffs);
  }

  const int inset = DT_GUI_CURVE_EDITOR_INSET;
  GtkAllocation allocation;
  gtk_widget_get_allocation(widget, &allocation);
  int width = allocation.width, height = allocation.height;
  cairo_surface_t *cst = dt_cairo_image_surface_create(CAIRO_FORMAT_ARGB32, width, height);
  cairo_t *cr = cairo_create(cst);
  // clear bg
  cairo_set_source_rgb(cr, .2, .2, .2);
  cairo_paint(cr);

  cairo_translate(cr, inset, inset);
  width -= 2 * inset;
  height -= 2 * inset;

  cairo_set_line_width(cr, DT_PIXEL_APPLY_DPI(1.0));
  cairo_set_source_rgb(cr, .1, .1, .1);
  cairo_rectangle(cr, 0, 0, width, height);
  cairo_stroke(cr);

  cairo_set_source_rgb(cr, .3, .3, .3);
  cairo_rectangle(cr, 0, 0, width, height);
  cairo_fill(cr);

  cairo_translate(cr, 0, height);
  int draw_selected = (g->selected >= 0) ? g->selected : g->last_selected;
  if(draw_selected >= 0)
  {
    char text[30];
    // draw information about current selected node
    PangoLayout *layout;
    PangoRectangle ink;
    PangoFontDescription *desc = pango_font_description_copy_static(darktable.bauhaus->pango_font_desc);
    pango_font_description_set_weight(desc, PANGO_WEIGHT_BOLD);
    pango_font_description_set_absolute_size(desc, PANGO_SCALE);
    layout = pango_cairo_create_layout(cr);
    pango_layout_set_font_description(layout, desc);

    const float x_node_value = basecurve[draw_selected].x * 100;
    const float y_node_value = basecurve[draw_selected].y * 100;
    const float d_node_value = y_node_value - x_node_value;
    // scale conservatively to 100% of width:
    snprintf(text, sizeof(text), "100.00 / 100.00 ( +100.00)");
    pango_layout_set_text(layout, text, -1);
    pango_layout_get_pixel_extents(layout, &ink, NULL);
    pango_font_description_set_absolute_size(desc, (double)width / ink.width * PANGO_SCALE);
    pango_layout_set_font_description(layout, desc);

    snprintf(text, sizeof(text), "%.2f / %.2f ( %+.2f)", x_node_value, y_node_value, d_node_value);

    cairo_set_source_rgb(cr, 0.1, 0.1, 0.1);
    pango_layout_set_text(layout, text, -1);
    pango_layout_get_pixel_extents(layout, &ink, NULL);
    cairo_move_to(cr, 0.98f * width - ink.width - ink.x, -0.02 * height - ink.height - ink.y);
    pango_cairo_show_layout(cr, layout);
    cairo_stroke(cr);
    pango_font_description_free(desc);
    g_object_unref(layout);
  }

  cairo_scale(cr, 1.0f, -1.0f);

  // draw grid
  cairo_set_line_width(cr, DT_PIXEL_APPLY_DPI(.4));
  cairo_set_source_rgb(cr, .1, .1, .1);
  if(g->loglogscale)
    dt_draw_loglog_grid(cr, 4, 0, 0, width, height, g->loglogscale + 1.0f);
  else
    dt_draw_grid(cr, 4, 0, 0, width, height);

  // draw nodes positions
  cairo_set_line_width(cr, DT_PIXEL_APPLY_DPI(1.));
  cairo_set_source_rgb(cr, 0.6, 0.6, 0.6);
  for(int k = 0; k < nodes; k++)
  {
    const float x = to_log(basecurve[k].x, g->loglogscale), y = to_log(basecurve[k].y, g->loglogscale);
    cairo_arc(cr, x * width, y * height, DT_PIXEL_APPLY_DPI(3), 0, 2. * M_PI);
    cairo_stroke(cr);
  }

  // draw selected cursor
  cairo_set_line_width(cr, DT_PIXEL_APPLY_DPI(1.));

  if(g->selected >= 0 || g->last_selected >= 0)
  {
    int node_to_draw = (g->selected >= 0) ? g->selected : g->last_selected;
    cairo_set_source_rgb(cr, 1., 1., 1.);
    const float x = to_log(basecurve[node_to_draw].x, g->loglogscale),
                y = to_log(basecurve[node_to_draw].y, g->loglogscale);
    cairo_arc(cr, x * width, y * height, DT_PIXEL_APPLY_DPI(5), 0, 2. * M_PI);
    cairo_fill(cr);
  }

  // draw curve
  cairo_set_line_width(cr, DT_PIXEL_APPLY_DPI(2.));
  cairo_set_source_rgb(cr, .9, .9, .9);
  // cairo_set_line_cap  (cr, CAIRO_LINE_CAP_SQUARE);
  cairo_move_to(cr, 0, height * to_log(g->draw_ys[0], g->loglogscale));
  for(int k = 1; k < DT_IOP_TONECURVE_RES; k++)
  {
    const float xx = k / (DT_IOP_TONECURVE_RES - 1.0f);
    if(xx > xm)
    {
      const float yy = dt_iop_eval_exp(unbounded_coeffs, xx);
      const float x = to_log(xx, g->loglogscale), y = to_log(yy, g->loglogscale);
      cairo_line_to(cr, x * width, height * y);
    }
    else
    {
      const float yy = g->draw_ys[k];
      const float x = to_log(xx, g->loglogscale), y = to_log(yy, g->loglogscale);
      cairo_line_to(cr, x * width, height * y);
    }
  }
  cairo_stroke(cr);

  // draw color picker indicator line
  if(self->request_color_pick == DT_REQUEST_COLORPICK_MODULE
     && gtk_toggle_button_get_active(GTK_TOGGLE_BUTTON(g->colorpicker)))
  {
    dt_iop_basecurve_global_data_t *gd = self->global_data;
    // picked_color is RGB (0..1 range for typical values)
    const float lum = 0.2126f * gd->picked_color[0]
                    + 0.7152f * gd->picked_color[1]
                    + 0.0722f * gd->picked_color[2];
    if(lum > 0.0f)
    {
      const float x_pick = to_log(fminf(lum, 1.0f), g->loglogscale);
      cairo_set_source_rgba(cr, 0.9f, 0.9f, 0.9f, 0.5f);
      cairo_set_line_width(cr, DT_PIXEL_APPLY_DPI(1.5));
      cairo_move_to(cr, width * x_pick, 0.0);
      cairo_line_to(cr, width * x_pick, height);
      cairo_stroke(cr);
    }
  }

  // draw vertical cursor line for hover+scroll
  if(g->hover_editing && g->cursor_valid)
  {
    if(!in_mask_editing(self)) {
      float norm = g->cursor_abscissa;
      float pos_x = to_log(norm, g->loglogscale);
      float out_norm = _basecurve_curve_value(self, norm);
      float pos_y = to_log(out_norm, g->loglogscale);
      pos_x = CLAMP(pos_x, 0.0f, 1.0f);
      pos_y = CLAMP(pos_y, 0.0f, 1.0f);
      if(pos_x > 0.0f && pos_x < 1.0f) {
        cairo_save(cr);
        cairo_set_operator(cr, CAIRO_OPERATOR_SOURCE);
        cairo_set_line_width(cr, DT_PIXEL_APPLY_DPI(2));
        cairo_set_dash(cr, NULL, 0, 0);
        cairo_set_source_rgb(cr, .9, .9, .9);
        float x = pos_x * width;
        cairo_move_to(cr, x, 0.0);
        cairo_line_to(cr, x, height);
        cairo_stroke(cr);
        float y = pos_y * height;
        cairo_set_line_width(cr, DT_PIXEL_APPLY_DPI(3));
        cairo_arc(cr, x, y, DT_PIXEL_APPLY_DPI(5), 0, 2.0 * M_PI);
        cairo_stroke(cr);
        cairo_restore(cr);
      }
    }
  }

  cairo_destroy(cr);
  cairo_set_source_surface(crf, cst, 0, 0);
  cairo_paint(crf);
  cairo_surface_destroy(cst);
  return TRUE;
}

static inline int _add_node(dt_iop_basecurve_node_t *basecurve, int *nodes, float x, float y)
{
  int selected = -1;
  if(basecurve[0].x > x)
    selected = 0;
  else
  {
    for(int k = 1; k < *nodes; k++)
    {
      if(basecurve[k].x > x)
      {
        selected = k;
        break;
      }
    }
  }
  if(selected == -1) selected = *nodes;
  for(int i = *nodes; i > selected; i--)
  {
    basecurve[i].x = basecurve[i - 1].x;
    basecurve[i].y = basecurve[i - 1].y;
  }
  // found a new point
  basecurve[selected].x = x;
  basecurve[selected].y = y;
  (*nodes)++;
  return selected;
}

static void dt_iop_basecurve_sanity_check(dt_iop_module_t *self, GtkWidget *widget)
{
  dt_iop_basecurve_gui_data_t *g = self->gui_data;
  dt_iop_basecurve_params_t *p = self->params;

  int ch = 0;
  int nodes = p->basecurve_nodes[ch];
  dt_iop_basecurve_node_t *basecurve = p->basecurve[ch];

  if(nodes <= 2) return;

  const float mx = basecurve[g->selected].x;

  // delete vertex if order has changed
  // for all points, x coordinate of point must be strictly larger than
  // the x coordinate of the previous point
  if((g->selected > 0 && (basecurve[g->selected - 1].x >= mx))
     || (g->selected < nodes - 1 && (basecurve[g->selected + 1].x <= mx)))
  {
    for(int k = g->selected; k < nodes - 1; k++)
    {
      basecurve[k].x = basecurve[k + 1].x;
      basecurve[k].y = basecurve[k + 1].y;
    }
    g->selected = -2; // avoid re-insertion of that point immediately after this
    p->basecurve_nodes[ch]--;
  }
}

static gboolean _move_point_internal(dt_iop_module_t *self,
                                     GtkWidget *widget,
                                     float dx,
                                     float dy,
                                     const guint state);

static gboolean dt_iop_basecurve_motion_notify(GtkWidget *widget,
                                               GdkEventMotion *event,
                                               dt_iop_module_t *self)
{
  dt_iop_basecurve_gui_data_t *g = self->gui_data;
  dt_iop_basecurve_params_t *p = self->params;
  int ch = 0;
  int nodes = p->basecurve_nodes[ch];
  dt_iop_basecurve_node_t *basecurve = p->basecurve[ch];

  GtkAllocation allocation;
  gtk_widget_get_allocation(widget, &allocation);
  const int inset = DT_GUI_CURVE_EDITOR_INSET;
  int height = allocation.height - 2 * inset, width = allocation.width - 2 * inset;
  const double old_m_x = g->mouse_x;
  const double old_m_y = g->mouse_y;
  g->mouse_x = event->x - inset;
  g->mouse_y = event->y - inset;

  const float mx = CLAMP(g->mouse_x, 0, width) / (float)width;
  const float my = 1.0f - CLAMP(g->mouse_y, 0, height) / (float)height;
  const float linx = to_lin(mx, g->loglogscale), liny = to_lin(my, g->loglogscale);

  if(event->state & GDK_BUTTON1_MASK)
  {
    // got a vertex selected:
    if(g->selected >= 0)
    {
      // this is used to translate mouse position in loglogscale to make this behavior unified with linear scale.
      const float translate_mouse_x = old_m_x / width - to_log(basecurve[g->selected].x, g->loglogscale);
      const float translate_mouse_y = 1 - old_m_y / height - to_log(basecurve[g->selected].y, g->loglogscale);
      // dx & dy are in linear coordinates
      const float dx = to_lin(g->mouse_x / width - translate_mouse_x, g->loglogscale)
                       - to_lin(old_m_x / width - translate_mouse_x, g->loglogscale);
      const float dy = to_lin(1 - g->mouse_y / height - translate_mouse_y, g->loglogscale)
                       - to_lin(1 - old_m_y / height - translate_mouse_y, g->loglogscale);

      return _move_point_internal(self, widget, dx, dy, event->state);
    }
    else if(nodes < MAXNODES && g->selected >= -1)
    {
      // no vertex was close, create a new one!
      g->selected = _add_node(basecurve, &p->basecurve_nodes[ch], linx, liny);
      if(g->selected >= 0 && g->selected < p->basecurve_nodes[0])
      {
        dt_bauhaus_slider_set(g->node_x_slider, p->basecurve[0][g->selected].x);
        dt_bauhaus_slider_set(g->node_y_slider, p->basecurve[0][g->selected].y);
      }
      dt_dev_add_history_item_target(darktable.develop, self, TRUE, widget);
    }
  }
  else
  {
    // minimum area around the node to select it:
    float min = .04f;
    min *= min; // comparing against square
    int nearest = -1;
    for(int k = 0; k < nodes; k++)
    {
      float dist
          = (my - to_log(basecurve[k].y, g->loglogscale)) * (my - to_log(basecurve[k].y, g->loglogscale))
            + (mx - to_log(basecurve[k].x, g->loglogscale)) * (mx - to_log(basecurve[k].x, g->loglogscale));
      if(dist < min)
      {
        min = dist;
        nearest = k;
      }
    }
    g->selected = nearest;
    if(g->selected >= 0 && g->selected < p->basecurve_nodes[0])
    {
      dt_bauhaus_slider_set(g->node_x_slider, p->basecurve[0][g->selected].x);
      dt_bauhaus_slider_set(g->node_y_slider, p->basecurve[0][g->selected].y);
    }
  }
  if(g->selected >= 0) gtk_widget_grab_focus(widget);
  gtk_widget_queue_draw(widget);
  return TRUE;
}

static gboolean dt_iop_basecurve_button_press(GtkWidget *widget,
                                              GdkEventButton *event,
                                              dt_iop_module_t *self)
{
  dt_iop_basecurve_params_t *p = self->params;
  const dt_iop_basecurve_params_t *const d = self->default_params;
  dt_iop_basecurve_gui_data_t *g = self->gui_data;

  int ch = 0;
  int nodes = p->basecurve_nodes[ch];
  dt_iop_basecurve_node_t *basecurve = p->basecurve[ch];

  if(event->button == GDK_BUTTON_PRIMARY)
  {
    if(event->type == GDK_BUTTON_PRESS && dt_modifier_is(event->state, GDK_CONTROL_MASK)
      && nodes < MAXNODES && g->selected == -1)
    {
      // if we are not on a node -> add a new node at the current x of the pointer and y of the curve at that x
      const int inset = DT_GUI_CURVE_EDITOR_INSET;
      GtkAllocation allocation;
      gtk_widget_get_allocation(widget, &allocation);
      int width = allocation.width - 2 * inset;
      g->mouse_x = event->x - inset;
      g->mouse_y = event->y - inset;

      const float mx = CLAMP(g->mouse_x, 0, width) / (float)width;
      const float linx = to_lin(mx, g->loglogscale);

      // don't add a node too close to others in x direction, it can crash dt
      int selected = -1;
      if(basecurve[0].x > linx)
        selected = 0;
      else
      {
        for(int k = 1; k < nodes; k++)
        {
          if(basecurve[k].x > linx)
          {
            selected = k;
            break;
          }
        }
      }
      if(selected == -1) selected = nodes;
      // > 0 -> check distance to left neighbour
      // < nodes -> check distance to right neighbour
      if(!((selected > 0 && linx - basecurve[selected - 1].x <= 0.025) ||
           (selected < nodes && basecurve[selected].x - linx <= 0.025)))
      {
        // evaluate the curve at the current x position
        const float y = dt_draw_curve_calc_value(g->minmax_curve, linx);

        if(y >= 0.0 && y <= 1.0) // never add something outside the viewport, you couldn't change it afterwards
        {
          // create a new node
          selected = _add_node(basecurve, &p->basecurve_nodes[ch], linx, y);

          // maybe set the new one as being selected
          float min = .04f;
          min *= min; // comparing against square
          for(int k = 0; k < nodes; k++)
          {
            float other_y = to_log(basecurve[k].y, g->loglogscale);
            float dist = (y - other_y) * (y - other_y);
            if(dist < min) g->selected = selected;
          }

          if(g->selected >= 0 && g->selected < p->basecurve_nodes[0])
          {
            dt_bauhaus_slider_set(g->node_x_slider, p->basecurve[0][g->selected].x);
            dt_bauhaus_slider_set(g->node_y_slider, p->basecurve[0][g->selected].y);
          }

          dt_dev_add_history_item_target(darktable.develop, self, TRUE, widget);
          gtk_widget_queue_draw(GTK_WIDGET(g->area));
        }
      }
      return TRUE;
    }
    else if(event->type == GDK_2BUTTON_PRESS)
    {
      // reset current curve
      if(p->workflow_mode > 0)
      {
        p->basecurve_nodes[ch] = 3;
        p->basecurve_type[ch] = CUBIC_SPLINE;
        p->basecurve[ch][0].x = 0.0f; p->basecurve[ch][0].y = 0.0f;
        p->basecurve[ch][1].x = 0.5f; p->basecurve[ch][1].y = 0.5f;
        p->basecurve[ch][2].x = 1.0f; p->basecurve[ch][2].y = 1.0f;
      }
      else
      {
        p->basecurve_nodes[ch] = d->basecurve_nodes[ch];
        p->basecurve_type[ch] = d->basecurve_type[ch];
        for(int k = 0; k < d->basecurve_nodes[ch]; k++)
        {
          p->basecurve[ch][k].x = d->basecurve[ch][k].x;
          p->basecurve[ch][k].y = d->basecurve[ch][k].y;
        }
      }
      // Select the middle node of the reset curve and show its real coordinates.
      // In scene mode: 3 nodes -> middle = node 1 (0.5, 0.5).
      // In display mode: camera curve may have many nodes -> pick the true middle.
      {
        const int mid = p->basecurve_nodes[ch] / 2;
        g->selected = mid;
        g->last_selected = mid;
        dt_bauhaus_slider_set(g->node_x_slider, p->basecurve[ch][mid].x);
        dt_bauhaus_slider_set(g->node_y_slider, p->basecurve[ch][mid].y);
      }
      dt_dev_add_history_item_target(darktable.develop, self, TRUE, widget);
      gtk_widget_queue_draw(GTK_WIDGET(g->area));
      return TRUE;
    }
  }
  else if(event->button == GDK_BUTTON_SECONDARY && g->selected >= 0)
  {
    if(g->selected == 0 || g->selected == nodes - 1)
    {
      float reset_value = g->selected == 0 ? 0 : 1;
      basecurve[g->selected].y = basecurve[g->selected].x = reset_value;
      gtk_widget_queue_draw(GTK_WIDGET(g->area));
      dt_dev_add_history_item_target(darktable.develop, self, TRUE, widget);
      return TRUE;
    }

    for(int k = g->selected; k < nodes - 1; k++)
    {
      basecurve[k].x = basecurve[k + 1].x;
      basecurve[k].y = basecurve[k + 1].y;
    }
    basecurve[nodes - 1].x = basecurve[nodes - 1].y = 0;
    g->selected = -2; // avoid re-insertion of that point immediately after this
    p->basecurve_nodes[ch]--;
    gtk_widget_queue_draw(GTK_WIDGET(g->area));
    dt_dev_add_history_item_target(darktable.develop, self, TRUE, widget);
    return TRUE;
  }
  return FALSE;
}

static gboolean _move_point_internal(dt_iop_module_t *self,
                                     GtkWidget *widget,
                                     float dx,
                                     float dy,
                                     const guint state)
{
  dt_iop_basecurve_params_t *p = self->params;
  dt_iop_basecurve_gui_data_t *g = self->gui_data;

  const int ch = 0;
  dt_iop_basecurve_node_t *basecurve = p->basecurve[ch];

  const float multiplier = dt_accel_get_speed_multiplier(widget, state);
  dx *= multiplier;
  dy *= multiplier;

  basecurve[g->selected].x = CLAMP(basecurve[g->selected].x + dx, 0.0f, 1.0f);
  basecurve[g->selected].y = CLAMP(basecurve[g->selected].y + dy, 0.0f, 1.0f);

  if(g->selected >= 0 && g->selected < p->basecurve_nodes[0])
  {
    dt_bauhaus_slider_set(g->node_x_slider, p->basecurve[0][g->selected].x);
    dt_bauhaus_slider_set(g->node_y_slider, p->basecurve[0][g->selected].y);
  }

  dt_iop_basecurve_sanity_check(self, widget);

  gtk_widget_queue_draw(widget);
  dt_dev_add_history_item_target(darktable.develop, self, TRUE, widget);
  return TRUE;
}

#define BASECURVE_DEFAULT_STEP (0.001f)

static gboolean _scrolled(GtkWidget *widget, GdkEventScroll *event, dt_iop_module_t *self)
{
  dt_iop_basecurve_gui_data_t *g = self->gui_data;

  if(dt_gui_ignore_scroll(event)) return FALSE;

  if(g->selected < 0) return TRUE;

  gdouble delta_y;
  if(dt_gui_get_scroll_delta(event, &delta_y))
  {
    delta_y *= -BASECURVE_DEFAULT_STEP;
    return _move_point_internal(self, widget, 0.0, delta_y, event->state);
  }

  return TRUE;
}

static gboolean dt_iop_basecurve_key_press(GtkWidget *widget,
                                           GdkEventKey *event,
                                           dt_iop_module_t *self)
{
  dt_iop_basecurve_gui_data_t *g = self->gui_data;

  if(g->selected < 0) return TRUE;

  int handled = 0;
  float dx = 0.0f, dy = 0.0f;
  if(event->keyval == GDK_KEY_Up || event->keyval == GDK_KEY_KP_Up)
  {
    handled = 1;
    dy = BASECURVE_DEFAULT_STEP;
  }
  else if(event->keyval == GDK_KEY_Down || event->keyval == GDK_KEY_KP_Down)
  {
    handled = 1;
    dy = -BASECURVE_DEFAULT_STEP;
  }
  else if(event->keyval == GDK_KEY_Right || event->keyval == GDK_KEY_KP_Right)
  {
    handled = 1;
    dx = BASECURVE_DEFAULT_STEP;
  }
  else if(event->keyval == GDK_KEY_Left || event->keyval == GDK_KEY_KP_Left)
  {
    handled = 1;
    dx = -BASECURVE_DEFAULT_STEP;
  }

  if(!handled) return FALSE;

  return _move_point_internal(self, widget, dx, dy, event->state);
}

#undef BASECURVE_DEFAULT_STEP

void gui_changed(dt_iop_module_t *self, GtkWidget *w, void *previous)
{
  dt_iop_basecurve_params_t *p = self->params;
  dt_iop_basecurve_gui_data_t *g = self->gui_data;

  if(w == g->fusion)
  {
    int prev = *(int *)previous;
    if(p->exposure_fusion != 0 && prev == 0)
    {
      gtk_widget_set_visible(g->exposure_step, TRUE);
      gtk_widget_set_visible(g->exposure_bias, TRUE);
    }
    if(p->exposure_fusion == 0 && prev != 0)
    {
      gtk_widget_set_visible(g->exposure_step, FALSE);
      gtk_widget_set_visible(g->exposure_bias, FALSE);
    }
  }

      if(!w || w == g->workflow_mode || w == g->color_look)
  {
    if(p->workflow_mode >= 1)
    {
      gtk_widget_set_visible(g->cmb_preserve_colors, FALSE);
      if(p->preserve_colors != DT_RGB_NORM_NONE)
        dt_bauhaus_combobox_set(g->cmb_preserve_colors, DT_RGB_NORM_NONE);
      gtk_widget_set_visible(g->shadow_lift, p->workflow_mode != 3);
      gtk_widget_set_visible(g->highlight_gain, TRUE);
      gtk_widget_set_visible(g->contrast_brilliance_power, p->workflow_mode == 3);
      gtk_widget_set_visible(g->node_x_slider, TRUE);
      gtk_widget_set_visible(g->node_y_slider, TRUE);
      gtk_widget_set_visible(g->saturation_boost, TRUE);
      gtk_widget_set_visible(g->ucs_saturation_balance, TRUE);
      gtk_widget_set_visible(g->gamut_section.expander, TRUE); // Rendre visible la section gamut
      gtk_widget_set_visible(g->gamut_strength, TRUE);
      gtk_widget_set_visible(g->purity_boost, TRUE);
      gtk_widget_set_visible(g->highlight_corr, TRUE);
      gtk_widget_set_visible(g->color_space, TRUE);
      gtk_widget_set_visible(g->color_look, TRUE);
      gtk_widget_set_visible(g->look_opacity, p->color_look > 0);
      gtk_widget_set_visible(g->use_rolloff, TRUE);
      gtk_widget_set_sensitive(g->shadow_lift, p->workflow_mode != 3);
      gtk_widget_set_sensitive(g->highlight_gain, TRUE);
      gtk_widget_set_sensitive(g->contrast_brilliance_power, p->workflow_mode == 3);
      gtk_widget_set_sensitive(g->node_x_slider, TRUE);
      gtk_widget_set_sensitive(g->node_y_slider, TRUE);
      gtk_widget_set_sensitive(g->saturation_boost, TRUE);
      gtk_widget_set_sensitive(g->ucs_saturation_balance, TRUE);
      gtk_widget_set_sensitive(g->gamut_strength, TRUE);
      gtk_widget_set_sensitive(g->highlight_corr, TRUE);
      gtk_widget_set_sensitive(g->color_space, TRUE);
      gtk_widget_set_sensitive(g->color_look, TRUE);
      gtk_widget_set_sensitive(g->look_opacity, p->color_look > 0);
      if(w == g->color_space)
      {
        /* color_space now only controls luminance coefficients, not gamut threshold/limit.
           The 6 gamut sliders are independent of color_space selection. */
      }
      if(w == g->color_look)
      {
        // Only reset opacity to 100% if a look is selected for the first time.
        if(p->color_look > 0 && !g->look_selected_first_time)
        {
          p->look_opacity = 1.0f;
          dt_bauhaus_slider_set(g->look_opacity, 1.0f);
          g->look_selected_first_time = TRUE;
        }
      }
    
      gtk_widget_set_tooltip_text(g->fusion, _("exposure fusion operates in linear scene-referred space as a luminance normalization step,\n"
                                               "providing a stable radiometric reference prior to the final tone-mapping curve.\n"
                                               "it does not perform HDR blending nor exposure compensation."));
      if(w == g->workflow_mode)
      {
          if(!((p->workflow_mode >= 1 && g->last_workflow_mode >= 1)))
          {
            p->shadow_lift = (p->workflow_mode == 3) ? 0.0f : 1.0f;
            dt_bauhaus_slider_set(g->shadow_lift, p->shadow_lift);
            p->highlight_gain = 1.0f;
          dt_bauhaus_slider_set(g->highlight_gain, 1.0f);
          p->contrast_brilliance_power = 1.0f;
          dt_bauhaus_slider_set(g->contrast_brilliance_power, 1.0f);
          p->ucs_saturation_balance = 0.2f;
          dt_bauhaus_slider_set(g->ucs_saturation_balance, 0.2f);
          p->saturation_boost = 0.0f;
          dt_bauhaus_slider_set(g->saturation_boost, 0.0f);

          if(p->workflow_mode == 3)
          {
            p->use_rolloff = 0.0f;
            dt_bauhaus_slider_set(g->use_rolloff, 0.0f);
          }
        
          // Set default color look when switching to this workflow
          p->color_look = 0; // Neutral look
          dt_bauhaus_combobox_set(g->color_look, 0);
          p->look_opacity = 1.0f;
          dt_bauhaus_slider_set(g->look_opacity, 1.0f);
          p->basecurve_type[0] = CUBIC_SPLINE;
          p->basecurve_nodes[0] = 3;
          p->basecurve[0][0].x = 0.0f; p->basecurve[0][0].y = 0.0f;
          p->basecurve[0][1].x = 0.5f; p->basecurve[0][1].y = 0.5f;
          p->basecurve[0][2].x = 1.0f; p->basecurve[0][2].y = 1.0f;

          gtk_widget_queue_draw(GTK_WIDGET(g->area));
        }

        if(p->workflow_mode == 3 && g->last_workflow_mode != 3 && !darktable.gui->reset)
        {
          p->shadow_lift = 0.0f;
          dt_bauhaus_slider_set(g->shadow_lift, 0.0f);
          p->use_rolloff = 0.0f;
          dt_bauhaus_slider_set(g->use_rolloff, 0.0f);
        }
        else if(g->last_workflow_mode == 3 && p->workflow_mode != 3 && !darktable.gui->reset)
        {
          p->shadow_lift = 1.0f;
          dt_bauhaus_slider_set(g->shadow_lift, 1.0f);
        }
        g->last_workflow_mode = p->workflow_mode;
      }
    }
    else
    {
      gtk_widget_set_visible(g->cmb_preserve_colors, TRUE);
      gtk_widget_set_visible(g->shadow_lift, FALSE);
      gtk_widget_set_visible(g->highlight_gain, FALSE);
      gtk_widget_set_visible(g->contrast_brilliance_power, FALSE);
      gtk_widget_set_visible(g->node_x_slider, TRUE);
      gtk_widget_set_visible(g->node_y_slider, TRUE);
      gtk_widget_set_visible(g->saturation_boost, FALSE);
      gtk_widget_set_visible(g->ucs_saturation_balance, FALSE);
      gtk_widget_set_visible(g->gamut_section.expander, FALSE); // Masquer la section gamut en mode display
      gtk_widget_set_visible(g->highlight_corr, FALSE); // Masquer highlight hue/sat en mode display
      gtk_widget_set_visible(g->color_look, TRUE);
      gtk_widget_set_visible(g->look_opacity, p->color_look > 0);
      gtk_widget_set_visible(g->use_rolloff, FALSE);
      gtk_widget_set_sensitive(g->shadow_lift, FALSE);
      gtk_widget_set_sensitive(g->highlight_gain, FALSE);
      gtk_widget_set_sensitive(g->contrast_brilliance_power, FALSE);
      gtk_widget_set_sensitive(g->saturation_boost, FALSE);
      gtk_widget_set_sensitive(g->ucs_saturation_balance, FALSE);
      gtk_widget_set_sensitive(g->gamut_strength, FALSE);
      gtk_widget_set_sensitive(g->highlight_corr, FALSE);
      gtk_widget_set_sensitive(g->color_space, FALSE);
      gtk_widget_set_sensitive(g->color_look, TRUE);
      gtk_widget_set_sensitive(g->look_opacity, p->color_look > 0);
      gtk_widget_set_sensitive(g->node_x_slider, TRUE);
      gtk_widget_set_sensitive(g->node_y_slider, TRUE);
      if(w == g->color_look)
      {
        if(p->color_look > 0 && !g->look_selected_first_time)
        {
          p->look_opacity = 1.0f;
          dt_bauhaus_slider_set(g->look_opacity, 1.0f);
          g->look_selected_first_time = TRUE;
        }
      }
      gtk_widget_set_tooltip_text(g->fusion, _("fuse this image stopped up/down a couple of times with itself, to "
                                               "compress high dynamic range. expose for the highlights before use."));
    }
  }

  if(!w || w == g->workflow_mode)
  {
    gtk_widget_show(g->logbase);
  }
}

void gui_update(dt_iop_module_t *self)
{
  dt_iop_basecurve_params_t *p = self->params;
  dt_iop_basecurve_gui_data_t *g = self->gui_data;
  g->in_gui_update = TRUE;

  dt_gui_update_collapsible_section(&g->gamut_section);

  gtk_widget_set_visible(g->exposure_step, p->exposure_fusion != 0);
  gtk_widget_set_visible(g->exposure_bias, p->exposure_fusion != 0);

  dt_bauhaus_slider_set(g->gamut_strength, p->gamut_strength);
  dt_bauhaus_slider_set(g->purity_boost, p->purity_boost);
  dt_bauhaus_slider_set(g->gamut_threshold_c, p->gamut_threshold_c);
  dt_bauhaus_slider_set(g->gamut_threshold_m, p->gamut_threshold_m);
  dt_bauhaus_slider_set(g->gamut_threshold_y, p->gamut_threshold_y);
  dt_bauhaus_slider_set(g->gamut_limit_c, p->gamut_limit_c);
  dt_bauhaus_slider_set(g->gamut_limit_m, p->gamut_limit_m);
  dt_bauhaus_slider_set(g->gamut_limit_y, p->gamut_limit_y);
  dt_bauhaus_slider_set(g->highlight_corr, p->highlight_corr);
  dt_bauhaus_combobox_set(g->color_space, p->color_space);
  dt_bauhaus_combobox_set(g->workflow_mode, p->workflow_mode);
  dt_bauhaus_slider_set(g->shadow_lift, p->shadow_lift);
  dt_bauhaus_slider_set(g->highlight_gain, p->highlight_gain);
  dt_bauhaus_slider_set(g->contrast_brilliance_power, p->contrast_brilliance_power);
  dt_bauhaus_slider_set(g->saturation_boost, p->saturation_boost);
  dt_bauhaus_slider_set(g->ucs_saturation_balance, p->ucs_saturation_balance);
  dt_bauhaus_slider_set(g->use_rolloff, p->use_rolloff);
  dt_bauhaus_combobox_set(g->color_look, p->color_look);
  dt_bauhaus_slider_set(g->look_opacity, p->look_opacity);

  int def_work = dt_conf_get_int("plugins/darkroom/basecurve/default_workflow");
  if(!dt_conf_key_exists("plugins/darkroom/basecurve/default_workflow") || def_work < 1) def_work = 3;
  dt_bauhaus_combobox_set(g->default_workflow, def_work - 1);

  int display_idx = (g->selected >= 0) ? g->selected : g->last_selected;
  if(display_idx < 0 || display_idx >= p->basecurve_nodes[0])
  {
    display_idx = p->basecurve_nodes[0] / 2;
    g->selected = display_idx;
    g->last_selected = display_idx;
  }
  if(display_idx >= 0 && display_idx < p->basecurve_nodes[0])
  {
    dt_bauhaus_slider_set(g->node_x_slider, p->basecurve[0][display_idx].x);
    dt_bauhaus_slider_set(g->node_y_slider, p->basecurve[0][display_idx].y);
  }
  g->last_workflow_mode = p->workflow_mode;
  g->look_selected_first_time = (p->color_look != 0);
  g->in_gui_update = FALSE;
  g->node_sliders_visible = FALSE;
  gui_changed(self, NULL, NULL);

  // gui curve is read directly from params during expose event.
  gtk_widget_queue_draw(GTK_WIDGET(g->area));
}

static void logbase_callback(GtkWidget *slider, dt_iop_module_t *self)
{
  dt_iop_basecurve_gui_data_t *g = self->gui_data;
  g->loglogscale = eval_grey(dt_bauhaus_slider_get(g->logbase));
  gtk_widget_queue_draw(GTK_WIDGET(g->area));
}

static void default_workflow_callback(GtkWidget *combo, dt_iop_module_t *self)
{
  if(darktable.gui->reset) return;
  // index 0 -> kinematic(1), 1 -> dynamic(2), 2 -> cinematic DRT(3)
  dt_conf_set_int("plugins/darkroom/basecurve/default_workflow", dt_bauhaus_combobox_get(combo) + 1);
}

static void node_x_slider_callback(GtkWidget *slider, dt_iop_module_t *self)
{
  dt_iop_basecurve_gui_data_t *g = self->gui_data;
  dt_iop_basecurve_params_t *p = self->params;

  int node_idx = g->selected;
  if(node_idx < 0) node_idx = g->last_selected;
  if(node_idx < 0) node_idx = p->basecurve_nodes[0] / 2;
  if(node_idx >= p->basecurve_nodes[0]) node_idx = p->basecurve_nodes[0] - 1;

  if(g->in_gui_update) return; // Skip during programmatic update to avoid spurious history entries
  float new_x = dt_bauhaus_slider_get(g->node_x_slider);
  p->basecurve[0][node_idx].x = new_x;
  g->selected = node_idx;
  g->last_selected = node_idx;
  gtk_widget_queue_draw(GTK_WIDGET(g->area));
  dt_dev_add_history_item_target(darktable.develop, self, TRUE, self->widget);
}

static void node_y_slider_callback(GtkWidget *slider, dt_iop_module_t *self)
{
  dt_iop_basecurve_gui_data_t *g = self->gui_data;
  dt_iop_basecurve_params_t *p = self->params;

  int node_idx = g->selected;
  if(node_idx < 0) node_idx = g->last_selected;
  if(node_idx < 0) node_idx = p->basecurve_nodes[0] / 2;
  if(node_idx >= p->basecurve_nodes[0]) node_idx = p->basecurve_nodes[0] - 1;

  if(g->in_gui_update) return; // Skip during programmatic update to avoid spurious history entries
  float new_y = dt_bauhaus_slider_get(g->node_y_slider);
  p->basecurve[0][node_idx].y = new_y;
  g->selected = node_idx;
  g->last_selected = node_idx;
  gtk_widget_queue_draw(GTK_WIDGET(g->area));
  dt_dev_add_history_item_target(darktable.develop, self, TRUE, self->widget);
}
void gui_reset(dt_iop_module_t *self)
{
  dt_iop_basecurve_gui_data_t *g = self->gui_data;
  if(g)
  {
    g->selected = -1;
    g->last_selected = -1;
  }
  dt_iop_color_picker_reset(self, TRUE);
}

/* hover_node_dist — distance (in graph scale) from the cursor abscissa to
 * the nearest node. */
static float _hover_node_dist(const dt_iop_basecurve_node_t *nodes, int count,
                              const float loglogscale, const float abscissa,
                              int *out_idx)
{
  float min = 1.0f;
  *out_idx = -1;
  for(int k = 0; k < count; k++)
  {
    // Endpoint anchors (x ~ 0 and x ~ 1) are skipped so that hovering in the
    // shadows or highlights creates/moves a localized node at the pointer
    // instead of dragging the global bottom/top anchor of the curve.
    if(nodes[k].x < 1e-3f || nodes[k].x > 1.0f - 1e-3f) continue;
    const float x_log = to_log(nodes[k].x, loglogscale);
    const float absc_log = to_log(abscissa, loglogscale);
    const float d = fabsf(x_log - absc_log);
    if(d < min)
    {
      min = d;
      *out_idx = k;
    }
  }
  return min;
}

/* adjust_params_hover — scroll moved the wheel: move the node nearest the
 * cursor abscissa (adding one if the cursor is far from every node). */
static void _adjust_params_hover(dt_iop_module_t *self, const float delta)
{
  if(!self->params) return;

  dt_iop_basecurve_params_t *p = self->params;
  dt_iop_basecurve_gui_data_t *g = self->gui_data;
  int nodes = p->basecurve_nodes[0];
  dt_iop_basecurve_node_t *basecurve = p->basecurve[0];

  int selected = -1;
  const float min = _hover_node_dist(basecurve, nodes, g->loglogscale,
                                     g->cursor_abscissa, &selected);

  if(selected < 0 || min > (1.0f / 16.0f))
  {
    if(nodes < MAXNODES)
    {
      // keep the new node outside the anchor-skip zone so it can be selected
      // by subsequent scrolls, and start it at the current curve value so
      // nothing jumps when the node is created.
      const float ax = CLAMP(g->cursor_abscissa, 1e-3f, 1.0f - 1e-3f);
      const float y0 = _basecurve_curve_value(self, ax);
      selected = _add_node(basecurve, &p->basecurve_nodes[0], ax, y0);
      nodes = p->basecurve_nodes[0];
    }
    else
      return;
  }

  basecurve[selected].y = CLAMP(basecurve[selected].y + delta, 0.0f, 1.0f);
  p->basecurve_nodes[0] = nodes;
  dt_dev_add_history_item_target(darktable.develop, self, TRUE, self->widget);
  if(g->selected >= 0 && g->selected < nodes)
  {
    dt_bauhaus_slider_set(g->node_x_slider, basecurve[g->selected].x);
    dt_bauhaus_slider_set(g->node_y_slider, basecurve[g->selected].y);
  }
  gtk_widget_queue_draw(GTK_WIDGET(g->area));
}

/* switch_cursors — hide the native cursor and rely on the custom indicator
 * drawn by gui_post_expose() while hover editing is active. */
static void _switch_cursors(dt_iop_module_t *self)
{
  dt_iop_basecurve_gui_data_t *g = self->gui_data;
  if(!g || !self->dev->gui_attached) return;

  if(in_mask_editing(self) || dt_iop_canvas_not_sensitive(self->dev))
  {
    dt_control_change_cursor("default");
    return;
  }

  if(!self->expanded) return;

  if(g->hover_editing && g->cursor_valid)
    dt_control_change_cursor("none");
  else
    dt_control_change_cursor("default");
}

/* hover_toggle_callback — crosshair toggle: enable/disable the hover+scroll
 * service.  Turning it on kicks a preview reprocess so the under-cursor
 * buffer is filled immediately and deactivates any active color picker. */
static void _hover_toggle_callback(GtkToggleButton *togglebutton,
                                   gpointer user_data)
{
  dt_iop_module_t *self = (dt_iop_module_t *)user_data;
  dt_iop_basecurve_gui_data_t *g = self->gui_data;
  if(!g) return;

  g->hover_editing = gtk_toggle_button_get_active(togglebutton);
  g->cursor_valid = FALSE;
  g->reprocess_pending = FALSE;

  if(g->hover_editing)
  {
    // deactivate any active color picker: the module picker AND the
    // global/primary picker.  An active primary pipette keeps
    // dt_iop_color_picker_is_visible() true and blocks mouse dispatch.
    dt_iop_color_picker_reset(self, FALSE);
    dt_iop_color_picker_reset(NULL, FALSE);
    dt_preview_data_invalidate(&g->pd);
    dt_dev_reprocess_preview(self->dev);
  }
  else
  {
    dt_preview_data_invalidate(&g->pd);
  }

  _switch_cursors(self);
  dt_control_queue_redraw_center();
}

/* read the stored module-input RGB under the normalized cursor position. */
static gboolean _read_pixel(dt_iop_module_t *self,
                            const float pzx,
                            const float pzy,
                            float out[3])
{
  dt_iop_basecurve_gui_data_t *g = self->gui_data;
  if(!g || !g->pd.buf || g->pd.width < 1 || g->pd.height < 1) return FALSE;

  const int cx = CLAMP((int)(pzx * g->pd.width),  0, (int)g->pd.width  - 1);
  const int cy = CLAMP((int)(pzy * g->pd.height), 0, (int)g->pd.height - 1);

  gboolean have = FALSE;
  dt_iop_gui_enter_critical_section(self);
  const float *buf = g->pd.buf;
  if(buf)
  {
    const size_t idx = (size_t)cy * g->pd.width + cx;
    out[0] = buf[3 * idx + 0];
    out[1] = buf[3 * idx + 1];
    out[2] = buf[3 * idx + 2];
    have = TRUE;
  }
  dt_iop_gui_leave_critical_section(self);
  return have;
}

int mouse_moved(dt_iop_module_t *self,
                const float pzx,
                const float pzy,
                const double pressure,
                const int which,
                const float zoom_scale)
{
  dt_iop_basecurve_gui_data_t *g = self->gui_data;
  if(!g || !g->hover_editing) return 0;

  if(in_mask_editing(self))
  {
    g->cursor_valid = FALSE;
    _switch_cursors(self);
    return 0;
  }

  if(!dt_preview_data_is_fresh(&g->pd))
  {
    if(!g->reprocess_pending)
    {
      g->reprocess_pending = TRUE;
      dt_dev_reprocess_preview(self->dev);
    }
    return 0;
  }

  g->cursor_pos_x = pzx;
  g->cursor_pos_y = pzy;

  float rgb[3] = { 0.0f, 0.0f, 0.0f };
  if(!_read_pixel(self, pzx, pzy, rgb))
  {
    g->cursor_valid = FALSE;
    _switch_cursors(self);
    dt_control_queue_redraw_center();
    return 0;
  }

  // luminance of the module input pixel = the curve abscissa [0,1]
  g->cursor_abscissa = CLAMP(0.2126f * rgb[0] + 0.7152f * rgb[1] + 0.0722f * rgb[2],
                             0.0f, 1.0f);
  g->cursor_valid = TRUE;
  g->reprocess_pending = FALSE;
  _switch_cursors(self);
  dt_control_queue_redraw_center();
  gtk_widget_queue_draw(GTK_WIDGET(g->area));
  return 0;
}

int mouse_leave(dt_iop_module_t *self)
{
  dt_iop_basecurve_gui_data_t *g = self->gui_data;
  if(!g || !g->hover_editing) return 0;

  g->cursor_valid = FALSE;
  g->reprocess_pending = FALSE;
  dt_preview_data_invalidate(&g->pd);
  _switch_cursors(self);
  dt_control_queue_redraw_center();
  gtk_widget_queue_draw(GTK_WIDGET(g->area));

  return 1;
}

int scrolled(dt_iop_module_t *self,
             const float x,
             const float y,
             const int up,
             const uint32_t state)
{
  dt_iop_basecurve_gui_data_t *g = self->gui_data;
  if(!g || !g->hover_editing) return 0;
  if(in_mask_editing(self)) return 0;
  if(!g->cursor_valid) return 0;

  const float delta_y = up ? 1.0f : -1.0f;
  _adjust_params_hover(self, delta_y / 250.0f);
  return 1;
}

void gui_post_expose(dt_iop_module_t *self,
                     cairo_t *cr,
                     const float width,
                     const float height,
                     const float pointerx,
                     const float pointery,
                     const float zoom_scale)
{
  dt_iop_basecurve_gui_data_t *g = self->gui_data;
  if(!g || !g->hover_editing || !self->dev->gui_attached) return;
  if(in_mask_editing(self)) return;
  if(!g->cursor_valid) return;

  const float cx = g->cursor_pos_x * width;
  const float cy = g->cursor_pos_y * height;

  // in/out colors at the pixel under the cursor
  float in_rgb[3] = { 0.5f, 0.5f, 0.5f };
  _read_pixel(self, g->cursor_pos_x, g->cursor_pos_y, in_rgb);

  const float in_norm = g->cursor_abscissa;
  const float out_norm = _basecurve_curve_value(self, in_norm);

  // approximate the module output color as the input scaled by the
  // luminance ratio (matches the luminance-preserving curve application)
  const float ratio = (in_norm > 0.0001f) ? out_norm / in_norm : 1.0f;
  float out_rgb[3];
  for(int c = 0; c < 3; c++)
    out_rgb[c] = CLAMP(in_rgb[c] * ratio, 0.0f, 1.0f);
  for(int c = 0; c < 3; c++)
    in_rgb[c] = CLAMP(in_rgb[c], 0.0f, 1.0f);

  float frame_color[3];
  float bg_rgb[3];
  dt_draw_backbuf_contrast(self->dev, g->cursor_pos_x, g->cursor_pos_y,
                           bg_rgb, frame_color, 16.0f / (zoom_scale * width));

  float correction_norm = out_norm - in_norm;
  char text[64];
  snprintf(text, sizeof(text), "%+.1f%%", (out_norm - in_norm) * 100.0f);

  dt_draw_correction_cursor(cr, cx, cy,
                            zoom_scale, correction_norm,
                            frame_color, in_rgb, FALSE,
                            out_rgb, FALSE, text);

  gtk_widget_queue_draw(GTK_WIDGET(g->area));
}

static void _toggle_node_sliders_callback(GtkWidget *btn, dt_iop_module_t *self)
{
  dt_iop_basecurve_gui_data_t *g = self->gui_data;
  g->node_sliders_visible = !g->node_sliders_visible;
  gtk_widget_set_visible(g->node_sliders_box, g->node_sliders_visible);
}

void gui_init(dt_iop_module_t *self)
{
  dt_iop_basecurve_gui_data_t *g = IOP_GUI_ALLOC(basecurve);
  const dt_iop_basecurve_params_t *const p = self->default_params;

  g->minmax_curve = dt_draw_curve_new(0.0, 1.0, p->basecurve_type[0]);
  g->minmax_curve_type = p->basecurve_type[0];
  g->minmax_curve_nodes = p->basecurve_nodes[0];
  for(int k = 0; k < p->basecurve_nodes[0]; k++)
    (void)dt_draw_curve_add_point(g->minmax_curve, p->basecurve[0][k].x, p->basecurve[0][k].y);
  g->mouse_x = g->mouse_y = -1.0;
  g->selected = -1;
  g->last_selected = -1;
  g->loglogscale = 0;
  g->look_selected_first_time = FALSE;
  g->in_gui_update = FALSE;
  g->last_workflow_mode = p->workflow_mode;

  g->area = GTK_DRAWING_AREA(dt_ui_resize_wrap(NULL, 0, "plugins/darkroom/basecurve/graph_height"));
  gtk_widget_set_tooltip_text(GTK_WIDGET(g->area), _("abscissa: input, ordinate: output. works on RGB channels"));
  g_object_set_data(G_OBJECT(g->area), "iop-instance", self);
  dt_action_define_iop(self, NULL, N_("curve"), GTK_WIDGET(g->area), NULL);

  self->widget = dt_gui_vbox();

    gtk_widget_add_events(GTK_WIDGET(g->area), GDK_POINTER_MOTION_MASK | darktable.gui->scroll_mask
                                           | GDK_BUTTON_PRESS_MASK | GDK_BUTTON_RELEASE_MASK
                                           | GDK_ENTER_NOTIFY_MASK | GDK_LEAVE_NOTIFY_MASK);
  gtk_widget_set_can_focus(GTK_WIDGET(g->area), TRUE);
  GtkWidget *overlay = gtk_overlay_new();
  gtk_box_pack_start(GTK_BOX(self->widget), overlay, TRUE, TRUE, 0);
  gtk_container_add(GTK_CONTAINER(overlay), GTK_WIDGET(g->area));
  gtk_widget_show(overlay);

  GtkWidget *box_btns = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 2);
  gtk_overlay_add_overlay(GTK_OVERLAY(overlay), box_btns);
  gtk_widget_set_halign(box_btns, GTK_ALIGN_START);
  gtk_widget_set_valign(box_btns, GTK_ALIGN_START);
  gtk_widget_set_margin_start(box_btns, DT_GUI_CURVE_EDITOR_INSET);
  gtk_widget_set_margin_top(box_btns, DT_GUI_CURVE_EDITOR_INSET);
  gtk_widget_show(box_btns);

  GtkWidget *btn_compute = dtgtk_button_new(dtgtk_cairo_paint_camera, 0, NULL);
  gtk_widget_set_tooltip_text(btn_compute, _("calculate 5-node curve automatically from embedded thumbnail"));
  g_signal_connect(G_OBJECT(btn_compute), "clicked", G_CALLBACK(_compute_from_thumbnail_callback), self);
  gtk_box_pack_start(GTK_BOX(box_btns), btn_compute, FALSE, FALSE, 0);
  dt_action_define_iop(self, NULL, N_("compute from thumbnail"), btn_compute, &dt_action_def_button);

  GtkWidget *btn_compute_bright = dtgtk_button_new(dtgtk_cairo_paint_styles, 0, NULL);
  gtk_widget_set_tooltip_text(btn_compute_bright, _("calculate curve for bright/high-key scenes"));
  g_signal_connect(G_OBJECT(btn_compute_bright), "clicked", G_CALLBACK(_compute_bright_callback), self);
  gtk_box_pack_start(GTK_BOX(box_btns), btn_compute_bright, FALSE, FALSE, 0);
  dt_action_define_iop(self, NULL, N_("compute for bright scenes"), btn_compute_bright, &dt_action_def_button);

  g->colorpicker = dt_color_picker_new(self, DT_COLOR_PICKER_POINT_AREA, NULL);
  gtk_widget_set_tooltip_text(g->colorpicker, _("pick luminance from image to show on curve"));
  gtk_box_pack_start(GTK_BOX(box_btns), g->colorpicker, FALSE, FALSE, 0);
  dt_action_define_iop(self, NULL, N_("pick luminance"), g->colorpicker, &dt_action_def_toggle);

  /* Crosshair toggle: adjust curve on image via hover+scroll */
  g->hover_toggle = dtgtk_togglebutton_new(dtgtk_cairo_paint_compass_star, 0, NULL);
  dt_gui_add_class(g->hover_toggle, "dt_transparent_background");
  gtk_widget_set_size_request(g->hover_toggle, DT_PIXEL_APPLY_DPI(14), DT_PIXEL_APPLY_DPI(14));
  gtk_widget_set_tooltip_text(g->hover_toggle,
                              _("adjust the curve directly on the image\n"
                                "move the mouse over the image and use the scroll wheel\n"
                                "a node is added automatically at the nearest position"));
  dt_action_define_iop(self, N_("pickers"), N_("adjust on image"),
                       g->hover_toggle, &dt_action_def_toggle);
  g_signal_connect(G_OBJECT(g->hover_toggle), "toggled",
                   G_CALLBACK(_hover_toggle_callback), self);
  gtk_box_pack_start(GTK_BOX(box_btns), g->hover_toggle, FALSE, FALSE, 0);

  /* Eye button: toggle node x/y sliders below the graph */
  g->btn_toggle_sliders = dtgtk_button_new(dtgtk_cairo_paint_eye_toggle, 0, NULL);
  gtk_widget_set_tooltip_text(g->btn_toggle_sliders,
                              _("show/hide node position sliders below the curve graph"));
  g_signal_connect(G_OBJECT(g->btn_toggle_sliders), "clicked",
                   G_CALLBACK(_toggle_node_sliders_callback), self);
  gtk_box_pack_start(GTK_BOX(box_btns), g->btn_toggle_sliders, FALSE, FALSE, 0);
  dt_action_define_iop(self, NULL, N_("toggle node sliders"),
                       g->btn_toggle_sliders, &dt_action_def_button);

  g->cmb_preserve_colors = dt_bauhaus_combobox_from_params(self, "preserve_colors");
  gtk_widget_set_tooltip_text(g->cmb_preserve_colors, _("method to preserve colors when applying contrast"));

  g->workflow_mode = dt_bauhaus_combobox_from_params(self, "workflow_mode");
  dt_bauhaus_combobox_add(g->workflow_mode, _("display"));
  dt_bauhaus_combobox_add(g->workflow_mode, _("kinematic"));
  dt_bauhaus_combobox_add(g->workflow_mode, _("dynamic"));
  dt_bauhaus_combobox_add(g->workflow_mode, _("cinematic DRT"));
  gtk_widget_set_tooltip_text(g->workflow_mode, _("tone mapping method applied after the curve"));

  g->color_look = dt_bauhaus_combobox_from_params(self, "color_look");
  dt_bauhaus_widget_set_label(g->color_look, NULL, _("color look"));
  dt_bauhaus_combobox_add(g->color_look, "neutral");
  dt_bauhaus_combobox_add(g->color_look, "natural look");
  dt_bauhaus_combobox_add(g->color_look, "portrait");
  dt_bauhaus_combobox_add(g->color_look, "vibrant");
  dt_bauhaus_combobox_add(g->color_look, "nature");
  dt_bauhaus_combobox_add(g->color_look, "blue sky");
  dt_bauhaus_combobox_add(g->color_look, "soft warm");
  dt_bauhaus_combobox_add(g->color_look, "soft");
  dt_bauhaus_combobox_add(g->color_look, "deep cool");
  dt_bauhaus_combobox_add(g->color_look, "authentic cinema");
  dt_bauhaus_combobox_add(g->color_look, "bright atmosphere");
  gtk_widget_set_tooltip_text(g->color_look, _("apply a color style: neutral (none), portrait (skin tones), nature (landscapes), vibrant, blue sky (depth), soft (organic), bright atmosphere, or warm/cool artistic tints."));
   g->look_opacity = dt_bauhaus_slider_from_params(self, "look_opacity");
  dt_bauhaus_widget_set_label(g->look_opacity, NULL, _("look opacity"));
  dt_bauhaus_slider_set_format(g->look_opacity, "%");
  dt_bauhaus_slider_set_factor(g->look_opacity, 100.0);
  gtk_widget_set_tooltip_text(g->look_opacity, _("adjust the strength of the selected color style (10% to 100%)."));

  g->highlight_gain = dt_bauhaus_slider_from_params(self, "highlight_gain");
  dt_bauhaus_widget_set_label(g->highlight_gain, NULL, _("highlight gain"));
  gtk_widget_set_tooltip_text(g->highlight_gain, _("adjusts the gain before tone mapping.\n"
                                                   "higher values push more data into highlights compression."));
  dt_bauhaus_slider_set_soft_range(g->highlight_gain, 0.25, 1.75);
  dt_bauhaus_slider_set_format(g->highlight_gain, "%");
  dt_bauhaus_slider_set_factor(g->highlight_gain, 100.0);
  dt_bauhaus_slider_set_offset(g->highlight_gain, -100.0);
  dt_bauhaus_slider_set_default(g->highlight_gain, 1.0);

  g->shadow_lift = dt_bauhaus_slider_from_params(self, "shadow_lift");
  dt_bauhaus_widget_set_label(g->shadow_lift, NULL, _("shadow correction"));
  gtk_widget_set_tooltip_text(g->shadow_lift, _("adjusts the shadows brightness.\n"
                                                 "positive values lift shadows,\n"
                                                 "while negative values darken them."));
  dt_bauhaus_slider_set_soft_range(g->shadow_lift, 0.25, 1.75);
  dt_bauhaus_slider_set_format(g->shadow_lift, "%");
  dt_bauhaus_slider_set_factor(g->shadow_lift, 100.0);
  dt_bauhaus_slider_set_offset(g->shadow_lift, -100.0);
  dt_bauhaus_slider_set_default(g->shadow_lift, 1.0);

  g->contrast_brilliance_power = dt_bauhaus_slider_from_params(self, "contrast_brilliance_power");
  dt_bauhaus_widget_set_label(g->contrast_brilliance_power, NULL, _("contrast"));
  dt_bauhaus_slider_set_soft_range(g->contrast_brilliance_power, 0.75, 1.25);
  dt_bauhaus_slider_set_default(g->contrast_brilliance_power, 1.0);
  dt_bauhaus_slider_set_format(g->contrast_brilliance_power, "%");
  dt_bauhaus_slider_set_factor(g->contrast_brilliance_power, 400.0);
  dt_bauhaus_slider_set_offset(g->contrast_brilliance_power, -400.0);
  dt_bauhaus_slider_set_digits(g->contrast_brilliance_power, 0);
  gtk_widget_set_tooltip_text(g->contrast_brilliance_power, _("adjust the brilliance contrast in Oklab space for cinematic DRT."));

  g->node_x_slider = dt_bauhaus_slider_new_with_range(self, 0.0f, 1.0f, 0, 0.5f, 3);
  dt_bauhaus_widget_set_label(g->node_x_slider, NULL, _("node x position"));
  gtk_widget_set_tooltip_text(g->node_x_slider, _("horizontal position of the selected node on the curve (0% = left, 100% = right)."));
  dt_bauhaus_slider_set_format(g->node_x_slider, "%");
  dt_bauhaus_slider_set_factor(g->node_x_slider, 100.0);
  dt_bauhaus_slider_set_default(g->node_x_slider, 0.5);

  g->node_y_slider = dt_bauhaus_slider_new_with_range(self, 0.0f, 1.0f, 0, 0.5f, 3);
  dt_bauhaus_widget_set_label(g->node_y_slider, NULL, _("node y position"));
  gtk_widget_set_tooltip_text(g->node_y_slider, _("vertical position of the selected node on the curve (0% = bottom, 100% = top)."));
  dt_bauhaus_slider_set_format(g->node_y_slider, "%");
  dt_bauhaus_slider_set_factor(g->node_y_slider, 100.0);
  dt_bauhaus_slider_set_default(g->node_y_slider, 0.5);

  g_signal_connect(G_OBJECT(g->node_x_slider), "value-changed", G_CALLBACK(node_x_slider_callback), self);
  g_signal_connect(G_OBJECT(g->node_y_slider), "value-changed", G_CALLBACK(node_y_slider_callback), self);

  /* Node sliders box: hidden by default, inserted at position 1 (just below the graph) */
  g->node_sliders_box = gtk_box_new(GTK_ORIENTATION_VERTICAL, 0);
  gtk_box_pack_start(GTK_BOX(g->node_sliders_box), g->node_x_slider, TRUE, TRUE, 0);
  gtk_box_pack_start(GTK_BOX(g->node_sliders_box), g->node_y_slider, TRUE, TRUE, 0);
  gtk_widget_set_no_show_all(g->node_sliders_box, TRUE);
  gtk_widget_hide(g->node_sliders_box);
  gtk_box_pack_start(GTK_BOX(self->widget), g->node_sliders_box, FALSE, FALSE, 0);
  gtk_box_reorder_child(GTK_BOX(self->widget), g->node_sliders_box, 1);

  g->fusion = dt_bauhaus_combobox_from_params(self, "exposure_fusion");
  dt_bauhaus_combobox_add(g->fusion, _("none"));
  dt_bauhaus_combobox_add(g->fusion, _("two exposures"));
  dt_bauhaus_combobox_add(g->fusion, _("three exposures"));
  gtk_widget_set_tooltip_text(g->fusion, _("fuse this image stopped up/down a couple of times with itself, to "
                                           "compress high dynamic range. expose for the highlights before use."));
  gtk_widget_set_margin_bottom(g->fusion, DT_PIXEL_APPLY_DPI(10));

  g->exposure_step = dt_bauhaus_slider_from_params(self, "exposure_stops");
  dt_bauhaus_slider_set_digits(g->exposure_step, 3);
  gtk_widget_set_tooltip_text(g->exposure_step, _("how many stops to shift the individual exposures apart"));
  gtk_widget_set_no_show_all(g->exposure_step, TRUE);
  gtk_widget_set_visible(g->exposure_step, p->exposure_fusion != 0 ? TRUE : FALSE);

  // initially set to 1 (consistency with previous versions), but double-click resets to 0
  // to get a quick way to reach 0 with the mouse.
  g->exposure_bias = dt_bauhaus_slider_from_params(self, "exposure_bias");
  dt_bauhaus_slider_set_default(g->exposure_bias, 0.0f);
  dt_bauhaus_slider_set_digits(g->exposure_bias, 3);
  gtk_widget_set_tooltip_text(g->exposure_bias, _("whether to shift exposure up or down "
                                                  "(-1: reduce highlight, +1: reduce shadows)"));
  gtk_widget_set_no_show_all(g->exposure_bias, TRUE);
  gtk_widget_set_visible(g->exposure_bias, p->exposure_fusion != 0 ? TRUE : FALSE);

  g->saturation_boost = dt_bauhaus_slider_from_params(self, "saturation_boost");
  dt_bauhaus_widget_set_label(g->saturation_boost, NULL, _("saturation boost ucs"));
  gtk_widget_set_tooltip_text(g->saturation_boost,
                              _("globally boost or reduce color saturation within the UCS color space."));
  dt_bauhaus_slider_set_format(g->saturation_boost, "%");
  dt_bauhaus_slider_set_factor(g->saturation_boost, 100.0);
  dt_bauhaus_slider_set_default(g->saturation_boost, 0.0);

  g->ucs_saturation_balance = dt_bauhaus_slider_from_params(self, "ucs_saturation_balance");
  dt_bauhaus_widget_set_label(g->ucs_saturation_balance, NULL, _("balance saturation ucs"));
  gtk_widget_set_tooltip_text(g->ucs_saturation_balance,
                              _("balances saturation between shadows and highlights (JzAzBz in modes 1 & 2, Oklab in mode 3).\n"
                                " move right to boost shadow saturation while taming highlights.\n"
                                " move left to boost highlight saturation while taming shadows.\n"
                                " ideal for making dark colors pop without clipping speculars."));
  dt_bauhaus_slider_set_format(g->ucs_saturation_balance, "%");
  dt_bauhaus_slider_set_factor(g->ucs_saturation_balance, 100.0);
  dt_bauhaus_slider_set_soft_range(g->ucs_saturation_balance, -0.75, 0.75);
  dt_bauhaus_slider_set_default(g->ucs_saturation_balance, 0.2);

  g->highlight_corr = dt_bauhaus_slider_from_params(self, "highlight_corr");
  dt_bauhaus_widget_set_label(g->highlight_corr, NULL, _("highlight hue/sat"));
  dt_bauhaus_slider_set_format(g->highlight_corr, "%");
  dt_bauhaus_slider_set_factor(g->highlight_corr, 100.0);
  dt_bauhaus_slider_set_digits(g->highlight_corr, 1);
  dt_bauhaus_slider_set_soft_range(g->highlight_corr, -1.0, 1.0);
  dt_bauhaus_slider_set_default(g->highlight_corr, 0.0);
  dt_bauhaus_slider_set_step(g->highlight_corr, 0.001);
  gtk_widget_set_tooltip_text(g->highlight_corr, _("corrects hue and saturation in highlights to mitigate color shifts\n"
                                                   "(e.g. salmon sunsets or magenta blues)"));

  g->use_rolloff = dt_bauhaus_slider_from_params(self, "use_rolloff");
  dt_bauhaus_widget_set_label(g->use_rolloff, NULL, _("highlight roll-off"));
  dt_bauhaus_slider_set_format(g->use_rolloff, "%");
  dt_bauhaus_slider_set_factor(g->use_rolloff, 100.0);
  dt_bauhaus_slider_set_default(g->use_rolloff, 0.0);
  gtk_widget_set_tooltip_text(g->use_rolloff, _("desaturate highlights progressively starting at 80% to avoid color clipping artifacts."));

  dt_gui_new_collapsible_section(&g->gamut_section, "plugins/darkroom/basecurve/expand_gamut",
                                 _("gamut and options"), GTK_BOX(self->widget), DT_ACTION(self));
  gtk_widget_set_tooltip_text(g->gamut_section.expander,
                     _("This section controls gamut compression to manage out-of-gamut colors in scene-referred modes.\n"
                       "It is particularly suited for Kinematic and Dynamic workflows which operate in the JzAzBz UCS color space.\n"
                       "For Cinematic DRT mode, gamut handling is not required as it is already processed in Oklab space,\n"
                       "but external sliders remain available and functional. You can combine internal Oklab compression \n"
                       "with Jed Smith (JzAzBz) compression for specific treatments."));

  GtkWidget *main_box = self->widget;
  self->widget = GTK_WIDGET(g->gamut_section.container);

  g->gamut_strength = dt_bauhaus_slider_from_params(self, "gamut_strength");
  g->purity_boost = dt_bauhaus_slider_from_params(self, "purity_boost");
  dt_bauhaus_widget_set_label(g->purity_boost, NULL, _("purity boost"));
  dt_bauhaus_slider_set_format(g->purity_boost, "%");
  dt_bauhaus_slider_set_factor(g->purity_boost, 100.0);
  dt_bauhaus_slider_set_digits(g->purity_boost, 1);
  dt_bauhaus_slider_set_soft_range(g->purity_boost, -0.5, 1.0);
  dt_bauhaus_slider_set_default(g->purity_boost, 0.0);
  dt_bauhaus_slider_set_step(g->purity_boost, 0.005);
  gtk_widget_set_tooltip_text(g->purity_boost,
    _("boosts color purity after gamut compression.\n"
      "stays within gamut via hue-preserving clamp.\n"
      "negative values add extra compression."));

  dt_bauhaus_widget_set_label(g->gamut_strength, NULL, _("compression smoothness"));
  gtk_widget_set_tooltip_text(g->gamut_strength,
                              _("defines how high in the highlights the compression starts.\n"
                                " lower values keep more saturation but may clip;\n"
                                " higher values create a professional roll-off\n"
                                " in the brightest colors without affecting midtones."));
  dt_bauhaus_slider_set_format(g->gamut_strength, "%");
  dt_bauhaus_slider_set_factor(g->gamut_strength, 100.0);
  dt_bauhaus_slider_set_digits(g->gamut_strength, 1);
  dt_bauhaus_slider_set_step(g->gamut_strength, 0.001);
  dt_bauhaus_slider_set_soft_range(g->gamut_strength, 0.0, 1.0);

  g->gamut_threshold_c = dt_bauhaus_slider_from_params(self, "gamut_threshold_c");
  dt_bauhaus_widget_set_label(g->gamut_threshold_c, NULL, _("threshold cyan"));
  dt_bauhaus_slider_set_format(g->gamut_threshold_c, "%");
  dt_bauhaus_slider_set_factor(g->gamut_threshold_c, 100.0);
  dt_bauhaus_slider_set_digits(g->gamut_threshold_c, 1);
  dt_bauhaus_slider_set_default(g->gamut_threshold_c, 0.15);
  dt_bauhaus_slider_set_step(g->gamut_threshold_c, 0.005);
  gtk_widget_set_tooltip_text(g->gamut_threshold_c,
    _("percentage of core gamut to protect from compression.\n"
      "higher values protect more colors but may leave out-of-gamut colors unhandled."));

  g->gamut_threshold_m = dt_bauhaus_slider_from_params(self, "gamut_threshold_m");
  dt_bauhaus_widget_set_label(g->gamut_threshold_m, NULL, _("threshold magenta"));
  dt_bauhaus_slider_set_format(g->gamut_threshold_m, "%");
  dt_bauhaus_slider_set_factor(g->gamut_threshold_m, 100.0);
  dt_bauhaus_slider_set_digits(g->gamut_threshold_m, 1);
  dt_bauhaus_slider_set_default(g->gamut_threshold_m, 0.15);
  dt_bauhaus_slider_set_step(g->gamut_threshold_m, 0.005);
  gtk_widget_set_tooltip_text(g->gamut_threshold_m, _("protect core gamut for magenta/green hues"));

  g->gamut_threshold_y = dt_bauhaus_slider_from_params(self, "gamut_threshold_y");
  dt_bauhaus_widget_set_label(g->gamut_threshold_y, NULL, _("threshold yellow"));
  dt_bauhaus_slider_set_format(g->gamut_threshold_y, "%");
  dt_bauhaus_slider_set_factor(g->gamut_threshold_y, 100.0);
  dt_bauhaus_slider_set_digits(g->gamut_threshold_y, 1);
  dt_bauhaus_slider_set_default(g->gamut_threshold_y, 0.15);
  dt_bauhaus_slider_set_step(g->gamut_threshold_y, 0.005);
  gtk_widget_set_tooltip_text(g->gamut_threshold_y, _("protect core gamut for yellow/blue hues"));

  g->gamut_limit_c = dt_bauhaus_slider_from_params(self, "gamut_limit_c");
  dt_bauhaus_widget_set_label(g->gamut_limit_c, NULL, _("limit cyan"));
  dt_bauhaus_slider_set_format(g->gamut_limit_c, "%");
  dt_bauhaus_slider_set_factor(g->gamut_limit_c, 100.0);
  dt_bauhaus_slider_set_digits(g->gamut_limit_c, 1);
  dt_bauhaus_slider_set_default(g->gamut_limit_c, 0.20);
  dt_bauhaus_slider_set_step(g->gamut_limit_c, 0.005);
  gtk_widget_set_tooltip_text(g->gamut_limit_c,
    _("distance limit for cyan/red channel compression.\n"
      "higher values compress more, creating more saturated results."));

  g->gamut_limit_m = dt_bauhaus_slider_from_params(self, "gamut_limit_m");
  dt_bauhaus_widget_set_label(g->gamut_limit_m, NULL, _("limit magenta"));
  dt_bauhaus_slider_set_format(g->gamut_limit_m, "%");
  dt_bauhaus_slider_set_factor(g->gamut_limit_m, 100.0);
  dt_bauhaus_slider_set_digits(g->gamut_limit_m, 1);
  dt_bauhaus_slider_set_default(g->gamut_limit_m, 0.30);
  dt_bauhaus_slider_set_step(g->gamut_limit_m, 0.005);
  gtk_widget_set_tooltip_text(g->gamut_limit_m, _("distance limit for magenta/green channel"));

  g->gamut_limit_y = dt_bauhaus_slider_from_params(self, "gamut_limit_y");
  dt_bauhaus_widget_set_label(g->gamut_limit_y, NULL, _("limit yellow"));
  dt_bauhaus_slider_set_format(g->gamut_limit_y, "%");
  dt_bauhaus_slider_set_factor(g->gamut_limit_y, 100.0);
  dt_bauhaus_slider_set_digits(g->gamut_limit_y, 1);
  dt_bauhaus_slider_set_default(g->gamut_limit_y, 0.20);
  dt_bauhaus_slider_set_step(g->gamut_limit_y, 0.005);
  gtk_widget_set_tooltip_text(g->gamut_limit_y, _("distance limit for yellow/blue channel"));

  g->color_space = dt_bauhaus_combobox_from_params(self, "color_space");
  dt_bauhaus_combobox_add(g->color_space, "sRGB (Rec.709)");
  dt_bauhaus_combobox_add(g->color_space, "AdobeRGB");
  dt_bauhaus_combobox_add(g->color_space, "Rec.2020");
  gtk_widget_set_tooltip_text(g->color_space, _("select the color space for luminance calculation.\n"
                                                  "This affects how brightness is computed for tone-mapping.\n"
                                                  "It does NOT control gamut compression - use the separate sliders for that.\n"
                                                  "\n"
                                                  "sRGB (Rec.709): standard coefficients, narrow gamut\n"
                                                  "AdobeRGB: medium gamut coefficients\n"
                                                  "Rec.2020: widest gamut, recommended for HDR/ACES workflows"));

  g->default_workflow = dt_bauhaus_combobox_new(self);
  dt_bauhaus_widget_set_label(g->default_workflow, NULL, _("default workflow"));
  // removed display from default preferences to avoid UI visibility issues
  dt_bauhaus_combobox_add(g->default_workflow, _("kinematic"));
  dt_bauhaus_combobox_add(g->default_workflow, _("dynamic"));
  dt_bauhaus_combobox_add(g->default_workflow, _("cinematic DRT"));
  gtk_widget_set_tooltip_text(g->default_workflow, _("select the default workflow mode used when resetting the module in scene-referred mode."));
  g_signal_connect(G_OBJECT(g->default_workflow), "value-changed", G_CALLBACK(default_workflow_callback), self);
  dt_gui_box_add(self->widget, g->default_workflow);

  self->widget = main_box;

  g->logbase = dt_bauhaus_slider_new_with_range(self, 0.0f, 40.0f, 0, 0.0f, 2);
  dt_bauhaus_widget_set_label(g->logbase, NULL, N_("scale for graph"));
  g_signal_connect(G_OBJECT(g->logbase), "value-changed", G_CALLBACK(logbase_callback), self);
  gtk_box_pack_start(GTK_BOX(self->widget), g->logbase, TRUE, TRUE, 0); 

  g_signal_connect(G_OBJECT(g->area), "draw", G_CALLBACK(dt_iop_basecurve_draw), self);
  g_signal_connect(G_OBJECT(g->area), "button-press-event", G_CALLBACK(dt_iop_basecurve_button_press), self);
  g_signal_connect(G_OBJECT(g->area), "motion-notify-event", G_CALLBACK(dt_iop_basecurve_motion_notify), self);
  g_signal_connect(G_OBJECT(g->area), "leave-notify-event", G_CALLBACK(dt_iop_basecurve_leave_notify), self);
  g_signal_connect(G_OBJECT(g->area), "scroll-event", G_CALLBACK(_scrolled), self);
  g_signal_connect(G_OBJECT(g->area), "key-press-event", G_CALLBACK(dt_iop_basecurve_key_press), self);

  dt_preview_data_alloc(&g->pd, self);
  g->pd.components = 3;
  g->hover_editing = FALSE;
  g->cursor_valid = FALSE;
  g->reprocess_pending = FALSE;
  g->cursor_abscissa = 0.0f;
  g->cursor_pos_x = 0.0f;
  g->cursor_pos_y = 0.0f;

  // hover+scroll on the image (gated by g->hover_editing)
  self->mouse_moved = mouse_moved;
  self->mouse_leave = mouse_leave;
  self->scrolled = scrolled;
  self->gui_post_expose = gui_post_expose;
}

void gui_cleanup(dt_iop_module_t *self)
{
  dt_iop_basecurve_gui_data_t *g = self->gui_data;
  dt_preview_data_free(&g->pd);
  dt_draw_curve_destroy(g->minmax_curve);
}

void gui_focus(dt_iop_module_t *self, gboolean in)
{
  dt_iop_basecurve_gui_data_t *g = self->gui_data;
  if(in)
  {
    if(g && g->hover_editing && !dt_preview_data_is_fresh(&g->pd) && !g->reprocess_pending)
    {
      g->reprocess_pending = TRUE;
      dt_dev_reprocess_preview(self->dev);
    }
    _switch_cursors(self);
  }
  else
  {
    if(g)
    {
      g->cursor_valid = FALSE;
      g->reprocess_pending = FALSE;
      dt_preview_data_invalidate(&g->pd);
    }
    _switch_cursors(self);
    dt_control_queue_redraw_center();
  }
}

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on
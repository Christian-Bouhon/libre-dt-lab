/*
    This file is part of darktable,
    Copyright (C) 2010-2026 darktable developers.
    Libre DT-lab Edition (C) 2026, Designed and developed by Christian Bouhon,
    with the assistance of artificial intelligence tools for code optimization
    and OpenCL porting.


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

    - dtrtuser experimental Glow module (pixls.us, 2026) : inspiration for the
      bloom, halation and trail direction.
      https://discuss.pixls.us/t/yet-another-experimental-darktable-branch-iphone-proraw-film-negative-inversion-manual-lens-corrections-and-glow/62651/7

    - "How about a lens flare module?" (pixls.us, 2026) : community discussion
      on adding a scene-referred lens flare module to darktable.
      https://discuss.pixls.us/t/how-about-a-lens-flare-module/56202

    - andriiryzhkov, RFC: add a scene-referred halation module
      (darktable PR #22150) : per-channel spread and gain model, bounce
      behaviour and energy-preservation approach that informed chromatic
      halation.
      https://github.com/darktable-org/darktable/pull/22150

    - Jandren's suggestions on darktable PR #22150 : generalized-Gaussian-
      inspired diffusion profile, chromatic halation spreading red wider than
      green and blue, and keeping the control set compact.
      https://en.wikipedia.org/wiki/Generalized_normal_distribution

    ---------------------------------------------------------------------------
*/

#include "bauhaus/bauhaus.h"
#include "common/darktable.h"
#include "common/gamut_mapping.h"
#include "common/gaussian.h"
#include "common/imagebuf.h"
#include "common/iop_profile.h"
#include "common/math.h"
#include "control/control.h"
#include "develop/blend.h"
#include "develop/develop.h"
#include "develop/imageop.h"
#include "develop/imageop_gui.h"
#include "develop/masks.h"
#include "develop/tiling.h"
#include "gui/gtk.h"
#include "gui/presets.h"
#include "iop/iop_api.h"

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

DT_MODULE_INTROSPECTION(1, dt_iop_opticalbloom_params_t)

/* the highlight transition above the threshold is fixed to one EV */
#define OPTICALBLOOM_KNEE_EV 1.0f

typedef enum dt_iop_opticalbloom_effects_t
{
  DT_OPTICALBLOOM_EFFECTS_NONE = 0,             // $DESCRIPTION: "none"
  DT_OPTICALBLOOM_EFFECTS_STARS = 1,            // $DESCRIPTION: "diffraction stars"
  DT_OPTICALBLOOM_EFFECTS_FLARE = 2,            // $DESCRIPTION: "lens flare"
  DT_OPTICALBLOOM_EFFECTS_TRAIL = 3,            // $DESCRIPTION: "light trail"
  DT_OPTICALBLOOM_EFFECTS_STARS_FLARE = 4,      // $DESCRIPTION: "stars + flare"
  DT_OPTICALBLOOM_EFFECTS_STARS_TRAIL = 5,      // $DESCRIPTION: "stars + trail"
  DT_OPTICALBLOOM_EFFECTS_FLARE_TRAIL = 6,      // $DESCRIPTION: "flare + trail"
  DT_OPTICALBLOOM_EFFECTS_ALL = 7,              // $DESCRIPTION: "stars + flare + trail"
} dt_iop_opticalbloom_effects_t;

/* the enum values follow the combobox order, not a bitmask: decode them
   through these helpers instead of testing bits */
static inline gboolean _effects_has_stars(const dt_iop_opticalbloom_effects_t e)
{
  return e == DT_OPTICALBLOOM_EFFECTS_STARS
      || e == DT_OPTICALBLOOM_EFFECTS_STARS_FLARE
      || e == DT_OPTICALBLOOM_EFFECTS_STARS_TRAIL
      || e == DT_OPTICALBLOOM_EFFECTS_ALL;
}

static inline gboolean _effects_has_flare(const dt_iop_opticalbloom_effects_t e)
{
  return e == DT_OPTICALBLOOM_EFFECTS_FLARE
      || e == DT_OPTICALBLOOM_EFFECTS_STARS_FLARE
      || e == DT_OPTICALBLOOM_EFFECTS_FLARE_TRAIL
      || e == DT_OPTICALBLOOM_EFFECTS_ALL;
}

static inline gboolean _effects_has_trail(const dt_iop_opticalbloom_effects_t e)
{
  return e == DT_OPTICALBLOOM_EFFECTS_TRAIL
      || e == DT_OPTICALBLOOM_EFFECTS_STARS_TRAIL
      || e == DT_OPTICALBLOOM_EFFECTS_FLARE_TRAIL
      || e == DT_OPTICALBLOOM_EFFECTS_ALL;
}

typedef enum dt_iop_opticalbloom_aperture_t
{
  DT_OPTICALBLOOM_APERTURE_CIRCLE = 0, // $DESCRIPTION: "circle"
  DT_OPTICALBLOOM_APERTURE_4 = 1,      // $DESCRIPTION: "4 blades"
  DT_OPTICALBLOOM_APERTURE_5 = 2,      // $DESCRIPTION: "5 blades"
  DT_OPTICALBLOOM_APERTURE_6 = 3,      // $DESCRIPTION: "6 blades"
  DT_OPTICALBLOOM_APERTURE_7 = 4,      // $DESCRIPTION: "7 blades"
  DT_OPTICALBLOOM_APERTURE_8 = 5,      // $DESCRIPTION: "8 blades"
  DT_OPTICALBLOOM_APERTURE_9 = 6,      // $DESCRIPTION: "9 blades"
} dt_iop_opticalbloom_aperture_t;

typedef enum dt_iop_opticalbloom_trail_t
{
  DT_OPTICALBLOOM_TRAIL_BOTH = 0, // $DESCRIPTION: "both ways"
  DT_OPTICALBLOOM_TRAIL_ONE = 1,  // $DESCRIPTION: "one way"
} dt_iop_opticalbloom_trail_t;

typedef enum dt_iop_opticalbloom_split_t
{
  DT_OPTICALBLOOM_SPLIT_OFF = 0,       // $DESCRIPTION: "no split"
  DT_OPTICALBLOOM_SPLIT_DIRECTION = 1, // $DESCRIPTION: "direction"
  DT_OPTICALBLOOM_SPLIT_RADIAL = 2,    // $DESCRIPTION: "radial"
} dt_iop_opticalbloom_split_t;

typedef struct dt_iop_opticalbloom_params_t
{
  float threshold;       // $MIN: -8.0 $MAX: 8.0 $DEFAULT: 2.0 $STEP: 0.1 $DESCRIPTION: "threshold (EV)"
  float radius;          // $MIN: 0.0 $MAX: 25.0 $DEFAULT: 2.0 $STEP: 0.1 $DESCRIPTION: "diffusion scale"
  float balance;         // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 0.5 $DESCRIPTION: "diffusion profile"
  float anisotropy;      // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 0.0 $DESCRIPTION: "anisotropy"
  float angle;           // $MIN: -90.0 $MAX: 90.0 $DEFAULT: 0.0 $STEP: 1.0 $DESCRIPTION: "angle"
  float strength;        // $MIN: 0.0 $MAX: 2.0 $DEFAULT: 0.5 $STEP: 0.01 $DESCRIPTION: "strength"
  float scatter;         // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 0.0 $DESCRIPTION: "scatter"
  float tint;            // $MIN: -1.0 $MAX: 1.0 $DEFAULT: 0.0 $DESCRIPTION: "warm/cool"
  float saturation;      // $MIN: 0.0 $MAX: 2.0 $DEFAULT: 1.0 $DESCRIPTION: "saturation"
  float halation;        // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 0.0 $DESCRIPTION: "halation"
  dt_iop_opticalbloom_effects_t effects; // $DEFAULT: DT_OPTICALBLOOM_EFFECTS_NONE $DESCRIPTION: "effects"
  float star_strength;   // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 0.25 $DESCRIPTION: "star strength"
  float star_length;     // $MIN: 0.0 $MAX: 20.0 $DEFAULT: 3.0 $DESCRIPTION: "star length"
  float star_angle;      // $MIN: -90.0 $MAX: 90.0 $DEFAULT: 0.0 $STEP: 1.0 $DESCRIPTION: "star angle"
  float star_dispersion; // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 0.0 $STEP: 0.01 $DESCRIPTION: "star dispersion"
  float flare_strength;  // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 0.05 $STEP: 0.001 $DESCRIPTION: "flare strength"
  int flare_ghosts;      // $MIN: 1 $MAX: 5 $DEFAULT: 2 $DESCRIPTION: "ghosts"
  float flare_distance;  // $MIN: -1.5 $MAX: 1.5 $DEFAULT: 0.5 $STEP: 0.01 $DESCRIPTION: "flare distance"
  float flare_spread;    // $MIN: 1.2 $MAX: 2.5 $DEFAULT: 1.3 $STEP: 0.01 $DESCRIPTION: "ghost spacing"
  float flare_angle;     // $MIN: -180.0 $MAX: 180.0 $DEFAULT: 0.0 $STEP: 1.0 $DESCRIPTION: "flare angle"
  float flare_size;      // $MIN: 0.0 $MAX: 20.0 $DEFAULT: 2.0 $DESCRIPTION: "flare size"
  float flare_softness;  // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 0.8 $DESCRIPTION: "edge softness"
  dt_iop_opticalbloom_aperture_t flare_aperture; // $DEFAULT: DT_OPTICALBLOOM_APERTURE_7 $DESCRIPTION: "aperture shape"
  float flare_shade;     // $MIN: 0.0 $MAX: 360.0 $DEFAULT: 40.0 $STEP: 1.0 $DESCRIPTION: "flare shade"
  float flare_shades;    // $MIN: -180.0 $MAX: 180.0 $DEFAULT: 0.0 $STEP: 0.1 $DESCRIPTION: "various shades"
  float flare_saturation; // $MIN: 0.0 $MAX: 2.0 $DEFAULT: 1.0 $DESCRIPTION: "ghost chroma"
  dt_iop_opticalbloom_trail_t trail_mode; // $DEFAULT: DT_OPTICALBLOOM_TRAIL_BOTH $DESCRIPTION: "trail"
  float trail_strength;  // $MIN: 0.0 $MAX: 2.0 $DEFAULT: 0.5 $STEP: 0.01 $DESCRIPTION: "trail strength"
  float trail_length;    // $MIN: 0.0 $MAX: 50.0 $DEFAULT: 8.0 $STEP: 0.1 $DESCRIPTION: "trail length"
  float trail_width;     // $MIN: 0.0 $MAX: 10.0 $DEFAULT: 1.0 $STEP: 0.05 $DESCRIPTION: "trail width"
  float trail_angle;     // $MIN: -180.0 $MAX: 180.0 $DEFAULT: 0.0 $STEP: 1.0 $DESCRIPTION: "trail angle"
  dt_iop_opticalbloom_split_t split_mode; // $DEFAULT: DT_OPTICALBLOOM_SPLIT_OFF $DESCRIPTION: "color split"
  float split;           // $MIN: 0.0 $MAX: 5.0 $DEFAULT: 0.5 $STEP: 0.05 $DESCRIPTION: "split amount"
  float split_angle;     // $MIN: -180.0 $MAX: 180.0 $DEFAULT: 0.0 $STEP: 1.0 $DESCRIPTION: "split angle"
} dt_iop_opticalbloom_params_t;

/* fill the params from the introspection defaults so that $DEFAULT stays the
   only place where a default value is written */
static void _load_defaults(dt_introspection_field_t *field,
                           dt_iop_opticalbloom_params_t *p)
{
  memset(p, 0, sizeof(*p));
  for(; field->header.type != DT_INTROSPECTION_TYPE_NONE; field++)
  {
    uint8_t *const dst = (uint8_t *)p + field->header.offset;
    switch(field->header.type)
    {
      case DT_INTROSPECTION_TYPE_FLOAT:
        *(float *)dst = field->Float.Default;
        break;
      case DT_INTROSPECTION_TYPE_INT:
        *(int *)dst = field->Int.Default;
        break;
      case DT_INTROSPECTION_TYPE_ENUM:
        *(int *)dst = field->Enum.Default;
        break;
      default:
        break;
    }
  }
}

typedef struct dt_iop_opticalbloom_data_t
{
  dt_iop_opticalbloom_params_t params;
} dt_iop_opticalbloom_data_t;

/* the preview pipe computes the flare sources over the whole image and keeps
   them normalized so that the full pipe and snapshot renders can reuse them
   at any zoom */
#define OPTICALBLOOM_CACHED_SOURCES 12
typedef struct _opticalbloom_cached_source_t
{
  float x, y;      // normalized image coordinates, 0..1
  float color[3];
} _opticalbloom_cached_source_t;

/* shared across develop instances so a snapshot uses the same flare sources
   as the live canvas */
typedef struct dt_iop_opticalbloom_global_data_t
{
#ifdef HAVE_OPENCL
  int kernel_extract;
  int kernel_downsample2;
  int kernel_box;
  int kernel_convolve1d;
  int kernel_accumulate;
  int kernel_flare_add;
  int kernel_saturate;
  int kernel_combine;
  int kernel_pointwise;
  int kernel_clear;
  int kernel_copy;
  int kernel_trail_extract;
  int kernel_trail_rotate;
  int kernel_trail_unrotate;
  int kernel_trail_run;
#endif
  dt_pthread_mutex_t flare_lock;
  dt_hash_t flare_hash;
  int flare_ns;
  _opticalbloom_cached_source_t flare_src[OPTICALBLOOM_CACHED_SOURCES];
} dt_iop_opticalbloom_global_data_t;

typedef struct dt_iop_opticalbloom_gui_data_t
{
  GtkWidget *threshold;
  GtkWidget *radius;
  GtkWidget *balance;
  GtkWidget *anisotropy;
  GtkWidget *angle;
  GtkWidget *strength;
  GtkWidget *tint;
  GtkWidget *saturation;
  GtkWidget *halation;
  GtkWidget *effects;
  GtkWidget *star_strength;
  GtkWidget *star_length;
  GtkWidget *star_angle;
  GtkWidget *star_dispersion;
  GtkWidget *flare_strength;
  GtkWidget *flare_ghosts;
  GtkWidget *flare_distance;
  GtkWidget *flare_size;
  GtkWidget *flare_softness;
  GtkWidget *flare_spread;
  GtkWidget *flare_angle;
  GtkWidget *flare_aperture;
  GtkWidget *flare_shade;
  GtkWidget *flare_shades;
  GtkWidget *flare_saturation;
  GtkWidget *trail_mode;
  GtkWidget *trail_strength;
  GtkWidget *trail_length;
  GtkWidget *trail_width;
  GtkWidget *trail_angle;
  GtkWidget *effect_tabs;
  GtkWidget *star_page;
  GtkWidget *flare_page;
  GtkWidget *trail_page;
  GtkWidget *split_mode;
  GtkWidget *split_amount;
  GtkWidget *split_angle;
  GtkWidget *scatter;
  const dt_iop_order_iccprofile_info_t *sliders_output_profile;
  gboolean flare_cache_updated;
} dt_iop_opticalbloom_gui_data_t;

static inline gboolean _roi_dims_valid(const dt_iop_roi_t *const roi)
{
  return roi && roi->width > 0 && roi->height > 0;
}

static inline gboolean _roi_contains(const dt_iop_roi_t *const roi_in,
                                     const dt_iop_roi_t *const roi_out)
{
  if(!_roi_dims_valid(roi_in) || !_roi_dims_valid(roi_out)) return FALSE;
  const int64_t ox = (int64_t)roi_out->x - (int64_t)roi_in->x;
  const int64_t oy = (int64_t)roi_out->y - (int64_t)roi_in->y;
  return ox >= 0 && oy >= 0
      && ox + roi_out->width <= roi_in->width
      && oy + roi_out->height <= roi_in->height;
}

static inline int _ceil_div_pos(const int a, const int b)
{
  if(a <= 0 || b <= 0) return 0;
  return (int)(((int64_t)a + (int64_t)b - 1) / (int64_t)b);
}

static inline float *_alloc_floats(const size_t n)
{
  if(n == 0 || n > SIZE_MAX / sizeof(float)) return NULL;
  return dt_alloc_align_float(n);
}

static inline float *_alloc_4c(const int w, const int h)
{
  if(w <= 0 || h <= 0) return NULL;
  const size_t sw = (size_t)w;
  const size_t sh = (size_t)h;
  if(sw > SIZE_MAX / sh) return NULL;
  const size_t pixels = sw * sh;
  if(pixels > SIZE_MAX / 4) return NULL;
  return _alloc_floats(pixels * 4);
}

#ifdef HAVE_OPENCL
static inline gboolean _bytes_4c(const int w, const int h, size_t *const bytes)
{
  if(!bytes || w <= 0 || h <= 0) return FALSE;
  const size_t sw = (size_t)w;
  const size_t sh = (size_t)h;
  if(sw > SIZE_MAX / sh) return FALSE;
  const size_t pixels = sw * sh;
  if(pixels > SIZE_MAX / (4 * sizeof(float))) return FALSE;
  *bytes = pixels * 4 * sizeof(float);
  return TRUE;
}
#endif

static gboolean _rotated_size(const int w, const int h,
                              const float c, const float s,
                              int *const rw, int *const rh)
{
  if(w <= 0 || h <= 0 || !rw || !rh) return FALSE;
  if(!isfinite(c) || !isfinite(s)) return FALSE;
  const float x = (float)w * fabsf(c) + (float)h * fabsf(s);
  const float y = (float)w * fabsf(s) + (float)h * fabsf(c);
  if(!isfinite(x) || !isfinite(y)
     || x < 0.0f || y < 0.0f
     || x > (float)(INT_MAX - 2) || y > (float)(INT_MAX - 2))
    return FALSE;
  *rw = (int)ceilf(x) + 2;
  *rh = (int)ceilf(y) + 2;
  return *rw >= 1 && *rh >= 1;
}

static void _sanitize_params(dt_iop_module_t *self,
                             dt_iop_opticalbloom_params_t *const p)
{
  if(!p || !self || !self->so || !self->so->get_introspection_linear) return;

  dt_introspection_field_t *field = self->so->get_introspection_linear();
  for(; field->header.type != DT_INTROSPECTION_TYPE_NONE; field++)
  {
    uint8_t *const dst = (uint8_t *)p + field->header.offset;
    switch(field->header.type)
    {
      case DT_INTROSPECTION_TYPE_FLOAT:
      {
        float *const v = (float *)dst;
        if(!isfinite(*v)) *v = field->Float.Default;
        else *v = CLAMPF(*v, field->Float.Min, field->Float.Max);
        break;
      }
      case DT_INTROSPECTION_TYPE_INT:
      {
        int *const v = (int *)dst;
        *v = CLAMP(*v, field->Int.Min, field->Int.Max);
        break;
      }
      case DT_INTROSPECTION_TYPE_ENUM:
      {
        // the enums of this module are sequential from 0
        int *const v = (int *)dst;
        if(*v < 0 || (size_t)*v >= field->Enum.entries)
          *v = field->Enum.Default;
        break;
      }
      default:
        break;
    }
  }
}

const char *name()
{
  return _("optical bloom & glow");
}

const char *aliases()
{
  return _("bloom|glow|halation|diffusion|orton");
}

const char **description(dt_iop_module_t *self)
{
  return dt_iop_set_description(self,
                                _("simulate optical bloom, glow and halation from bright scene-referred highlights"),
                                _("creative"),
                                _("linear, RGB, scene-referred"),
                                _("linear, RGB"),
                                _("linear, RGB, scene-referred"));
}

int flags()
{
  return IOP_FLAGS_INCLUDE_IN_STYLES | IOP_FLAGS_SUPPORTS_BLENDING
         | IOP_FLAGS_ALLOW_TILING;
}

int default_group()
{
  return IOP_GROUP_EFFECTS | IOP_GROUP_EFFECT;
}

dt_iop_colorspace_type_t default_colorspace(dt_iop_module_t *self,
                                            dt_dev_pixelpipe_t *pipe,
                                            dt_dev_pixelpipe_iop_t *piece)
{
  return IOP_CS_RGB;
}

void init(dt_iop_module_t *self)
{
  dt_iop_default_init(self);
}

void cleanup(dt_iop_module_t *self)
{
  dt_iop_default_cleanup(self);
}

static void _preset_defaults(dt_iop_module_so_t *self,
                             dt_iop_opticalbloom_params_t *p)
{
  _load_defaults(self->get_introspection_linear(), p);
}

void init_presets(dt_iop_module_so_t *self)
{
  dt_iop_opticalbloom_params_t p;

  _preset_defaults(self, &p);
  p.radius = 1.5f;
  p.strength = 0.35f;
  dt_gui_presets_add_generic(_("subtle glow"), self->op, self->version(),
                             &p, sizeof(p), TRUE, DEVELOP_BLEND_CS_RGB_SCENE);

  _preset_defaults(self, &p);
  p.threshold = 1.0f;
  p.radius = 1.0f;
  p.balance = 0.7f;
  p.strength = 0.6f;
  p.scatter = 0.2f;
  p.tint = 0.2f;
  p.saturation = 1.2f;
  p.halation = 0.6f;
  dt_gui_presets_add_generic(_("warm halation"), self->op, self->version(),
                             &p, sizeof(p), TRUE, DEVELOP_BLEND_CS_RGB_SCENE);

  _preset_defaults(self, &p);
  p.radius = 1.5f;
  p.balance = 0.8f;
  p.anisotropy = 0.8f;
  p.strength = 0.5f;
  p.tint = -0.3f;
  p.saturation = 1.1f;
  dt_gui_presets_add_generic(_("anamorphic streak"), self->op, self->version(),
                             &p, sizeof(p), TRUE, DEVELOP_BLEND_CS_RGB_SCENE);

  _preset_defaults(self, &p);
  p.threshold = 1.0f;
  p.radius = 1.0f;
  p.strength = 0.3f;
  p.effects = DT_OPTICALBLOOM_EFFECTS_STARS;
  p.flare_aperture = DT_OPTICALBLOOM_APERTURE_6;
  p.star_strength = 0.5f;
  p.star_length = 5.0f;
  dt_gui_presets_add_generic(_("diffraction star 6"), self->op, self->version(),
                             &p, sizeof(p), TRUE, DEVELOP_BLEND_CS_RGB_SCENE);
}

void init_pipe(dt_iop_module_t *self,
               dt_dev_pixelpipe_t *pipe,
               dt_dev_pixelpipe_iop_t *piece)
{
  piece->data = calloc(1, sizeof(dt_iop_opticalbloom_data_t));
  if(!piece->data) return;

  dt_iop_opticalbloom_data_t *d = piece->data;
  memcpy(&d->params, self->default_params, sizeof(dt_iop_opticalbloom_params_t));
}

void cleanup_pipe(dt_iop_module_t *self,
                  dt_dev_pixelpipe_t *pipe,
                  dt_dev_pixelpipe_iop_t *piece)
{
  if(!piece) return;
  free(piece->data);
  piece->data = NULL;
}

void commit_params(dt_iop_module_t *self,
                   dt_iop_params_t *p1,
                   dt_dev_pixelpipe_t *pipe,
                   dt_dev_pixelpipe_iop_t *piece)
{
  if(!piece || !piece->data || !p1) return;
  dt_iop_opticalbloom_data_t *d = piece->data;

  memcpy(&d->params, p1, sizeof(dt_iop_opticalbloom_params_t));
  _sanitize_params(self, &d->params);
  const dt_iop_opticalbloom_params_t *const p = &d->params;

  // ghosts are placed about the image center from sources found anywhere in
  // the buffer, which no local tile overlap can cover
  const gboolean trail = _effects_has_trail(p->effects)
                      && p->trail_strength > 0.0f;
  const gboolean flare = _effects_has_flare(p->effects)
                      && p->flare_strength > 0.0f;
  if(flare || trail)
    piece->process_tiling_ready = FALSE;
}

static inline float _soft_knee(const float y, const float t0, const float t1)
{
  if(y <= t0) return 0.0f;
  if(t1 <= t0 || y >= t1) return 1.0f;

  const float x = (y - t0) / (t1 - t0);
  return x * x * (3.0f - 2.0f * x);
}

static inline float _highlight_weight(const float *const in,
                                      const float lum[3],
                                      const float t0,
                                      const float t1)
{
  const float y = lum[0] * in[0] + lum[1] * in[1] + lum[2] * in[2];
  return _soft_knee(y, t0, t1);
}

/* average the weighted highlights of each 2x2 block into the half-resolution
   glow buffer; do not keep a full-resolution copy of the extracted light */
static void _extract_and_downsample(const float *const in,
                                    const int in_width,
                                    const int in_height,
                                    const float lum[3],
                                    const float t0,
                                    const float t1,
                                    float *const out,
                                    const int out_width,
                                    const int out_height)
{
  DT_OMP_FOR()
  for(int py = 0; py < out_height; py++)
  {
    const int y0 = 2 * py;
    const int y1 = MIN(y0 + 2, in_height);

    for(int px = 0; px < out_width; px++)
    {
      const int x0 = 2 * px;
      const int x1 = MIN(x0 + 2, in_width);

      float sum[3] = { 0.0f, 0.0f, 0.0f };
      int n = 0;

      for(int y = y0; y < y1; y++)
      {
        const float *const row = in + (size_t)y * in_width * 4;
        for(int x = x0; x < x1; x++)
        {
          const float *const src = row + (size_t)x * 4;
          const float w = _highlight_weight(src, lum, t0, t1);
          for(int c = 0; c < 3; c++)
            sum[c] += fmaxf(src[c], 0.0f) * w;
          n++;
        }
      }

      const float inv = n > 0 ? 1.0f / (float)n : 0.0f;
      float *const dst = out + ((size_t)py * out_width + px) * 4;
      for(int c = 0; c < 3; c++) dst[c] = sum[c] * inv;
      dst[3] = 1.0f;
    }
  }
}

static void _downsample_2x2(const float *const in,
                            const int in_width,
                            const int in_height,
                            float *const out,
                            const int out_width,
                            const int out_height)
{
  DT_OMP_FOR()
  for(int py = 0; py < out_height; py++)
  {
    const int y0 = 2 * py;
    const int y1 = MIN(y0 + 2, in_height);

    for(int px = 0; px < out_width; px++)
    {
      const int x0 = 2 * px;
      const int x1 = MIN(x0 + 2, in_width);

      float sum[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
      int n = 0;

      for(int y = y0; y < y1; y++)
      {
        const float *const row = in + ((size_t)y * in_width + x0) * 4;
        for(int x = x0; x < x1; x++)
        {
          const float *const src = row + (size_t)(x - x0) * 4;
          for(int c = 0; c < 4; c++) sum[c] += src[c];
          n++;
        }
      }

      const float inv = n > 0 ? 1.0f / (float)n : 0.0f;
      float *const dst = out + ((size_t)py * out_width + px) * 4;
      for(int c = 0; c < 4; c++) dst[c] = sum[c] * inv;
    }
  }
}

static void _blur_4c(float *const buf,
                     const int width,
                     const int height,
                     const float sigma)
{
  if(sigma < 0.1f) return;
  // same helper as the OpenCL path, so both clamp identically
  dt_gaussian_mean_blur(buf, width, height, 4, sigma);
}

static inline void _sample_bilinear_4c(const float *const buf,
                                       const int width,
                                       const int height,
                                       const float x,
                                       const float y,
                                       float out[4])
{
  const float cx = fminf(fmaxf(x, 0.0f), (float)(width - 1));
  const float cy = fminf(fmaxf(y, 0.0f), (float)(height - 1));

  const int x0 = (int)cx;
  const int y0 = (int)cy;
  const int x1 = MIN(x0 + 1, width - 1);
  const int y1 = MIN(y0 + 1, height - 1);

  const float fx = cx - (float)x0;
  const float fy = cy - (float)y0;

  const float *const p00 = buf + ((size_t)y0 * width + x0) * 4;
  const float *const p01 = buf + ((size_t)y0 * width + x1) * 4;
  const float *const p10 = buf + ((size_t)y1 * width + x0) * 4;
  const float *const p11 = buf + ((size_t)y1 * width + x1) * 4;

  for(int c = 0; c < 4; c++)
  {
    const float top = p00[c] + fx * (p01[c] - p00[c]);
    const float bottom = p10[c] + fx * (p11[c] - p10[c]);
    out[c] = top + fy * (bottom - top);
  }
}

/* one-dimensional convolution along an arbitrary direction. sampling is
   local, so the tile overlap only needs the kernel support. used with a
   gaussian kernel for the anisotropic diffusion and with an exponential
   kernel for the diffraction spikes */
static void _convolve_1d_4c_kernel(const float *const in,
                                   float *const out,
                                   const int width,
                                   const int height,
                                   const float *const kernel,
                                   const int taps,
                                   const float step,
                                   const float dx,
                                   const float dy)
{
  const int center = taps / 2;

  DT_OMP_FOR()
  for(int y = 0; y < height; y++)
  {
    for(int x = 0; x < width; x++)
    {
      float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

      for(int k = 0; k < taps; k++)
      {
        const float t = (float)(k - center) * step;
        float s[4];
        _sample_bilinear_4c(in, width, height,
                            (float)x + t * dx,
                            (float)y + t * dy, s);
        const float w = kernel[k];
        for(int c = 0; c < 4; c++) acc[c] += w * s[c];
      }

      float *const dst = out + ((size_t)y * width + x) * 4;
      for(int c = 0; c < 4; c++) dst[c] = acc[c];
    }
  }
}

/* gaussian taps shared by the CPU convolution and the OpenCL kernel uploads */
static gboolean _convolve_1d_geometry(const float sigma,
                                      int *const taps,
                                      float *const step)
{
  if(!taps || !step) return FALSE;
  *taps = 1;
  *step = 0.0f;
  if(!isfinite(sigma) || sigma < 0.1f) return TRUE;

  const float st = fmaxf(1.0f, sigma / 24.0f);
  const float n = ceilf(3.0f * sigma / st);
  if(!isfinite(n) || n < 1.0f || n > 1024.0f) return FALSE;

  *step = st;
  *taps = 2 * (int)n + 1;
  return TRUE;
}

#ifdef HAVE_OPENCL
static int _convolve_1d_taps(const float sigma)
{
  int taps = 1;
  float step = 0.0f;
  return _convolve_1d_geometry(sigma, &taps, &step) ? MAX(taps, 1) : 0;
}
#endif

static float *_convolve_1d_kernel(const float sigma,
                                  int *const taps,
                                  float *const step)
{
  if(!_convolve_1d_geometry(sigma, taps, step)) return NULL;

  float *const kernel = _alloc_floats((size_t)*taps);
  if(!kernel) return NULL;

  if(*taps == 1)
  {
    kernel[0] = 1.0f;
    return kernel;
  }

  float sum = 0.0f;
  for(int k = 0; k < *taps; k++)
  {
    const float t = (float)(k - *taps / 2) * *step;
    const float v = expf(-0.5f * (t * t) / (sigma * sigma));
    kernel[k] = v;
    sum += v;
  }
  if(!(sum > 0.0f) || !isfinite(sum))
  {
    dt_free_align(kernel);
    return NULL;
  }
  for(int k = 0; k < *taps; k++) kernel[k] /= sum;
  return kernel;
}

static gboolean _convolve_1d_4c(const float *const in,
                                float *const out,
                                const int width,
                                const int height,
                                const float sigma,
                                const float dx,
                                const float dy)
{
  if(width <= 0 || height <= 0) return TRUE;
  if(!isfinite(sigma) || sigma < 0.1f)
  {
    memcpy(out, in, (size_t)width * height * 4 * sizeof(float));
    return TRUE;
  }

  int taps = 1;
  float step = 0.0f;
  float *const kernel = _convolve_1d_kernel(sigma, &taps, &step);
  if(!kernel) return FALSE;

  _convolve_1d_4c_kernel(in, out, width, height, kernel, taps, step, dx, dy);

  dt_free_align(kernel);
  return TRUE;
}

/* symmetric diffraction spikes: one convolution per unique axis, each axis
   normalized so that the total star energy matches the extracted highlights */
static gboolean _blur_anisotropic_4c(float *const buf,
                                     const int width,
                                     const int height,
                                     const float sigma,
                                     const float ratio,
                                     const float angle_deg)
{
  if(width <= 0 || height <= 0) return TRUE;
  const float sigma_long = sigma * sqrtf(ratio);
  // keep the short axis wide enough to avoid a one-pixel staircase on the
  // quarter-resolution buffer when the stretch is extreme
  const float sigma_short = fmaxf(sigma / sqrtf(ratio), 0.6f);

  if(sigma_long < 0.1f && sigma_short < 0.1f) return TRUE;

  float *const tmp = _alloc_4c(width, height);
  if(!tmp) return FALSE;

  const float theta = angle_deg * M_PI_F / 180.0f;
  const float ct = cosf(theta);
  const float st = sinf(theta);

  const gboolean ok = _convolve_1d_4c(buf, tmp, width, height, sigma_long, ct, st)
                   && _convolve_1d_4c(tmp, buf, width, height, sigma_short, -st, ct);

  dt_free_align(tmp);
  return ok;
}

/* light trail.
   an exponential trail is smeared along one direction: the highlights are
   extracted on a small work buffer, rotated so the direction runs along its
   rows, scanned with a recursive exponential, blurred across the trail and
   rotated back. the result is added to the image with its own strength, on
   top of the normal two-scale glow, so nothing is replaced by the trail */

static inline void _sample_bilinear_zero_4c(const float *const buf,
                                            const int width,
                                            const int height,
                                            const float x,
                                            const float y,
                                            float out[4])
{
  out[0] = out[1] = out[2] = out[3] = 0.0f;
  const int x0 = (int)floorf(x);
  const int y0 = (int)floorf(y);
  const float fx = x - (float)x0;
  const float fy = y - (float)y0;

  for(int dy = 0; dy < 2; dy++)
    for(int dx = 0; dx < 2; dx++)
    {
      const int xx = x0 + dx;
      const int yy = y0 + dy;
      if(xx < 0 || yy < 0 || xx >= width || yy >= height) continue;
      const float w = (dx ? fx : 1.0f - fx) * (dy ? fy : 1.0f - fy);
      const float *const p = buf + 4 * ((size_t)yy * width + xx);
      for(int c = 0; c < 4; c++) out[c] += w * p[c];
    }
}

/* thresholded extraction into the trail work buffer: each work pixel
   averages factor x factor input pixels, with the threshold applied at full
   resolution so a small light is not averaged below it */
static void _trail_extract(const float *const in,
                           const int width,
                           const int height,
                           float *const out,
                           const int ww,
                           const int wh,
                           const int factor,
                           const float lum[3],
                           const float t0,
                           const float t1)
{
  DT_OMP_FOR()
  for(int j = 0; j < wh; j++)
    for(int i = 0; i < ww; i++)
    {
      float acc[3] = { 0.0f, 0.0f, 0.0f };
      int count = 0;
      for(int y = j * factor; y < MIN((j + 1) * factor, height); y++)
        for(int x = i * factor; x < MIN((i + 1) * factor, width); x++)
        {
          const float *const p = in + 4 * ((size_t)y * width + x);
          const float w = _highlight_weight(p, lum, t0, t1);
          for(int c = 0; c < 3; c++) acc[c] += w * fmaxf(p[c], 0.0f);
          count++;
        }

      float *const o = out + 4 * ((size_t)j * ww + i);
      const float inv = count ? 1.0f / (float)count : 0.0f;
      for(int c = 0; c < 3; c++) o[c] = acc[c] * inv;
      o[3] = 0.0f;
    }
}

static void _trail_rotate(const float *const src,
                          float *const dst,
                          const int ww,
                          const int wh,
                          const int rw,
                          const int rh,
                          const float c,
                          const float s)
{
  const float cx = 0.5f * (float)(ww - 1);
  const float cy = 0.5f * (float)(wh - 1);
  const float rcx = 0.5f * (float)(rw - 1);
  const float rcy = 0.5f * (float)(rh - 1);

  DT_OMP_FOR()
  for(int v = 0; v < rh; v++)
    for(int u = 0; u < rw; u++)
    {
      const float du = (float)u - rcx;
      const float dv = (float)v - rcy;
      float *const o = dst + 4 * ((size_t)v * rw + u);
      _sample_bilinear_zero_4c(src, ww, wh,
                               cx + du * c + dv * s,
                               cy - du * s + dv * c, o);
    }
}

static void _trail_unrotate(const float *const src,
                            float *const dst,
                            const int ww,
                            const int wh,
                            const int rw,
                            const int rh,
                            const float c,
                            const float s)
{
  const float cx = 0.5f * (float)(ww - 1);
  const float cy = 0.5f * (float)(wh - 1);
  const float rcx = 0.5f * (float)(rw - 1);
  const float rcy = 0.5f * (float)(rh - 1);

  DT_OMP_FOR()
  for(int y = 0; y < wh; y++)
    for(int x = 0; x < ww; x++)
    {
      const float dx = (float)x - cx;
      const float dy = (float)y - cy;
      float *const o = dst + 4 * ((size_t)y * ww + x);
      _sample_bilinear_zero_4c(src, rw, rh,
                               rcx + dx * c - dy * s,
                               rcy + dx * s + dy * c, o);
    }
}

/* recursive exponential along the rows. one way keeps the forward pass; both
   ways adds the backward pass and removes the doubly counted centre. `back`
   is scratch of rw x rh pixels, only needed for both ways */
static gboolean _trail_run(float *const buf,
                           float *const back,
                           const int rw,
                           const int rh,
                           const float a[3],
                           const gboolean both_ways)
{
  if(rw <= 0 || rh <= 0) return TRUE;
  if(both_ways && !back) return FALSE;
  float b[3];
  float norm[3];
  for(int c = 0; c < 3; c++)
  {
    b[c] = 1.0f - a[c];
    norm[c] = 1.0f / (1.0f + a[c]);
  }

  DT_OMP_FOR()
  for(int v = 0; v < rh; v++)
  {
    float *const row = buf + (size_t)4 * v * rw;
    float acc[3] = { 0.0f, 0.0f, 0.0f };

    if(!both_ways)
    {
      for(int u = 0; u < rw; u++)
        for(int c = 0; c < 3; c++)
        {
          acc[c] = b[c] * row[4 * u + c] + a[c] * acc[c];
          row[4 * u + c] = acc[c];
        }
      continue;
    }

    float *const brow = back + (size_t)4 * v * rw;
    for(int u = 0; u < rw; u++)
    {
      for(int c = 0; c < 3; c++)
      {
        const float x = row[4 * u + c];
        brow[4 * u + c] = x;
        acc[c] = b[c] * x + a[c] * acc[c];
        row[4 * u + c] = acc[c];
      }
    }

    float bw[3] = { 0.0f, 0.0f, 0.0f };
    for(int u = rw - 1; u >= 0; u--)
      for(int c = 0; c < 3; c++)
      {
        const float x = brow[4 * u + c];
        bw[c] = b[c] * x + a[c] * bw[c];
        row[4 * u + c] = (row[4 * u + c] + bw[c] - b[c] * x) * norm[c];
      }
  }
  return TRUE;
}

/* symmetric diffraction spikes: an exponential about each source along every
   unique axis. this is the same recursive two-sided scan as the light trail,
   with no perpendicular width, on the quarter-resolution wide buffer. the
   rotated buffer is resampled back for each axis and accumulated with 1/axes
   so the total star energy matches the extracted highlights */
static gboolean _stars_generate(const float *const src,
                                float *const stars,
                                const int width,
                                const int height,
                                const int branches,
                                const float angle_deg,
                                const float length_px,
                                const float dispersion)
{
  const int axes = branches / 2;
  if(axes <= 0 || length_px < 1.0f) return TRUE;
  if(width <= 0 || height <= 0) return FALSE;

  const float d = CLAMPF(dispersion, 0.0f, 1.0f);
  const float scale[3] = { 1.0f + 0.5f * d, 1.0f, 1.0f - 0.5f * d };
  float a[3];
  for(int c = 0; c < 3; c++)
  {
    const float tau = fmaxf(1.0f, length_px * scale[c] / 3.0f);
    a[c] = expf(-1.0f / tau);
  }
  const float theta0 = angle_deg * M_PI_F / 180.0f;
  const float angle_step = M_PI_F / (float)axes;
  const float weight = 1.0f / (float)axes;

  int max_rw = 0;
  int max_rh = 0;
  for(int ax = 0; ax < axes; ax++)
  {
    const float theta = theta0 + (float)ax * angle_step;
    int rw = 0;
    int rh = 0;
    if(!_rotated_size(width, height, cosf(theta), sinf(theta), &rw, &rh))
      return FALSE;
    max_rw = MAX(max_rw, rw);
    max_rh = MAX(max_rh, rh);
  }

  float *const rot = _alloc_4c(max_rw, max_rh);
  float *const back = _alloc_4c(max_rw, max_rh);
  float *const tmp = _alloc_4c(width, height);
  if(!rot || !back || !tmp)
  {
    dt_free_align(rot);
    dt_free_align(back);
    dt_free_align(tmp);
    return FALSE;
  }

  memset(stars, 0, (size_t)width * height * 4 * sizeof(float));

  for(int ax = 0; ax < axes; ax++)
  {
    const float theta = theta0 + (float)ax * angle_step;
    const float c = cosf(theta);
    const float s = sinf(theta);
    int rw = 0;
    int rh = 0;
    if(!_rotated_size(width, height, c, s, &rw, &rh))
    {
      dt_free_align(rot);
      dt_free_align(back);
      dt_free_align(tmp);
      return FALSE;
    }

    // the trail rotation maps its rows to image direction (c, -s); negate s
    // so the spike follows the same direction as the old convolution (c, s)
    _trail_rotate(src, rot, width, height, rw, rh, c, -s);
    if(!_trail_run(rot, back, rw, rh, a, TRUE))
    {
      dt_free_align(rot);
      dt_free_align(back);
      dt_free_align(tmp);
      return FALSE;
    }
    _trail_unrotate(rot, tmp, width, height, rw, rh, c, -s);

    DT_OMP_FOR()
    for(size_t k = 0; k < (size_t)width * height * 4; k++)
      stars[k] += weight * tmp[k];
  }

  dt_free_align(rot);
  dt_free_align(back);
  dt_free_align(tmp);
  return TRUE;
}

/* lens ghosts.
   a ghost is the defocused image of a *point source* reflected between lens
   elements: a sharp-edged copy of the aperture shape (disk or polygon), placed
   on the line through the source and the optical center, colored by a
   dedicated hue. blurring the whole highlight map instead gives fog
   and soft blobs, so the few brightest sources are extracted first and each
   ghost is drawn as a sprite.

   the result must not depend on the processing scale (darkroom at any zoom
   level, export), so everything is relative to the ghost size:
   - the sources are searched on a coarse map whose cells are a fixed fraction
     of the image width, so the same sources are found at every scale
   - the ghosts are drawn in a buffer where their radius is never below
     OPTICALBLOOM_FLARE_MIN_RADIUS pixels, and the softness of their edge is
     a fraction of their radius */

#define OPTICALBLOOM_FLARE_MAX_SOURCES 12
G_STATIC_ASSERT(OPTICALBLOOM_CACHED_SOURCES == OPTICALBLOOM_FLARE_MAX_SOURCES);
// must match the $MAX of flare_ghosts in the params
#define OPTICALBLOOM_FLARE_MAX_GHOSTS 5
#define OPTICALBLOOM_FLARE_WIN_MIN 4.0f
#define OPTICALBLOOM_FLARE_WIN_MAX 24.0f
#define OPTICALBLOOM_FLARE_SOURCE_WIN 6.0f
#define OPTICALBLOOM_FLARE_LOCAL_RADIUS 2
#define OPTICALBLOOM_FLARE_MIN_RADIUS 24.0f
#define OPTICALBLOOM_FLARE_MAX_PIXELS 6000000u

typedef struct _flare_source_t
{
  float x, y;        // centroid in source-map coordinates
  float color[3];    // mean scene-linear color of the source
} _flare_source_t;

typedef struct _flare_draw_t
{
  float x, y;        // centroid in flare-buffer coordinates
  float nx, ny;      // normalized full-image centroid, 0..1
  float color[3];
} _flare_draw_t;

static inline int _aperture_blades(const dt_iop_opticalbloom_aperture_t aperture)
{
  return aperture == DT_OPTICALBLOOM_APERTURE_CIRCLE ? 0 : (int)aperture + 3;
}

/* straight aperture edges diffract: an even blade count gives N spikes on
   N/2 axes, an odd count gives 2N spikes because no two edges are parallel;
   a round aperture has no straight edge and no spikes */
static inline int _aperture_branches(const dt_iop_opticalbloom_aperture_t aperture)
{
  const int blades = _aperture_blades(aperture);
  if(blades <= 0) return 0;
  return (blades & 1) ? 2 * blades : blades;
}

static inline float _edge_smooth(const float a, const float b, const float x)
{
  const float t = CLAMPF((x - a) / (b - a), 0.0f, 1.0f);
  return t * t * (3.0f - 2.0f * t);
}

/* mean of box x box blocks, partial blocks at the border are averaged over the
   pixels they actually contain */
static void _downsample_box_4c(const float *const in,
                               const int in_width,
                               const int in_height,
                               const int box,
                               float *const out,
                               const int out_width,
                               const int out_height)
{
  DT_OMP_FOR()
  for(int j = 0; j < out_height; j++)
  {
    const int y0 = j * box;
    const int y1 = MIN(y0 + box, in_height);

    for(int i = 0; i < out_width; i++)
    {
      const int x0 = i * box;
      const int x1 = MIN(x0 + box, in_width);

      float sum[3] = { 0.0f, 0.0f, 0.0f };
      for(int y = y0; y < y1; y++)
        for(int x = x0; x < x1; x++)
        {
          const float *const p = in + ((size_t)y * in_width + x) * 4;
          for(int c = 0; c < 3; c++) sum[c] += p[c];
        }

      const float inv = 1.0f / (float)((x1 - x0) * (y1 - y0));
      float *const o = out + ((size_t)j * out_width + i) * 4;
      for(int c = 0; c < 3; c++) o[c] = sum[c] * inv;
      o[3] = 0.0f;
    }
  }
}

/* successive maxima with a suppression window of `win` cells: returns the
   number of sources found (0 is valid), or -1 if the work buffer cannot be
   allocated */
static int _flare_find_sources(const float *const smap,
                               const int width,
                               const int height,
                               const float lum[3],
                               const float threshold,
                               const float win,
                               _flare_source_t *const src)
{
  if(width <= 0 || height <= 0 || !smap || !src) return 0;
  if((size_t)width > SIZE_MAX / (size_t)height) return -1;
  const size_t n = (size_t)width * (size_t)height;
  float *const y = _alloc_floats(n);
  if(!y) return -1;

  DT_OMP_FOR()
  for(size_t k = 0; k < n; k++)
  {
    const float *const p = smap + 4 * k;
    y[k] = lum[0] * p[0] + lum[1] * p[1] + lum[2] * p[2];
  }

  const int R = (int)ceilf(CLAMPF(win, OPTICALBLOOM_FLARE_WIN_MIN,
                                  OPTICALBLOOM_FLARE_WIN_MAX));
  int count = 0;

  while(count < OPTICALBLOOM_FLARE_MAX_SOURCES)
  {
    size_t best = 0;
    float ymax = 0.0f;
    for(size_t k = 0; k < n; k++)
      if(y[k] > ymax)
      {
        ymax = y[k];
        best = k;
      }
    if(ymax < threshold) break;

    const int bx = (int)(best % width);
    const int by = (int)(best / width);
    // refine on a small disk around the peak: the source, and its ghost,
    // stay anchored to the brightest point instead of sliding toward
    // secondary lights inside the suppression window
    const int LR = OPTICALBLOOM_FLARE_LOCAL_RADIUS;
    float sw = 0.0f, sx = 0.0f, sy = 0.0f;
    float ec[3] = { 0.0f, 0.0f, 0.0f };
    int npx = 0;

    for(int j = MAX(by - LR, 0); j <= MIN(by + LR, height - 1); j++)
      for(int i = MAX(bx - LR, 0); i <= MIN(bx + LR, width - 1); i++)
      {
        if((i - bx) * (i - bx) + (j - by) * (j - by) > LR * LR) continue;
        const size_t k = (size_t)j * width + i;
        const float e = y[k] - threshold;
        if(e > 0.0f)
        {
          sw += e;
          sx += e * i;
          sy += e * j;
          npx++;
          for(int c = 0; c < 3; c++) ec[c] += smap[4 * k + c];
        }
      }

    // suppress the wider neighbourhood so closer lights are ignored
    for(int j = MAX(by - R, 0); j <= MIN(by + R, height - 1); j++)
      for(int i = MAX(bx - R, 0); i <= MIN(bx + R, width - 1); i++)
      {
        if((i - bx) * (i - bx) + (j - by) * (j - by) > R * R) continue;
        y[(size_t)j * width + i] = 0.0f;
      }

    if(sw > 0.0f && npx > 0)
    {
      src[count].x = sx / sw;
      src[count].y = sy / sw;
      for(int c = 0; c < 3; c++) src[count].color[c] = ec[c] / (float)npx;
    }
    else
    {
      // peak exactly at the threshold or no luma excess in the local disk
      src[count].x = (float)bx;
      src[count].y = (float)by;
      for(int c = 0; c < 3; c++) src[count].color[c] = smap[4 * best + c];
    }
    count++;
  }

  dt_free_align(y);
  return count;
}

typedef struct _flare_ghost_t
{
  float gx, gy;   // center in flare-buffer pixels
  float r;        // circumradius
  float peak;     // intensity before the source color
} _flare_ghost_t;

static inline float _flare_ghost_k(const float distance,
                                   const float spread,
                                   const int g)
{
  return -distance * powf(spread, (float)g) * ((g & 1) ? -1.0f : 1.0f);
}

static inline float _flare_ghost_radius(const float radius, const int g)
{
  return radius * (1.0f + 0.35f * (float)g);
}

/* geometry of ghost g of one source; shared by the CPU drawing loop and the
   OpenCL launch parameters so that both place the ghosts identically */
static inline void _flare_ghost(const _flare_draw_t *const src,
                                const int g,
                                const float cx, const float cy,
                                const float radius,
                                const float distance, const float spread,
                                const float cos_axis, const float sin_axis,
                                _flare_ghost_t *const ghost)
{
  const float ox = src->x - cx;
  const float oy = src->y - cy;
  // position along the line source - optical center, as a fraction of the
  // source's distance to the center: distance = 1 is the exact mirror image
  // through the center, 0 the center itself, negative stays on the source
  // side. the first ghost sits exactly at -distance; each next ghost is
  // `spread` times further and on the other side of the center, with no
  // clamp so that a ghost can fall beyond the source. the whole line is
  // then rotated about the optical center by the flare angle
  const float k = _flare_ghost_k(distance, spread, g);
  ghost->gx = cx + k * (ox * cos_axis - oy * sin_axis);
  ghost->gy = cy + k * (ox * sin_axis + oy * cos_axis);
  ghost->r = fmaxf(_flare_ghost_radius(radius, g), 2.0f);
  ghost->peak = 0.2f / (1.0f + 0.5f * (float)g);
}

/* map a hue angle to a fully saturated RGB shade normalized to unit
   luminance, so the ghost keeps the brightness of its source */
static inline void _flare_shade_rgb(const float hue,
                                    const float lum[3],
                                    float out[3])
{
  float h = fmodf(hue, 360.0f);
  if(h < 0.0f) h += 360.0f;
  const float h6 = h / 60.0f;
  const float sector_f = floorf(h6);
  const int sector = ((int)sector_f) % 6;
  const float f = h6 - sector_f;
  float r = 0.0f, g = 0.0f, b = 0.0f;
  switch(sector)
  {
    case 0: r = 1.0f; g = f; break;
    case 1: r = 1.0f - f; g = 1.0f; break;
    case 2: g = 1.0f; b = f; break;
    case 3: g = 1.0f - f; b = 1.0f; break;
    case 4: r = f; b = 1.0f; break;
    default: r = 1.0f; b = 1.0f - f; break;
  }
  const float y = lum[0] * r + lum[1] * g + lum[2] * b;
  if(isfinite(y) && y > 1e-6f)
  {
    out[0] = r / y;
    out[1] = g / y;
    out[2] = b / y;
  }
  else
  {
    out[0] = out[1] = out[2] = 1.0f;
  }
}

/* the ghost color before chroma scaling: source luminance times the ghost's
   hue, graded from one ghost to the next by various shades */
static inline void _flare_ghost_color(const _flare_draw_t *const src,
                                      const int g,
                                      const float shade,
                                      const float shades,
                                      const float lum[3],
                                      float out[3])
{
  float rgb[3];
  _flare_shade_rgb(shade + (float)g * shades, lum, rgb);
  const float y = lum[0] * src->color[0] + lum[1] * src->color[1]
                + lum[2] * src->color[2];
  for(int c = 0; c < 3; c++) out[c] = y * rgb[c];
}

typedef struct _flare_circle_t
{
  float x, y;
  float r;
} _flare_circle_t;

/* drop the weaker sources whose ghost disks would overlap a stronger one.
   draw[] arrives ordered from brightest to faintest, so keeping the first
   source of each overlapping group keeps the strongest. the source cache
   stays unfiltered so a source masked by a large ghost reappears when the
   ghost is made smaller. the test uses normalized full-image positions in
   width units, with the geometric ghost radius, so it gives the same result
   at every zoom level, flare buffer downscale and export scale. */
static int _flare_filter_sources(const dt_iop_opticalbloom_params_t *const p,
                                 _flare_draw_t *const draw,
                                 const int ns,
                                 const float aspect)
{
  if(!p || !draw || ns <= 0) return 0;
  if(!isfinite(aspect) || aspect <= 0.0f) return ns;
  const int n = CLAMP(p->flare_ghosts, 1, OPTICALBLOOM_FLARE_MAX_GHOSTS);
  const float soft = 0.04f + 0.4f * CLAMPF(p->flare_softness, 0.0f, 1.0f);
  const float axis = p->flare_angle * M_PI_F / 180.0f;
  const float cos_axis = cosf(axis);
  const float sin_axis = sinf(axis);
  const float radius = (p->flare_size / 100.0f)
                     * sqrtf(1.0f + aspect * aspect);
  _flare_circle_t kept[OPTICALBLOOM_CACHED_SOURCES * OPTICALBLOOM_FLARE_MAX_GHOSTS];
  int nkept = 0;
  int out = 0;

  for(int s = 0; s < ns; s++)
  {
    const float ox = draw[s].nx - 0.5f;
    const float oy = (draw[s].ny - 0.5f) * aspect;
    _flare_circle_t cand[OPTICALBLOOM_FLARE_MAX_GHOSTS];
    for(int g = 0; g < n; g++)
    {
      const float k = _flare_ghost_k(p->flare_distance, p->flare_spread, g);
      cand[g].x = k * (ox * cos_axis - oy * sin_axis);
      cand[g].y = k * (ox * sin_axis + oy * cos_axis);
      cand[g].r = _flare_ghost_radius(radius, g) * (1.0f + soft);
    }

    gboolean overlap = FALSE;
    for(int g = 0; g < n && !overlap; g++)
      for(int k = 0; k < nkept; k++)
      {
        const float dx = cand[g].x - kept[k].x;
        const float dy = cand[g].y - kept[k].y;
        const float rr = cand[g].r + kept[k].r;
        if(dx * dx + dy * dy < rr * rr)
        {
          overlap = TRUE;
          break;
        }
      }
    if(overlap) continue;

    for(int g = 0; g < n; g++) kept[nkept++] = cand[g];
    draw[out++] = draw[s];
  }
  return out;
}

/* draw sources whose positions are already in flare-buffer pixels */
static void _flare_draw_sources(const _flare_draw_t *const src, const int ns,
                                float *const flare, const int fw, const int fh,
                                const float cx, const float cy,
                                const float radius,
                                const float distance, const float spread,
                                const float axis_angle,
                                const float softness,
                                const int ghosts, const int blades,
                                const float shade, const float shades,
                                const float lum[3])
{
  const float cos_axis = cosf(axis_angle);
  const float sin_axis = sinf(axis_angle);

  memset(flare, 0, (size_t)fw * fh * 4 * sizeof(float));

  const int n = CLAMP(ghosts, 1, OPTICALBLOOM_FLARE_MAX_GHOSTS);
  // half-width of the edge transition, as a fraction of the ghost radius
  const float soft = 0.04f + 0.4f * CLAMPF(softness, 0.0f, 1.0f);

  for(int s = 0; s < ns; s++)
  {
    for(int g = 0; g < n; g++)
    {
      _flare_ghost_t ghost;
      _flare_ghost(&src[s], g, cx, cy, radius, distance, spread,
                   cos_axis, sin_axis, &ghost);
      const float gx = ghost.gx;
      const float gy = ghost.gy;
      const float r = ghost.r;
      const float peak = ghost.peak;
      float color[3];
      _flare_ghost_color(&src[s], g, shade, shades, lum, color);

      const int R = (int)ceilf(r * (1.0f + soft) + 2.0f);
      const int j0 = MAX((int)gy - R, 0), j1 = MIN((int)gy + R, fh - 1);
      const int i0 = MAX((int)gx - R, 0), i1 = MIN((int)gx + R, fw - 1);
      // the transition never gets thinner than a pixel
      const float ew = fmaxf(soft * r, 1.0f);
      const float edge_size = fmaxf(r - ew, 0.0f);

      DT_OMP_FOR()
      for(int j = j0; j <= j1; j++)
      {
        for(int i = i0; i <= i1; i++)
        {
          const float dx = i - gx;
          const float dy = j - gy;
          float d = sqrtf(dx * dx + dy * dy);
          if(blades >= 3)
          {
            // polygonal distance, circumradius r; the blades are fixed in the
            // lens, so every ghost keeps the same orientation in the image
            const float sec = 2.0f * M_PI_F / (float)blades;
            const float a = fmodf(atan2f(dy, dx) + 4.0f * M_PI_F, sec) - 0.5f * sec;
            d *= cosf(a) / cosf(0.5f * sec);
          }

          float *const o = flare + ((size_t)j * fw + i) * 4;
          const float rho = d / r;
          const float edge = 1.0f - _edge_smooth(edge_size, r + ew, d);
          const float body = 0.55f + 0.45f * rho * rho;   // darker center
          const float a = peak * edge * body;
          for(int c = 0; c < 3; c++) o[c] += color[c] * a;
        }
      }
    }
  }
}

static inline void _tint_color(const float tint,
                               const float lum[3],
                               float out[3])
{
  out[0] = out[1] = out[2] = 1.0f;

  if(tint > 0.0f)
  {
    out[1] = 1.0f - 0.35f * tint;
    out[2] = 1.0f - 0.60f * tint;
  }
  else if(tint < 0.0f)
  {
    const float t = -tint;
    out[0] = 1.0f - 0.25f * t;
    out[1] = 1.0f - 0.10f * t;
  }

  const float y = lum[0] * out[0] + lum[1] * out[1] + lum[2] * out[2];
  if(y > 1e-6f)
    for(int c = 0; c < 3; c++) out[c] /= y;
}

static inline void _halation_color(const float lum[3], float out[3])
{
  out[0] = 1.0f;
  out[1] = 0.25f;
  out[2] = 0.10f;

  const float y = lum[0] * out[0] + lum[1] * out[1] + lum[2] * out[2];
  if(y > 1e-6f)
    for(int c = 0; c < 3; c++) out[c] /= y;
}

/* move the chroma of a drawn buffer toward gray (0) or away from it (> 1)
   while keeping its luminance; applied to the ghosts and the stars only, the
   glow has its own saturation control */
static void _saturate_4c(float *const buf, const size_t n,
                         const float lum[3], const float saturation)
{
  if(fabsf(saturation - 1.0f) < 1e-6f) return;

  DT_OMP_FOR()
  for(size_t k = 0; k < n; k++)
  {
    float *const p = buf + 4 * k;
    const float y = lum[0] * p[0] + lum[1] * p[1] + lum[2] * p[2];
    for(int c = 0; c < 3; c++)
      p[c] = fmaxf(y + saturation * (p[c] - y), 0.0f);
  }
}

/* chroma and tint of a glow contribution: shared by the halo, the ghost
   and the trail */
static inline void _colorize_glow(float rgb[3],
                                  const float lum[3],
                                  const float saturation,
                                  const float tint_rgb[3])
{
  const float y = lum[0] * rgb[0] + lum[1] * rgb[1] + lum[2] * rgb[2];
  for(int c = 0; c < 3; c++)
  {
    const float h = (y + saturation * (rgb[c] - y)) * tint_rgb[c];
    rgb[c] = h < 0.0f ? 0.0f : h;
  }
}

static void _process_pointwise(dt_dev_pixelpipe_iop_t *piece,
                               const void *const ivoid,
                               void *const ovoid,
                               const dt_iop_roi_t *const roi_in,
                               const dt_iop_roi_t *const roi_out,
                               const float lum[3],
                               const float t0,
                               const float t1,
                               const float add)
{
  const size_t ch = piece->colors;
  const int in_width = roi_in->width;
  const int out_width = roi_out->width;
  const int ox = roi_out->x - roi_in->x;
  const int oy = roi_out->y - roi_in->y;

  DT_OMP_FOR()
  for(int j = 0; j < roi_out->height; j++)
  {
    const float *in = (const float *)ivoid
                      + (size_t)ch * ((size_t)in_width * (size_t)(j + oy)
                                      + (size_t)ox);
    float *out = (float *)ovoid + (size_t)ch * out_width * j;

    for(int i = 0; i < roi_out->width; i++)
    {
      const float w = _highlight_weight(in, lum, t0, t1);

      if(w <= 0.0f)
      {
        copy_pixel(out, in);
      }
      else
      {
        for(int c = 0; c < 3; c++)
        {
          const float e = fmaxf(in[c], 0.0f) * w;
          const float v = in[c] + add * e;
          out[c] = v < 0.0f ? 0.0f : v;
        }
        out[3] = in[3];
      }

      in += ch;
      out += ch;
    }
  }
}

/* full image size of this module's input, in pixels at the roi scale.
   piece->buf_in already contains upstream geometry (crop, rotation) and is
   expressed at scale 1; roi->scale converts it to processing pixels.
   piece->iwidth/iheight are the pipe input buffer and piece->iscale belongs
   to that input, so neither is used here */
static inline void _image_size(const dt_dev_pixelpipe_iop_t *piece,
                               const dt_iop_roi_t *roi,
                               float *w,
                               float *h)
{
  *w = (float)piece->buf_in.width * roi->scale;
  *h = (float)piece->buf_in.height * roi->scale;
}

static inline float _diag_px(const dt_dev_pixelpipe_iop_t *piece,
                             const dt_iop_roi_t *roi)
{
  float w, h;
  _image_size(piece, roi, &w, &h);
  return sqrtf(w * w + h * h);
}

static inline float _aniso_ratio(const float anisotropy)
{
  return powf(16.0f, anisotropy);
}

/* generalized-Gaussian-inspired shape control on the two existing Gaussian
   scales. balance 0 is a single Gaussian; increasing it puts more weight in
   a compact near core and a longer wide tail, while the standard deviations
   are scaled so the mixture keeps the variance of radius_px. */
static inline float _near_weight(const float balance)
{
  const float t = CLAMPF(balance, 0.0f, 1.0f);
  const float s = t * t * (3.0f - 2.0f * t);
  return 0.5f * s;
}

static inline float _wide_weight(const float balance)
{
  return 1.0f - _near_weight(balance);
}

static inline float _spread_scale(const float balance)
{
  const float wn = _near_weight(balance);
  const float ww = 1.0f - wn;
  return 1.0f / sqrtf(fmaxf(ww + wn * 0.0625f, 1e-6f));
}

static float _radius_px(const dt_iop_opticalbloom_params_t *p,
                        const dt_dev_pixelpipe_iop_t *piece,
                        const dt_iop_roi_t *roi)
{
  return (p->radius / 100.0f) * _diag_px(piece, roi);
}

static float _star_length_px(const dt_iop_opticalbloom_params_t *p,
                             const dt_dev_pixelpipe_iop_t *piece,
                             const dt_iop_roi_t *roi)
{
  return (p->star_length / 100.0f) * _diag_px(piece, roi);
}

/* shared by process() and tiling_callback() so that the declared overlap
   cannot drift from the ghost actually generated */
static inline float _flare_radius_px(const dt_iop_opticalbloom_params_t *p,
                                     const dt_dev_pixelpipe_iop_t *piece,
                                     const dt_iop_roi_t *roi)
{
  return (p->flare_size / 100.0f) * _diag_px(piece, roi);
}

/* cell of the source map, in input pixels (even, at least 4): about 1/320 of
   the image width at every scale, so that the same sources are found in the
   darkroom and in the export */
static int _flare_source_cell(const dt_dev_pixelpipe_iop_t *piece,
                              const dt_iop_roi_t *roi)
{
  float width, height;
  _image_size(piece, roi, &width, &height);
  if(!isfinite(width) || width <= 0.0f) return 4;
  const float cells = roundf(width / 640.0f);
  if(!isfinite(cells) || cells <= 1.0f) return 4;
  const int half = (int)fminf(cells, (float)(INT_MAX / 2 - 1));
  return MAX(2 * half, 4);
}

/* downscale of the flare buffer: the largest one (1, 2 or 4) that keeps the
   ghost radius at OPTICALBLOOM_FLARE_MIN_RADIUS pixels or more, raised if the
   buffer would exceed OPTICALBLOOM_FLARE_MAX_PIXELS */
static int _flare_buffer_ds(const float radius_px, const dt_iop_roi_t *roi)
{
  int ds = radius_px >= 4.0f * OPTICALBLOOM_FLARE_MIN_RADIUS ? 4
         : radius_px >= 2.0f * OPTICALBLOOM_FLARE_MIN_RADIUS ? 2 : 1;
  const double pixels = (double)roi->width * (double)roi->height;
  while(ds < 4
        && pixels / ((double)ds * (double)ds) > (double)OPTICALBLOOM_FLARE_MAX_PIXELS)
    ds *= 2;
  return ds;
}

/* optical center in flare-buffer coordinates; pixel i of a buffer downscaled
   by ds is centered at input index ds * i + (ds - 1) / 2 */
static void _flare_geometry(const dt_dev_pixelpipe_iop_t *piece,
                            const dt_iop_roi_t *roi,
                            const int ds,
                            float *cx,
                            float *cy)
{
  const float off = 0.5f * (float)(ds - 1);
  float width, height;
  _image_size(piece, roi, &width, &height);

  *cx = (0.5f * width - roi->x - off) / (float)ds;
  *cy = (0.5f * height - roi->y - off) / (float)ds;
}

/* the trail is computed on a small work buffer whose long edge is about
   1024 px of the image at the current scale: low-frequency by nature, and
   bounded whatever the image size */
#define OPTICALBLOOM_TRAIL_WORK_SIZE 1024.0f

static int _trail_factor(const dt_dev_pixelpipe_iop_t *piece,
                         const dt_iop_roi_t *roi)
{
  float w, h;
  _image_size(piece, roi, &w, &h);
  if(!isfinite(w) || !isfinite(h)) return 1;
  const float factor = ceilf(fmaxf(w, h) / OPTICALBLOOM_TRAIL_WORK_SIZE);
  if(!isfinite(factor) || factor <= 1.0f) return 1;
  if(factor >= (float)INT_MAX) return INT_MAX;
  return (int)factor;
}

/* extent in pixels at the roi scale needed around the output for the glow
   blur and the diffraction stars; shared by tiling_callback() and
   modify_roi_in() so the two margins cannot drift */
static float _spread_support_px(const dt_iop_opticalbloom_params_t *p,
                                const dt_dev_pixelpipe_iop_t *piece,
                                const dt_iop_roi_t *roi)
{
  float halo_support = 0.0f;
  if(p->strength > 0.0f)
  {
    const float radius_px = _radius_px(p, piece, roi);
    const float ratio = _aniso_ratio(p->anisotropy);
    halo_support = fmaxf(5.0f, 3.0f * sqrtf(ratio)) * radius_px
                 * _spread_scale(p->balance);
  }
  float star_support = 0.0f;
  const float star_px = _star_length_px(p, piece, roi);
  if(_effects_has_stars(p->effects)
     && _aperture_branches(p->flare_aperture) > 0
     && p->star_strength > 0.0f
     && star_px >= 4.0f)
    star_support = 4.0f * ceilf(star_px * 0.25f);
  return fmaxf(halo_support, star_support);
}

/* lights outside the visible crop still diffuse into it: request the spread
   support, the trail length and the split offset around the output */
void modify_roi_in(dt_iop_module_t *self,
                   dt_dev_pixelpipe_iop_t *piece,
                   const dt_iop_roi_t *const roi_out,
                   dt_iop_roi_t *roi_in)
{
  if(!roi_in || !roi_out) return;
  *roi_in = *roi_out;
  if(!piece || !piece->data || !_roi_dims_valid(roi_out)) return;
  const dt_iop_opticalbloom_data_t *const d = piece->data;
  const dt_iop_opticalbloom_params_t *const p = &d->params;

  const float diag = _diag_px(piece, roi_out);
  if(!isfinite(diag)) return;
  float pad_f = _spread_support_px(p, piece, roi_out);
  const gboolean trail_on = _effects_has_trail(p->effects)
                         && p->trail_strength > 0.0f;
  if(trail_on)
  {
    const float tau = (p->trail_length / 100.0f) * diag;
    const float sigma = (p->trail_width / 100.0f) * diag;
    pad_f = fmaxf(pad_f, 3.0f * tau + 3.0f * sigma);
  }
  const gboolean split_on = p->split_mode != DT_OPTICALBLOOM_SPLIT_OFF
                         && p->split > 1e-6f
                         && (p->strength > 0.0f || trail_on);
  if(split_on)
    pad_f += (p->split / 100.0f) * diag;
  if(!isfinite(pad_f) || pad_f <= 0.0f) return;

  const float pad_c = fminf(pad_f, (float)INT_MAX / 4.0f);
  const int pad = (int)ceilf(pad_c) + 8;
  float img_wf, img_hf;
  _image_size(piece, roi_out, &img_wf, &img_hf);
  if(!isfinite(img_wf) || !isfinite(img_hf)) return;
  const int64_t img_w = img_wf > 0.0f
                      ? (img_wf >= (float)INT_MAX ? (int64_t)INT_MAX
                                                  : (int64_t)roundf(img_wf))
                      : 0;
  const int64_t img_h = img_hf > 0.0f
                      ? (img_hf >= (float)INT_MAX ? (int64_t)INT_MAX
                                                  : (int64_t)roundf(img_hf))
                      : 0;
  const int64_t out_x0 = roi_out->x;
  const int64_t out_y0 = roi_out->y;
  const int64_t out_x1 = out_x0 + roi_out->width;
  const int64_t out_y1 = out_y0 + roi_out->height;
  const int64_t x0 = MAX(out_x0 - (int64_t)pad, (int64_t)0);
  const int64_t y0 = MAX(out_y0 - (int64_t)pad, (int64_t)0);
  const int64_t x1 = MAX(MIN(out_x1 + (int64_t)pad, img_w), out_x1);
  const int64_t y1 = MAX(MIN(out_y1 + (int64_t)pad, img_h), out_y1);
  if(x1 <= x0 || y1 <= y0) return;
  roi_in->x = (int)x0;
  roi_in->y = (int)y0;
  roi_in->width = (int)(x1 - x0);
  roi_in->height = (int)(y1 - y0);
}

static dt_hash_t _flare_mask_form_hash(dt_hash_t hash,
                                       const dt_develop_t *dev,
                                       const dt_mask_id_t formid)
{
  dt_masks_form_t *form = dt_masks_get_from_id(dev, formid);
  if(!form) return hash;
  hash = dt_hash(hash, &form->type, sizeof(form->type));
  hash = dt_hash(hash, &form->formid, sizeof(form->formid));
  hash = dt_hash(hash, &form->version, sizeof(form->version));
  hash = dt_hash(hash, &form->source, sizeof(float) * 3);
  for(const GList *points = form->points; points; points = g_list_next(points))
  {
    if(form->type & DT_MASKS_GROUP)
    {
      const dt_masks_point_group_t *grpt = points->data;
      dt_masks_form_t *child = dt_masks_get_from_id(dev, grpt->formid);
      if(child)
      {
        hash = dt_hash(hash, &grpt->state, sizeof(grpt->state));
        hash = dt_hash(hash, &grpt->opacity, sizeof(grpt->opacity));
        hash = _flare_mask_form_hash(hash, dev, grpt->formid);
      }
    }
    else if(form->functions)
      hash = dt_hash(hash, points->data, form->functions->point_struct_size);
  }
  return hash;
}

/* the source map only depends on the upstream image and on the parameters
   that select/group the sources, not on the ghost drawing controls. the
   upstream state is hashed from history params because snapshot pipelines
   render from history items while their module->params stay at defaults */
static dt_hash_t _flare_source_hash(dt_iop_module_t *self,
                                    const dt_iop_opticalbloom_params_t *p,
                                    const float lum[3],
                                    const float grey)
{
  dt_hash_t h = DT_INITHASH;
  dt_pthread_mutex_lock(&self->dev->history_mutex);
  GList *history = self->dev->history;
  const int history_end = self->dev->history_end;
  for(int k = 0; k < history_end && history; k++, history = g_list_next(history))
  {
    const dt_dev_history_item_t *hist = history->data;
    if(!hist || !hist->module || hist->iop_order >= self->iop_order) continue;
    const char *op = hist->op_name[0] ? hist->op_name
                                      : (hist->module->so ? hist->module->so->op : "");
    h = dt_hash(h, op, strlen(op));
    h = dt_hash(h, &hist->enabled, sizeof(hist->enabled));
    h = dt_hash(h, &hist->iop_order, sizeof(hist->iop_order));
    h = dt_hash(h, &hist->multi_priority, sizeof(hist->multi_priority));
    const int params_size = hist->module->params_size;
    h = dt_hash(h, &params_size, sizeof(params_size));
    if(hist->params && params_size > 0)
      h = dt_hash(h, hist->params, (size_t)params_size);
    if(hist->blend_params)
    {
      h = dt_hash(h, hist->blend_params, sizeof(*hist->blend_params));
      if(hist->blend_params->mask_mode > DEVELOP_MASK_ENABLED)
        h = _flare_mask_form_hash(h, self->dev,
                                  hist->blend_params->mask_id);
    }
  }
  dt_pthread_mutex_unlock(&self->dev->history_mutex);
  h = dt_hash(h, &self->dev->image_storage.id,
              sizeof(self->dev->image_storage.id));
  h = dt_hash(h, &p->threshold, sizeof(float));
  h = dt_hash(h, &grey, sizeof(float));
  return dt_hash(h, lum, 3 * sizeof(float));
}

enum
{
  _FLARE_CACHE_MISS = -2,
  _FLARE_CACHE_WAIT = -1,
};

/* look up the shared whole-image source map for the current source state.
   returns the cached source count, _FLARE_CACHE_WAIT when a live canvas must
   wait for the preview to publish, or _FLARE_CACHE_MISS when the local map
   has to be built. */
static int _flare_cached_draw(dt_iop_module_t *self,
                              dt_dev_pixelpipe_iop_t *piece,
                              const dt_iop_opticalbloom_params_t *p,
                              const dt_iop_roi_t *roi,
                              const int ds,
                              const float lum[3], const float grey,
                              _flare_draw_t draw[OPTICALBLOOM_CACHED_SOURCES])
{
  if(!self || !self->dev || !piece || !piece->pipe || !p || !roi || !draw)
    return _FLARE_CACHE_MISS;
  dt_iop_opticalbloom_gui_data_t *g = self->gui_data;
  dt_iop_opticalbloom_global_data_t *gd = self->global_data;
  float img_w, img_h;
  _image_size(piece, roi, &img_w, &img_h);
  const gboolean cache_ok = gd && isfinite(img_w) && isfinite(img_h)
                         && img_w > 0.0f && img_h > 0.0f;
  if(!cache_ok) return _FLARE_CACHE_MISS;
  const gboolean is_image = dt_pipe_is_image(piece->pipe);
  const gboolean is_preview = dt_pipe_is_preview(piece->pipe);
  const gboolean is_canvas = dt_pipe_is_canvas(piece->pipe) && !is_image;
  const gboolean is_snapshot = is_image && self->dev->snapshot_id != -1;
  const gboolean gui = self->dev->gui_attached && g;
  const gboolean whole_image = roi->x == 0 && roi->y == 0
    && (float)roi->width >= 0.98f * img_w
    && (float)roi->height >= 0.98f * img_h;
  const gboolean publish_preview = gui && is_preview && whole_image;
  const gboolean publish_full = gui && dt_pipe_is_full(piece->pipe)
                             && !is_image && whole_image;
  const gboolean can_publish = publish_preview || publish_full;
  const gboolean wants_cache = can_publish || (is_canvas && gui) || is_snapshot;
  if(!wants_cache) return _FLARE_CACHE_MISS;

  const dt_hash_t source_hash = _flare_source_hash(self, p, lum, grey);
  _opticalbloom_cached_source_t cached[OPTICALBLOOM_CACHED_SOURCES];
  int cached_ns = -1;
  dt_pthread_mutex_lock(&gd->flare_lock);
  if(gd->flare_hash == source_hash && gd->flare_ns >= 0)
  {
    cached_ns = CLAMP(gd->flare_ns, 0, OPTICALBLOOM_CACHED_SOURCES);
    for(int s = 0; s < cached_ns; s++) cached[s] = gd->flare_src[s];
  }
  dt_pthread_mutex_unlock(&gd->flare_lock);

  if(cached_ns >= 0)
  {
    dt_print(DT_DEBUG_PIPE,
             "[opticalbloom] using %d cached flare sources\n", cached_ns);
    const float off = 0.5f * (float)(ds - 1);
    for(int s = 0; s < cached_ns; s++)
    {
      draw[s].x = (cached[s].x * img_w - roi->x - off) / (float)ds;
      draw[s].y = (cached[s].y * img_h - roi->y - off) / (float)ds;
      draw[s].nx = cached[s].x;
      draw[s].ny = cached[s].y;
      for(int c = 0; c < 3; c++) draw[s].color[c] = cached[s].color[c];
    }
    return cached_ns;
  }

  // the live canvas must not draw a second, locally detected flare map
  // before the whole-image map is published: wait for the preview callback
  if(gui && is_canvas)
  {
    dt_print(DT_DEBUG_PIPE,
             "[opticalbloom] waiting for cached flare sources\n");
    return _FLARE_CACHE_WAIT;
  }
  return _FLARE_CACHE_MISS;
}

/* publish the preview-pipe source map and return the ghosts to draw, in
   flare-buffer pixels. the cached map wins on the canvas pipes so that the
   ghosts do not move when the view is zoomed or panned; otherwise the local
   sources are used as they are. shared by process() and process_cl() */
static int _flare_prepare_draw(dt_iop_module_t *self,
                               dt_dev_pixelpipe_iop_t *piece,
                               const dt_iop_opticalbloom_params_t *p,
                               const dt_iop_roi_t *roi,
                               const _flare_source_t *src, const int ns,
                               const int cell, const int ds,
                               const float lum[3], const float grey,
                               _flare_draw_t draw[OPTICALBLOOM_CACHED_SOURCES])
{
  if(!self || !self->dev || !piece || !piece->pipe || !p || !roi || !draw)
    return 0;
  dt_iop_opticalbloom_gui_data_t *g = self->gui_data;
  dt_iop_opticalbloom_global_data_t *gd = self->global_data;
  const int safe_ns = src ? CLAMP(ns, 0, OPTICALBLOOM_CACHED_SOURCES) : 0;
  float img_w, img_h;
  _image_size(piece, roi, &img_w, &img_h);
  const gboolean cache_ok = gd && isfinite(img_w) && isfinite(img_h)
                         && img_w > 0.0f && img_h > 0.0f;
  const gboolean is_image = dt_pipe_is_image(piece->pipe);
  const gboolean is_preview = dt_pipe_is_preview(piece->pipe);
  const gboolean is_canvas = dt_pipe_is_canvas(piece->pipe) && !is_image;
  const gboolean is_snapshot = is_image && self->dev->snapshot_id != -1;
  const gboolean gui = self->dev->gui_attached && g;
  const gboolean whole_image = cache_ok && roi->x == 0 && roi->y == 0
    && (float)roi->width >= 0.98f * img_w
    && (float)roi->height >= 0.98f * img_h;
  const gboolean publish_preview = cache_ok && gui && is_preview && whole_image;
  const gboolean publish_full = cache_ok && gui && dt_pipe_is_full(piece->pipe)
                             && !is_image && whole_image;
  const gboolean can_publish = publish_preview || publish_full;
  const gboolean wants_cache = cache_ok && (can_publish
    || (is_canvas && gui) || is_snapshot);
  const dt_hash_t source_hash = wants_cache
    ? _flare_source_hash(self, p, lum, grey) : DT_INVALID_HASH;

  if(can_publish)
  {
    // keep the first full-image map for a given source state: all pipes then
    // reconstruct exactly the same ghost positions
    gboolean published = FALSE;
    dt_pthread_mutex_lock(&gd->flare_lock);
    if(gd->flare_hash != source_hash)
    {
      gd->flare_ns = safe_ns;
      for(int s = 0; s < safe_ns; s++)
      {
        gd->flare_src[s].x =
          CLAMPF((roi->x + (src[s].x + 0.5f) * (float)cell) / img_w,
                 0.0f, 1.0f);
        gd->flare_src[s].y =
          CLAMPF((roi->y + (src[s].y + 0.5f) * (float)cell) / img_h,
                 0.0f, 1.0f);
        for(int c = 0; c < 3; c++)
          gd->flare_src[s].color[c] = src[s].color[c];
      }
      gd->flare_hash = source_hash;
      published = TRUE;
    }
    dt_pthread_mutex_unlock(&gd->flare_lock);
    if(published)
    {
      dt_print(DT_DEBUG_PIPE,
               "[opticalbloom] cached %d flare sources from the %s pipe\n",
               safe_ns, is_preview ? "preview" : "full");
      if(is_preview)
      {
        dt_iop_gui_enter_critical_section(self);
        g->flare_cache_updated = TRUE;
        dt_iop_gui_leave_critical_section(self);
      }
    }
  }

  const int cached_ns = _flare_cached_draw(self, piece, p, roi, ds, lum, grey, draw);
  if(cached_ns >= 0) return cached_ns;
  if(cached_ns == _FLARE_CACHE_WAIT) return 0;

  dt_print(DT_DEBUG_PIPE,
           "[opticalbloom] using %d local flare sources\n", safe_ns);
  const float cell_f = (float)cell / (float)ds;
  for(int s = 0; s < safe_ns; s++)
  {
    draw[s].x = (src[s].x + 0.5f) * cell_f - 0.5f;
    draw[s].y = (src[s].y + 0.5f) * cell_f - 0.5f;
    draw[s].nx = (isfinite(img_w) && img_w > 0.0f)
               ? CLAMPF((roi->x + (src[s].x + 0.5f) * (float)cell) / img_w,
                        0.0f, 1.0f)
               : 0.5f;
    draw[s].ny = (isfinite(img_h) && img_h > 0.0f)
               ? CLAMPF((roi->y + (src[s].y + 0.5f) * (float)cell) / img_h,
                        0.0f, 1.0f)
               : 0.5f;
    for(int c = 0; c < 3; c++) draw[s].color[c] = src[s].color[c];
  }
  return safe_ns;
}

void process(dt_iop_module_t *self,
             dt_dev_pixelpipe_iop_t *piece,
             const void *const ivoid,
             void *const ovoid,
             const dt_iop_roi_t *const roi_in,
             const dt_iop_roi_t *const roi_out)
{
  if(!self || !piece || !roi_in || !roi_out || !ivoid || !ovoid) return;
  if(!_roi_contains(roi_in, roi_out)) return;
  if(!dt_iop_have_required_input_format(4 /*we need full-color pixels*/,
                                        self,
                                        piece->colors,
                                        ivoid,
                                        ovoid,
                                        roi_in,
                                        roi_out))
    return;

  const dt_iop_opticalbloom_data_t *d = piece->data;
  if(!d || !piece->pipe)
  {
    dt_iop_copy_image_roi((float *)ovoid, (const float *)ivoid,
                          piece->colors, roi_in, roi_out);
    return;
  }
  const dt_iop_opticalbloom_params_t *p = &d->params;

  const gboolean stars_effect = _effects_has_stars(p->effects);
  const gboolean flare_effect = _effects_has_flare(p->effects);
  const int branches = stars_effect ? _aperture_branches(p->flare_aperture) : 0;
  const float star_length_px = _star_length_px(p, piece, roi_in);
  // the stars are convolved on the quarter-resolution wide buffer
  const float star_length_q = star_length_px * 0.25f;
  const gboolean do_stars = stars_effect && branches > 0
                         && p->star_strength > 0.0f
                         && star_length_q >= 1.0f;
  const gboolean do_flare = flare_effect && p->flare_strength > 0.0f;
  const gboolean do_trail = _effects_has_trail(p->effects)
                         && p->trail_strength > 0.0f;

  if(p->strength <= 0.0f && p->scatter <= 0.0f && !do_stars && !do_flare
     && !do_trail)
  {
    dt_iop_copy_image_roi((float *)ovoid, (const float *)ivoid,
                          piece->colors, roi_in, roi_out);
    return;
  }

  const dt_iop_order_iccprofile_info_t *profile =
    dt_ioppr_get_pipe_work_profile_info(piece->pipe);

  float lum[3] = { 0.2627f, 0.6780f, 0.0593f }; // linear Rec2020 fallback
  float grey = 0.18f;
  if(profile)
  {
    for(int c = 0; c < 3; c++) lum[c] = profile->matrix_in[1][c];
    if(profile->grey > 0.0f) grey = profile->grey;
  }

  const float t0 = grey * exp2f(p->threshold);
  const float t1 = t0 * exp2f(OPTICALBLOOM_KNEE_EV);
  const int blades = _aperture_blades(p->flare_aperture);
  const float radius_px = _radius_px(p, piece, roi_in);
  const gboolean do_halo = p->strength > 0.0f && radius_px >= 1.0f;

  const float flare_radius_px = _flare_radius_px(p, piece, roi_in);
  const int flare_ds = _flare_buffer_ds(flare_radius_px, roi_in);
  const int flare_cell = _flare_source_cell(piece, roi_in);
  float flare_cx;
  float flare_cy;
  _flare_geometry(piece, roi_in, flare_ds, &flare_cx, &flare_cy);

  _flare_draw_t flare_draw[OPTICALBLOOM_CACHED_SOURCES];
  int flare_draw_ns = 0;
  gboolean flare_need_map = FALSE;
  if(do_flare)
  {
    const int cached = _flare_cached_draw(self, piece, p, roi_in, flare_ds,
                                          lum, grey, flare_draw);
    if(cached >= 0) flare_draw_ns = cached;
    else if(cached == _FLARE_CACHE_MISS) flare_need_map = TRUE;
  }

  if(!do_halo && !do_stars && !do_flare && !do_trail)
  {
    const float add = p->strength - p->scatter;
    if(fabsf(add) < 1e-6f)
      dt_iop_copy_image_roi((float *)ovoid, (const float *)ivoid,
                            piece->colors, roi_in, roi_out);
    else
      _process_pointwise(piece, ivoid, ovoid, roi_in, roi_out,
                         lum, t0, t1, add);
    return;
  }

  const int pw0 = _ceil_div_pos(roi_in->width, 2);
  const int ph0 = _ceil_div_pos(roi_in->height, 2);
  const int pw1 = _ceil_div_pos(pw0, 2);
  const int ph1 = _ceil_div_pos(ph0, 2);
  // the ghosts are drawn at their own resolution, from a coarse source map
  const int flare_w = _ceil_div_pos(roi_in->width, flare_ds);
  const int flare_h = _ceil_div_pos(roi_in->height, flare_ds);
  const int cell_near = flare_cell / 2;
  const int smap_w = _ceil_div_pos(pw0, cell_near);
  const int smap_h = _ceil_div_pos(ph0, cell_near);
  if(pw0 < 1 || ph0 < 1 || pw1 < 1 || ph1 < 1
     || flare_w < 1 || flare_h < 1 || smap_w < 1 || smap_h < 1)
  {
    dt_iop_copy_image_roi((float *)ovoid, (const float *)ivoid,
                          piece->colors, roi_in, roi_out);
    return;
  }

  float *const near = _alloc_4c(pw0, ph0);
  float *const wide = _alloc_4c(pw1, ph1);
  float *const stars = do_stars ? _alloc_4c(pw1, ph1) : NULL;
  float *const flare = do_flare ? _alloc_4c(flare_w, flare_h) : NULL;
  float *const smap = do_flare && flare_need_map ? _alloc_4c(smap_w, smap_h) : NULL;

  if(!near || !wide || (do_stars && !stars)
     || (do_flare && (!flare || (flare_need_map && !smap))))
  {
    dt_free_align(near);
    dt_free_align(wide);
    dt_free_align(stars);
    dt_free_align(flare);
    dt_free_align(smap);
    dt_iop_set_module_trouble_message(self, _("out of memory"),
                                      _("not enough memory to allocate the bloom buffers"),
                                      NULL);
    dt_iop_copy_image_roi((float *)ovoid, (const float *)ivoid,
                          piece->colors, roi_in, roi_out);
    return;
  }

  _extract_and_downsample((const float *)ivoid, roi_in->width, roi_in->height,
                          lum, t0, t1, near, pw0, ph0);
  _downsample_2x2(near, pw0, ph0, wide, pw1, ph1);

  if(do_stars
     && !_stars_generate(wide, stars, pw1, ph1, branches,
                         p->star_angle, star_length_q, p->star_dispersion))
  {
    dt_free_align(near);
    dt_free_align(wide);
    dt_free_align(stars);
    dt_free_align(flare);
    dt_free_align(smap);
    dt_iop_set_module_trouble_message(self, _("out of memory"),
                                      _("not enough memory to generate the diffraction stars"),
                                      NULL);
    dt_iop_copy_image_roi((float *)ovoid, (const float *)ivoid,
                          piece->colors, roi_in, roi_out);
    return;
  }

  if(do_flare)
  {
    if(flare_need_map)
    {
      _downsample_box_4c((const float *)ivoid, roi_in->width, roi_in->height,
                         flare_cell, smap, smap_w, smap_h);
      _flare_source_t flare_src[OPTICALBLOOM_FLARE_MAX_SOURCES];
      const int flare_ns = _flare_find_sources(smap, smap_w, smap_h,
                                               lum, t0,
                                               OPTICALBLOOM_FLARE_SOURCE_WIN,
                                               flare_src);
      if(flare_ns < 0)
      {
        dt_free_align(near);
        dt_free_align(wide);
        dt_free_align(stars);
        dt_free_align(flare);
        dt_free_align(smap);
        dt_iop_set_module_trouble_message(self, _("out of memory"),
                                          _("not enough memory to find the flare sources"),
                                          NULL);
        dt_iop_copy_image_roi((float *)ovoid, (const float *)ivoid,
                              piece->colors, roi_in, roi_out);
        return;
      }

      flare_draw_ns = _flare_prepare_draw(self, piece, p, roi_in,
                                          flare_src, flare_ns,
                                          flare_cell, flare_ds,
                                          lum, grey, flare_draw);
    }

    const float flare_radius = flare_radius_px / (float)flare_ds;
    const float aspect = piece->buf_in.width > 0 && piece->buf_in.height > 0
                       ? (float)piece->buf_in.height / (float)piece->buf_in.width
                       : 1.0f;
    const int draw_ns = _flare_filter_sources(p, flare_draw, flare_draw_ns, aspect);
    _flare_draw_sources(flare_draw, draw_ns, flare, flare_w, flare_h,
                        flare_cx, flare_cy, flare_radius,
                        p->flare_distance, p->flare_spread,
                        p->flare_angle * M_PI_F / 180.0f,
                        p->flare_softness, p->flare_ghosts,
                        blades, p->flare_shade, p->flare_shades, lum);
  }

  if(do_stars)
    _saturate_4c(stars, (size_t)pw1 * ph1, lum, p->flare_saturation);
  if(do_flare)
    _saturate_4c(flare, (size_t)flare_w * flare_h, lum, p->flare_saturation);

  if(do_halo)
  {
    gboolean near_ok;
    gboolean wide_ok;
    const float spread_scale = _spread_scale(p->balance);

    if(p->anisotropy > 0.001f)
    {
      const float ratio = _aniso_ratio(p->anisotropy);
      near_ok = _blur_anisotropic_4c(near, pw0, ph0,
                                     radius_px * 0.125f * spread_scale,
                                     ratio, p->angle);
      wide_ok = _blur_anisotropic_4c(wide, pw1, ph1,
                                     radius_px * 0.25f * spread_scale,
                                     ratio, p->angle);
    }
    else
    {
      near_ok = wide_ok = TRUE;
      _blur_4c(near, pw0, ph0, radius_px * 0.125f * spread_scale);
      _blur_4c(wide, pw1, ph1, radius_px * 0.25f * spread_scale);
    }

    if(!near_ok || !wide_ok)
    {
      dt_free_align(near);
      dt_free_align(wide);
      dt_free_align(stars);
      dt_free_align(flare);
      dt_free_align(smap);
      dt_iop_set_module_trouble_message(self, _("out of memory"),
                                        _("not enough memory to blur the bloom buffers"),
                                        NULL);
      dt_iop_copy_image_roi((float *)ovoid, (const float *)ivoid,
                            piece->colors, roi_in, roi_out);
      return;
    }
  }

  const gboolean trail_both = p->trail_mode == DT_OPTICALBLOOM_TRAIL_BOTH;
  int trail_factor = 1;
  int trail_w = 0;
  int trail_h = 0;
  float *trail = NULL;
  if(do_trail)
  {
    trail_factor = _trail_factor(piece, roi_in);
    trail_w = _ceil_div_pos(roi_in->width, trail_factor);
    trail_h = _ceil_div_pos(roi_in->height, trail_factor);
    const float diag_px = _diag_px(piece, roi_in);
    const float tau = (p->trail_length / 100.0f) * diag_px / (float)trail_factor;
    const float sigma = (p->trail_width / 100.0f) * diag_px / (float)trail_factor;
    const float theta = p->trail_angle * M_PI_F / 180.0f;
    const float ct = cosf(theta);
    const float st = sinf(theta);
    int rw = 0;
    int rh = 0;
    float *trot = NULL;
    float *ttmp = NULL;
    float *tback = NULL;

    gboolean trail_ok = isfinite(diag_px) && trail_w >= 1 && trail_h >= 1
                     && _rotated_size(trail_w, trail_h, ct, st, &rw, &rh);
    if(trail_ok)
    {
      const float a_scalar = expf(-1.0f / fmaxf(tau, 1e-3f));
      const float a[3] = { a_scalar, a_scalar, a_scalar };
      trail = _alloc_4c(trail_w, trail_h);
      trot = _alloc_4c(rw, rh);
      ttmp = _alloc_4c(rw, rh);
      tback = trail_both ? _alloc_4c(rw, rh) : NULL;
      trail_ok = trail && trot && ttmp && (!trail_both || tback);
      if(trail_ok)
      {
        _trail_extract((const float *)ivoid, roi_in->width, roi_in->height,
                       trail, trail_w, trail_h, trail_factor, lum, t0, t1);
        _trail_rotate(trail, trot, trail_w, trail_h, rw, rh, ct, st);
        trail_ok = _trail_run(trot, tback, rw, rh, a, trail_both);
        if(trail_ok)
          trail_ok = _convolve_1d_4c(trot, ttmp, rw, rh, sigma, 0.0f, 1.0f);
        if(trail_ok)
          _trail_unrotate(ttmp, trail, trail_w, trail_h, rw, rh, ct, st);
      }
    }

    dt_free_align(trot);
    dt_free_align(ttmp);
    dt_free_align(tback);

    if(!trail_ok)
    {
      dt_free_align(trail);
      dt_free_align(near);
      dt_free_align(wide);
      dt_free_align(stars);
      dt_free_align(flare);
      dt_free_align(smap);
      dt_iop_set_module_trouble_message(self, _("out of memory"),
                                        _("not enough memory to generate the trail"),
                                        NULL);
      dt_iop_copy_image_roi((float *)ovoid, (const float *)ivoid,
                            piece->colors, roi_in, roi_out);
      return;
    }
  }

  const int ox = roi_out->x - roi_in->x;
  const int oy = roi_out->y - roi_in->y;
  const int in_width = roi_in->width;
  const int out_width = roi_out->width;
  const float near_weight = _near_weight(p->balance);
  const float wide_weight = _wide_weight(p->balance);
  const float strength = p->strength;
  const float scatter = p->scatter;
  const float star_strength = p->star_strength;
  const float flare_strength = p->flare_strength;
  const float trail_strength = p->trail_strength;
  const float flare_off = 0.5f * (float)(flare_ds - 1);
  const float flare_inv = 1.0f / (float)flare_ds;
  const float saturation = p->saturation;
  const float halation = p->halation;
  const gboolean colorize = fabsf(p->tint) > 1e-6f
                         || fabsf(saturation - 1.0f) > 1e-6f;

  float tint_rgb[3];
  _tint_color(p->tint, lum, tint_rgb);

  float halation_rgb[3];
  _halation_color(lum, halation_rgb);

  const gboolean do_split = p->split_mode != DT_OPTICALBLOOM_SPLIT_OFF
                         && p->split > 1e-6f && (do_halo || do_trail);
  const float split_diag = _diag_px(piece, roi_in);
  const float split_px = (p->split / 100.0f) * split_diag;
  const float split_theta = p->split_angle * M_PI_F / 180.0f;
  const float split_dx = p->split_mode == DT_OPTICALBLOOM_SPLIT_DIRECTION
                       ? split_px * cosf(split_theta) : 0.0f;
  const float split_dy = p->split_mode == DT_OPTICALBLOOM_SPLIT_DIRECTION
                       ? split_px * sinf(split_theta) : 0.0f;
  float split_img_w, split_img_h;
  _image_size(piece, roi_in, &split_img_w, &split_img_h);
  const float split_cx = 0.5f * split_img_w - (float)roi_in->x;
  const float split_cy = 0.5f * split_img_h - (float)roi_in->y;

  DT_OMP_FOR()
  for(int j = 0; j < roi_out->height; j++)
  {
    const float *in = (const float *)ivoid
                      + (size_t)4 * ((size_t)in_width * (size_t)(j + oy)
                                     + (size_t)ox);
    float *out = (float *)ovoid + (size_t)4 * out_width * j;

    const float y_rel = (float)(j + oy);
    const float v0 = (y_rel - 0.5f) * 0.5f;
    const float v1 = (y_rel - 1.5f) * 0.25f;
    const float vf = (y_rel - flare_off) * flare_inv;
    const float tv = do_trail
                   ? ((float)y_rel + 0.5f) / (float)trail_factor - 0.5f
                   : 0.0f;

    for(int i = 0; i < roi_out->width; i++)
    {
      const float x_rel = (float)(i + ox);
      // 2x2 and 4x4 averages are centered at full-res index 0.5 and 1.5,
      // hence the different half-pixel offsets in the two sampling grids
      const float u0 = (x_rel - 0.5f) * 0.5f;
      const float u1 = (x_rel - 1.5f) * 0.25f;
      const float uf = (x_rel - flare_off) * flare_inv;

      const float weight = _highlight_weight(in, lum, t0, t1);

      float e[3];
      for(int c = 0; c < 3; c++)
        e[c] = fmaxf(in[c], 0.0f) * weight;

      float sdx = 0.0f;
      float sdy = 0.0f;
      if(do_split)
      {
        if(p->split_mode == DT_OPTICALBLOOM_SPLIT_DIRECTION)
        {
          sdx = split_dx;
          sdy = split_dy;
        }
        else
        {
          const float rx = x_rel - split_cx;
          const float ry = y_rel - split_cy;
          const float len = sqrtf(rx * rx + ry * ry);
          if(len > 1e-3f)
          {
            sdx = split_px * rx / len;
            sdy = split_px * ry / len;
          }
        }
      }

      float near_px[3] = { 0.0f, 0.0f, 0.0f };
      float wide_px[3] = { 0.0f, 0.0f, 0.0f };
      float halo[3];
      if(do_halo)
      {
        if(do_split)
        {
          float nc[4], nr[4], nb[4];
          float wc[4], wr[4], wb[4];
          // sampling at -offset moves the drawn channel to +offset
          _sample_bilinear_4c(near, pw0, ph0, u0, v0, nc);
          _sample_bilinear_4c(near, pw0, ph0,
                              u0 - sdx * 0.5f, v0 - sdy * 0.5f, nr);
          _sample_bilinear_4c(near, pw0, ph0,
                              u0 + sdx * 0.5f, v0 + sdy * 0.5f, nb);
          _sample_bilinear_4c(wide, pw1, ph1, u1, v1, wc);
          _sample_bilinear_4c(wide, pw1, ph1,
                              u1 - sdx * 0.25f, v1 - sdy * 0.25f, wr);
          _sample_bilinear_4c(wide, pw1, ph1,
                              u1 + sdx * 0.25f, v1 + sdy * 0.25f, wb);
          near_px[0] = nr[0]; near_px[1] = nc[1]; near_px[2] = nb[2];
          wide_px[0] = wr[0]; wide_px[1] = wc[1]; wide_px[2] = wb[2];
        }
        else
        {
          float n[4];
          float w[4];
          _sample_bilinear_4c(near, pw0, ph0, u0, v0, n);
          _sample_bilinear_4c(wide, pw1, ph1, u1, v1, w);
          for(int c = 0; c < 3; c++)
          {
            near_px[c] = n[c];
            wide_px[c] = w[c];
          }
        }
        for(int c = 0; c < 3; c++)
          halo[c] = near_weight * near_px[c] + wide_weight * wide_px[c];
      }
      else
      {
        for(int c = 0; c < 3; c++) halo[c] = e[c];
      }

      if(colorize)
        _colorize_glow(halo, lum, saturation, tint_rgb);

      if(halation > 0.0f)
      {
        if(do_halo)
        {
          // film halation is chromatic: red spreads through the wider scale
          // more strongly, blue stays tighter
          static const float hal_spread_bias[3] = { 0.25f, 0.0f, -0.25f };
          for(int c = 0; c < 3; c++)
          {
            const float hw_c = CLAMPF(wide_weight + hal_spread_bias[c], 0.0f, 1.0f);
            const float hraw = (1.0f - hw_c) * near_px[c] + hw_c * wide_px[c];
            // quadratic up to 2.0, then linear: the red scatter comes from
            // the brightest highlights rather than from the whole glow
            halo[c] += halation * halation_rgb[c] * hraw * fminf(hraw, 2.0f);
          }
        }
        else
        {
          const float yh = lum[0] * halo[0] + lum[1] * halo[1] + lum[2] * halo[2];
          const float hw = halation * yh * fminf(yh, 2.0f);
          for(int c = 0; c < 3; c++)
            halo[c] += hw * halation_rgb[c];
        }
      }

      float star[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
      if(do_stars)
        _sample_bilinear_4c(stars, pw1, ph1, u1, v1, star);

      float ghost[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
      if(do_flare)
      {
        _sample_bilinear_4c(flare, flare_w, flare_h, uf, vf, ghost);
        if(colorize)
          _colorize_glow(ghost, lum, saturation, tint_rgb);
      }

      float trail_px[3] = { 0.0f, 0.0f, 0.0f };
      if(do_trail)
      {
        const float tu = ((float)x_rel + 0.5f) / (float)trail_factor - 0.5f;
        if(do_split)
        {
          float tc[4], tr[4], tb[4];
          const float tx = sdx / (float)trail_factor;
          const float ty = sdy / (float)trail_factor;
          _sample_bilinear_4c(trail, trail_w, trail_h, tu, tv, tc);
          _sample_bilinear_4c(trail, trail_w, trail_h, tu - tx, tv - ty, tr);
          _sample_bilinear_4c(trail, trail_w, trail_h, tu + tx, tv + ty, tb);
          trail_px[0] = tr[0];
          trail_px[1] = tc[1];
          trail_px[2] = tb[2];
        }
        else
        {
          float t4[4];
          _sample_bilinear_4c(trail, trail_w, trail_h, tu, tv, t4);
          for(int c = 0; c < 3; c++) trail_px[c] = t4[c];
        }
        if(colorize)
          _colorize_glow(trail_px, lum, saturation, tint_rgb);
        if(halation > 0.0f)
        {
          const float yt = lum[0] * trail_px[0] + lum[1] * trail_px[1]
                         + lum[2] * trail_px[2];
          const float hw = halation * yt * fminf(yt, 2.0f);
          for(int c = 0; c < 3; c++)
            trail_px[c] += hw * halation_rgb[c];
        }
      }

      for(int c = 0; c < 3; c++)
      {
        const float v = in[c] - scatter * e[c] + strength * halo[c]
                        + (do_stars ? star_strength * star[c] : 0.0f)
                        + (do_flare ? flare_strength * ghost[c] : 0.0f)
                        + (do_trail ? trail_strength * trail_px[c] : 0.0f);
        out[c] = v < 0.0f ? 0.0f : v;
      }
      out[3] = in[3];

      in += 4;
      out += 4;
    }
  }

  dt_free_align(near);
  dt_free_align(wide);
  dt_free_align(stars);
  dt_free_align(flare);
  dt_free_align(smap);
  dt_free_align(trail);
}

#ifdef HAVE_OPENCL
/* upload a 1D kernel and convolve src into dst along (dx, dy) */
static cl_int _convolve_1d_cl_kernel(const int devid,
                                     const int kernel_id,
                                     const cl_mem src,
                                     const cl_mem dst,
                                     const int w,
                                     const int h,
                                     const float *const kernel,
                                     const int taps,
                                     const float step,
                                     const float dx,
                                     const float dy,
                                     const cl_mem dev_kernel)
{
  cl_int err = dt_opencl_write_buffer_to_device(devid, (void *)kernel, dev_kernel,
                                                0, (size_t)taps * sizeof(float),
                                                CL_TRUE);
  if(err != CL_SUCCESS) return err;

  return dt_opencl_enqueue_kernel_2d_args(devid, kernel_id, w, h,
           CLARG(src), CLARG(dst), CLARGINT(w), CLARGINT(h),
           CLARG(dev_kernel), CLARGINT(taps), CLARGFLOAT(step),
           CLARGFLOAT(dx), CLARGFLOAT(dy));
}

static cl_int _convolve_1d_cl(const int devid,
                              const int kernel_id,
                              const cl_mem src,
                              const cl_mem dst,
                              const int w,
                              const int h,
                              const float sigma,
                              const float dx,
                              const float dy,
                              const cl_mem dev_kernel)
{
  if(w <= 0 || h <= 0) return CL_SUCCESS;
  if(!isfinite(sigma) || sigma < 0.1f)
  {
    // the CPU path copies the buffer below that sigma; one tap does the same
    const float one = 1.0f;
    return _convolve_1d_cl_kernel(devid, kernel_id, src, dst, w, h,
                                  &one, 1, 0.0f, dx, dy, dev_kernel);
  }

  int taps = 1;
  float step = 0.0f;
  float *const kernel = _convolve_1d_kernel(sigma, &taps, &step);
  if(!kernel) return DT_OPENCL_SYSMEM_ALLOCATION;

  const cl_int err = _convolve_1d_cl_kernel(devid, kernel_id, src, dst, w, h,
                                            kernel, taps, step, dx, dy, dev_kernel);
  dt_free_align(kernel);
  return err;
}

static cl_int _copy_roi_cl(const dt_iop_opticalbloom_global_data_t *const gd,
                           const int devid,
                           const cl_mem src,
                           const cl_mem dst,
                           const dt_iop_roi_t *const roi_in,
                           const dt_iop_roi_t *const roi_out)
{
  return dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_copy,
           roi_out->width, roi_out->height,
           CLARG(src), CLARG(dst),
           CLARGINT(roi_out->width), CLARGINT(roi_out->height),
           CLARGINT(roi_out->x - roi_in->x),
           CLARGINT(roi_out->y - roi_in->y));
}

static cl_mem _alloc_dev_4c(const int devid, const int w, const int h)
{
  size_t bytes = 0;
  if(!_bytes_4c(w, h, &bytes)) return NULL;
  return dt_opencl_alloc_device_buffer(devid, bytes);
}

int process_cl(dt_iop_module_t *self,
               dt_dev_pixelpipe_iop_t *piece,
               cl_mem dev_in,
               cl_mem dev_out,
               const dt_iop_roi_t *const roi_in,
               const dt_iop_roi_t *const roi_out)
{
  if(!self || !piece || !piece->pipe || !roi_in || !roi_out
     || !dev_in || !dev_out)
    return DT_OPENCL_PROCESS_CL;
  const dt_iop_opticalbloom_data_t *const d = piece->data;
  const dt_iop_opticalbloom_global_data_t *const gd = self->global_data;
  if(!d || !gd) return DT_OPENCL_PROCESS_CL;
  const dt_iop_opticalbloom_params_t *const p = &d->params;

  if(piece->colors != 4) return DT_OPENCL_PROCESS_CL;
  if(!_roi_contains(roi_in, roi_out)) return CL_SUCCESS;

  const int devid = piece->pipe->devid;
  const int in_w = roi_in->width;
  const int in_h = roi_in->height;
  const int out_w = roi_out->width;
  const int out_h = roi_out->height;
  const int ox = roi_out->x - roi_in->x;
  const int oy = roi_out->y - roi_in->y;

  const gboolean stars_effect = _effects_has_stars(p->effects);
  const gboolean flare_effect = _effects_has_flare(p->effects);
  const int branches = stars_effect ? _aperture_branches(p->flare_aperture) : 0;
  const float star_length_px = _star_length_px(p, piece, roi_in);
  const float star_length_q = star_length_px * 0.25f;
  const gboolean do_stars = stars_effect && branches > 0
                         && p->star_strength > 0.0f
                         && star_length_q >= 1.0f;
  const gboolean do_flare = flare_effect && p->flare_strength > 0.0f;
  const gboolean do_trail = _effects_has_trail(p->effects)
                         && p->trail_strength > 0.0f;
  const gboolean trail_both = p->trail_mode == DT_OPTICALBLOOM_TRAIL_BOTH;

  if(p->strength <= 0.0f && p->scatter <= 0.0f && !do_stars && !do_flare
     && !do_trail)
    return _copy_roi_cl(gd, devid, dev_in, dev_out, roi_in, roi_out);

  const dt_iop_order_iccprofile_info_t *profile =
    dt_ioppr_get_pipe_work_profile_info(piece->pipe);

  float lum[3] = { 0.2627f, 0.6780f, 0.0593f }; // linear Rec2020 fallback
  float grey = 0.18f;
  if(profile)
  {
    for(int c = 0; c < 3; c++) lum[c] = profile->matrix_in[1][c];
    if(profile->grey > 0.0f) grey = profile->grey;
  }

  const float t0 = grey * exp2f(p->threshold);
  const float t1 = t0 * exp2f(OPTICALBLOOM_KNEE_EV);
  const int blades = _aperture_blades(p->flare_aperture);
  const float radius_px = _radius_px(p, piece, roi_in);
  const float ratio = _aniso_ratio(p->anisotropy);
  const gboolean do_halo = p->strength > 0.0f && radius_px >= 1.0f;

  const float flare_radius_px = _flare_radius_px(p, piece, roi_in);
  const int flare_ds = _flare_buffer_ds(flare_radius_px, roi_in);
  const int flare_cell = _flare_source_cell(piece, roi_in);
  float flare_cx;
  float flare_cy;
  _flare_geometry(piece, roi_in, flare_ds, &flare_cx, &flare_cy);

  _flare_draw_t flare_draw[OPTICALBLOOM_CACHED_SOURCES];
  int flare_draw_ns = 0;
  gboolean flare_need_map = FALSE;
  if(do_flare)
  {
    const int cached = _flare_cached_draw(self, piece, p, roi_in, flare_ds,
                                          lum, grey, flare_draw);
    if(cached >= 0) flare_draw_ns = cached;
    else if(cached == _FLARE_CACHE_MISS) flare_need_map = TRUE;
  }

  if(!do_halo && !do_stars && !do_flare && !do_trail)
  {
    const float add = p->strength - p->scatter;
    if(fabsf(add) < 1e-6f)
      return _copy_roi_cl(gd, devid, dev_in, dev_out, roi_in, roi_out);

    return dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_pointwise,
             out_w, out_h,
             CLARG(dev_in), CLARG(dev_out),
             CLARGINT(in_w), CLARGINT(in_h), CLARGINT(out_w), CLARGINT(out_h),
             CLARGINT(ox), CLARGINT(oy),
             CLARGFLOAT(lum[0]), CLARGFLOAT(lum[1]), CLARGFLOAT(lum[2]),
             CLARGFLOAT(t0), CLARGFLOAT(t1), CLARGFLOAT(add));
  }

  const int pw0 = _ceil_div_pos(in_w, 2);
  const int ph0 = _ceil_div_pos(in_h, 2);
  const int pw1 = _ceil_div_pos(pw0, 2);
  const int ph1 = _ceil_div_pos(ph0, 2);
  const int flare_w = _ceil_div_pos(in_w, flare_ds);
  const int flare_h = _ceil_div_pos(in_h, flare_ds);
  const int cell_near = flare_cell / 2;
  const int smap_w = _ceil_div_pos(pw0, cell_near);
  const int smap_h = _ceil_div_pos(ph0, cell_near);
  if(pw0 < 1 || ph0 < 1 || pw1 < 1 || ph1 < 1
     || flare_w < 1 || flare_h < 1 || smap_w < 1 || smap_h < 1)
    return DT_OPENCL_PROCESS_CL;
  const gboolean aniso = do_halo && p->anisotropy > 0.001f;

  const int trail_factor = _trail_factor(piece, roi_in);
  const int trail_w = do_trail ? _ceil_div_pos(in_w, trail_factor) : 0;
  const int trail_h = do_trail ? _ceil_div_pos(in_h, trail_factor) : 0;
  const float trail_diag = _diag_px(piece, roi_in);
  const float trail_tau = (p->trail_length / 100.0f) * trail_diag / (float)trail_factor;
  const float trail_sigma = (p->trail_width / 100.0f) * trail_diag / (float)trail_factor;
  const float trail_theta = p->trail_angle * M_PI_F / 180.0f;
  const float trail_ct = cosf(trail_theta);
  const float trail_st = sinf(trail_theta);
  int trail_rw = 0;
  int trail_rh = 0;
  if(do_trail && (!isfinite(trail_diag) || trail_w < 1 || trail_h < 1
                  || !_rotated_size(trail_w, trail_h, trail_ct, trail_st,
                                    &trail_rw, &trail_rh)))
    return DT_OPENCL_PROCESS_CL;

  cl_int err = CL_SUCCESS;
  cl_mem dev_near = NULL, dev_wide = NULL, dev_stars = NULL, dev_tmp = NULL;
  cl_mem dev_flare = NULL, dev_smap = NULL, dev_kernel = NULL;
  cl_mem dev_ttrail = NULL, dev_trot = NULL, dev_ttmp = NULL, dev_tback = NULL;
  cl_mem dev_srot = NULL, dev_sback = NULL;
  float *host_smap = NULL;

  int star_max_rw = 0;
  int star_max_rh = 0;
  if(do_stars)
  {
    const int axes = branches / 2;
    if(axes <= 0) return DT_OPENCL_PROCESS_CL;
    const float theta0 = p->star_angle * M_PI_F / 180.0f;
    const float angle_step = M_PI_F / (float)axes;
    for(int ax = 0; ax < axes; ax++)
    {
      const float theta = theta0 + (float)ax * angle_step;
      int rw = 0;
      int rh = 0;
      if(!_rotated_size(pw1, ph1, cosf(theta), sinf(theta), &rw, &rh))
        return DT_OPENCL_PROCESS_CL;
      star_max_rw = MAX(star_max_rw, rw);
      star_max_rh = MAX(star_max_rh, rh);
    }
    if(star_max_rw < 1 || star_max_rh < 1)
      return DT_OPENCL_PROCESS_CL;
  }

  size_t near_bytes = 0;
  size_t smap_bytes = 0;
  if(!_bytes_4c(pw0, ph0, &near_bytes)
     || (do_flare && flare_need_map
         && !_bytes_4c(smap_w, smap_h, &smap_bytes)))
  {
    err = CL_MEM_OBJECT_ALLOCATION_FAILURE;
    goto cleanup;
  }
  dev_near = dt_opencl_alloc_device_buffer(devid, near_bytes);
  dev_wide = _alloc_dev_4c(devid, pw1, ph1);
  if(do_stars)
  {
    dev_stars = _alloc_dev_4c(devid, pw1, ph1);
    dev_srot = _alloc_dev_4c(devid, star_max_rw, star_max_rh);
    dev_sback = _alloc_dev_4c(devid, star_max_rw, star_max_rh);
  }
  if(do_flare)
  {
    dev_flare = _alloc_dev_4c(devid, flare_w, flare_h);
    if(flare_need_map)
      dev_smap = dt_opencl_alloc_device_buffer(devid, smap_bytes);
  }
  if(do_stars || aniso)
    dev_tmp = dt_opencl_alloc_device_buffer(devid, near_bytes);
  if(do_trail)
  {
    dev_ttrail = _alloc_dev_4c(devid, trail_w, trail_h);
    dev_trot = _alloc_dev_4c(devid, trail_rw, trail_rh);
    dev_ttmp = _alloc_dev_4c(devid, trail_rw, trail_rh);
    if(trail_both)
      dev_tback = _alloc_dev_4c(devid, trail_rw, trail_rh);
  }

  if(!dev_near || !dev_wide || (do_stars && (!dev_stars || !dev_srot || !dev_sback))
     || (do_flare && (!dev_flare || (flare_need_map && !dev_smap)))
     || ((do_stars || aniso) && !dev_tmp)
     || (do_trail && (!dev_ttrail || !dev_trot || !dev_ttmp
                      || (trail_both && !dev_tback))))
  {
    err = CL_MEM_OBJECT_ALLOCATION_FAILURE;
    goto cleanup;
  }

  if(aniso || do_trail)
  {
    int max_taps = 1;
    if(aniso)
    {
      const float sqrt_ratio = sqrtf(ratio);
      const float spread_scale = _spread_scale(p->balance);
      const float sigma_long = 0.25f * radius_px * sqrt_ratio * spread_scale;
      const float sigma_short = fmaxf(0.25f * radius_px * spread_scale / sqrt_ratio, 0.6f);
      max_taps = MAX(max_taps, _convolve_1d_taps(sigma_long));
      max_taps = MAX(max_taps, _convolve_1d_taps(sigma_short));
    }
    if(do_trail)
      max_taps = MAX(max_taps, _convolve_1d_taps(trail_sigma));
    max_taps = MAX(max_taps, 1);
    dev_kernel = dt_opencl_alloc_device_buffer(devid, (size_t)max_taps * sizeof(float));
    if(!dev_kernel) { err = CL_MEM_OBJECT_ALLOCATION_FAILURE; goto cleanup; }
  }

  err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_extract, pw0, ph0,
          CLARG(dev_in), CLARG(dev_near),
          CLARGINT(in_w), CLARGINT(in_h), CLARGINT(pw0), CLARGINT(ph0),
          CLARGFLOAT(lum[0]), CLARGFLOAT(lum[1]), CLARGFLOAT(lum[2]),
          CLARGFLOAT(t0), CLARGFLOAT(t1));
  if(err != CL_SUCCESS) goto cleanup;

  err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_downsample2, pw1, ph1,
          CLARG(dev_near), CLARG(dev_wide),
          CLARGINT(pw0), CLARGINT(ph0), CLARGINT(pw1), CLARGINT(ph1));
  if(err != CL_SUCCESS) goto cleanup;

  if(do_flare)
  {
    if(flare_need_map)
    {
      err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_box, smap_w, smap_h,
              CLARG(dev_in), CLARG(dev_smap),
              CLARGINT(in_w), CLARGINT(in_h), CLARGINT(smap_w), CLARGINT(smap_h),
              CLARGINT(flare_cell));
      if(err != CL_SUCCESS) goto cleanup;

      host_smap = _alloc_4c(smap_w, smap_h);
      if(!host_smap) { err = DT_OPENCL_SYSMEM_ALLOCATION; goto cleanup; }

      err = dt_opencl_read_buffer_from_device(devid, host_smap, dev_smap, 0,
              smap_bytes, CL_TRUE);
      if(err != CL_SUCCESS) goto cleanup;

      // the sources and the draw list stay on the CPU: the map is small, and it
      // keeps the preview-pipe cache identical to the CPU path
      _flare_source_t src[OPTICALBLOOM_FLARE_MAX_SOURCES];
      const int ns = _flare_find_sources(host_smap, smap_w, smap_h, lum, t0,
                                         OPTICALBLOOM_FLARE_SOURCE_WIN, src);
      if(ns < 0) { err = DT_OPENCL_SYSMEM_ALLOCATION; goto cleanup; }

      flare_draw_ns = _flare_prepare_draw(self, piece, p, roi_in, src, ns,
                                          flare_cell, flare_ds, lum, grey, flare_draw);
    }

    const float aspect = piece->buf_in.width > 0 && piece->buf_in.height > 0
                       ? (float)piece->buf_in.height / (float)piece->buf_in.width
                       : 1.0f;
    const int draw_ns = _flare_filter_sources(p, flare_draw, flare_draw_ns, aspect);

    const int n = CLAMP(p->flare_ghosts, 1, OPTICALBLOOM_FLARE_MAX_GHOSTS);
    const float soft = 0.04f + 0.4f * CLAMPF(p->flare_softness, 0.0f, 1.0f);
    const float axis = p->flare_angle * M_PI_F / 180.0f;
    const float cos_axis = cosf(axis);
    const float sin_axis = sinf(axis);
    const float fradius = flare_radius_px / (float)flare_ds;

    const size_t flare_pixels = (size_t)flare_w * (size_t)flare_h;
    const cl_ulong flare_pixels_arg = (cl_ulong)flare_pixels;
    err = dt_opencl_enqueue_kernel_1d_args(devid, gd->kernel_clear,
            flare_pixels,
            CLARG(dev_flare), CLARG(flare_pixels_arg));
    if(err != CL_SUCCESS) goto cleanup;

    for(int s = 0; s < draw_ns; s++)
    {
      for(int g = 0; g < n; g++)
      {
        _flare_ghost_t ghost;
        _flare_ghost(&flare_draw[s], g, flare_cx, flare_cy, fradius,
                     p->flare_distance, p->flare_spread,
                     cos_axis, sin_axis, &ghost);

        const int R = (int)ceilf(ghost.r * (1.0f + soft) + 2.0f);
        const int j0 = MAX((int)ghost.gy - R, 0);
        const int j1 = MIN((int)ghost.gy + R, flare_h - 1);
        const int i0 = MAX((int)ghost.gx - R, 0);
        const int i1 = MIN((int)ghost.gx + R, flare_w - 1);
        if(i1 < i0 || j1 < j0) continue;
        const int bw = i1 - i0 + 1;
        const int bh = j1 - j0 + 1;
        float color[3];
        _flare_ghost_color(&flare_draw[s], g, p->flare_shade, p->flare_shades,
                           lum, color);

        err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_flare_add, bw, bh,
                CLARG(dev_flare),
                CLARGINT(flare_w), CLARGINT(flare_h),
                CLARGINT(i0), CLARGINT(j0), CLARGINT(bw), CLARGINT(bh),
                CLARGFLOAT(ghost.gx), CLARGFLOAT(ghost.gy),
                CLARGFLOAT(ghost.r), CLARGFLOAT(ghost.peak),
                CLARGFLOAT(color[0]), CLARGFLOAT(color[1]),
                CLARGFLOAT(color[2]),
                CLARGFLOAT(soft), CLARGINT(blades));
        if(err != CL_SUCCESS) goto cleanup;
      }
    }
  }

  if(do_stars)
  {
    const int axes = branches / 2;
    const float disp = CLAMPF(p->star_dispersion, 0.0f, 1.0f);
    const float scale[3] = { 1.0f + 0.5f * disp, 1.0f, 1.0f - 0.5f * disp };
    float a[3];
    for(int c = 0; c < 3; c++)
    {
      const float tau = fmaxf(1.0f, star_length_q * scale[c] / 3.0f);
      a[c] = expf(-1.0f / tau);
    }
    const float theta0 = p->star_angle * M_PI_F / 180.0f;
    const float angle_step = M_PI_F / (float)axes;
    const float weight = 1.0f / (float)axes;

    const size_t star_pixels = (size_t)pw1 * (size_t)ph1;
    const cl_ulong star_pixels_arg = (cl_ulong)star_pixels;
    err = dt_opencl_enqueue_kernel_1d_args(devid, gd->kernel_clear,
            star_pixels,
            CLARG(dev_stars), CLARG(star_pixels_arg));
    if(err != CL_SUCCESS) goto cleanup;

    for(int ax = 0; ax < axes; ax++)
    {
      const float theta = theta0 + (float)ax * angle_step;
      const float c = cosf(theta);
      const float s = sinf(theta);
      int rw = 0;
      int rh = 0;
      if(!_rotated_size(pw1, ph1, c, s, &rw, &rh))
      {
        err = CL_INVALID_WORK_GROUP_SIZE;
        goto cleanup;
      }

      // negate s so the rotated rows follow the same (c, s) direction as the
      // old direct convolution
      err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_trail_rotate, rw, rh,
              CLARG(dev_wide), CLARG(dev_srot),
              CLARGINT(pw1), CLARGINT(ph1), CLARGINT(rw), CLARGINT(rh),
              CLARGFLOAT(c), CLARGFLOAT(-s));
      if(err != CL_SUCCESS) goto cleanup;
      err = dt_opencl_enqueue_kernel_1d_args(devid, gd->kernel_trail_run, (size_t)rh,
              CLARG(dev_srot), CLARG(dev_sback),
              CLARGINT(rw), CLARGINT(rh),
              CLARGFLOAT(a[0]), CLARGFLOAT(a[1]), CLARGFLOAT(a[2]),
              CLARGINT(1));
      if(err != CL_SUCCESS) goto cleanup;
      err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_trail_unrotate, pw1, ph1,
              CLARG(dev_srot), CLARG(dev_tmp),
              CLARGINT(pw1), CLARGINT(ph1), CLARGINT(rw), CLARGINT(rh),
              CLARGFLOAT(c), CLARGFLOAT(-s));
      if(err != CL_SUCCESS) goto cleanup;
      err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_accumulate, pw1, ph1,
              CLARG(dev_stars), CLARG(dev_tmp),
              CLARGINT(pw1), CLARGINT(ph1), CLARGFLOAT(weight));
      if(err != CL_SUCCESS) goto cleanup;
    }
  }

  if(do_halo)
  {
    const float spread_scale = _spread_scale(p->balance);
    if(aniso)
    {
      const float sqrt_ratio = sqrtf(ratio);
      const float sigma_long_n = radius_px * 0.125f * sqrt_ratio * spread_scale;
      const float sigma_short_n =
        fmaxf(radius_px * 0.125f * spread_scale / sqrt_ratio, 0.6f);
      const float theta = p->angle * M_PI_F / 180.0f;
      const float ct = cosf(theta);
      const float st = sinf(theta);

      err = _convolve_1d_cl(devid, gd->kernel_convolve1d, dev_near, dev_tmp,
              pw0, ph0, sigma_long_n, ct, st, dev_kernel);
      if(err == CL_SUCCESS)
        err = _convolve_1d_cl(devid, gd->kernel_convolve1d, dev_tmp, dev_near,
                pw0, ph0, sigma_short_n, -st, ct, dev_kernel);
      if(err == CL_SUCCESS)
      {
        const float sigma_long_w = radius_px * 0.25f * sqrt_ratio * spread_scale;
        const float sigma_short_w =
          fmaxf(radius_px * 0.25f * spread_scale / sqrt_ratio, 0.6f);
        err = _convolve_1d_cl(devid, gd->kernel_convolve1d, dev_wide, dev_tmp,
                pw1, ph1, sigma_long_w, ct, st, dev_kernel);
        if(err == CL_SUCCESS)
          err = _convolve_1d_cl(devid, gd->kernel_convolve1d, dev_tmp, dev_wide,
                  pw1, ph1, sigma_short_w, -st, ct, dev_kernel);
      }
      if(err != CL_SUCCESS) goto cleanup;
    }
    else
    {
      // same IIR gaussian as _blur_4c(), on the device buffers
      const float sigma_near = radius_px * 0.125f * spread_scale;
      const float sigma_wide = radius_px * 0.25f * spread_scale;
      if(sigma_near >= 0.1f)
      {
        err = dt_gaussian_mean_blur_cl(devid, dev_near, pw0, ph0, 4, sigma_near);
        if(err != CL_SUCCESS) goto cleanup;
      }
      if(sigma_wide >= 0.1f)
      {
        err = dt_gaussian_mean_blur_cl(devid, dev_wide, pw1, ph1, 4, sigma_wide);
        if(err != CL_SUCCESS) goto cleanup;
      }
    }
  }

  if(fabsf(p->flare_saturation - 1.0f) > 1e-6f)
  {
    if(do_stars)
    {
      err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_saturate, pw1, ph1,
              CLARG(dev_stars), CLARGINT(pw1), CLARGINT(ph1),
              CLARGFLOAT(lum[0]), CLARGFLOAT(lum[1]), CLARGFLOAT(lum[2]),
              CLARGFLOAT(p->flare_saturation));
      if(err != CL_SUCCESS) goto cleanup;
    }
    if(do_flare)
    {
      err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_saturate, flare_w, flare_h,
              CLARG(dev_flare), CLARGINT(flare_w), CLARGINT(flare_h),
              CLARGFLOAT(lum[0]), CLARGFLOAT(lum[1]), CLARGFLOAT(lum[2]),
              CLARGFLOAT(p->flare_saturation));
      if(err != CL_SUCCESS) goto cleanup;
    }
  }

  if(do_trail)
  {
    const float a_scalar = expf(-1.0f / fmaxf(trail_tau, 1e-3f));
    const float a[3] = { a_scalar, a_scalar, a_scalar };
    const cl_mem tback_arg = trail_both ? dev_tback : dev_trot;

    err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_trail_extract,
            trail_w, trail_h,
            CLARG(dev_in), CLARG(dev_ttrail),
            CLARGINT(in_w), CLARGINT(in_h), CLARGINT(trail_w), CLARGINT(trail_h),
            CLARGINT(trail_factor),
            CLARGFLOAT(lum[0]), CLARGFLOAT(lum[1]), CLARGFLOAT(lum[2]),
            CLARGFLOAT(t0), CLARGFLOAT(t1));
    if(err != CL_SUCCESS) goto cleanup;

    err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_trail_rotate,
            trail_rw, trail_rh,
            CLARG(dev_ttrail), CLARG(dev_trot),
            CLARGINT(trail_w), CLARGINT(trail_h),
            CLARGINT(trail_rw), CLARGINT(trail_rh),
            CLARGFLOAT(trail_ct), CLARGFLOAT(trail_st));
    if(err != CL_SUCCESS) goto cleanup;

    err = dt_opencl_enqueue_kernel_1d_args(devid, gd->kernel_trail_run,
            (size_t)trail_rh,
            CLARG(dev_trot), CLARG(tback_arg),
            CLARGINT(trail_rw), CLARGINT(trail_rh),
            CLARGFLOAT(a[0]), CLARGFLOAT(a[1]), CLARGFLOAT(a[2]),
            CLARGINT(trail_both ? 1 : 0));
    if(err != CL_SUCCESS) goto cleanup;

    err = _convolve_1d_cl(devid, gd->kernel_convolve1d, dev_trot, dev_ttmp,
            trail_rw, trail_rh, trail_sigma, 0.0f, 1.0f, dev_kernel);
    if(err != CL_SUCCESS) goto cleanup;

    err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_trail_unrotate,
            trail_w, trail_h,
            CLARG(dev_ttmp), CLARG(dev_ttrail),
            CLARGINT(trail_w), CLARGINT(trail_h),
            CLARGINT(trail_rw), CLARGINT(trail_rh),
            CLARGFLOAT(trail_ct), CLARGFLOAT(trail_st));
    if(err != CL_SUCCESS) goto cleanup;
  }

  const float near_weight = _near_weight(p->balance);
  const float wide_weight = _wide_weight(p->balance);
  const float flare_off = 0.5f * (float)(flare_ds - 1);
  const float flare_inv = 1.0f / (float)flare_ds;
  const gboolean colorize = fabsf(p->tint) > 1e-6f
                         || fabsf(p->saturation - 1.0f) > 1e-6f;
  float tint_rgb[3];
  _tint_color(p->tint, lum, tint_rgb);
  float halation_rgb[3];
  _halation_color(lum, halation_rgb);

  // the combine kernel guards the sampling with the do_* flags; an unused
  // buffer is replaced by the near one so that no argument is NULL
  const cl_mem dev_star_arg = do_stars ? dev_stars : dev_near;
  const cl_mem dev_flare_arg = do_flare ? dev_flare : dev_near;
  const cl_mem dev_trail_arg = do_trail ? dev_ttrail : dev_near;
  const gboolean do_split = p->split_mode != DT_OPTICALBLOOM_SPLIT_OFF
                         && p->split > 1e-6f && (do_halo || do_trail);
  const int split_mode = do_split ? (int)p->split_mode : 0;
  const float split_diag = _diag_px(piece, roi_in);
  const float split_px = (p->split / 100.0f) * split_diag;
  const float split_theta = p->split_angle * M_PI_F / 180.0f;
  const float split_dx = split_mode == DT_OPTICALBLOOM_SPLIT_DIRECTION
                       ? split_px * cosf(split_theta) : 0.0f;
  const float split_dy = split_mode == DT_OPTICALBLOOM_SPLIT_DIRECTION
                       ? split_px * sinf(split_theta) : 0.0f;
  float split_img_w, split_img_h;
  _image_size(piece, roi_in, &split_img_w, &split_img_h);
  const float split_cx = 0.5f * split_img_w - (float)roi_in->x;
  const float split_cy = 0.5f * split_img_h - (float)roi_in->y;

  err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_combine, out_w, out_h,
          CLARG(dev_in), CLARG(dev_out),
          CLARG(dev_near), CLARG(dev_wide),
          CLARG(dev_star_arg), CLARG(dev_flare_arg), CLARG(dev_trail_arg),
          CLARGINT(in_w), CLARGINT(in_h), CLARGINT(out_w), CLARGINT(out_h),
          CLARGINT(ox), CLARGINT(oy),
          CLARGINT(pw0), CLARGINT(ph0), CLARGINT(pw1), CLARGINT(ph1),
          CLARGINT(flare_w), CLARGINT(flare_h),
          CLARGINT(do_trail ? trail_w : 1), CLARGINT(do_trail ? trail_h : 1),
          CLARGFLOAT(lum[0]), CLARGFLOAT(lum[1]), CLARGFLOAT(lum[2]),
          CLARGFLOAT(t0), CLARGFLOAT(t1),
          CLARGFLOAT(near_weight), CLARGFLOAT(wide_weight),
          CLARGFLOAT(p->strength), CLARGFLOAT(p->scatter),
          CLARGFLOAT(p->star_strength), CLARGFLOAT(p->flare_strength),
          CLARGFLOAT(p->saturation), CLARGFLOAT(p->halation),
          CLARGFLOAT(tint_rgb[0]), CLARGFLOAT(tint_rgb[1]), CLARGFLOAT(tint_rgb[2]),
          CLARGFLOAT(halation_rgb[0]), CLARGFLOAT(halation_rgb[1]),
          CLARGFLOAT(halation_rgb[2]),
          CLARGINT(do_halo), CLARGINT(do_stars), CLARGINT(do_flare),
          CLARGINT(colorize),
          CLARGFLOAT(flare_off), CLARGFLOAT(flare_inv),
          CLARGFLOAT(p->trail_strength),
          CLARGFLOAT(1.0f / (float)trail_factor), CLARGINT(do_trail),
          CLARGINT(split_mode), CLARGFLOAT(split_dx), CLARGFLOAT(split_dy),
          CLARGFLOAT(split_px), CLARGFLOAT(split_cx), CLARGFLOAT(split_cy));

cleanup:
  dt_free_align(host_smap);
  dt_opencl_release_mem_object(dev_near);
  dt_opencl_release_mem_object(dev_wide);
  dt_opencl_release_mem_object(dev_stars);
  dt_opencl_release_mem_object(dev_tmp);
  dt_opencl_release_mem_object(dev_flare);
  dt_opencl_release_mem_object(dev_smap);
  dt_opencl_release_mem_object(dev_kernel);
  dt_opencl_release_mem_object(dev_ttrail);
  dt_opencl_release_mem_object(dev_trot);
  dt_opencl_release_mem_object(dev_ttmp);
  dt_opencl_release_mem_object(dev_tback);
  dt_opencl_release_mem_object(dev_srot);
  dt_opencl_release_mem_object(dev_sback);
  return err;
}
#endif

void tiling_callback(dt_iop_module_t *self,
                     dt_dev_pixelpipe_iop_t *piece,
                     const dt_iop_roi_t *roi_in,
                     const dt_iop_roi_t *roi_out,
                     dt_develop_tiling_t *tiling)
{
  if(!tiling) return;
  tiling->factor = 1.0f;
  tiling->factor_cl = 1.0f;
  tiling->maxbuf = 1.0f;
  tiling->maxbuf_cl = 1.0f;
  tiling->overhead = 0;
  tiling->overlap = 0;
  tiling->align = 4;
  if(!piece || !piece->data || !roi_in || !roi_out
     || !_roi_dims_valid(roi_in) || !_roi_dims_valid(roi_out))
    return;

  const dt_iop_opticalbloom_data_t *d = piece->data;
  const float star_px = _star_length_px(&d->params, piece, roi_in);
  const gboolean do_stars = _effects_has_stars(d->params.effects)
                         && _aperture_branches(d->params.flare_aperture) > 0
                         && d->params.star_strength > 0.0f
                         && star_px >= 4.0f;

  const gboolean do_flare = _effects_has_flare(d->params.effects)
                         && d->params.flare_strength > 0.0f;
  const gboolean do_trail = _effects_has_trail(d->params.effects)
                         && d->params.trail_strength > 0.0f;
  // commit_params() already does this; repeat it here so a caller that
  // re-evaluates tiling after commit cannot split an image-centered ghost
  // or a trail that reaches across the whole image
  if(do_flare || do_trail)
    piece->process_tiling_ready = FALSE;

  const gboolean split_on = d->params.split_mode != DT_OPTICALBLOOM_SPLIT_OFF
                         && d->params.split > 1e-6f;
  const float split_px = split_on
                       ? (d->params.split / 100.0f) * _diag_px(piece, roi_in)
                       : 0.0f;
  const float support = _spread_support_px(&d->params, piece, roi_in)
                      + split_px;
  if(!isfinite(support) || support < 0.0f) return;

  const float flare_radius_px = _flare_radius_px(&d->params, piece, roi_in);
  const int flare_ds = _flare_buffer_ds(flare_radius_px, roi_in);
  const int flare_cell = _flare_source_cell(piece, roi_in);
  const float flare_factor = do_flare ? 1.0f / ((float)flare_ds * flare_ds) : 0.0f;
  const float smap_factor = do_flare ? 1.0f / ((float)flare_cell * flare_cell) : 0.0f;
  // trail work buffer, rotated buffer, blurred rotated and backward buffer;
  // the rotated buffers can cover up to twice the work area each
  const int trail_factor = _trail_factor(piece, roi_in);
  const float trail_mem = do_trail
                        ? 7.0f / ((float)trail_factor * trail_factor)
                        : 0.0f;

  // in + out + half-res glow and its blur temp + quarter-res wide, stars
  // (quarter-res result plus rotated and backward buffers), flare,
  // source-map and trail temporaries
  const float factor = 2.0f + 0.25f + 0.25f + 0.0625f
                     + (do_stars ? 0.3125f : 0.0f)
                     + flare_factor + smap_factor + trail_mem;
  if(!isfinite(factor) || factor <= 0.0f) return;
  tiling->factor = factor;
  tiling->factor_cl = tiling->factor;
  tiling->overlap = do_flare
                  ? 0
                  : (int)ceilf(fminf(support, (float)INT_MAX - 8.0f)) + 8;
  tiling->align = 4;
}

static void _preview_pipe_finished_callback(gpointer instance,
                                            dt_iop_module_t *self)
{
  if(!self || !self->gui_data || !self->enabled) return;
  dt_iop_opticalbloom_gui_data_t *g = self->gui_data;

  dt_iop_gui_enter_critical_section(self);
  const gboolean updated = g->flare_cache_updated;
  g->flare_cache_updated = FALSE;
  dt_iop_gui_leave_critical_section(self);

  // the preview has published a new global source map: redraw the center so
  // the full pipe stops using its local fallback
  if(updated) dt_iop_refresh_center(self);
}

/* paint the full hue wheel on the flare shade slider, using the same
   profile-aware rendering as the color balance rgb hue sliders */
static void _paint_flare_shade_slider(const dt_iop_order_iccprofile_info_t *output_profile,
                                      const dt_colormatrix_t output_matrix,
                                      GtkWidget *w)
{
  for(int i = 0; i < DT_BAUHAUS_SLIDER_MAX_STOPS; i++)
  {
    const float stop = (float)i / (float)(DT_BAUHAUS_SLIDER_MAX_STOPS - 1);
    // Filmlight Yrg puts red at 330 degrees, shift the conventional wheel
    const float h = deg2radf(stop * 360.0f - 30.0f);
    const float max_chroma = Ych_max_chroma_without_negatives(output_matrix, cosf(h), sinf(h));
    dt_aligned_pixel_t Ych = { 0.f };
    make_Ych(0.75f, MIN(0.2f, max_chroma), h, Ych);

    dt_aligned_pixel_t XYZ_D65 = { 0.f };
    dt_aligned_pixel_t XYZ_D50 = { 0.f };
    dt_aligned_pixel_t rgb = { 0.f };
    Ych_to_XYZ(Ych, XYZ_D65);
    XYZ_D65_to_D50(XYZ_D65, XYZ_D50);
    dt_apply_transposed_color_matrix(XYZ_D50, output_profile->matrix_out_transposed, rgb);

    const float max_RGB = max3f(rgb);
    if(max_RGB > 0.0f)
      for(int c = 0; c < 3; c++) rgb[c] = MAX(rgb[c] / max_RGB, 0.0f);

    dt_aligned_pixel_t display = { 0.f };
    if(output_profile->nonlinearlut)
      dt_ioppr_apply_trc(rgb, display, output_profile->lut_out,
                         output_profile->unbounded_coeffs_out,
                         output_profile->lutsize);
    else
      memcpy(display, rgb, sizeof(display));

    dt_bauhaus_slider_set_stop(w, stop, display[0], display[1], display[2]);
  }
  gtk_widget_queue_draw(w);
}

/* cool-to-warm background on the tint slider, matching its effect on the glow */
static void _paint_tint_slider(GtkWidget *w)
{
  static const float stops[5] = { 0.0f, 0.25f, 0.5f, 0.75f, 1.0f };
  static const float colors[5][3] = {
    { 0.50f, 0.70f, 1.00f }, // cool blue
    { 0.72f, 0.85f, 1.00f },
    { 1.00f, 1.00f, 1.00f }, // neutral
    { 1.00f, 0.86f, 0.65f },
    { 1.00f, 0.62f, 0.30f }, // warm amber
  };

  for(int i = 0; i < 5; i++)
    dt_bauhaus_slider_set_stop(w, stops[i],
                               colors[i][0], colors[i][1], colors[i][2]);
  gtk_widget_queue_draw(w);
}

static void _effect_tabs_update(dt_iop_module_t *self)
{
  dt_iop_opticalbloom_gui_data_t *g = self->gui_data;
  const dt_iop_opticalbloom_params_t *const p = self->params;
  if(!g || !g->effect_tabs || !p) return;

  const dt_iop_opticalbloom_effects_t effects = p->effects;
  const gboolean active[3] = {
    _effects_has_stars(effects),
    _effects_has_flare(effects),
    _effects_has_trail(effects),
  };
  GtkWidget *const pages[3] = { g->star_page, g->flare_page, g->trail_page };
  const char *const labels[3] = {
    C_("section", "stars"),
    C_("section", "flare"),
    C_("section", "trail"),
  };
  const char *const tooltips[3] = {
    _("diffraction stars"),
    _("lens flare"),
    _("light trail"),
  };
  GtkNotebook *nb = GTK_NOTEBOOK(g->effect_tabs);

  GtkWidget *const current =
    gtk_notebook_get_current_page(nb) >= 0
      ? gtk_notebook_get_nth_page(nb, gtk_notebook_get_current_page(nb))
      : NULL;

  const int active_count = (active[0] ? 1 : 0) + (active[1] ? 1 : 0)
                         + (active[2] ? 1 : 0);
  gboolean matches = gtk_notebook_get_n_pages(nb) == active_count;
  if(matches)
  {
    int pos = 0;
    for(int k = 0; k < 3 && matches; k++)
    {
      if(!active[k]) continue;
      if(gtk_notebook_get_nth_page(nb, pos) != pages[k]) matches = FALSE;
      pos++;
    }
  }

  if(!matches)
  {
    while(gtk_notebook_get_n_pages(nb) > 0)
      gtk_notebook_remove_page(nb, gtk_notebook_get_n_pages(nb) - 1);

    for(int k = 0; k < 3; k++)
    {
      if(!active[k]) continue;
      GtkWidget *const tab = gtk_label_new(labels[k]);
      gtk_label_set_ellipsize(GTK_LABEL(tab), PANGO_ELLIPSIZE_END);
      gtk_widget_set_tooltip_text(tab, tooltips[k]);
      gtk_notebook_append_page(nb, pages[k], tab);
      gtk_container_child_set(GTK_CONTAINER(nb), pages[k],
                              "tab-expand", TRUE, "tab-fill", TRUE, NULL);
    }
  }

  if(active_count == 0)
  {
    gtk_widget_hide(g->effect_tabs);
    return;
  }

  int page_num = current ? gtk_notebook_page_num(nb, current) : -1;
  if(page_num < 0) page_num = 0;
  gtk_notebook_set_current_page(nb, page_num);
  gtk_notebook_set_show_tabs(nb, active_count > 1);
  gtk_widget_show(g->effect_tabs);
}

void gui_init(dt_iop_module_t *self)
{
  dt_iop_opticalbloom_gui_data_t *g = IOP_GUI_ALLOC(opticalbloom);
  GtkWidget *main_box = self->widget = dt_gui_vbox();

  g->sliders_output_profile = NULL;
  g->flare_cache_updated = FALSE;

  dt_gui_box_add(main_box, dt_ui_section_label_new(C_("section", "source")));

  g->threshold = dt_bauhaus_slider_from_params(self, "threshold");
  dt_bauhaus_slider_set_digits(g->threshold, 1);
  gtk_widget_set_tooltip_text(g->threshold,
                              _("highlights above this scene-linear level are diffused\n"
                                "the value is in EV above middle gray\n"
                                "the transition spans the next 1 EV\n"
                                "the lens flare also takes its sources from this level"));

  dt_gui_box_add(main_box, dt_ui_section_label_new(C_("section", "diffusion")));

  g->radius = dt_bauhaus_slider_from_params(self, "radius");
  dt_bauhaus_slider_set_format(g->radius, "%");
  dt_bauhaus_slider_set_digits(g->radius, 1);
  gtk_widget_set_tooltip_text(g->radius,
                              _("standard deviation of the widest diffusion, in % of the image diagonal"));

  g->balance = dt_bauhaus_slider_from_params(self, "balance");
  dt_bauhaus_slider_set_format(g->balance, "%");
  dt_bauhaus_slider_set_factor(g->balance, 100.0f);
  dt_bauhaus_slider_set_digits(g->balance, 0);
  gtk_widget_set_tooltip_text(g->balance,
                              _("shape of the diffusion profile\n"
                                "zero gives a smooth Gaussian with the radius above\n"
                                "higher values mix in a sharper core and a longer atmospheric tail"));

  g->anisotropy = dt_bauhaus_slider_from_params(self, "anisotropy");
  dt_bauhaus_slider_set_format(g->anisotropy, "%");
  dt_bauhaus_slider_set_factor(g->anisotropy, 100.0f);
  dt_bauhaus_slider_set_digits(g->anisotropy, 0);
  gtk_widget_set_tooltip_text(g->anisotropy,
                              _("zero keeps the diffusion circular\n"
                                "higher values stretch it up to a 16:1 ratio"));

  g->angle = dt_bauhaus_slider_from_params(self, "angle");
  dt_bauhaus_slider_set_format(g->angle, "°");
  dt_bauhaus_slider_set_digits(g->angle, 0);
  gtk_widget_set_tooltip_text(g->angle,
                              _("direction of the stretched diffusion"));

  dt_gui_box_add(main_box, dt_ui_section_label_new(C_("section", "rendering")));

  g->strength = dt_bauhaus_slider_from_params(self, "strength");
  dt_bauhaus_slider_set_format(g->strength, "%");
  dt_bauhaus_slider_set_factor(g->strength, 100.0f);
  dt_bauhaus_slider_set_digits(g->strength, 0);
  gtk_widget_set_tooltip_text(g->strength,
                              _("amount of diffused light added back to the image"));

  g->scatter = dt_bauhaus_slider_from_params(self, "scatter");
  dt_bauhaus_slider_set_format(g->scatter, "%");
  dt_bauhaus_slider_set_factor(g->scatter, 100.0f);
  dt_bauhaus_slider_set_digits(g->scatter, 0);
  gtk_widget_set_tooltip_text(g->scatter,
                              _("amount of light removed from the source before diffusion\n"
                                "the counterpart of strength: equal values keep the energy\n"
                                "only acts on the pixels above the threshold"));

  g->tint = dt_bauhaus_slider_from_params(self, "tint");
  dt_bauhaus_slider_set_format(g->tint, "%");
  dt_bauhaus_slider_set_factor(g->tint, 100.0f);
  dt_bauhaus_slider_set_digits(g->tint, 0);
  gtk_widget_set_tooltip_text(g->tint,
                              _("negative cools the glow, positive warms it"));
  _paint_tint_slider(g->tint);

  g->saturation = dt_bauhaus_slider_from_params(self, "saturation");
  dt_bauhaus_slider_set_format(g->saturation, "%");
  dt_bauhaus_slider_set_factor(g->saturation, 100.0f);
  dt_bauhaus_slider_set_digits(g->saturation, 0);
  gtk_widget_set_tooltip_text(g->saturation,
                              _("chroma of the glow; 100 keeps the extracted color"));

  g->halation = dt_bauhaus_slider_from_params(self, "halation");
  dt_bauhaus_slider_set_format(g->halation, "%");
  dt_bauhaus_slider_set_factor(g->halation, 100.0f);
  dt_bauhaus_slider_set_digits(g->halation, 0);
  gtk_widget_set_tooltip_text(g->halation,
                              _("adds a warm halation to the strongest highlights\n"
                                "red spreads wider than green and blue, like film halation"));

  g->split_mode = dt_bauhaus_combobox_from_params(self, "split_mode");
  gtk_widget_set_tooltip_text(g->split_mode,
                              _("spatial separation of the red and blue glow\n"
                                "radial moves red outward and blue inward from the center,\n"
                                "direction separates them along an angle"));

  g->split_amount = dt_bauhaus_slider_from_params(self, "split");
  dt_bauhaus_slider_set_format(g->split_amount, "%");
  dt_bauhaus_slider_set_digits(g->split_amount, 2);
  gtk_widget_set_tooltip_text(g->split_amount,
                              _("separation between the red and blue glow,\n"
                                "in % of the image diagonal"));

  g->split_angle = dt_bauhaus_slider_from_params(self, "split_angle");
  dt_bauhaus_slider_set_format(g->split_angle, "°");
  dt_bauhaus_slider_set_digits(g->split_angle, 0);
  gtk_widget_set_tooltip_text(g->split_angle,
                              _("direction of the red and blue separation"));

  dt_gui_box_add(main_box, dt_ui_section_label_new(C_("section", "optical effects")));

  g->effects = dt_bauhaus_combobox_from_params(self, "effects");
  gtk_widget_set_tooltip_text(g->effects,
                              _("add one or more optical effects to the diffused highlights"));

  g->flare_aperture = dt_bauhaus_combobox_from_params(self, "flare_aperture");
  gtk_widget_set_tooltip_text(g->flare_aperture,
                              _("shape of the ghosts and number of diffraction spikes,\n"
                                "set by the lens aperture blades: an even blade count gives\n"
                                "as many spikes, an odd count twice as many, a circle none"));

  g->flare_saturation = dt_bauhaus_slider_from_params(self, "flare_saturation");
  dt_bauhaus_slider_set_format(g->flare_saturation, "%");
  dt_bauhaus_slider_set_factor(g->flare_saturation, 100.0f);
  dt_bauhaus_slider_set_digits(g->flare_saturation, 0);
  gtk_widget_set_tooltip_text(g->flare_saturation,
                              _("chroma of the ghost and of the diffraction stars\n"
                                "0 gives a neutral gray, 100 keeps the color of the source"));

  g->effect_tabs = gtk_notebook_new();
  gtk_widget_set_no_show_all(g->effect_tabs, TRUE);
  dt_gui_box_add(main_box, g->effect_tabs);

  g->star_page = dt_gui_vbox();
  g->flare_page = dt_gui_vbox();
  g->trail_page = dt_gui_vbox();
  g_object_ref_sink(g->star_page);
  g_object_ref_sink(g->flare_page);
  g_object_ref_sink(g->trail_page);

  self->widget = g->star_page;
  g->star_strength = dt_bauhaus_slider_from_params(self, "star_strength");
  dt_bauhaus_slider_set_format(g->star_strength, "%");
  dt_bauhaus_slider_set_factor(g->star_strength, 100.0f);
  dt_bauhaus_slider_set_digits(g->star_strength, 0);
  gtk_widget_set_tooltip_text(g->star_strength,
                              _("intensity of the diffraction spikes"));

  g->star_length = dt_bauhaus_slider_from_params(self, "star_length");
  dt_bauhaus_slider_set_format(g->star_length, "%");
  dt_bauhaus_slider_set_digits(g->star_length, 1);
  gtk_widget_set_tooltip_text(g->star_length,
                              _("length of the diffraction spikes, in % of the image diagonal"));

  g->star_angle = dt_bauhaus_slider_from_params(self, "star_angle");
  dt_bauhaus_slider_set_format(g->star_angle, "°");
  dt_bauhaus_slider_set_digits(g->star_angle, 0);
  gtk_widget_set_tooltip_text(g->star_angle,
                              _("rotation of the diffraction spikes"));

  g->star_dispersion = dt_bauhaus_slider_from_params(self, "star_dispersion");
  dt_bauhaus_slider_set_format(g->star_dispersion, "%");
  dt_bauhaus_slider_set_factor(g->star_dispersion, 100.0f);
  dt_bauhaus_slider_set_digits(g->star_dispersion, 0);
  gtk_widget_set_tooltip_text(g->star_dispersion,
                              _("different spike length per color channel\n"
                                "zero gives white spikes"));

  self->widget = g->flare_page;
  g->flare_strength = dt_bauhaus_slider_from_params(self, "flare_strength");
  dt_bauhaus_slider_set_format(g->flare_strength, "%");
  dt_bauhaus_slider_set_factor(g->flare_strength, 100.0f);
  // 0.001 in parameter units is 0.1% on screen; the introspection $STEP tag
  // is not used by dt_bauhaus_slider_from_params()
  dt_bauhaus_slider_set_step(g->flare_strength, 0.001f);
  dt_bauhaus_slider_set_digits(g->flare_strength, 1);
  gtk_widget_set_tooltip_text(g->flare_strength,
                              _("intensity of the offset lens ghost"));

  g->flare_ghosts = dt_bauhaus_slider_from_params(self, "flare_ghosts");
  dt_bauhaus_slider_set_digits(g->flare_ghosts, 0);
  gtk_widget_set_tooltip_text(g->flare_ghosts,
                              _("number of reflected ghosts"));

  g->flare_distance = dt_bauhaus_slider_from_params(self, "flare_distance");
  dt_bauhaus_slider_set_format(g->flare_distance, "%");
  dt_bauhaus_slider_set_factor(g->flare_distance, 100.0f);
  dt_bauhaus_slider_set_digits(g->flare_distance, 1);
  gtk_widget_set_tooltip_text(g->flare_distance,
                              _("position of the first ghost on the line through each bright point and\n"
                                "the optical center, relative to the distance of that point\n"
                                "0% puts the ghost on the center, negative values stay on the point side\n"
                                "100% is the exact mirror image through the center, above 100% moves farther past it\n"
                                "each bright point has its own ghost set; overlapping ghost disks keep only the brightest\n"
                                "bringing points closer can merge their flares\n"
                                "very close bright points are treated as a single source"));

  g->flare_spread = dt_bauhaus_slider_from_params(self, "flare_spread");
  dt_bauhaus_slider_set_digits(g->flare_spread, 2);
  gtk_widget_set_tooltip_text(g->flare_spread,
                              _("ratio between the distances of successive ghosts\n"
                                "each ghost lies on the other side of the center"));

  g->flare_angle = dt_bauhaus_slider_from_params(self, "flare_angle");
  dt_bauhaus_slider_set_format(g->flare_angle, "°");
  dt_bauhaus_slider_set_digits(g->flare_angle, 0);
  gtk_widget_set_tooltip_text(g->flare_angle,
                              _("rotation of the line of ghosts about the optical center\n"
                                "zero keeps the ghosts on the line through the source"));

  g->flare_size = dt_bauhaus_slider_from_params(self, "flare_size");
  dt_bauhaus_slider_set_format(g->flare_size, "%");
  dt_bauhaus_slider_set_digits(g->flare_size, 1);
  gtk_widget_set_tooltip_text(g->flare_size,
                              _("radius of the ghost disks, in % of the image diagonal"));

  g->flare_softness = dt_bauhaus_slider_from_params(self, "flare_softness");
  dt_bauhaus_slider_set_format(g->flare_softness, "%");
  dt_bauhaus_slider_set_factor(g->flare_softness, 100.0f);
  dt_bauhaus_slider_set_digits(g->flare_softness, 0);
  gtk_widget_set_tooltip_text(g->flare_softness,
                              _("softness of the ghost edge, relative to the ghost size\n"
                                "the ghosts look the same at any zoom level and in the export"));

  g->flare_shade = dt_bauhaus_slider_from_params(self, "flare_shade");
  dt_bauhaus_slider_set_format(g->flare_shade, "°");
  dt_bauhaus_slider_set_step(g->flare_shade, 1.0f);
  dt_bauhaus_slider_set_digits(g->flare_shade, 0);
  gtk_widget_set_tooltip_text(g->flare_shade,
                              _("base hue of the lens ghosts\n"
                                "0 is red, 120 green and 240 blue\n"
                                "the brightness of the source is preserved"));

  g->flare_shades = dt_bauhaus_slider_from_params(self, "flare_shades");
  dt_bauhaus_slider_set_format(g->flare_shades, "°");
  dt_bauhaus_slider_set_soft_range(g->flare_shades, -20.0f, 20.0f);
  dt_bauhaus_slider_set_step(g->flare_shades, 0.1f);
  dt_bauhaus_slider_set_digits(g->flare_shades, 1);
  gtk_widget_set_tooltip_text(g->flare_shades,
                              _("hue shift from one ghost to the next, in degrees\n"
                                "zero gives all ghosts the same color\n"
                                "positive and negative turn the hue wheel in opposite directions"));

  self->widget = g->trail_page;
  g->trail_mode = dt_bauhaus_combobox_from_params(self, "trail_mode");
  gtk_widget_set_tooltip_text(g->trail_mode,
                              _("shape of the trail\n"
                                "both ways draws a symmetric streak, one way a motion trail"));

  g->trail_strength = dt_bauhaus_slider_from_params(self, "trail_strength");
  dt_bauhaus_slider_set_format(g->trail_strength, "%");
  dt_bauhaus_slider_set_factor(g->trail_strength, 100.0f);
  dt_bauhaus_slider_set_digits(g->trail_strength, 0);
  gtk_widget_set_tooltip_text(g->trail_strength,
                              _("intensity of the trail added to the image"));

  g->trail_length = dt_bauhaus_slider_from_params(self, "trail_length");
  dt_bauhaus_slider_set_format(g->trail_length, "%");
  dt_bauhaus_slider_set_digits(g->trail_length, 1);
  gtk_widget_set_tooltip_text(g->trail_length,
                              _("length of the trail, in % of the image diagonal"));

  g->trail_width = dt_bauhaus_slider_from_params(self, "trail_width");
  dt_bauhaus_slider_set_format(g->trail_width, "%");
  dt_bauhaus_slider_set_digits(g->trail_width, 1);
  gtk_widget_set_tooltip_text(g->trail_width,
                              _("width of the trail, in % of the image diagonal"));

  g->trail_angle = dt_bauhaus_slider_from_params(self, "trail_angle");
  dt_bauhaus_slider_set_format(g->trail_angle, "°");
  dt_bauhaus_slider_set_digits(g->trail_angle, 0);
  gtk_widget_set_tooltip_text(g->trail_angle,
                              _("direction of the trail"));

  self->widget = main_box;
  gtk_widget_show_all(g->star_page);
  gtk_widget_show_all(g->flare_page);
  gtk_widget_show_all(g->trail_page);
  _effect_tabs_update(self);

  DT_CONTROL_SIGNAL_HANDLE(DT_SIGNAL_DEVELOP_PREVIEW_PIPE_FINISHED,
                           _preview_pipe_finished_callback);
}

void gui_cleanup(dt_iop_module_t *self)
{
  DT_CONTROL_SIGNAL_DISCONNECT(_preview_pipe_finished_callback, self);
  dt_iop_opticalbloom_gui_data_t *g = self->gui_data;
  if(g)
  {
    if(g->star_page) g_object_unref(g->star_page);
    if(g->flare_page) g_object_unref(g->flare_page);
    if(g->trail_page) g_object_unref(g->trail_page);
    g->star_page = g->flare_page = g->trail_page = NULL;
  }
}

void gui_changed(dt_iop_module_t *self, GtkWidget *w, void *previous)
{
  if(!self || !self->gui_data || !self->params) return;
  dt_iop_opticalbloom_gui_data_t *g = self->gui_data;
  const dt_iop_opticalbloom_params_t *p = self->params;

  // make our best effort to find the display profile; fall back to sRGB
  const dt_iop_order_iccprofile_info_t *output_profile = NULL;
  if(self->dev && self->dev->full.pipe)
    output_profile = dt_ioppr_get_pipe_output_profile_info(self->dev->full.pipe);
  if(!output_profile || !dt_is_valid_colormatrix(output_profile->matrix_out[0][0]))
    output_profile = dt_ioppr_add_profile_info_to_list(self->dev, DT_COLORSPACE_SRGB, "",
                                                       DT_INTENT_RELATIVE_COLORIMETRIC);
  if(output_profile && g->flare_shade && output_profile != g->sliders_output_profile)
  {
    dt_colormatrix_t input_matrix = { { 0.f } };
    dt_colormatrix_t output_matrix = { { 0.f } };
    prepare_RGB_Yrg_matrices(output_profile, input_matrix, output_matrix);
    DT_ENTER_GUI_UPDATE();
    _paint_flare_shade_slider(output_profile, output_matrix, g->flare_shade);
    DT_LEAVE_GUI_UPDATE();
    g->sliders_output_profile = output_profile;
  }

  if(!w || w == g->anisotropy)
    gtk_widget_set_visible(g->angle, p->anisotropy > 0.0f);

  if(!w || w == g->split_mode)
  {
    const gboolean split_on = p->split_mode != DT_OPTICALBLOOM_SPLIT_OFF;
    gtk_widget_set_visible(g->split_amount, split_on);
    gtk_widget_set_visible(g->split_angle,
                           p->split_mode == DT_OPTICALBLOOM_SPLIT_DIRECTION);
  }

  if(!w || w == g->effects || w == g->flare_ghosts
     || w == g->flare_strength || w == g->flare_distance)
  {
    const gboolean stars_on = _effects_has_stars(p->effects);
    const gboolean flare_on = _effects_has_flare(p->effects);
    const gboolean trail_on = _effects_has_trail(p->effects);
    const gboolean flare_ok = flare_on && p->flare_strength > 0.0f;
    const gboolean shared_ok = stars_on || flare_ok;
    const gboolean multi_ghost = p->flare_ghosts > 1;
    const gboolean on_axis = fabsf(p->flare_distance) > 1e-6f;

    _effect_tabs_update(self);
    gtk_widget_set_visible(g->flare_saturation, flare_on || stars_on);
    gtk_widget_set_sensitive(g->flare_saturation, shared_ok);
    gtk_widget_set_visible(g->star_strength, stars_on);
    gtk_widget_set_visible(g->star_length, stars_on);
    gtk_widget_set_visible(g->star_angle, stars_on);
    gtk_widget_set_visible(g->star_dispersion, stars_on);

    gtk_widget_set_visible(g->flare_strength, flare_on);
    gtk_widget_set_visible(g->flare_ghosts, flare_on);
    gtk_widget_set_sensitive(g->flare_ghosts, flare_ok);
    gtk_widget_set_visible(g->flare_distance, flare_on);
    gtk_widget_set_sensitive(g->flare_distance, flare_ok);
    // spacing and varied hues only matter with several ghosts
    gtk_widget_set_visible(g->flare_spread, flare_on && multi_ghost);
    gtk_widget_set_sensitive(g->flare_spread,
                             flare_ok && multi_ghost && on_axis);
    gtk_widget_set_visible(g->flare_angle, flare_on);
    gtk_widget_set_sensitive(g->flare_angle, flare_ok && on_axis);
    gtk_widget_set_visible(g->flare_size, flare_on);
    gtk_widget_set_sensitive(g->flare_size, flare_ok);
    gtk_widget_set_visible(g->flare_softness, flare_on);
    gtk_widget_set_sensitive(g->flare_softness, flare_ok);
    gtk_widget_set_visible(g->flare_aperture, stars_on || flare_on);
    gtk_widget_set_sensitive(g->flare_aperture, shared_ok);
    gtk_widget_set_visible(g->flare_shade, flare_on);
    gtk_widget_set_sensitive(g->flare_shade, flare_ok);
    gtk_widget_set_visible(g->flare_shades, flare_on && multi_ghost);
    gtk_widget_set_sensitive(g->flare_shades, flare_ok && multi_ghost);

    gtk_widget_set_visible(g->trail_mode, trail_on);
    gtk_widget_set_visible(g->trail_strength, trail_on);
    gtk_widget_set_visible(g->trail_length, trail_on);
    gtk_widget_set_visible(g->trail_width, trail_on);
    gtk_widget_set_visible(g->trail_angle, trail_on);
  }
}

void gui_update(dt_iop_module_t *self)
{
  gui_changed(self, NULL, NULL);
}

void init_global(dt_iop_module_so_t *self)
{
  if(!self) return;
  dt_iop_opticalbloom_global_data_t *gd = calloc(1, sizeof(*gd));
  if(!gd)
  {
    self->data = NULL;
    return;
  }
  self->data = gd;
  dt_pthread_mutex_init(&gd->flare_lock, NULL);
  gd->flare_hash = DT_INVALID_HASH;
  gd->flare_ns = -1;
#ifdef HAVE_OPENCL
  const int program = 47; // opticalbloom.cl, from programs.conf
  gd->kernel_extract    = dt_opencl_create_kernel(program, "opticalbloom_extract");
  gd->kernel_downsample2 = dt_opencl_create_kernel(program, "opticalbloom_downsample2");
  gd->kernel_box        = dt_opencl_create_kernel(program, "opticalbloom_box");
  gd->kernel_convolve1d = dt_opencl_create_kernel(program, "opticalbloom_convolve1d");
  gd->kernel_accumulate = dt_opencl_create_kernel(program, "opticalbloom_accumulate");
  gd->kernel_flare_add  = dt_opencl_create_kernel(program, "opticalbloom_flare_add");
  gd->kernel_saturate   = dt_opencl_create_kernel(program, "opticalbloom_saturate");
  gd->kernel_combine    = dt_opencl_create_kernel(program, "opticalbloom_combine");
  gd->kernel_pointwise  = dt_opencl_create_kernel(program, "opticalbloom_pointwise");
  gd->kernel_clear      = dt_opencl_create_kernel(program, "opticalbloom_clear");
  gd->kernel_copy       = dt_opencl_create_kernel(program, "opticalbloom_copy_roi");
  gd->kernel_trail_extract = dt_opencl_create_kernel(program, "opticalbloom_trail_extract");
  gd->kernel_trail_rotate = dt_opencl_create_kernel(program, "opticalbloom_trail_rotate");
  gd->kernel_trail_unrotate = dt_opencl_create_kernel(program, "opticalbloom_trail_unrotate");
  gd->kernel_trail_run = dt_opencl_create_kernel(program, "opticalbloom_trail_run");
#endif
}

void cleanup_global(dt_iop_module_so_t *self)
{
  if(!self || !self->data) return;
  dt_iop_opticalbloom_global_data_t *gd = self->data;
#ifdef HAVE_OPENCL
  dt_opencl_free_kernel(gd->kernel_extract);
  dt_opencl_free_kernel(gd->kernel_downsample2);
  dt_opencl_free_kernel(gd->kernel_box);
  dt_opencl_free_kernel(gd->kernel_convolve1d);
  dt_opencl_free_kernel(gd->kernel_accumulate);
  dt_opencl_free_kernel(gd->kernel_flare_add);
  dt_opencl_free_kernel(gd->kernel_saturate);
  dt_opencl_free_kernel(gd->kernel_combine);
  dt_opencl_free_kernel(gd->kernel_pointwise);
  dt_opencl_free_kernel(gd->kernel_clear);
  dt_opencl_free_kernel(gd->kernel_copy);
  dt_opencl_free_kernel(gd->kernel_trail_extract);
  dt_opencl_free_kernel(gd->kernel_trail_rotate);
  dt_opencl_free_kernel(gd->kernel_trail_unrotate);
  dt_opencl_free_kernel(gd->kernel_trail_run);
#endif
  dt_pthread_mutex_destroy(&gd->flare_lock);
  free(gd);
  self->data = NULL;
}

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on
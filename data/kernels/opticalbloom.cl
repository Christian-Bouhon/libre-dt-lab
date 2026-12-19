/*
    This file is part of darktable,
    Copyright (C) 2026 darktable developers.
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
    OpenCL kernels for the "optical bloom & glow" module. Each kernel mirrors
    its CPU counterpart in src/iop/opticalbloom.c:
      opticalbloom_extract      <- _extract_and_downsample()
      opticalbloom_downsample2  <- _downsample_2x2()
      opticalbloom_box          <- _downsample_box_4c()
      opticalbloom_convolve1d   <- _convolve_1d_4c_kernel() for the glow and trail
      opticalbloom_accumulate   <- the weighted sum of the star axes
      opticalbloom_flare_add    <- one source/ghost of _flare_draw_sources()
      opticalbloom_saturate     <- _saturate_4c()
      opticalbloom_combine      <- the composition loop of process()
      opticalbloom_pointwise    <- _process_pointwise()
      opticalbloom_clear        <- the memset of the star and flare buffers
      opticalbloom_copy_roi     <- dt_iop_copy_image_roi() on the device
      opticalbloom_trail_extract <- _trail_extract()
      opticalbloom_trail_rotate  <- _trail_rotate()
      opticalbloom_trail_unrotate <- _trail_unrotate()
      opticalbloom_trail_run     <- _trail_run(), also used by _stars_generate()

    The flare sources themselves are still found on the CPU from a read-back
    of the small source map, so that the preview-pipe cache and the local
    fallback use exactly the same sources as the CPU path.
*/

#include "common.h"

/* ── helpers ───────────────────────────────────────────────────────────── */

static inline float4 _ob_load(const __global float *buf,
                              const int w,
                              const int x,
                              const int y)
{
  const size_t k = ((size_t)y * (size_t)w + (size_t)x) * 4;
  return (float4)(buf[k], buf[k + 1], buf[k + 2], buf[k + 3]);
}

/* same as _sample_bilinear_4c(): clamp the coordinates to the image */
static inline float4 _ob_bilinear(const __global float *buf,
                                  const int w,
                                  const int h,
                                  const float x,
                                  const float y)
{
  const float cx = clamp(x, 0.0f, (float)(w - 1));
  const float cy = clamp(y, 0.0f, (float)(h - 1));
  const int x0 = (int)cx;
  const int y0 = (int)cy;
  const int x1 = min(x0 + 1, w - 1);
  const int y1 = min(y0 + 1, h - 1);
  const float fx = cx - (float)x0;
  const float fy = cy - (float)y0;

  const float4 p00 = _ob_load(buf, w, x0, y0);
  const float4 p01 = _ob_load(buf, w, x1, y0);
  const float4 p10 = _ob_load(buf, w, x0, y1);
  const float4 p11 = _ob_load(buf, w, x1, y1);

  return mix(mix(p00, p01, fx), mix(p10, p11, fx), fy);
}

/* bilinear sample with zero outside the buffer, used by the trail rotation */
static inline float4 _ob_bilinear_zero(const __global float *buf,
                                       const int w,
                                       const int h,
                                       const float x,
                                       const float y)
{
  float4 out = (float4)(0.0f);
  const int x0 = (int)floor(x);
  const int y0 = (int)floor(y);
  const float fx = x - (float)x0;
  const float fy = y - (float)y0;

  for(int dy = 0; dy < 2; dy++)
    for(int dx = 0; dx < 2; dx++)
    {
      const int xx = x0 + dx;
      const int yy = y0 + dy;
      if(xx < 0 || yy < 0 || xx >= w || yy >= h) continue;
      const float wgt = (dx ? fx : 1.0f - fx) * (dy ? fy : 1.0f - fy);
      out += wgt * _ob_load(buf, w, xx, yy);
    }
  return out;
}

static inline float _ob_soft_knee(const float y, const float t0, const float t1)
{
  if(y <= t0) return 0.0f;
  if(t1 <= t0 || y >= t1) return 1.0f;
  const float x = (y - t0) / (t1 - t0);
  return x * x * (3.0f - 2.0f * x);
}

/* tint and saturation of a glow contribution, mirrors _colorize_glow() */
static inline float3 _ob_colorize(const float3 rgb,
                                  const float3 lum,
                                  const float saturation,
                                  const float3 tint_rgb)
{
  const float y = dot(rgb, lum);
  return fmax((y + saturation * (rgb - y)) * tint_rgb, (float3)(0.0f));
}

static inline float _ob_edge_smooth(const float a, const float b, const float x)
{
  const float t = clamp((x - a) / (b - a), 0.0f, 1.0f);
  return t * t * (3.0f - 2.0f * t);
}

/* ── highlight extraction and downsampling ─────────────────────────────── */

__kernel void opticalbloom_extract(__read_only image2d_t in,
                                   __global float *out,
                                   const int iw,
                                   const int ih,
                                   const int ow,
                                   const int oh,
                                   const float lr,
                                   const float lg,
                                   const float lb,
                                   const float t0,
                                   const float t1)
{
  if(ow <= 0 || oh <= 0 || iw <= 0 || ih <= 0) return;
  const size_t gx = get_global_id(0);
  const size_t gy = get_global_id(1);
  if(gx >= (size_t)ow || gy >= (size_t)oh) return;
  const int px = (int)gx;
  const int py = (int)gy;

  const int x0 = 2 * px;
  const int y0 = 2 * py;
  const int x1 = min(x0 + 2, iw);
  const int y1 = min(y0 + 2, ih);

  float3 sum = (float3)(0.0f);
  int n = 0;
  for(int y = y0; y < y1; y++)
  {
    for(int x = x0; x < x1; x++)
    {
      const float4 p = read_imagef(in, sampleri, (int2)(x, y));
      const float e = lr * p.x + lg * p.y + lb * p.z;
      sum += fmax(p.xyz, (float3)(0.0f)) * _ob_soft_knee(e, t0, t1);
      n++;
    }
  }

  const float inv = n > 0 ? 1.0f / (float)n : 0.0f;
  const size_t k = ((size_t)py * (size_t)ow + (size_t)px) * 4;
  out[k] = sum.x * inv;
  out[k + 1] = sum.y * inv;
  out[k + 2] = sum.z * inv;
  out[k + 3] = 1.0f;
}

__kernel void opticalbloom_downsample2(__global const float *in,
                                       __global float *out,
                                       const int iw,
                                       const int ih,
                                       const int ow,
                                       const int oh)
{
  if(ow <= 0 || oh <= 0 || iw <= 0 || ih <= 0) return;
  const size_t gx = get_global_id(0);
  const size_t gy = get_global_id(1);
  if(gx >= (size_t)ow || gy >= (size_t)oh) return;
  const int px = (int)gx;
  const int py = (int)gy;

  const int x0 = 2 * px;
  const int y0 = 2 * py;
  const int x1 = min(x0 + 2, iw);
  const int y1 = min(y0 + 2, ih);

  float4 sum = (float4)(0.0f);
  int n = 0;
  for(int y = y0; y < y1; y++)
    for(int x = x0; x < x1; x++)
    {
      sum += _ob_load(in, iw, x, y);
      n++;
    }

  const float inv = n > 0 ? 1.0f / (float)n : 0.0f;
  const size_t k = ((size_t)py * (size_t)ow + (size_t)px) * 4;
  out[k] = sum.x * inv;
  out[k + 1] = sum.y * inv;
  out[k + 2] = sum.z * inv;
  out[k + 3] = sum.w * inv;
}

__kernel void opticalbloom_box(__read_only image2d_t in,
                               __global float *out,
                               const int iw,
                               const int ih,
                               const int ow,
                               const int oh,
                               const int box)
{
  if(ow <= 0 || oh <= 0 || iw <= 0 || ih <= 0 || box <= 0) return;
  const size_t gx = get_global_id(0);
  const size_t gy = get_global_id(1);
  if(gx >= (size_t)ow || gy >= (size_t)oh) return;
  const int px = (int)gx;
  const int py = (int)gy;

  const int x0 = px * box;
  const int y0 = py * box;
  const int x1 = min(x0 + box, iw);
  const int y1 = min(y0 + box, ih);
  if(x1 <= x0 || y1 <= y0) return;

  float3 sum = (float3)(0.0f);
  for(int y = y0; y < y1; y++)
    for(int x = x0; x < x1; x++)
    {
      const float4 p = read_imagef(in, sampleri, (int2)(x, y));
      sum += p.xyz;
    }

  const float inv = 1.0f / (float)((x1 - x0) * (y1 - y0));
  const size_t o = ((size_t)py * (size_t)ow + (size_t)px) * 4;
  out[o] = sum.x * inv;
  out[o + 1] = sum.y * inv;
  out[o + 2] = sum.z * inv;
  out[o + 3] = 0.0f;
}

/* ── one-dimensional convolution along an arbitrary direction ──────────── */

__kernel void opticalbloom_convolve1d(__global const float *in,
                                      __global float *out,
                                      const int w,
                                      const int h,
                                      __global const float *weights,
                                      const int taps,
                                      const float step,
                                      const float dx,
                                      const float dy)
{
  if(w <= 0 || h <= 0 || taps <= 0) return;
  const size_t gx = get_global_id(0);
  const size_t gy = get_global_id(1);
  if(gx >= (size_t)w || gy >= (size_t)h) return;
  const int x = (int)gx;
  const int y = (int)gy;

  const int center = taps / 2;
  float4 acc = (float4)(0.0f);
  for(int k = 0; k < taps; k++)
  {
    const float t = (float)(k - center) * step;
    acc += weights[k] * _ob_bilinear(in, w, h,
                                    (float)x + t * dx,
                                    (float)y + t * dy);
  }

  const size_t o = ((size_t)y * (size_t)w + (size_t)x) * 4;
  out[o] = acc.x;
  out[o + 1] = acc.y;
  out[o + 2] = acc.z;
  out[o + 3] = acc.w;
}

__kernel void opticalbloom_accumulate(__global float *dst,
                                      __global const float *src,
                                      const int w,
                                      const int h,
                                      const float weight)
{
  if(w <= 0 || h <= 0) return;
  const size_t gx = get_global_id(0);
  const size_t gy = get_global_id(1);
  if(gx >= (size_t)w || gy >= (size_t)h) return;
  const int x = (int)gx;
  const int y = (int)gy;

  const size_t k = ((size_t)y * (size_t)w + (size_t)x) * 4;
  dst[k] += weight * src[k];
  dst[k + 1] += weight * src[k + 1];
  dst[k + 2] += weight * src[k + 2];
  dst[k + 3] += weight * src[k + 3];
}

/* ── lens ghosts ───────────────────────────────────────────────────────── */

/* one source and one ghost of _flare_draw_sources(); the work grid is the
   bounding box of the ghost, and every item adds to the flare buffer */
__kernel void opticalbloom_flare_add(__global float *flare,
                                     const int fw,
                                     const int fh,
                                     const int i0,
                                     const int j0,
                                     const int bw,
                                     const int bh,
                                     const float gx,
                                     const float gy,
                                     const float r,
                                     const float peak,
                                     const float c0,
                                     const float c1,
                                     const float c2,
                                     const float soft,
                                     const int blades)
{
  if(fw <= 0 || fh <= 0 || bw <= 0 || bh <= 0) return;
  const size_t tid_x = get_global_id(0);
  const size_t tid_y = get_global_id(1);
  if(tid_x >= (size_t)bw || tid_y >= (size_t)bh) return;
  const int li = (int)tid_x;
  const int lj = (int)tid_y;
  const int i = i0 + li;
  const int j = j0 + lj;
  if(i < 0 || i >= fw || j < 0 || j >= fh) return;

  const float dx = (float)i - gx;
  const float dy = (float)j - gy;
  float d = sqrt(dx * dx + dy * dy);

  if(blades >= 3)
  {
    // polygonal distance, circumradius r; the blades are fixed in the lens,
    // so every ghost keeps the same orientation in the image
    const float sec = 2.0f * M_PI_F / (float)blades;
    const float a = fmod(atan2(dy, dx) + 4.0f * M_PI_F, sec) - 0.5f * sec;
    d *= cos(a) / cos(0.5f * sec);
  }

  const size_t o = ((size_t)j * (size_t)fw + (size_t)i) * 4;
  // the transition never gets thinner than a pixel
  const float ew = fmax(soft * r, 1.0f);
  const float edge_size = fmax(r - ew, 0.0f);
  const float rho = d / r;
  const float edge = 1.0f - _ob_edge_smooth(edge_size, r + ew, d);
  const float body = 0.55f + 0.45f * rho * rho;   // darker center
  const float wgt = peak * edge * body;
  flare[o] += c0 * wgt;
  flare[o + 1] += c1 * wgt;
  flare[o + 2] += c2 * wgt;
}

__kernel void opticalbloom_saturate(__global float *buf,
                                    const int w,
                                    const int h,
                                    const float lr,
                                    const float lg,
                                    const float lb,
                                    const float saturation)
{
  if(w <= 0 || h <= 0) return;
  const size_t gx = get_global_id(0);
  const size_t gy = get_global_id(1);
  if(gx >= (size_t)w || gy >= (size_t)h) return;
  const int x = (int)gx;
  const int y = (int)gy;

  const size_t k = ((size_t)y * (size_t)w + (size_t)x) * 4;
  const float3 c = (float3)(buf[k], buf[k + 1], buf[k + 2]);
  const float yv = lr * c.x + lg * c.y + lb * c.z;
  const float3 o = fmax(yv + saturation * (c - yv), (float3)(0.0f));
  buf[k] = o.x;
  buf[k + 1] = o.y;
  buf[k + 2] = o.z;
}

/* ── light trail ───────────────────────────────────────────────────────── */

__kernel void opticalbloom_trail_extract(__read_only image2d_t in,
                                         __global float *out,
                                         const int iw,
                                         const int ih,
                                         const int ow,
                                         const int oh,
                                         const int factor,
                                         const float lr,
                                         const float lg,
                                         const float lb,
                                         const float t0,
                                         const float t1)
{
  if(iw <= 0 || ih <= 0 || ow <= 0 || oh <= 0 || factor <= 0) return;
  const size_t gx = get_global_id(0);
  const size_t gy = get_global_id(1);
  if(gx >= (size_t)ow || gy >= (size_t)oh) return;
  const int i = (int)gx;
  const int j = (int)gy;

  const int x0 = i * factor;
  const int y0 = j * factor;
  const int x1 = min(x0 + factor, iw);
  const int y1 = min(y0 + factor, ih);

  float3 acc = (float3)(0.0f);
  int count = 0;
  for(int y = y0; y < y1; y++)
    for(int x = x0; x < x1; x++)
    {
      const float4 p = read_imagef(in, sampleri, (int2)(x, y));
      const float Y = lr * p.x + lg * p.y + lb * p.z;
      acc += _ob_soft_knee(Y, t0, t1) * fmax(p.xyz, (float3)(0.0f));
      count++;
    }

  const float inv = count ? 1.0f / (float)count : 0.0f;
  const size_t k = ((size_t)j * (size_t)ow + (size_t)i) * 4;
  out[k] = acc.x * inv;
  out[k + 1] = acc.y * inv;
  out[k + 2] = acc.z * inv;
  out[k + 3] = 0.0f;
}

__kernel void opticalbloom_trail_rotate(__global const float *src,
                                        __global float *dst,
                                        const int ww,
                                        const int wh,
                                        const int rw,
                                        const int rh,
                                        const float c,
                                        const float s)
{
  if(ww <= 0 || wh <= 0 || rw <= 0 || rh <= 0) return;
  const size_t gx = get_global_id(0);
  const size_t gy = get_global_id(1);
  if(gx >= (size_t)rw || gy >= (size_t)rh) return;
  const int u = (int)gx;
  const int v = (int)gy;

  const float cx = 0.5f * (float)(ww - 1);
  const float cy = 0.5f * (float)(wh - 1);
  const float rcx = 0.5f * (float)(rw - 1);
  const float rcy = 0.5f * (float)(rh - 1);
  const float du = (float)u - rcx;
  const float dv = (float)v - rcy;
  const float4 val = _ob_bilinear_zero(src, ww, wh,
                                       cx + du * c + dv * s,
                                       cy - du * s + dv * c);

  const size_t k = ((size_t)v * (size_t)rw + (size_t)u) * 4;
  dst[k] = val.x;
  dst[k + 1] = val.y;
  dst[k + 2] = val.z;
  dst[k + 3] = val.w;
}

__kernel void opticalbloom_trail_unrotate(__global const float *src,
                                          __global float *dst,
                                          const int ww,
                                          const int wh,
                                          const int rw,
                                          const int rh,
                                          const float c,
                                          const float s)
{
  if(ww <= 0 || wh <= 0 || rw <= 0 || rh <= 0) return;
  const size_t gx = get_global_id(0);
  const size_t gy = get_global_id(1);
  if(gx >= (size_t)ww || gy >= (size_t)wh) return;
  const int x = (int)gx;
  const int y = (int)gy;

  const float cx = 0.5f * (float)(ww - 1);
  const float cy = 0.5f * (float)(wh - 1);
  const float rcx = 0.5f * (float)(rw - 1);
  const float rcy = 0.5f * (float)(rh - 1);
  const float dx = (float)x - cx;
  const float dy = (float)y - cy;
  const float4 val = _ob_bilinear_zero(src, rw, rh,
                                       rcx + dx * c - dy * s,
                                       rcy + dx * s + dy * c);

  const size_t k = ((size_t)y * (size_t)ww + (size_t)x) * 4;
  dst[k] = val.x;
  dst[k + 1] = val.y;
  dst[k + 2] = val.z;
  dst[k + 3] = val.w;
}

__kernel void opticalbloom_trail_run(__global float *buf,
                                     __global float *back,
                                     const int rw,
                                     const int rh,
                                     const float ar,
                                     const float ag,
                                     const float ab,
                                     const int both_ways)
{
  if(rw <= 0 || rh <= 0) return;
  const size_t gv = get_global_id(0);
  if(gv >= (size_t)rh) return;
  const int v = (int)gv;

  const float3 a = (float3)(ar, ag, ab);
  const float3 b = (float3)(1.0f) - a;
  const float3 norm = (float3)(1.0f) / ((float3)(1.0f) + a);
  const size_t row = (size_t)v * (size_t)rw;

  if(!both_ways)
  {
    float3 acc = (float3)(0.0f);
    for(int u = 0; u < rw; u++)
    {
      const size_t k = (row + (size_t)u) * 4;
      const float3 x = (float3)(buf[k], buf[k + 1], buf[k + 2]);
      acc = b * x + a * acc;
      buf[k] = acc.x;
      buf[k + 1] = acc.y;
      buf[k + 2] = acc.z;
    }
    return;
  }

  float3 acc = (float3)(0.0f);
  for(int u = 0; u < rw; u++)
  {
    const size_t k = (row + (size_t)u) * 4;
    const float3 x = (float3)(buf[k], buf[k + 1], buf[k + 2]);
    back[k] = x.x;
    back[k + 1] = x.y;
    back[k + 2] = x.z;
    acc = b * x + a * acc;
    buf[k] = acc.x;
    buf[k + 1] = acc.y;
    buf[k + 2] = acc.z;
  }

  float3 bw = (float3)(0.0f);
  for(int u = rw - 1; u >= 0; u--)
  {
    const size_t k = (row + (size_t)u) * 4;
    const float3 x = (float3)(back[k], back[k + 1], back[k + 2]);
    bw = b * x + a * bw;
    const float3 f = (float3)(buf[k], buf[k + 1], buf[k + 2]);
    const float3 o = (f + bw - b * x) * norm;
    buf[k] = o.x;
    buf[k + 1] = o.y;
    buf[k + 2] = o.z;
  }
}

/* ── composition ───────────────────────────────────────────────────────── */

__kernel void opticalbloom_combine(__read_only image2d_t in,
                                   __write_only image2d_t out,
                                   __global const float *near_buf,
                                   __global const float *wide_buf,
                                   __global const float *star_buf,
                                   __global const float *flare_buf,
                                   __global const float *trail_buf,
                                   const int iw,
                                   const int ih,
                                   const int ow,
                                   const int oh,
                                   const int ox,
                                   const int oy,
                                   const int nw,
                                   const int nh,
                                   const int ww,
                                   const int wh,
                                   const int fw,
                                   const int fh,
                                   const int tww,
                                   const int tth,
                                   const float lr,
                                   const float lg,
                                   const float lb,
                                   const float t0,
                                   const float t1,
                                   const float near_weight,
                                   const float wide_weight,
                                   const float strength,
                                   const float scatter,
                                   const float star_strength,
                                   const float flare_strength,
                                   const float saturation,
                                   const float halation,
                                   const float tr,
                                   const float tg,
                                   const float tb,
                                   const float hr,
                                   const float hg,
                                   const float hb,
                                   const int do_halo,
                                   const int do_stars,
                                   const int do_flare,
                                   const int colorize,
                                   const float flare_off,
                                   const float flare_inv,
                                   const float trail_strength,
                                   const float trail_inv,
                                   const int do_trail,
                                   const int split_mode,
                                   const float split_dx,
                                   const float split_dy,
                                   const float split_px,
                                   const float split_cx,
                                   const float split_cy)
{
  if(ow <= 0 || oh <= 0) return;
  if(do_halo && (nw <= 0 || nh <= 0 || ww <= 0 || wh <= 0)) return;
  if(do_stars && (ww <= 0 || wh <= 0)) return;
  if(do_flare && (fw <= 0 || fh <= 0)) return;
  if(do_trail && (tww <= 0 || tth <= 0)) return;
  const size_t gi = get_global_id(0);
  const size_t gj = get_global_id(1);
  if(gi >= (size_t)ow || gj >= (size_t)oh) return;
  const int i = (int)gi;
  const int j = (int)gj;

  const int xi = i + ox;
  const int yj = j + oy;
  const float4 p = read_imagef(in, sampleri, (int2)(xi, yj));
  const float3 lum = (float3)(lr, lg, lb);
  const float3 tint_rgb = (float3)(tr, tg, tb);
  const float3 hal_rgb = (float3)(hr, hg, hb);

  const float y = lr * p.x + lg * p.y + lb * p.z;
  const float weight = _ob_soft_knee(y, t0, t1);
  const float3 e = fmax(p.xyz, (float3)(0.0f)) * weight;

  // 2x2 and 4x4 averages are centered at full-res index 0.5 and 1.5,
  // hence the different half-pixel offsets in the two sampling grids
  const float u0 = ((float)xi - 0.5f) * 0.5f;
  const float v0 = ((float)yj - 0.5f) * 0.5f;
  const float u1 = ((float)xi - 1.5f) * 0.25f;
  const float v1 = ((float)yj - 1.5f) * 0.25f;

  float sdx = 0.0f;
  float sdy = 0.0f;
  if(split_mode)
  {
    if(split_mode == 1)
    {
      sdx = split_dx;
      sdy = split_dy;
    }
    else
    {
      const float rx = (float)xi - split_cx;
      const float ry = (float)yj - split_cy;
      const float len = sqrt(rx * rx + ry * ry);
      if(len > 1e-3f)
      {
        sdx = split_px * rx / len;
        sdy = split_px * ry / len;
      }
    }
  }

  float3 near_px = (float3)(0.0f);
  float3 wide_px = (float3)(0.0f);
  float3 halo;
  if(do_halo)
  {
    if(split_mode)
    {
      // sampling at -offset moves the drawn channel to +offset
      const float4 nc = _ob_bilinear(near_buf, nw, nh, u0, v0);
      const float4 nr = _ob_bilinear(near_buf, nw, nh,
                                     u0 - sdx * 0.5f, v0 - sdy * 0.5f);
      const float4 nb = _ob_bilinear(near_buf, nw, nh,
                                     u0 + sdx * 0.5f, v0 + sdy * 0.5f);
      const float4 wc = _ob_bilinear(wide_buf, ww, wh, u1, v1);
      const float4 wr = _ob_bilinear(wide_buf, ww, wh,
                                     u1 - sdx * 0.25f, v1 - sdy * 0.25f);
      const float4 wb = _ob_bilinear(wide_buf, ww, wh,
                                     u1 + sdx * 0.25f, v1 + sdy * 0.25f);
      near_px = (float3)(nr.x, nc.y, nb.z);
      wide_px = (float3)(wr.x, wc.y, wb.z);
    }
    else
    {
      near_px = _ob_bilinear(near_buf, nw, nh, u0, v0).xyz;
      wide_px = _ob_bilinear(wide_buf, ww, wh, u1, v1).xyz;
    }
    halo = near_weight * near_px + wide_weight * wide_px;
  }
  else
  {
    halo = e;
  }

  if(colorize)
    halo = _ob_colorize(halo, lum, saturation, tint_rgb);

  if(halation > 0.0f)
  {
    if(do_halo)
    {
      // film halation is chromatic: red spreads through the wider scale more
      // strongly, blue stays tighter
      const float3 bias = (float3)(0.25f, 0.0f, -0.25f);
      const float3 hw_c = clamp((float3)(wide_weight) + bias, 0.0f, 1.0f);
      const float3 hraw = (1.0f - hw_c) * near_px + hw_c * wide_px;
      halo += halation * hal_rgb * hraw * fmin(hraw, (float3)(2.0f));
    }
    else
    {
      const float yh = dot(halo, lum);
      // quadratic up to 2.0, then linear: the red scatter comes from the
      // brightest highlights rather than from the whole glow
      const float hw = halation * yh * fmin(yh, 2.0f);
      halo += hw * hal_rgb;
    }
  }

  float3 star = (float3)(0.0f);
  if(do_stars) star = _ob_bilinear(star_buf, ww, wh, u1, v1).xyz;

  float3 ghost = (float3)(0.0f);
  if(do_flare)
  {
    const float uf = ((float)xi - flare_off) * flare_inv;
    const float vf = ((float)yj - flare_off) * flare_inv;
    ghost = _ob_bilinear(flare_buf, fw, fh, uf, vf).xyz;
    if(colorize)
      ghost = _ob_colorize(ghost, lum, saturation, tint_rgb);
  }

  float3 trail = (float3)(0.0f);
  if(do_trail)
  {
    const float tu = ((float)xi + 0.5f) * trail_inv - 0.5f;
    const float tv = ((float)yj + 0.5f) * trail_inv - 0.5f;
    if(split_mode)
    {
      const float tx = sdx * trail_inv;
      const float ty = sdy * trail_inv;
      const float4 tc = _ob_bilinear(trail_buf, tww, tth, tu, tv);
      const float4 tr = _ob_bilinear(trail_buf, tww, tth, tu - tx, tv - ty);
      const float4 tb = _ob_bilinear(trail_buf, tww, tth, tu + tx, tv + ty);
      trail = (float3)(tr.x, tc.y, tb.z);
    }
    else
    {
      trail = _ob_bilinear(trail_buf, tww, tth, tu, tv).xyz;
    }
    if(colorize)
      trail = _ob_colorize(trail, lum, saturation, tint_rgb);
    if(halation > 0.0f)
    {
      const float yt = dot(trail, lum);
      const float hw = halation * yt * fmin(yt, 2.0f);
      trail += hw * hal_rgb;
    }
  }

  float3 v = p.xyz - scatter * e + strength * halo
             + (do_stars ? star_strength * star : (float3)(0.0f))
             + (do_flare ? flare_strength * ghost : (float3)(0.0f))
             + (do_trail ? trail_strength * trail : (float3)(0.0f));
  v = fmax(v, (float3)(0.0f));

  write_imagef(out, (int2)(i, j), (float4)(v, p.w));
}

__kernel void opticalbloom_pointwise(__read_only image2d_t in,
                                     __write_only image2d_t out,
                                     const int iw,
                                     const int ih,
                                     const int ow,
                                     const int oh,
                                     const int ox,
                                     const int oy,
                                     const float lr,
                                     const float lg,
                                     const float lb,
                                     const float t0,
                                     const float t1,
                                     const float add)
{
  if(ow <= 0 || oh <= 0) return;
  const size_t gi = get_global_id(0);
  const size_t gj = get_global_id(1);
  if(gi >= (size_t)ow || gj >= (size_t)oh) return;
  const int i = (int)gi;
  const int j = (int)gj;

  const float4 p = read_imagef(in, sampleri, (int2)(i + ox, j + oy));
  const float y = lr * p.x + lg * p.y + lb * p.z;
  const float weight = _ob_soft_knee(y, t0, t1);

  float4 o = p;
  if(weight > 0.0f)
  {
    const float3 e = fmax(p.xyz, (float3)(0.0f)) * weight;
    const float3 v = fmax(p.xyz + add * e, (float3)(0.0f));
    o = (float4)(v, p.w);
  }

  write_imagef(out, (int2)(i, j), o);
}

__kernel void opticalbloom_clear(__global float *buf, const ulong n)
{
  const size_t k = get_global_id(0);
  if((ulong)k >= n || k > (size_t)-1 / 4) return;
  const size_t o = k * 4;
  buf[o] = 0.0f;
  buf[o + 1] = 0.0f;
  buf[o + 2] = 0.0f;
  buf[o + 3] = 0.0f;
}

__kernel void opticalbloom_copy_roi(__read_only image2d_t in,
                                    __write_only image2d_t out,
                                    const int ow,
                                    const int oh,
                                    const int ox,
                                    const int oy)
{
  if(ow <= 0 || oh <= 0) return;
  const size_t gi = get_global_id(0);
  const size_t gj = get_global_id(1);
  if(gi >= (size_t)ow || gj >= (size_t)oh) return;
  const int i = (int)gi;
  const int j = (int)gj;
  write_imagef(out, (int2)(i, j),
               read_imagef(in, sampleri, (int2)(i + ox, j + oy)));
}

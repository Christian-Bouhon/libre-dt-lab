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
      opticalbloom_convolve1d   <- _convolve_1d_4c_kernel()
      opticalbloom_accumulate   <- the weighted sum of _stars_generate()
      opticalbloom_flare_add    <- one source/ghost of _flare_draw_sources()
      opticalbloom_saturate     <- _saturate_4c()
      opticalbloom_combine      <- the composition loop of process()
      opticalbloom_pointwise    <- _process_pointwise()
      opticalbloom_clear        <- the memset of the star and flare buffers
      opticalbloom_copy_roi     <- dt_iop_copy_image_roi() on the device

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

static inline float _ob_soft_knee(const float y, const float t0, const float t1)
{
  if(y <= t0) return 0.0f;
  if(t1 <= t0 || y >= t1) return 1.0f;
  const float x = (y - t0) / (t1 - t0);
  return x * x * (3.0f - 2.0f * x);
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
  const int px = get_global_id(0);
  const int py = get_global_id(1);
  if(px >= ow || py >= oh) return;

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
  const int px = get_global_id(0);
  const int py = get_global_id(1);
  if(px >= ow || py >= oh) return;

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

__kernel void opticalbloom_box(__global const float *in,
                               __global float *out,
                               const int iw,
                               const int ih,
                               const int ow,
                               const int oh,
                               const int box)
{
  const int px = get_global_id(0);
  const int py = get_global_id(1);
  if(px >= ow || py >= oh) return;

  const int x0 = px * box;
  const int y0 = py * box;
  const int x1 = min(x0 + box, iw);
  const int y1 = min(y0 + box, ih);

  float3 sum = (float3)(0.0f);
  for(int y = y0; y < y1; y++)
    for(int x = x0; x < x1; x++)
    {
      const size_t k = ((size_t)y * (size_t)iw + (size_t)x) * 4;
      sum += (float3)(in[k], in[k + 1], in[k + 2]);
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
  const int x = get_global_id(0);
  const int y = get_global_id(1);
  if(x >= w || y >= h) return;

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
  const int x = get_global_id(0);
  const int y = get_global_id(1);
  if(x >= w || y >= h) return;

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
                                     const float ca,
                                     const float soft,
                                     const float rim_c,
                                     const float rim_w,
                                     const float ring_a,
                                     const int blades)
{
  const int li = get_global_id(0);
  const int lj = get_global_id(1);
  if(li >= bw || lj >= bh) return;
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

  const float color[3] = { c0, c1, c2 };
  const size_t o = ((size_t)j * (size_t)fw + (size_t)i) * 4;

  for(int c = 0; c < 3; c++)
  {
    const float rc = r * (1.0f + (c == 0 ? ca : (c == 2 ? -ca : 0.0f)));
    // the transition never gets thinner than a pixel
    const float ew = fmax(soft * rc, 1.0f);
    const float rho = d / rc;
    const float edge = 1.0f - _ob_edge_smooth(rc - ew, rc + ew, d);
    const float body = 0.55f + 0.45f * rho * rho;   // darker center
    const float t = (rho - rim_c) / rim_w;
    const float rim = ring_a * 1.6f * exp(-t * t);  // bright rim
    flare[o + c] += color[c] * peak * edge * (body + rim);
  }
}

__kernel void opticalbloom_saturate(__global float *buf,
                                    const int w,
                                    const int h,
                                    const float lr,
                                    const float lg,
                                    const float lb,
                                    const float saturation)
{
  const int x = get_global_id(0);
  const int y = get_global_id(1);
  if(x >= w || y >= h) return;

  const size_t k = ((size_t)y * (size_t)w + (size_t)x) * 4;
  const float3 c = (float3)(buf[k], buf[k + 1], buf[k + 2]);
  const float yv = lr * c.x + lg * c.y + lb * c.z;
  const float3 o = fmax(yv + saturation * (c - yv), (float3)(0.0f));
  buf[k] = o.x;
  buf[k + 1] = o.y;
  buf[k + 2] = o.z;
}

/* ── composition ───────────────────────────────────────────────────────── */

__kernel void opticalbloom_combine(__read_only image2d_t in,
                                   __write_only image2d_t out,
                                   __global const float *near_buf,
                                   __global const float *wide_buf,
                                   __global const float *star_buf,
                                   __global const float *flare_buf,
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
                                   const float flare_inv)
{
  const int i = get_global_id(0);
  const int j = get_global_id(1);
  if(i >= ow || j >= oh) return;

  const int xi = i + ox;
  const int yj = j + oy;
  const float4 p = read_imagef(in, sampleri, (int2)(xi, yj));
  const float3 lum = (float3)(lr, lg, lb);
  const float3 tint_rgb = (float3)(tr, tg, tb);
  const float3 hal_rgb = (float3)(hr, hg, hb);

  const float y = lr * p.x + lg * p.y + lb * p.z;
  const float weight = _ob_soft_knee(y, t0, t1);
  const float3 e = fmax(p.xyz, (float3)(0.0f)) * weight;

  // 2x2 and 4x4 averages are centered at full-res index 1.0 and 2.0,
  // hence the different half-pixel offsets in the two sampling grids
  const float u0 = ((float)xi - 0.5f) * 0.5f;
  const float v0 = ((float)yj - 0.5f) * 0.5f;
  const float u1 = ((float)xi - 1.5f) * 0.25f;
  const float v1 = ((float)yj - 1.5f) * 0.25f;

  float3 halo;
  if(do_halo)
  {
    const float3 n = _ob_bilinear(near_buf, nw, nh, u0, v0).xyz;
    const float3 w = _ob_bilinear(wide_buf, ww, wh, u1, v1).xyz;
    halo = near_weight * n + wide_weight * w;
  }
  else
  {
    halo = e;
  }

  if(colorize)
  {
    const float yh = dot(halo, lum);
    halo = fmax((yh + saturation * (halo - yh)) * tint_rgb, (float3)(0.0f));
  }

  if(halation > 0.0f)
  {
    const float yh = dot(halo, lum);
    // quadratic up to 2.0, then linear: the red scatter comes from the
    // brightest highlights rather than from the whole glow
    const float hw = halation * yh * fmin(yh, 2.0f);
    halo += hw * hal_rgb;
  }

  float3 star = (float3)(0.0f);
  if(do_stars) star = _ob_bilinear(star_buf, nw, nh, u1, v1).xyz;

  float3 ghost = (float3)(0.0f);
  if(do_flare)
  {
    const float uf = ((float)xi - flare_off) * flare_inv;
    const float vf = ((float)yj - flare_off) * flare_inv;
    ghost = _ob_bilinear(flare_buf, fw, fh, uf, vf).xyz;
    if(colorize)
    {
      const float yf = dot(ghost, lum);
      ghost = fmax((yf + saturation * (ghost - yf)) * tint_rgb, (float3)(0.0f));
    }
  }

  float3 v = p.xyz - scatter * e + strength * halo
             + (do_stars ? star_strength * star : (float3)(0.0f))
             + (do_flare ? flare_strength * ghost : (float3)(0.0f));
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
  const int i = get_global_id(0);
  const int j = get_global_id(1);
  if(i >= ow || j >= oh) return;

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

__kernel void opticalbloom_clear(__global float *buf, const int n)
{
  const int k = get_global_id(0);
  if(k >= n) return;
  const size_t o = (size_t)k * 4;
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
  const int i = get_global_id(0);
  const int j = get_global_id(1);
  if(i >= ow || j >= oh) return;
  write_imagef(out, (int2)(i, j),
               read_imagef(in, sampleri, (int2)(i + ox, j + oy)));
}

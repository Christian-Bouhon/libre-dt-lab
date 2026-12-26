## Libre DT-Lab 1.2.0 — mask eraser and preview comfort

- The assistant is marked experimental in Preferences. Its suggestions and
  the module list it may use can still change.
- The assistant can now use a vision model to describe the scene instead of
  asking it for slider values. With "send preview image" off, only the local
  deterministic fast path runs. With it on, a vision-capable model returns a
  short scene, light, color and issue diagnosis, and a local mapper turns it
  into bounded slider changes. If the vision path fails, the error is shown,
  the fast path handles that request, and the preview is turned off.
- Auto-refine is only offered with the preview image. When enabled, a second
  diagnosis runs on the provisional render and corrects only the remaining
  issues; if nothing remains or the pass fails, the first plan is kept.
- Tonal corrections now follow the tone & texture preference: Tone & Texture,
  Tone Equalizer, or the active module with Tone & Texture as fallback. The
  Tone & Texture path can move the pivot and the CSF adaptation, kept between
  40% and 60%.
- The assistant can apply a selected 3DCF color look automatically before the
  preview, in the lighttable batch and, when the darkroom panel is enabled, in
  the darkroom. The look uses the existing 3DCF presets and keeps the module's
  look opacity.
- The assistant panel is shown in the lighttable by default. The new
  "show the assistant in the darkroom" option in Preferences > Assistant is off
  by default and adds the same panel to the darkroom, where the automatic 3DCF
  pass now goes through the lighttable batch code path.
- Shadow lifting is measured on a central subject mask, so a bright studio
  background no longer hides crushed subject shadows in the global
  percentiles. A confident vision diagnosis reinforces the mask when it covers
  little of the frame.
- High-contrast renders now reduce the active tone mapper's own contrast and
  the tone engine's correction, each by half, instead of stacking another
  contrast increase on top.
- The lighttable per-image batch and group pre-processing now use the same
  vision diagnosis and mapper when the preview is on. Both apply the auto
  3DCF/AGX settings per image, tag and label applied images, and can refine
  per image or per group.
- Assistant batches now accept up to 100 images by default, show an estimated
  time remaining, and report how many images were applied, failed or left
  unchanged.
- Applied batch images also register an `Assistant: pretreated` collection
  preset filtering on the `assistant|pretreated` tag, so the triage selection
  is one click away. The end-of-batch report adds the strong-correction and
  low-confidence counts with a capped list of the images that most need a
  review, and a batch interrupted before completion can have its applied
  images reverted from the panel after a restart.
- Vision requests now use a larger model context, so a 1280 px preview and the
  repair or refine pass no longer overflow the server context. A context
  overflow is reported instead of being retried text-only with a generic plan.
- Group pre-processing is available from Preferences > Assistant. It stays off
  until enabled; it plans once per capture group, applies bounded per-image
  offsets, tags and labels the applied images, and keeps a job file that can be
  resumed: after an interruption, the panel offers a Resume button that skips
  the images already processed. Every image receives the group look as an
  offset from its own current settings, so it keeps its own base exposure. A
  per-image exposure offset never brightens an image that already clips its
  highlights. The job records, for every image, whether it
  was applied, left unchanged, rejected or failed, and why, so a finished run
  can be reviewed; job files written by older versions are still read.
- The assistant can keep an optional local journal of its decisions: one JSON
  line per proposal in the cache directory, with a short hash of the image, the
  proposed changes, the outcome, the context and, for group batches, the group
  and reference ids. A hashed condition key (camera, lens, ISO range, light
  level) is stored instead of raw metadata; there is still no file name, folder
  or GPS coordinate. It is off by default and observation only; Preferences >
  Assistant has the switch and a button that clears both the journal and its
  rotated copy.
- Added the optical bloom & glow module, a scene-referred RGB creative
  effect with soft highlight extraction, generalized-Gaussian-inspired
  diffusion profile, anisotropic glow, halo tint and chromatic halation,
  diffraction stars, one to five lens ghosts with an adjustable hue and
  varied hues from one ghost to the next, a directional light trail
  (symmetric streak or one-way motion) and a red/blue chromatic split of the
  glow, on CPU and OpenCL. When several optical effects are active, their
  controls are grouped into adaptive tabs so the module stays compact, and
  the highlight transition is fixed to one EV.
- Added an eraser to the drawn-mask panel. It paints a brush combined with
  "difference", removing the painted area from the mask built by the shapes
  above it; reorder it with the existing up/down controls. The button is
  disabled while the mask is empty.
- The mask preview now switches itself off when a module setting is changed,
  so the effect of the adjustment is visible instead of the overlay. Changing
  the mask or blend controls keeps the preview on.
- The mask preview also turns itself on when a shape is drawn, so the existing
  mask is visible while adding to or erasing from it.
- Right-click a shape name to duplicate it or open a properties popover with
  opacity and, when the shape supports them, size, feather, rotation,
  curvature and compression sliders. These edit the same properties as the
  mask manager and the mouse shortcuts. Duplicates keep the geometry and
  combine operator, and an AI object mask is duplicated as a whole.
- While a mask shape is being drawn, the mask is previewed as a red overlay on
  the color image. The "display mask" button still switches to the yellow mask
  view. Selecting a shape row shows the mask in red and highlights that shape's
  outline in red. With the mask elements shown, every outline is highlighted.
- Presets can now tell raw images with a color filter array from sRaw and
  linear DNG files such as DxO PureRAW output, so a lens-correction preset no
  longer applies to an already demosaiced file.
- 3DCF's highlight hue rotation now works in CIE xz instead of the RGB Abney
  approximation. Positive and negative settings keep their direction in every
  output color space, luminance is preserved exactly, and the rotation reaches
  the advertised 23 degrees instead of 46. The effect now fades in with the
  tone-mapped luminance, from moderate highlights to clipping, so it covers
  the upper highlights instead of only the pixels just below white, and deep
  shadows no longer rotate. Edits that set this slider to a nonzero value will
  render differently.
- 3DCF's highlight detail recovery now runs on the GPU. The OpenCL path
  rejected its own working images and silently fell back to the CPU, so
  exports with detail recovery enabled were much slower than they should be.
- 3DCF's highlight roll-off now desaturates toward the pixel's luminance
  instead of fixed white, preserving brightness and avoiding new clipping
  when the roll-off strength is raised.
- Added a pre-SSTS input highlight curve to 3DCF, applied on max(R,G,B) and
  preserving chromaticity and hue, with strength and shape controls plus the
  desaturation threshold moved to the advanced tab.
- The 3DCF module is now split into three tabs, tone, colors and advanced,
  instead of one long panel. The highlight hue rotation, highlight roll-off
  and desaturation threshold sit at the end of the colors tab. The active tab
  is remembered for the current photo and resets to tone for a new one.
- Fixed denoise (profiled) barely denoising luma in its default Y0U0V0
  color mode, where the luma channel was normalized several times too
  large, and where per-channel white balance exponents could tint neutral
  textures in chroma. New edits get the fixes; existing edits render as
  before and show a "fix Y0U0V0 luma normalization" option to switch to
  it.

## Libre DT-Lab 1.1.1 - opt-in AI assistant and provider presets

The AI assistant is now disabled by default and hidden from darkroom and
lighttable. Enabling it requires accepting a risk screen that covers cloud API
costs, batch and auto-refine request counts, and the photos that can leave the
machine when the preview image is enabled. A second warning covers the first
cloud provider selection. Disabling the assistant withdraws the consent, stops
a running request or batch, and hides the panel again. The preview image is
forced off each time the assistant is enabled.

The provider layer now has four adapters (Ollama, OpenAI-compatible, Google
Gemini and Anthropic Claude). OpenAI, DeepSeek, OpenRouter, Groq, Mistral, xAI,
Together, Fireworks, Perplexity, local servers and custom endpoints are presets
of the OpenAI-compatible adapter. Existing endpoints, models and secure key
slots are preserved.

The Microsoft Store/MSIX package is no longer built. Windows builds are
distributed from GitHub Releases as the Inno Setup installer and the portable
ZIP.

## Libre DT-Lab 1.1.0 — AI assistant and MCP server

This release adds an optional, local-first AI photography assistant and a
headless MCP server on top of the Libre DT-Lab 1.0.0 feature set.

AI ASSISTANT (DARKROOM)

- Native assistant panel that proposes conservative slider adjustments for the
  current image, with explicit Analyze / Apply / Revert steps and a progressive,
  revertible application.
- Metadata, slider values and local image statistics are sent as text by
  default. The 768 px preview is strictly opt-in ("send preview image") and only
  used by vision-capable models; providers such as Claude and Gemini are not
  text-only.
- Local Ollama models out of the box, plus optional DeepSeek, OpenAI,
  OpenRouter, Groq, Mistral, xAI, Together, Fireworks, Perplexity, Google Gemini
  and Anthropic Claude endpoints, each with its own secure key slot.
- Automatic refine, automatic 3DCF/AGX selection, deterministic exposure and a
  configurable lighttable batch (1 to 1000 images, default 10).
- Full setup, privacy and troubleshooting notes in `dev-doc/AI_ASSISTANT.md`.

MCP SERVER

- `libre-dt-lab-mcp` exposes the raw engine to AI agents over stdio, with a
  read-only mode for safe experiments. It is built by default
  (`-DUSE_MCP=OFF` or `./build.sh --disable-mcp` to disable it).
- Client setup and tool reference in `dev-doc/MCP.md` and `src/mcp/README.md`.

This release also includes the 1.0.0 white balance and chromatic adaptation
pipeline, the Libre DT-Lab modules and the native `.lab.xmp` sidecar format.

We're proud to announce the bug-fix release of darktable, 5.6.1!

## Libre DT-Lab — new white balance and chromatic adaptation pipeline

This fork introduces a reworked white balance workflow:

- The white balance module is now the single control surface for white
  balance and chromatic adaptation. Camera presets, the picker,
  temperature/tint and the advanced illuminant source drive the scene
  illuminant.
- New edits reference the raw channels to D65 before demosaicing. A hidden
  chromatic adaptation module then applies the scene adaptation plus gamut
  compression and clipping.
- Color calibration keeps its channel mixer and color checker calibration,
  while its CAT tab is hidden for new edits. Multiple color calibration
  instances are safe and never apply CAT twice.
- Legacy edits keep the previous white balance and color calibration
  pipeline unchanged.
- The new chromatic adaptation module supports OpenCL.

The github release is here: [https://github.com/darktable-org/darktable/releases/tag/release-5.6.1](https://github.com/darktable-org/darktable/releases/tag/release-5.6.1).

To build from source, do not use the autogenerated tarball provided by GitHub on the release page, download our tar.xz file instead. If you're just building for yourself without creating a package for some distribution, then using source code cloning in git is an even more convenient way.

The checksums are:

```
$ sha256sum darktable-5.6.1.tar.xz
  darktable-5.6.1.tar.xz

$ sha256sum darktable-5.6.1-x86_64.AppImage
  Darktable-5.6.1-x86_64.AppImage

$ sha256sum darktable-5.6.1-aarch64.AppImage
  Darktable-5.6.1-aarch64.AppImage

$ sha256sum darktable-5.6.1-x86_64.dmg
  darktable-5.6.1-x86_64.dmg

$ sha256sum darktable-5.6.1-arm64.dmg
  darktable-5.6.1-arm64.dmg

$ sha256sum darktable-5.6.1-win64.exe
  darktable-5.6.1-win64.exe

$ sha256sum darktable-5.6.1-woa64.exe
  darktable-5.6.1-woa64.exe
```

When updating from the stable 5.4 series, please bear in mind that your edits will be preserved during this process, but the new library and configuration will no longer be usable with 5.4.

You are strongly advised to take a backup first.

#### Important note: to make sure that darktable can keep on supporting the raw file format for your camera, *please* read [this post](https://discuss.pixls.us/t/raw-samples-wanted/5420?u=lebedevri) on how/what raw samples you can contribute to ensure that we have the *full* raw sample set for your camera under CC0 license!

Since darktable 5.6.0:

- ??? commits to darktable+rawspeed
- ??? pull requests handled
- ??? issues closed

_Please note that the darktable documentation is not currently
complete for release 5.6 and contributions are greatly
appreciated. Please see the [project
documentation](https://github.com/darktable-org/dtdocs#contributing)
for more information on how to contribute._

## The Big Ones

The following is a summary of the main features added to darktable
5.6.1. Please see the user manual for more details of the individual
changes (where available).

- N/A

## UI/UX Improvements

- Added a *file type* filter to the lighttable filter bar, to show only raw,
  sRaw (including linear DNG) or non-raw images.
- Pinned topbar filters can now be reordered independently of the order in
  which they were added.

## Performance Improvements

- Reverted increased preview pipe dimension for UI performance.

## Other Changes

- The AI assistant now talks only to a local or private-network model server
  (Ollama, LM Studio, vLLM or llama.cpp). Cloud providers, API keys and cloud
  models were removed; the optional preview image stays on your machine or
  private LAN.

## Bug Fixes

- Fixed a bug that left OpenCL AMD devices disabled on Windows
  systems.
- Fixed the assistant preferences showing a corrupted endpoint and reporting
  invalid UTF-8 after the local server detection completed.

- Fixed a bug in demosaic module resulting from bad green
  equilibration data.

- Fixed a bug preventing the tether mode to connect when using a non
  English UI.

- Fixed an out-of-bounds read in wavelet decomposition that could
  occasionally crash darktable when generating previews.

- Fixed an out-of-bounds write in path masks that could lead to
  crashes when two nodes overlapped exactly.

- Fixed a bug in the retouch module that would prevent cache
  invalidation after shape changes when blending is active.

- Fixed an out-of-bounds read in the code responsible for raster
  mask caching.

- Enforce darktable loading screen on windows systems to avoid
  darkroom refreshing issues.

- Fixed a bug in CPU opposed highlights code that could lead to out of
  memory crashes.

- Fixed a crash on Windows when auto-detecting an incompatible ONNX
  Runtime library, or when reopening preferences after configuring
  one.

- Fixed the preferences dialog blocking when opened on a slow or
  unreachable network. The AI model update check now runs in the
  background.

- Fixed a crash in neural restore raw denoise on raws where the
  visible area extends to the sensor edge, e.g. some phone
  tele-lens DNGs.

- Fixed the "add to the current collection" checkbox in neural
  restore being ignored when the global "ignore non-raw images"
  import filter is enabled.

- Fixed neural restore writing past the CFA buffer on 4-Bayer
  sensors (CYGM, RGBE). Output is now a Linear DNG.

- Fixed Sony embedded lens-correction tags being stripped from
  exported TIFF and DNG files. Re-imported files now offer the
  "embedded metadata" lens-correction mode again.

- Fixed a crash and white cast in neural restore preview on
  LINEAR-class images (Apple ProRAW, computational raws).

- Fixed sRaw images being rejected as unsupported by neural
  restore. They now route through the LINEAR pipeline.

- Fixed wrong blue colors for 16bit png exports.

- Fixed some subtle segment issues in highlights segmentation mode.

- Fixed two-finger scrolling falling through to zoom when drawing masks,
  scrolling now pans unless the active mask consumes the gesture.

- Fix feather rendering on path masks whose control points coincide
  with their corners; previously produced wildly displaced border
  lines instead of a proper offset outline.

- Fixed the on-screen rating message showing the wrong value when
  rating multiple images at once (for example, clearing 1-star still
  reported rating 1).

- Fixed a bug leading to subtle color errors after history changes.

- Fixed lighttable full preview jumping to the first image when
  rejecting with filmstrip auto-scroll disabled and the collection
  filtered to hide rejected images.

- Fixed the image index and filmstrip selection in culling mode not
  updating when navigating with the arrow keys.

- Fixed lighttable filemanager scrolling to the top when assigning
  a star rating or color label while the first row was only partly
  visible.

- Fixed exposure's area mapping blowing out the image when its target
  lightness was set to zero. Such a target cannot be reached, so the
  correction is now left alone instead.

- Fixed highlights laplacian OpenCL code.

- Fixed OpenCL input gamma corrected scaling for some devices.

- Fixed an OpenCL error in filmicrgb leading to wrong masks.

- Fixed highlights modes for 4BAYER (CYGM/RGBE) raws, only clipping mode
  is available for those.

- Fixed highlights modes for 4BAYER (CYGM/RGBE) raws, only clipping mode
  is available for those.

## Lua

### API Version

- N/A

### New Features

- N/A

### Bug Fixes

- Stop script_manager from starting twice and causing a stack overflow.

- Change to user installed scripts directory before updating.

### New Scripts

- N/A

### Other Lua changes

- N/A

## Notes

- When exporting to AVIF, EXR, JPEG XL, or XCF, selecting specific
  metadata (e.g. geo-tag or creator) is not currently possible. For
  AVIF, EXR, JPEG XL, and XCF formats, darktable will not include any
  metadata fields unless the user selects all of the checkboxes in the
  export module's preference options.

- Starting with release 5.4, macOS versions older than 14.0 are no
  longer supported on Apple Silicon Macs, nor older than macOS 15 on
  Intel Macs.

## Changed Dependencies

### Mandatory

- N/A

### Optional

- N/A

## Camera support, compared to 5.6.0

### Base Support

- N/A

### White Balance Presets

- N/A

### Noise Profiles

- N/A

### Missing Compression Mode Support

- Apple ProRAW DNGs
- CinemaDNG lossless (Blackmagic, some DJI, etc.) and lossy (Blackmagic)
- DNG 1.7 using JPEG XL (Adobe enhanced, Samsung Expert RAW)
- Fujifilm lossy RAFs
- Nikon high efficiency NEFs
- Phase One other than IIQ L
- Sony ARW 4.0/5.0 downsized lossless ("M" for full-frame, "S" for full-frame & APS-C)
- Sony ARW 6.0 compressed and compressed (HQ)

### Suspended Support

Support for the following cameras is suspended because no samples are available on https://raw.pixls.us:

- Creo/Leaf Aptus 22(LF3779)/Hasselblad H1
- Fujifilm IS-1
- Kodak EasyShare Z980
- Leaf Aptus-II 5(LI300059)/Mamiya 645 AFD
- Leaf Credo 60
- Leaf Credo 80
- Olympus SP320
- Phase One IQ250
- ST Micro STV680

## Translations

- Czech
- German
- European Spanish
- Finnish
- French
- Hungarian
- Japanese
- Norwegian Bokmål
- Dutch
- Polish
- Brazilian Portuguese
- Russian
- Slovenian
- Albanian
- Swedish
- Ukrainian
- Chinese (Simplified)
- Chinese (Traditional)

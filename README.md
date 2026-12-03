# Libre DT-Lab

![Logo](data/pixmaps/256x256/libre-dt-lab.png)

> **Libre DT-Lab is an independent fork.**
> It is not affiliated with, endorsed by or sponsored by the darktable project.
>
> Detailed upstream build instructions and the FAQ are kept in
> [README.darktable.md](README.darktable.md).

**Libre DT-Lab** is an experimental fork of [darktable](https://www.darktable.org/), an open source photography workflow application and non-destructive RAW developer.

This fork serves as a development lab for exploring new approaches to the photographic workflow. It includes original modules and modifications to existing tools that are not yet part of the official darktable release.

---

## What's different from darktable

### New module, Tone & Texture
A multi-scale tonal and contrast processing module for scene-referred linear RGB space, fully compatible with Rec.2020 wide-gamut workflows.

**Architecture:**
- Five interdependent frequency scales using Edge-aware Image Guided Filtering (EIGF)
- **Global contrast** via a Contrast Sensitivity Function (CSF) centered on middle gray (0.1845)
- **Pyramidal local contrast**, micro to extended, driven by a spatial blending parameter
- **Tone controls** for shadows and highlights, evaluated on a low-frequency base so local contrast is preserved
- **Chromatic contrast**, colorimetric (red/blue channel difference) and colorful (warm/cool separation)
- Automatic resolution adaptation, normalized to 36 MP sensor as reference

Built upon the proof-of-concept algorithm proposed by WileCoyote:
https://discuss.pixls.us/t/experiments-with-a-scene-referred-local-contrast-module-proof-of-concept/55402

### Enhanced module, Basecurve (scene-referred workflow)
Extended basecurve with an adaptive tone-mapping engine layered on top of the
reference curve, selectable through four workflows:

- **display** — the classic display-referred curve
- **kinematic** — ACES 1.0 curve (Narkowicz 2016) with a luminance-adaptive
  shoulder `k = 1 + α × Jz²` (JzAzBz) that protects already-bright areas from
  highlight crushing
- **dynamic** — ACES RRT/ODT approximation (BakingLab RRTAndODTFit) with the same
  adaptive JzAzBz shoulder
- **cinematic DRT** — an OpenDRT-inspired colour appearance pipeline in Oklab:
  UCS saturation balance, gamut-safe chroma compression, vector-norm/purity
  grading (contrast-brilliance, highlight gain, shadow lift) and highlight
  hue/saturation correction

Additional tools:

- Lightness-independent gamut compression with separate cyan/magenta/yellow
  thresholds and limits
- Color look matrix (11 presets) with look opacity
- Luminance reference selectable between sRGB/Rec.709, AdobeRGB and Rec. 2020
- Highlight roll-off control

### New module, 3DCF (3D Colorimetric Film)
A global tone mapping module built on the official **ACES 2.0 SSTS** (Single-Stage
Tone Scale), the "texture of light" of the ACES 2.0 reference rendering, combined
with a spectral-gamut film simulation.

- **ACES 2.0 SSTS**, Michaelis-Menten parametric curve with flare compensation
- Spectral film gamut handling in CIE xy chromaticity space (Spektrafilm-inspired),
  preserving perceived hue while smoothly compressing out-of-gamut colors
- Full parameter set: contrast, contrast pivot, gamma, toe/shoulder power, vibrance,
  chromatic boost, peak luminance, input exposure, Abney rotation (hue roll-off),
  highlight desaturation with threshold, gamut knee/steepness, detail recovery
- Display targets: sRGB, Rec. 2020, Display P3, ProPhoto RGB, Adobe RGB
- 11 color looks (neutral to authentic cinema), with look opacity
- CPU and OpenCL GPU implementations

### New module, ACES 2.0 Reference Rendering
The ACES 2.0 CAM DRT (colour appearance model display rendering transform),
faithful to the official ACES 2.0 reference output transform (April 2025).

- Working-space agnostic: converts from/to the pipe's profile internally via ACES AP1 (D60)
- CAT16-based JMh pipeline: `pipe RGB → AP1 → XYZ → ×100 nits → CAT16 JMh`
- Tone mapping in JMh (display-J tonescale) + chroma compression, then double gamut
  compression (JMh and AP1)
- AP0/AP1 matrices per SMPTE ST 2065-1

### Tone-mapping (TM) selector
A tone-mapping workflow selector in the bottom toolchain modulegroups that swaps
the active tone mapper with one click, while keeping all other modules untouched:

- none · filmic · sigmoid · AgX · basecurve · 3DCF · ACES 2.0

Selecting an entry automatically disables the other tone mappers, loads and enables
the chosen one, expands it and switches to its module group. The selector is
synchronized with the quick-access preset panel and stored in the workflow
setting.

### AI assistant (experimental, opt-in)
A darkroom assistant that proposes **slider adjustments** for the image you are
editing. You review each proposal, then use **Analyze**, **Apply** and **Revert**.
Edits are non-destructive, and suggestions can be inaccurate: results depend
heavily on the model you choose.

- **Disabled by default.** The panel is hidden in darkroom and lighttable until
  you enable it in *Preferences > Assistant*. Enabling it requires accepting a
  risk screen covering cloud costs and the photos that can leave your machine;
  a restart is then required. Disabling it hides the panel and withdraws the
  consent.
- **Four API adapters:** Ollama, OpenAI-compatible, Google Gemini and Anthropic
  Claude. The OpenAI-compatible adapter covers OpenAI, DeepSeek, OpenRouter,
  Groq, Mistral, xAI, Together AI, Fireworks AI, Perplexity, local servers
  (LM Studio, vLLM, llama.cpp) and a custom endpoint through presets.
- **Local first:** Ollama or a local OpenAI-compatible server works offline,
  with no account and no API key. Cloud providers are optional and use your own
  API key. A second warning appears the first time you select a cloud preset.
- **What is sent to a cloud provider:** text and numbers only (camera and lens
  data, current slider values, simple image statistics and your request), never
  file names, GPS coordinates, serial numbers or the original file. An optional
  **preview image** (1280 px JPEG, no metadata) is **off by default** and is
  reset off each time the assistant is enabled. It may contain faces, people,
  documents, screens or location clues.
- Keys are stored only in your system's secure store (GNOME Keyring, KWallet,
  macOS Keychain or Windows Credential Manager), one slot per preset. The
  developer receives nothing: there is no server and no telemetry.

Setup and details: [dev-doc/AI_ASSISTANT.md](dev-doc/AI_ASSISTANT.md). Privacy:
see the [privacy policy](docs/privacy-policy.md).

### Detachable modules
Module headers can show a **detach button** (enable via *preferences → darkroom →
modules → "show detach button in module headers"*), which moves the entire module
panel into a separate window.

- The detached window keeps the module's enable/disable toggle in its header
- The module keeps a placeholder in the panel; clicking detach again re-attaches it
- Uses the same settings and history as the in-place module

### Native sidecar format :`.lab.xmp`
Libre DT-Lab writes sidecars as `image.ext.lab.xmp` instead of `image.ext.xmp`.

This allows **safe coexistence** with darktable on the same image library:
- Libre DT-Lab reads and writes `.lab.xmp` (native)
- If no `.lab.xmp` exists, falls back to reading `.xmp` (darktable compatibility)
- darktable is never affected by Libre DT-Lab edits

### Separate configuration directory
Configuration and cache are stored in `~/.config/libre-dt-lab/` and `~/.cache/libre-dt-lab/`, completely separate from darktable.

---

## Download

Pre-built stable packages are available in the [latest release](https://github.com/Christian-Bouhon/libre-dt-lab/releases/latest) section. Development builds are published in the [Main prerelease](https://github.com/Christian-Bouhon/libre-dt-lab/releases/tag/Main).

### Linux AppImage
```bash
chmod +x libre-dt-lab-*-x86-64.AppImage
./libre-dt-lab-*-x86-64.AppImage
```

For ARM64, use `libre-dt-lab-*-aarch64.AppImage`.

### Windows
Download `libre-dt-lab-*-win64.exe` for the Inno Setup installer, or
`libre-dt-lab-portable-win64.zip` for the portable build. The Microsoft Store
package is no longer built; Windows builds are distributed from GitHub
Releases.

---

## Build from source

### Dependencies (Ubuntu/Debian)
```bash
sudo apt install build-essential cmake ninja-build \
    libgtk-3-dev liblcms2-dev liblensfun-dev \
    libsqlite3-dev libcurl4-gnutls-dev libpng-dev \
    libtiff5-dev libexiv2-dev libpugixml-dev \
    libgphoto2-dev libgmic-dev intltool
```

### Compile
```bash
git clone https://github.com/Christian-Bouhon/libre-dt-lab.git
cd ./libre-dt-lab
git submodule init
git submodule update --init --recursive
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DUSE_AI=ON
cmake --build build -- -j$(nproc)
sudo cmake --install build
```

For platform-specific dependencies, troubleshooting and the upstream FAQ, see
[README.darktable.md](README.darktable.md).

`-DUSE_AI=ON` enables the optional ONNX-based AI modules and requires ONNX
Runtime; omit it if you do not need them. The installed binary is
`libre-dt-lab`.

---

### Relationship with darktable

Libre DT-Lab is a friendly laboratory built on top of darktable, not a competitor.
Think of it as a workbench where new ideas can be tested and refined freely, without the constraints of a large open source project. All original copyright headers are preserved, and new code is contributed under the same GPLv3 license.
My recent developments are available here for anyone who wishes to use them, study them, or draw inspiration from them.
Feedback and contributions are very welcome, this is a lab, not a cathedral. 🔬

Libre DT-Lab is an independent fork. It is **not affiliated with, endorsed by or
sponsored by** the darktable project.


---

## ⚠️ Important notes

- This is **experimental software**, use with caution
- Database schema may differ from official darktable, **use a separate library**
- The `.lab.xmp` sidecar format is specific to Libre DT-Lab
- The **AI assistant is experimental and disabled by default**. Its suggestions can be wrong; review them before applying
- If you enable a **cloud AI provider**, your request data is sent to that provider (see [AI assistant](#ai-assistant-experimental-opt-in) and the [privacy policy](docs/privacy-policy.md))

---

## License

GNU General Public License v3.0, see [LICENSE](LICENSE) for details.

Third-party components and their licences are listed in
[THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).

## Privacy

No telemetry, no analytics, no user accounts. See the
[privacy policy](docs/privacy-policy.md) ([français](docs/privacy-policy.fr.md)).

---

## Credits

- [darktable project](https://www.darktable.org/) and all its contributors
- [RapidRAW](https://github.com/CyberTimon/RapidRAW) by Timon Käch, inspiration for the RCD green debias (independent GPL reimplementation)
- Hanno Schwalm, darktable RCD cardinal-eps, Markesteijn precision and CPU/OpenCL parity fixes
- [WileCoyote, original local contrast proof-of-concept](https://discuss.pixls.us/t/experiments-with-a-scene-referred-local-contrast-module-proof-of-concept/55402)
- [XYZ sigmoid curve (GIMP 3 plug-in), inspiration for the 3DCF X/Z chroma contrast](https://discuss.pixls.us/t/python-plug-in-for-gimp3-xyz-sigmoid-curve/60096)
- Academy of Motion Picture Arts and Sciences (A.M.P.A.S.), ACES 2.0 reference code (see [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md))
- [BakingLab](https://github.com/TheRealMJP/BakingLab) by MJP, `RRTAndODTFit` by Stephen Hill (MIT)
- Krzysztof Narkowicz, [ACES filmic tone mapping curve](https://knarkowicz.wordpress.com/2016/01/06/aces-filmic-tone-mapping-curve/) (2016)
- Jed Smith, [OpenDRT](https://github.com/jedypod/open-display-transform) and [gamut-compress](https://github.com/jedypod/gamut-compress), inspiration for the vector norm and gamut compression
- Andrea Volpato, [Spektrafilm](https://github.com/andreavolpato/spektrafilm), inspiration for the spectral gamut management
- Christian Bouhon, Libre DT-Lab fork, Tone & Texture module, basecurve enhancements, AI assistant

*Greetings from Luberon, Provence* 🌿
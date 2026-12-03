# Third-party notices — Libre DT-Lab

Libre DT-Lab is an experimental fork of [darktable](https://www.darktable.org/)
and is distributed under the **GNU General Public License v3.0** (see
[LICENSE](LICENSE)). It includes or builds on the third-party components listed
below. Each remains under its own licence; this file does not replace the
licence files shipped with those components.

## 1. Base application

| Component | Licence | Notes |
|---|---|---|
| darktable | GPL-3.0-or-later | <https://www.darktable.org/>; copyright darktable developers (see [AUTHORS](AUTHORS)) |

## 2. Code with notice requirements reproduced here

### Academy Color Encoding System (ACES) 2.0 — `src/iop/aces_v2-0-0-2025-04-04/`

Used by the ACES 2.0 Reference Rendering and 3DCF modules. Full licence text:
`src/iop/aces_v2-0-0-2025-04-04/LICENSE.md` (and the same file in each
sub-folder). Binary distributions must reproduce the following in their
documentation:

> Copyright 2024 Academy of Motion Picture Arts and Sciences (A.M.P.A.S.).
> Portions contributed by others as indicated. All rights reserved.
>
> Neither the name "A.M.P.A.S." nor the name of any other contributors to this
> software may be used to endorse or promote products derivative of or based on
> this software without express prior written permission of A.M.P.A.S. or the
> contributors, as appropriate.
>
> Disclaimer of Warranty: THIS SOFTWARE IS PROVIDED BY A.M.P.A.S. AND
> CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
> LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY, FITNESS FOR A
> PARTICULAR PURPOSE, AND NON-INFRINGEMENT ARE DISCLAIMED. IN NO EVENT SHALL
> A.M.P.A.S., OR ANY CONTRIBUTORS OR DISTRIBUTORS, BE LIABLE FOR ANY DIRECT,
> INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, RESITUTIONARY, OR CONSEQUENTIAL
> DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
> SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
> CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
> OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
> OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
>
> WITHOUT LIMITING THE GENERALITY OF THE FOREGOING, THE ACADEMY SPECIFICALLY
> DISCLAIMS ANY REPRESENTATIONS OR WARRANTIES WHATSOEVER RELATED TO PATENT OR
> OTHER INTELLECTUAL PROPERTY RIGHTS IN THE ACADEMY COLOR ENCODING SYSTEM, OR
> APPLICATIONS THEREOF, HELD BY PARTIES OTHER THAN A.M.P.A.S., WHETHER
> DISCLOSED OR UNDISCLOSED.

"ACES" and "A.M.P.A.S." are names of the Academy; no endorsement is implied.

### BakingLab `RRTAndODTFit` — `src/iop/basecurve.c`, `data/kernels/basecurve.cl`

The ACES RRT+ODT rational fit used in the basecurve "dynamic" and "cinematic"
workflows follows the `RRTAndODTFit` function of BakingLab
(<https://github.com/TheRealMJP/BakingLab>), originally written by
Stephen Hill (@self_shadow). BakingLab is distributed under the MIT licence:

> MIT License
>
> Copyright (c) 2016 MJP
>
> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction, including without limitation the rights
> to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all
> copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
> SOFTWARE.

## 3. Bundled libraries (`src/external/`)

Licences below were read from the upstream repositories' licence files.

| Component | Licence | Source |
|---|---|---|
| rawspeed | LGPL-2.1 (see per-file headers for "or later") | <https://github.com/darktable-org/rawspeed> |
| LibRaw | LGPL-2.1 **or** CDDL-1.0, at your choice — Copyright (C) 2008-2026 LibRaw LLC | <https://github.com/LibRaw/LibRaw> |
| LibRaw-cmake | BSD-style, 3 clauses — see `src/external/LibRaw-cmake/LICENSE` | — |
| LuaAutoC | BSD-style, Copyright (c) 2012 Daniel Holden — see `src/external/LuaAutoC/LICENSE.md` | — |
| Lua 5.4.6 | MIT — Copyright (C) 1994-2023 Lua.org, PUC-Rio | <https://www.lua.org/> |
| libxcf | MIT — Copyright (c) 2020 Tobias Ellinghaus | <https://github.com/houz/libxcf> |
| whereami | MIT **or** WTFPL v2, at your choice — Copyright Gregory Pakosz | <https://github.com/gpakosz/whereami> |
| OpenCL-Headers | Apache-2.0 | <https://github.com/KhronosGroup/OpenCL-Headers> |
| lua-scripts | Mixed, per file: mostly GPL-3.0(+); a few GPL-2.0 / GPL-2.0+ / LGPL-2.0+ — see each script's header | <https://github.com/darktable-org/lua-scripts> |

Source code for the LGPL components is available from the links above and from
this repository's submodules.

The GPL-2.0-only scripts (`contrib/LabelsToTags.lua`, `contrib/autostyle.lua`,
`contrib/transfer_hierarchy.lua`, `contrib/rate_group.lua` and
`contrib/rename-tags.lua`) are excluded from the install rule in
`src/external/CMakeLists.txt`, so binary distributions do not combine them
with the GPL-3.0 application. They remain in the source tree as separate
works, alongside the GPL-2.0-or-later scripts.

## 4. Algorithms, references and inspirations

Credited for transparency. Unless stated in section 2, the code in this
repository is an independent implementation.

* **WileCoyote** — proof-of-concept scene-referred local-contrast module, basis
  of *Tone & Texture* —
  <https://discuss.pixls.us/t/experiments-with-a-scene-referred-local-contrast-module-proof-of-concept/55402>
* **RapidRAW** by Timon Käch — inspiration for the RCD green debias
  (independent GPL reimplementation) — <https://github.com/CyberTimon/RapidRAW>
* **XYZ sigmoid curve** (GIMP 3 plug-in) — inspiration for the 3DCF X/Z chroma
  contrast —
  <https://discuss.pixls.us/t/python-plug-in-for-gimp3-xyz-sigmoid-curve/60096>
* **OpenDRT and gamut-compress** by Jed Smith — inspiration for the vector norm,
  brilliance and gamut compression (both GPL-3.0) —
  <https://github.com/jedypod/open-display-transform>,
  <https://github.com/jedypod/gamut-compress>
* **Spektrafilm** by Andrea Volpato — inspiration for the spectral gamut
  management approach. Its code is GPL-3.0; its film profiles and LUTs are
  CC BY-SA 4.0. Libre DT-Lab implements the approach independently and does not
  include those profiles or LUTs —
  <https://github.com/andreavolpato/spektrafilm>
* **Krzysztof Narkowicz (2016)**, *ACES Filmic Tone Mapping Curve* — rational
  approximation used in the basecurve "kinematic" workflow —
  <https://knarkowicz.wordpress.com/2016/01/06/aces-filmic-tone-mapping-curve/>
* **Oklab** (Björn Ottosson, 2020), **JzAzBz** (Safdar et al., 2017), **CAT16**
  and **SMPTE ST 2065-1** — published colour-science references.
* **Hanno Schwalm** — RCD cardinal-eps, Markesteijn precision and CPU/OpenCL
  parity fixes (darktable contributor).

## 5. AI models (optional downloads, not bundled)

The neural models are not shipped with Libre DT-Lab: the user downloads them
on demand from the model repository. They are separate works under their own
licences. Each downloaded `.dtmodel` carries its `config.json` model card with
the licence, author and source; new packages also carry a `LICENSE.txt` and a
`NOTICE.txt`. The full licence texts are kept in
<https://github.com/Christian-Bouhon/darktable-ai>.

| Model | Task | Licence | Source |
|---|---|---|---|
| `denoise-nind` | denoise | GPL-3.0 | <https://github.com/trougnouf/nind-denoise> |
| `rawdenoise-nind` | raw denoise | GPL-3.0 | <https://github.com/trougnouf/rawnind_jddc> |
| `denoise-nafnet` | denoise | MIT | <https://github.com/megvii-research/NAFNet> |
| `mask-object-segnext-b2hq` | object mask | MIT | <https://github.com/uncbiag/SegNext> |
| `mask-object-sam21-tiny/small/base-plus` | object mask | Apache-2.0 | <https://github.com/facebookresearch/sam2> |
| `upscale-bsrgan` | upscale | Apache-2.0 | <https://github.com/cszn/BSRGAN> |
| `upscale-realplksr` | upscale | MIT | <https://github.com/dslisleedh/PLKSR> |

## 6. AI providers (optional services, not bundled)

The AI assistant can connect, with a key you supply, to services operated by
third parties (for example Ollama, OpenAI, Anthropic, Google, DeepSeek,
OpenRouter, Groq, Mistral, xAI, Together AI, Fireworks AI, Perplexity, a local
server such as LM Studio, vLLM or llama.cpp, or a custom endpoint). No
provider software or key is distributed with Libre DT-Lab. Use of those
services is governed by each provider's own terms. See the AI assistant section
of the [privacy policy](docs/privacy-policy.md).

## 7. Trademarks

darktable and the names of the third parties above belong to their respective
owners. Libre DT-Lab is an independent fork and is not affiliated with,
endorsed by, or sponsored by the darktable project, the Academy of Motion
Picture Arts and Sciences, or any AI provider.

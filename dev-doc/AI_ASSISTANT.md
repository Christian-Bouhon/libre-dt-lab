# Assistant (lighttable and darkroom)

A native, photographer-friendly assistant that proposes **slider adjustments**
for the lighttable selection or for the image currently open in the darkroom. It
is not an MCP client and needs no command line or external agent.

The assistant can adjust modules that are already active, and can **activate
allowed modules** that are available but inactive. The photographer reviews the
proposal and applies or ignores it.

The assistant talks only to a **local model server** (Ollama, LM Studio, vLLM
or llama.cpp) on localhost or a private LAN address. Cloud providers, API keys
and cloud models are not supported.

Requests use a 4096-token context in text-only mode and a 16384-token context
when the preview image is attached, so the image, the plan and the repair or
refine pass fit together.

## Enabling and consent

The assistant is **experimental**. Its suggestions and the module list it may
use can still change between releases.

The assistant is **disabled by default**. `plugins/assistant/enabled` is false,
the panel is not attached to darkroom or lighttable, and every request path
checks `dt_assistant_is_enabled()` before doing anything.

Enable it in *Preferences > Assistant*. The checkbox opens a modal risk screen
that explains:

- the assistant runs entirely on your computer and only talks to the local
  model server you choose; no cloud provider is involved;
- by default only text and numbers are shared, never file names, GPS
  coordinates, serial numbers or the original file;
- the preview image is optional and off by default; if enabled, the JPEG stays
  on your machine or private LAN, never on the internet;
- AI suggestions can be wrong; review them before applying, and you can disable
  the assistant at any time.

The user must tick an acknowledgement before the enable button becomes
sensitive. Accepting writes `plugins/assistant/consent_version` and forces
`plugins/assistant/send_image` to false. A restart is required because the panel
is built at startup. Disabling clears `consent_version`, stops any running
request or batch, and hides the panel until the next restart.

There is no cloud consent and no API key.

## Privacy

By default, **no image is sent**. The model receives text and numbers only:

- camera maker/model, lens, ISO, shutter, aperture, focal length, dimensions;
- current slider values for active modules and default values for available
  modules;
- local image statistics: luminance percentiles, clipping, contrast spread;
- the user's request.

It does **not** receive file names, GPS coordinates, serial numbers or the
original file.

An optional **preview image** can be enabled in the assistant: a 1280 px JPEG
(quality 90) of the **current darkroom render**, generated in memory, with no
metadata. It is opt-in and off by default. It is sent only to the configured
local model endpoint. On loopback it stays on this machine; on a private LAN it
can reach the model-server host, but never the public Internet. The selected model must
support vision; if preview capture fails or the model rejects the image, the
assistant continues text-only and logs the fallback. When the rejection clearly
means the model cannot accept images (as opposed to a payload-size limit), the
**send preview image** option is unchecked and saved off.

An optional **local journal** records what the assistant proposed and what was
kept, so the decisions can be reviewed later. It is off by default and switched
in *Preferences > Assistant*. The journal is written to
`<cachedir>/assistant/feedback.jsonl`, one JSON object per line (schema 2):

- the timestamp and a short hash of the image, with no file name, folder, GPS
  coordinate or metadata;
- the module, the parameter, the previous and the proposed value, and whether
  the change was applied;
- the source (`darkroom`, `fast path`, `model`, `model+refine`, `auto`), the
  provenance (`assistant` or `user`), the outcome (`applied`, `ignored`,
  `no change`, `rejected`, `failed` or `reverted`) and a stable reason code
  when there is one;
- the catalog hash, the context (`darkroom`, `batch` or `group`), the job id,
  the group id and reference flag for the series batch, and a one-way condition
  key hashing camera, lens, ISO octave and light bucket (the raw metadata is
  never stored);
- one plan entry per change with `operation`, `param`, `current`, `proposed`
  and `applied`.

Both darkroom and lighttable batches journal their decisions, including each
image of a group batch; a pending plan left unapplied or replaced is recorded
as `ignored`. Errors are scrubbed before they are written: any token containing
a slash, and therefore any path or URL, is replaced by `<path>`. Nothing reads
the journal back in this version: it is observation only, not learning. The
file is rotated to `feedback.jsonl.1` once it reaches 8 MiB, and **clear the
journal** in the preferences removes both files.

## Setup

Preferences -> **Assistant**.

### Ollama, LM Studio, vLLM or llama.cpp

The **local system** list and the **detect** button search the machine for
these servers on their default ports. Choose one in the list, or type an
endpoint. The assistant uses the native Ollama API for `/api/chat` endpoints and
the OpenAI-compatible API for `/v1/chat/completions` endpoints.

- **Ollama** (default port 11434): install Ollama and pull a model.
  `llama3.1:8b` is a reliable text-only baseline; `qwen2.5:7b` and
  `qwen2.5-coder:7b` are worth testing for strict JSON. For vision,
  `gemma3:4b` is a good default and fits in about 6 GB of VRAM;
  `qwen2.5vl:3b` is faster but less consistent. Endpoint:
  `http://localhost:11434/api/chat`.
- **LM Studio** (default port 1234): load a model and enable its local server.
  Endpoint: `http://127.0.0.1:1234/v1/chat/completions`.
- **vLLM** (default port 8000): serve a model with `vllm serve <model>`.
  Endpoint: `http://127.0.0.1:8000/v1/chat/completions`.
- **llama.cpp** (default port 8080): run `llama-server -m model.gguf`.
  Endpoint: `http://127.0.0.1:8080/v1/chat/completions`.

No API key is needed. Click **detect** to list the models exposed by the
selected server. The model field is a dropdown with a free-text entry. Names
ending in `-cloud` or `:cloud` are filtered from the list and rejected by the
configuration check.

A server on another machine of the private LAN can be used by typing its
literal address, for example `http://192.168.x.y:11434/api/chat` for Ollama or
`http://192.168.x.y:1234/v1/chat/completions` for LM Studio.

### Local fast path or vision diagnosis

The **send preview image** checkbox selects the pipeline:

- **off**: the assistant is local and deterministic. It builds a suggestion
  from the image statistics only (exposure, highlight and shadow recovery,
  global contrast, saturation). No model is called.
- **on**: the image is sent to a vision model, which describes the scene,
  light, color, issues and intended look. A local mapper turns that diagnosis
  into a bounded slider plan. The model never chooses slider values, and the
  plan is validated like any other assistant plan.

The vision model must support images. Ollama models are checked through
`/api/show`; a model without the `vision` capability is refused. OpenAI-
compatible servers cannot be checked the same way, so a rejection is reported
at request time. When the vision path fails (no server, no vision, rejected
image, invalid diagnosis), the error is shown, the local fast path is used for
that request, and the preview checkbox is turned off.

A small 3-8B vision model is enough: it only describes the image, for example
`gemma3:4b`. The mapper keeps the numeric work and the bounds in C.

Both lighttable modes use the same diagnosis/mapper pipeline when the preview
is on. The group mode diagnoses one reference per group; the per-image batch
diagnoses each image. Both apply the auto 3DCF/AGX settings per image.

### Group pre-processing

The **group pre-processing** checkbox in *Preferences > Assistant* adds a
button next to the lighttable batch controls. It is off by default; the button
appears once the box is ticked and the view is refreshed.

The button groups the selection by capture time (20 minutes), camera, lens,
ISO octave and, when known, median luminance. Each group is planned once on
its median reference: one vision diagnosis, then the local mapper. When
auto-refine is enabled, a second diagnosis runs on the provisional reference
and its correction is merged before the final plan is applied to the group.
Every image then receives the group plan plus
bounded offsets: 0.3 EV of exposure, 0.15 of highlight or shadow correction.
A positive exposure offset is refused when the image already clips its
highlights, so a group correction never adds clipping. The group plan is read
as an offset from the reference image's settings and applied to each image's
own values: an image keeps its own base exposure and tone instead of inheriting
the reference's absolute settings.
The result is validated against the target image before it is applied.

Auto 3DCF/AGX runs per image before the statistics and the plan, and the same
snapshot is reused by the plan so the batch Revert restores the image before
the auto step.

Applied images are tagged `assistant|pretreated` and receive the yellow color
label, and the panel registers a collection preset `Assistant: pretreated`
(a stable, untranslated name) filtering on that tag, so the triage selection is
one click away in the collections module. When a batch finishes, the panel
reports how many images were applied, failed, unchanged and processed, plus how
many applied images carry a strong correction or a low-confidence plan; a
capped list (at most 12 entries) names the images that most need a review.
The run writes a versioned job file under
`~/.cache/libre-dt-lab/assistant/jobs/` with one state per image (`pending`,
`done`, `failed`, `skipped`) and a per-image report: the outcome (`applied`,
`no_change`, `rejected`, `failed`, `skipped`), the reason code when something
went wrong (`plan_invalid`, `apply_failed`, `stats_unavailable`,
`image_missing`, …), the human-readable note and the strong / low-confidence
flags. Outcome and reason are stable English codes, never translated, so a job
written in one language stays analysable after a language change. When the
panel starts, the newest job file is
loaded: images already `done` are skipped, `failed` ones are queued again, and
images that left the library are marked `skipped`. If anything is left, a
`Resume (n/total)` button appears next to the batch buttons. A job written with
another module catalogue is rejected instead of being replayed with wrong
bounds. The existing Revert last batch control removes the applied history
steps. For a batch interrupted before completion, the panel rebuilds that
revert from the history length recorded in the job, so the images applied
before the stop can still be undone after a restart; the tag and label remain
and can be removed by hand.

The group path plans once per group, not once per image. The per-image batch
remains available for small, heterogeneous selections.

### Optional preview image

The persisted **send preview image** checkbox is available in both the darkroom
assistant panel and Preferences -> Assistant. It is also the mode switch
described above: off means the local fast path only, on means the vision
diagnosis pipeline. When enabled:

- a 1280 px JPEG (quality 90) of the current darkroom render is generated in
  memory;
- no file is written, and no metadata, filename or GPS is included;
- the JPEG is sent only to the configured local model endpoint;
- the text request and local statistics are still sent;
- if the model does not support images, or capture/upload fails, the assistant
  falls back to text-only and logs it.

The setting applies to all following photos until unchecked.

The diagnosis is shown in the assistant panel as a short structured block:
scene, light, color, look, issues and confidence.

### Vision diagnosis

The diagnosis JSON is deliberately small:

```json
{
  "scene": "food",
  "light": { "key": "bright", "contrast": "flat" },
  "color": { "cast": "neutral", "saturation": "muted" },
  "issues": ["clipped_highlights", "flat_contrast"],
  "look": "cinematic",
  "confidence": 0.8
}
```

The look vocabulary is `cinematic`, `natural`, `food`, `portrait`,
`landscape`, `street`, `macro` and `concert`. The mapper combines the look and
issues with the image statistics, ignores a diagnosis that contradicts the
statistics (for example "flat" on a high-contrast image), and emits at most
five bounded changes.

For tonal work, the mapper follows the **tone & texture preference**:
highlights, shadows and global contrast use Tone & Texture (`contrast`) or
Tone Equalizer (`toneequal`), never both for the same correction. The Tone &
Texture path can move `pivot_percentile` and `csf_adaptation`; CSF is kept
between 40% and 60% because outside that band it either barely protects the
midtones or flattens the response.

Shadows are measured on a **subject mask**, not on the whole frame. The mask
keeps the central 15-85% box below the bright background level, estimated from
the image border, so a white studio background no longer hides crushed subject
shadows in the global percentiles. A 10th percentile below 0.08, or more than
2% of subject pixels at the black point, triggers a full lift; a 10th
percentile below 0.12 triggers half a lift. When the mask covers less than 5%
of the frame, the mapper falls back to a confident `crushed_shadows` diagnosis,
and a diagnosis that contradicts a reliable mask needs high confidence before
it is used. A global shadow reading still triggers the lift when no subject
mask is available.

When the render is already contrasty, either from the statistics or from a
`hard` light contrast diagnosis, the mapper reduces the active tone mapper's
own contrast (`3dcf.contrast`, `agx.curve_contrast_around_pivot`,
`filmicrgb.contrast` or `sigmoid.middle_grey_contrast`) and the tone engine's
correction, each carrying half of the change. A look that would add contrast is
dropped in that case, so the tone mapper and the tone engine do not stack.

### Endpoint rules

The endpoint must be:

- `http://localhost:11434/api/chat` (canonicalized to `127.0.0.1`), or
- a literal IPv4 loopback/RFC1918 address (`127.0.0.0/8`, `10/8`,
  `172.16/12`, `192.168/16`), or
- a literal IPv6 loopback/ULA address (`::1`, `fc00::/7`),

with the exact `/api/chat` or `/v1/chat/completions` path and a port between 1
and 65535. Host names other than `localhost`, user information, query strings
and fragments are rejected.
Redirects and proxies are disabled for the assistant transport, so a private
endpoint cannot forward a request to the Internet.

### Assistant modules

The tab contains a **assistant modules** list:

- the assistant can only use modules in this list;
- the list is prefilled with the v1 modules;
- use **add** / **remove** to choose modules, and **reset** to restore the
  default list;
- an allowed module may be active or inactive; if inactive, the assistant can
  activate it.

The list is stored in `plugins/assistant/modules`.

A **tone & texture preference** chooses which module the assistant favours for
local tonal work:

- **Tone & Texture** (default): `contrast` is preferred when allowed;
- **Tone Equalizer**: `toneequal` is preferred when allowed;
- **Automatic**: the module already active, falling back to Tone & Texture.

The preference drives the local mapper as well as the model's menu: the
highlights, shadows and contrast rules use the selected module, and the
parameter list shown to the model follows it.

The assistant never changes the tone equalizer's internal mask parameters
(`blending`, `feathering`, `contrast_boost`, `exposure_boost`, `iterations`).
When it activates Tone Equalizer, it reloads the module defaults and only moves
the nine tonal-band sliders, so the fork's default luminance mask is preserved.
When the module is already active, its current mask is left untouched.

Other role preferences are available in the same tab:

- **Tone mapper**: **default** (follows `plugins/darkroom/workflow`), then
  `3DCF`, `ACES 2.0`, `AgX`, `Filmic RGB`, `Sigmoid`.
- **Color**: **automatic** (default), `Color Balance RGB`, `Color Harmonizer`,
  `RGB Primaries`. This is a soft preference: other color modules may still be
  used when the request needs them.
- **Detail**: **automatic** (default), `Diffuse or Sharpen`, `Sharpen`. This is
  also a soft preference.

A role preference never overrides the allowed-module list. If the selected
module is not allowed, the assistant ignores the preference.

For global exposure corrections, the assistant prefers the **Exposure** module
(`exposure.exposure`) rather than a tone mapper's exposure control. A tone
mapper's exposure is reserved for small refinements of the tone mapping.

The **exposure bias (EV)** preference (default `0.0`, range `-2.0` to `+2.0`,
step `0.1`) is added to the assistant's exposure suggestion. It is additive: a
base suggestion of `-0.5 EV` with a `+0.7 EV` bias becomes `+0.2 EV`, not
`+0.7 EV`. A positive bias is skipped when highlights are clipping
(`clip_high_pct > 0.5` or `p99 > 0.995`); a negative bias is still applied. The
value is included in `suggested_exposure_ev`, so the model is told not to add it
twice. If the model omits an exposure change even though the preference applies,
the assistant adds one `exposure.exposure` change based on
`suggested_exposure_ev`; it still appears in the plan and can be unticked. No
change is written to the history until **Apply**.

## Using it

The panel is available in the lighttable by default, where the batch work
happens. A second copy is added to the darkroom only when *Preferences >
Assistant > show the assistant in the darkroom*
(`plugins/assistant/darkroom_enabled`) is ticked; it is off by default and
takes effect without a restart.

In the darkroom, open an image, then open the **Assistant** panel on the right.

- **Analyze**: sends metadata, current/default slider values and local image
  statistics, then shows a proposal. Duplicate sliders, excess changes and
  conflicting tone mappers are trimmed rather than rejected. If the remaining
  proposal is still invalid, the assistant sends one repair request containing
  the rejected answer and the exact allowed window of each slider it used.
- Review the table: module, slider, current value, proposed value, reason.
- A module that will be activated is marked `· enable`.
- Untick any change you do not want.
- **Apply**: writes the selected changes as normal darktable history entries.
  Inactive allowed modules are activated. After a successful apply the
  proposals are unticked and greyed out, the status confirms the result, and
  **Apply** is disabled until a new plan is requested; **Revert** remains
  available.
- **Revert**: restores a temporary history snapshot taken just before Apply.
  Slider values, activation state, module order and masks return to the
  pre-apply state, and the assistant history entries are removed so the history
  is not lengthened. Edits made manually after Apply are also discarded.
- **Stop**: cancels a request in progress.
- **New chat**: forgets the previous exchanges and starts a fresh conversation
  (only enabled once there is something to forget).
- **Settings**: opens the Assistant preferences tab.

The optional chat field lets the photographer add intent, for example:

> moins d'accentuation et de contraste, style portrait

The assistant still replies with a slider plan; nothing is applied until the
photographer clicks **Apply**.

When a request is typed, it takes priority over the image statistics. The
assistant detects its scope (color/saturation, exposure/brightness,
contrast/tonality, detail) and drops changes from other topics before
validation; for example "a bit more saturation" cannot add an exposure change.
A general **Analyze** without a request keeps the full first-pass behaviour.
If nothing remains inside the requested scope, one repair request is sent, then
the assistant reports **No change in the requested scope** instead of applying
an unrelated correction.

## Conversation context

The system prompt contains three worked JSON examples (a first-pass edit, an
empty plan and a saturation-only request). They are illustrative: every real
request still carries the current
image context, the allowed sliders and their maximum deltas.

Up to the last three exchanges are kept in memory and prepended to the next
request, so follow-up messages can refer to earlier intent ("less contrast than
that"). Only the user request and a short summary of the previous plan are kept;
the full previous JSON answer is not replayed, to avoid anchoring the model on
a stale proposal. User messages are clipped to 600 characters. The slider
values in the image context are always rebuilt from the current edit, and the
prompt states that the attached preview and current context are authoritative.
The conversation is cleared when another photo is opened in the darkroom or
when **New chat** is clicked; nothing is persisted on disk.

The module list sent to the model is now a set of curated cards: each module has
a short purpose, when to use it, when to avoid it, and each slider has a human
label plus the effect of raising or lowering it. This is how the model gets
the same knowledge about darktable modules without a model-specific fine-tune.
Ollama's schema `format` enumerates the allowed operations and parameter
names. If the model rejects the strict schema with HTTP 400, the assistant retries
with plain JSON mode, then with no structured-output constraint; the exact
prompt list and the validator/repair loop remain the final safety net.

### Refine on the provisional preview

The **auto-refine plans** checkbox is only visible when **send preview image**
is on. When enabled:

1. the first diagnosis and mapper plan are applied temporarily;
2. the worker captures the new preview and statistics;
3. the vision model describes only what still needs correction, with the
   look set to natural;
4. the mapper builds a correction plan from the remaining issues only, with
   half-sized deltas, so it does not repeat the first look;
5. the correction is merged into the first plan (a repeated slider keeps its
   final target value, new sliders are appended);
6. the original history is restored before the merged plan is shown.

Nothing is kept until the photographer clicks **Apply**; that single Apply
creates one history snapshot and one **Revert** entry covering both the first
plan and the refinement. If the second diagnosis or mapper fails, or returns
nothing, the first plan is kept and the panel reports it. The refinement is
bounded to one pass and is cancelled or cleaned up when the image changes, the
panel closes, or the user presses **Stop**.

### Autoapply

The darkroom panel has an **autoapply plans** checkbox next to **send preview
image**. When enabled:

- the first valid plan is applied immediately and kept in the history;
- if refinement is enabled, its corrections are applied on top as a second,
  distinct history step;
- both steps share one snapshot, so a single **Revert** restores the image
  before the first step;
- if the refinement is empty or fails, step 1 remains applied;
- no final **Apply** click is needed.

**autoapply plans** itself remains limited to the darkroom image. The
lighttable batch does not need it: each image goes through a headless per-image
apply context that repeats the same preflight and applies the plan directly.

### 3DCF auto-adjust before the preview

When 3DCF is active on the current image, the panel shows:

- **auto-adjust 3DCF before preview**;
- a **contrasty / neutral / soft** selector;
- **auto 3DCF look before preview**;
- a color look selector with the 3DCF presets (Natural look, Portrait,
  Vibrant, ...).

At the first request for an image, the assistant takes the session snapshot,
applies the selected 3DCF color look when its option is on, asks 3DCF to
compute its automatic tone adjustment with the selected rendering, waits for
the history item, then builds the context and captures the preview. The look
keeps the look opacity already set in the 3DCF module, like choosing the look
by hand. The look and the auto adjustment become step 0 of the same assistant
session, so a single Revert restores the image before them. The look is
skipped when it already matches the module, and the auto adjustment is skipped
after that until the image, the selected mode or the tone mapper changes. If
3DCF does not answer within five seconds, the assistant continues without auto
and logs the fallback.
In the lighttable the option stays visible (the module list of the current
darkroom image is irrelevant there); the batch applies it per image where 3DCF
is active.

### AGX auto levels before the preview

When AGX is active, the panel shows two independent checkboxes:

- **AGX auto levels**;
- **AGX auto pivot target output**.

At the first request for an image:

- **AGX auto levels** runs the same logic as the **read exposure from metadata
  and exposure module** button, not the black/white pickers;
- **AGX auto pivot target output** uses the target-output picker semantics: it
  samples an active picker area when one is placed, otherwise the whole preview,
  then adjusts the pivot input and output together. The separate "pivot relative
  exposure" picker is never used.

The adjustment is recorded as step 0 of the assistant session, so the same
single Revert restores the image before it. Each part is remembered for the
image; toggling a checkbox re-enables that part. If the module or preview is
unavailable, the assistant continues with the current preview. In the
lighttable the two options stay visible and the batch applies them per image
where AGX is active.

The refinement pass receives the configured exposure bias explicitly and is
told not to reset it; the bias is never added twice.

### Lighttable batch

The assistant panel is also available in the lighttable. In that view the
darkroom-only controls (Analyze, Apply, Revert, Send, New chat,
**autoapply plans** and the plan list) are hidden and the batch buttons take
their place. The batch always applies; it does not depend on the darkroom
**autoapply plans** setting:

- select the images to process;
- optionally type a request in the chat field;
- click **Batch pre-processing**.

The number of images processed in one batch is limited by
Preferences -> Assistant (default 100, minimum 1, maximum 1000). If the
selection is larger, only the first N images are processed and the panel log
reports how many were skipped. While a batch runs, a **Stop** button appears
next to the batch buttons; it ends the batch after the image in progress, and
the images already applied remain revertable with **Revert last batch**.

Each image is analyzed and applied sequentially in a background worker. With
the preview off, the batch uses the local fast path only. With the preview on,
it runs one vision diagnosis and mapper per image. Before the assistant sees
the image, the batch repeats the darkroom preflight on that image when the
corresponding options are enabled:

- **auto-adjust 3DCF** computes the 3DCF preset from the image itself;
- **auto 3DCF look** applies the selected 3DCF color look before the preview
  and statistics; the module must be enabled;
- **AGX auto levels** reads the exposure from the image metadata and the
  exposure module;
- **AGX auto pivot target output** samples the AGX input buffer;
- if **auto-refine plans** is enabled, the first plan is applied temporarily,
  a second diagnosis runs on the provisional render, the correction is merged
  into the first plan, the provisional edit is restored, and the merged plan
  is applied once.

The auto-refine checkbox is only shown when the preview is enabled. Auto
3DCF/AGX and the refinement are skipped per image when the corresponding
module is not active, and a failure or timeout never aborts the batch. As in the
darkroom, the configured exposure bias is added deterministically when the
model omits exposure and the request leaves exposure in scope; the value is
computed from the image statistics of that image. All the steps for one image
share a single snapshot; **Revert last batch** restores every successfully
modified image, including its auto steps. Images with no
useful change or an error are reported in the panel log and left untouched.
Applied images are tagged `assistant|pretreated`, receive the yellow color
label, and feed the same `Assistant: pretreated` collection preset and
end-of-batch report (applied / failed / unchanged, strong corrections and
low-confidence plans) as the group mode.

For troubleshooting, run darktable with `-d ai`. The assistant then logs the
model, endpoint, request preview, request/response sizes, HTTP status and retry
decisions, plus the detected request scope, dropped out-of-scope changes, parse,
trim, repair and validation outcomes. The preview size in base64 bytes is logged
too. The preview JPEG and image statistics are never logged; answer previews
are clipped to 600 characters.

## Allowed modules

The list is controlled by Preferences -> Assistant. The v1 set is:

| Module | Sliders |
|---|---|
| `exposure` | `exposure`, `black` |
| `toneequal` | the nine tonal bands (`noise` to `speculars`) |
| `agx` | `look_brightness`, `look_saturation`, `curve_contrast_around_pivot` |
| `filmicrgb` | `contrast`, `saturation`, `balance` |
| `sigmoid` | `middle_grey_contrast`, `contrast_skewness`, `display_white_target`, `display_black_target`, `input_exposure` |
| `3dcf` | `contrast`, `gamma`, `vibrance`, `input_exposure`, `contrast_pivot`, `toe_power`, `shoulder_power`, `hl_desaturation`, `hl_detail_recovery` |
| `aces20` | `exposure_ev`, `peak_luminance` |
| `contrast` | `global_scale`, `micro/fine/local/broad/coarse_scale`, `gain_highlights`, `gain_shadows`, `pivot_percentile`, `csf_adaptation`, `colorful_contrast`, `contrast_balance`, `color_balance` |
| `colorbalancergb` | `contrast`, `vibrance`, `saturation_global`, `chroma_global` |
| `colorharmonizer` | `anchor_hue`, `pull_strength`, `neutral_protection`, `pull_width`, `smoothing` |
| `primaries` | RGB hue/purity and achromatic tint sliders |
| `sharpen` | `amount`, `threshold` |
| `diffuse` | `sharpness` |

Each parameter has a maximum allowed change per proposal. Proposals are capped
at five changes and at most two newly activated modules. Before validation, the
assistant simplifies the proposal by dropping, in order, duplicate sliders,
changes that would activate a third new module, and any tone mapper that
conflicts with the active or preferred one; the first occurrence of a slider is
kept and every drop is logged as `Simplified proposal: ...`.

The remaining plan is then validated. An out-of-range or too-large value is
first reported back to the model once, together with the rejected answer and
the exact `[min, max]` window for each slider (slider range intersected with
the maximum delta around its current value). Only if no repair round trip is
left — or the repair is still invalid — is the value clamped to the nearest
safe value, marked `(safety-limited)` in its reason, and logged. A change that
cannot move the slider at all is dropped; the rest of the plan is kept.

### Tone mapper

Only one tone mapper may be active. The assistant uses:

1. the tone mapper already active in the history, if any;
2. otherwise the explicit **tone mapper preference**, when one is selected and
   allowed;
3. otherwise the one selected by `plugins/darkroom/workflow` (the **default**
   choice, currently `3DCF`).

It never stacks a second tone mapper, and it does not switch an already active
tone mapper. The darktable workflow preference itself is not changed.

## Local image statistics

The assistant exports the current image at 512 px **in memory**, through the user
pipeline, in linear Rec.2020. Each pixel is converted to linear
sRGB/Rec.709 before the sRGB transfer curve and the Rec.709 luma coefficients
are applied, so primaries, transfer function and luma weights stay in the same
color space. The assistant then computes:

- luminance percentiles p1, p5, p25, p50, p75, p95, p99;
- low/high clipping percentages, globally and per channel;
- a central subject mask with its own p10, p25, p50, p90, spread, clipping
  percentages and coverage, using the border to estimate a bright background;
- mean luminance and contrast spread;
- mean RGB, saturation mean/percentiles and warm/cool color cast;
- deterministic hints (exposure, shadows, highlights, contrast, muted colors,
  color separation, color cast);
- an `suggested_exposure_ev` that includes the configured exposure bias when
  highlights allow.

No file is written. These statistics stay local and the 512 px capture itself
is never sent. Only the separate optional 1280 px preview is sent, when
**send preview image** is enabled and the model supports vision. The hints
help the model make a first-pass proposal instead of guessing from metadata
alone.

## Styles and looks

Named looks (Portrait, Landscape, ...) are **not implemented yet**. They will be
slider recipes, not darktable `.dtstyle` presets. A look will only change the
same allowed sliders, never the history stack, masks, or module order.

## Troubleshooting

- **"Assistant not configured"**: open Preferences -> Assistant and fill in the
  endpoint and model.
- **Local server connection error**: check that Ollama, LM Studio, vLLM or
  llama.cpp is running. In Preferences -> Assistant, click **detect** to search
  again.
- **Configured model is not available**: click **detect**; the assistant will
  select an available model and tell you which one was missing.
- **No local model found**: pull a model with Ollama, or load one in LM Studio,
  vLLM or llama.cpp, then click **detect** again.
- **"module is not allowed in preferences"**: add the module in Preferences ->
  Assistant.
- **"`module.param` is not an allowed slider"**: the model invented a slider
  that is not in the catalog. The assistant ignores that change, keeps the valid
  ones, and logs it. If no valid change remains, it retries once.
- **"Simplified proposal: ..."**: the model repeated a slider, proposed too
  many changes/new modules, or tried to stack a tone mapper. Those changes were
  dropped and the accepted ones were kept; no repair request was needed.
- **"Ignored out-of-scope change: ..."**: the model added a change from another
  topic than the typed request (for example an exposure change for a
  saturation-only request). The change was dropped before validation.
- **"No change in the requested scope"**: every proposed change was outside the
  typed request and the repair round did not return a relevant change. No
  unrelated correction is applied.
- **"another tone mapper is already active"**: the plan tried to activate a
  second tone mapper. Use the active one or adjust it manually.
- **"preferred tone mapper is ..."**: no tone mapper is active, and the plan
  tried a different one than the selected tone mapper preference (or the
  `plugins/darkroom/workflow` default). Use the preferred one, or choose
  **default** in the tone mapper preference.
- **"proposed X is outside [min, max]" / "change is too large"**: the proposal
  exceeded a safety limit. The assistant first retries once with the exact
  allowed window of the slider; if that fails, the value is clamped to the
  limit, marked `safety-limited`, and the rest of the plan is kept. If clamping
  cannot produce a valid change either, the change is rejected; for a tone
  mapper's exposure control it suggests `exposure.exposure` for a larger global
  correction.
- **"the model stopped before the answer was complete"**: the model hit
  its token limit. The assistant automatically retries once with a doubled
  token budget (4096 instead of 2048). If it still fails, use a shorter request
  or a model with a larger output limit.
- **HTTP 408/429/5xx or timeout**: transient failure. The assistant retries up
  to three times for rate limits/server errors and twice for timeouts or
  connection failures, with a short cancellable backoff. If it still fails,
  wait a moment or check that a local model is not still loading.
- **HTTP 400 with a JSON-mode error**: some models reject the strict schema
  or the enforced JSON response format. The assistant retries with plain JSON
  mode, then with no structured-output constraint, and parses the answer.
- **Changing image or closing the panel during analysis**: the request is
  abandoned immediately and the worker is detached. Statistics or preview
  export already in progress may finish in the background, but the interface
  no longer waits for it. **Stop** cancels the network request; the local
  export step itself is not interruptible.
- **Apply refused with "could not create the revert snapshot"**: the snapshot
  transaction failed, so no slider change was applied. This protects the
  current history from an unrevertable edit. Check free space and the library
  database, then retry.
- **Revert reports a restore failure**: the snapshot is missing or could not be
  copied back. The current history is left untouched and the snapshot is kept,
  so Revert can be retried; restart darktable if the problem persists.
- **Refinement preview could not be restored**: the provisional edit is still
  active. Use **Revert** to return to the original history; the refined plan is
  discarded rather than shown against the wrong state.
- **3DCF auto-adjust timed out**: the assistant continues with the current
  preview and logs the fallback. Check that 3DCF is active and that the preview
  is not blocked by a modal dialog or a long-running job.
- **AGX auto levels unavailable**: the AGX preview sample or module could not
  provide values. The request continues with the current AGX settings; check
  that AGX is active and that a picker sample, if armed, is valid.
- **Preview image unavailable or rejected**: the assistant automatically retries
  text-only and logs the reason. A clear vision rejection also unchecks and saves
  off **send preview image** so the next images are text-only; an HTTP 413 only
  disables it for the current batch. Re-enable it after changing to a
  vision-capable model.
- **Model rejected**: click **detect** and choose an installed local model.
- **Endpoint rejected**: use a loopback or private LAN address ending in
  `/api/chat`.

## Measuring a campaign

`bench_assistant` replays the batch path headless and prints one CSV line per
image, so a run can be attributed per stage instead of only totalled. It calls
the same public entry points as the lighttable batch, in the same order:
automatic 3DCF/AGX, image load, statistics, vision plan, deterministic fast
path, sanitise/clamp/validate, apply.

It is **not** a unit test and is not registered with ctest: it needs a real
catalogue, the source images on disk and, for the vision stage, a model server.
It **writes history** through the normal assistant functions, so it must run on
a copy of the catalogue, never on the live one.

Build it like the rest of the project:

```bash
cmake -S . -B build -G Ninja -DBUILD_TESTING=ON
cmake --build build
```

The binary lands in `build/bin/bench_assistant`, next to the main executable on
purpose: the plugin and data directories are resolved as `<exe>/../lib` and
`<exe>/../share`, so from `bin/tests/unittests/...` the pixelpipe would start
without modules.

Prepare a catalogue copy and a list of image ids:

```bash
mkdir -p /tmp/bench/cache
cp ~/.config/libre-dt-lab/library.db /tmp/bench/library.db
printf '33874\n33872\n' > /tmp/bench/ids.txt
```

Take the ids from the catalogue itself, for example with
`sqlite3 ~/.config/libre-dt-lab/library.db 'select id from images limit 500'`;
image ids only make sense with the catalogue that produced them.

Run it:

```bash
DT_BENCH_IDS=/tmp/bench/ids.txt DT_BENCH_CSV=/tmp/bench/run.csv \
  ./build/bin/bench_assistant --configdir /tmp/bench --cachedir /tmp/bench/cache \
  --library /tmp/bench/library.db -d ai
```

| Variable | Default | Effect |
|---|---|---|
| `DT_BENCH_IDS` | required | file with one image id per line |
| `DT_BENCH_CSV` | stdout | output file |
| `DT_BENCH_LIMIT` | all | stop after N images |
| `DT_BENCH_VISION` | `send_image` | run the model stage |
| `DT_BENCH_APPLY` | `1` | write the plan to the image; `0` plans only |
| `DT_BENCH_AUTO` | `1` | run auto 3DCF/AGX first |
| `DT_BENCH_REQUEST` | batch default | request sent to the model |

The columns are
`imgid,total_s,auto_s,load_s,stats_s,llm_s,parse_s,apply_s,src,applied,auto_applied,note`.
Times are in seconds and always use a dot: they go through `g_ascii_formatd()`,
because the decimal comma of the user locale would break the columns. `src` is
`model`, `fast path`, `planned` (dry run) or `invalid`; `note` carries the first
error or the reason a stage was skipped.

The vision stage needs a configured, enabled assistant in the bench config
directory, which is a copy of your preferences: `plugins/assistant/enabled`
must be true and `plugins/assistant/consent_version` must be at least the
current `DT_ASSISTANT_CONSENT_VERSION` (`src/common/assistant/assistant_provider.h`),
otherwise `_chat()` refuses with *the assistant is disabled*.

The application logs the same numbers under `-d ai`, one line per request and
one per image in a batch. Those lines follow the user locale, so a French
configuration prints decimal commas:

```
[assistant] timings: total=13,461s build=0,001s http=13,459s parse=0,000s attempts=1 prompt=1502B response_last=584B
[assistant] batch 33874 timings: total=1,805s auto=0,000s load=0,231s stats=1,566s llm=0,000s parse=0,000s apply=0,008s src=fast path applied=1
```

## Implementation

- `src/libs/ai_assistant.c` - darkroom panel, chat, apply/revert UI.
- `src/common/assistant/assistant_provider.c` - Ollama transport (text and
  optional preview images), endpoint validation and model detection.
- `src/common/assistant/assistant_catalog.c` - module catalog loading.
- `src/common/assistant/assistant_context.c` - metadata, modules, tone mapper.
- `src/common/assistant/assistant_actions.c` - allowlist, activation,
  validation, apply/revert.
- `src/common/assistant/assistant_stats.c` - local 512 px statistics and hints.
- `src/common/assistant/assistant_image.c` - optional in-memory JPEG preview.
- `src/gui/preferences_assistant.c` - Assistant preferences tab and module list.
- `data/ai_assistant_modules.json` - editable module catalog.
- `src/common/assistant/assistant_journal.c` - opt-in local journal of the
  assistant decisions, observation only.
- `src/tests/unittests/assistant/bench_assistant.c` - headless batch bench
  harness, built but not registered with ctest.

The assistant transport talks only to Ollama or a local OpenAI-compatible
server. It validates the endpoint (loopback, RFC1918 or IPv6 ULA, exact
`/api/chat` or `/v1/chat/completions` path), rejects cloud model names, and
disables HTTP redirects and proxies so a request cannot be forwarded to the
Internet. Model detection uses Ollama's `/api/tags` or the server's `/v1/models`,
and the local-system search probes the default ports of Ollama, LM Studio, vLLM
and llama.cpp.

## Extending the module catalog

`data/ai_assistant_modules.json` is installed to
`<datadir>/libre-dt-lab/ai_assistant_modules.json`. Add a module entry with its
operation, description, role and allowed params. The assistant validates every
parameter against the runtime introspection, so the catalog cannot apply
unknown fields. The Preferences list is where the user chooses which catalog
modules the assistant may use.

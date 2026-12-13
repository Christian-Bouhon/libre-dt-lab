# AGENTS.md - Libre DT-Lab

Instructions for AI coding agents working on Libre DT-Lab, an experimental fork
of darktable. It covers what agents specifically get wrong; it is not an
overview of the codebase.

**Read [`dev-doc/`](dev-doc/README.md) before changing a subsystem.** It is the
in-tree developer documentation, inherited from darktable and extended with the
fork's AI, MCP and assistant work: IOP module API, pixelpipe, introspection, GUI
helpers, AI subsystem. It is versioned with the code, so it describes the
checkout you have. Prefer it over the upstream wiki wherever the two disagree.
Most bad agent patches come from inferring an API instead of opening the page
that documents it.

The fork keeps darktable's coding style, described in the upstream
[Developer's guide](https://github.com/darktable-org/darktable/wiki/Developer's-guide).
[`CONTRIBUTING.md`](CONTRIBUTING.md) is inherited from darktable and documents
the upstream project's process, not this fork's; use the fork's GitHub issues
and pull requests.

**GTK3 only.** This fork will not migrate to GTK4. Do not spend a change making
the GUI GTK4-ready, do not convert working GTK3 code, and do not add
`#if GTK_CHECK_VERSION(4, 0, 0)` branches. See [GUI code](#gui-code).

## The one rule that matters most

**Every commit must compile on its own.**

`git bisect` is how regressions are found here too, and it is useless across
commits that do not build. A series where only the last commit compiles is worse
than one squashed commit, because it silently poisons the history.

If you produce a series, build at each step:

```bash
git rebase --exec 'cmake --build build' <base>
```

If you cannot or will not do that, squash into a single commit that builds.

Do not commit a "checkpoint" or "work in progress" state. Do not split a change
so that the halves only work together.

## Where fork-specific work lives

| Area | Files |
|---|---|
| Tone & Texture | `src/iop/contrast.c` (the module id stays `contrast`) |
| 3D Colorimetric Film | `src/iop/3dcf.c` |
| ACES 2.0 reference rendering | `src/iop/aces20.c` |
| Spectral tone | `src/iop/spectral_tone.c` |
| Basecurve scene-referred modes | `src/iop/basecurve.c` |
| White balance and CAT | `src/iop/temperature.c`, `src/iop/cat.c`, `src/common/wb_correction.h`, `src/common/wb_gamut_mapping.h` |
| Sidecar naming and lookup | `src/common/image.c` |
| Native assistant | `src/common/assistant/`, `src/libs/ai_assistant.c`, `data/ai_assistant_modules.json` |
| AI backends | `src/ai/`, `src/common/ai/` |
| MCP server | `src/mcp/`, `data/mcp_tools.json` |
| Tone mapper selector | `src/libs/workflow_helpers.c`, `src/libs/modulegroups.c` |
| Detachable modules | `src/develop/imageop.c`, `src/libs/modulegroups.c` |

## Boundaries

Go ahead without asking: read anything, build, run the test suites, run
`libre-dt-lab-cli`, and edit the files the task is about.

Ask first: adding a dependency, changing a public API or the database schema,
changing the rendering of existing edits, touching the sidecar naming or the
config/cache/database paths, touching a subsystem the task did not name, and
anything this file calls substantial. Discuss those before writing them, not
after.

Finish at a staged change, and a drafted commit message if one was asked for.
Committing, pushing and opening the PR are the human's steps, and they will
usually not be asked for at all. Stage only the files the task touched: never
`git add -A` over a tree you have not looked at, and keep build output, editor
files and scratch notes out of it.

Never reformat, rename or tidy code the task did not touch, and never fix an
unrelated bug you notice in passing: mention it instead. Do not add a comment,
file or abstraction that nobody requested.

## Commits

Subject on one line, under about 72 characters, no full stop. Prefix with the
area (`history:`, `demosaic:`, `white balance:`, `cmake:`, `ci:`) or use a
conventional scope (`fix(ai):`, `feat(assistant):`). Both forms appear in the
fork's history and either is fine within a series. Do not copy the date-stamped
subjects (`20261020 3DCF ...`) that a few old commits carry.

Both a bare subject and a subject plus body are normal. A subject alone is
enough when the diff explains itself: data additions, translation updates,
version bumps, typos. Anything behavioural earns a body saying what was wrong
before and what the change does about it, wrapped at about 72 columns. If you
cannot tell which applies, write the body: an unnecessary paragraph costs far
less than a behavioural change nobody can account for later.

```text
fix(ai): do not abort model metadata fetches on slow links

The release index and checksum requests used a 5 s connect/total budget,
which is below the TCP/TLS handshake time on some networks and surfaced
as 'network error: timeout was reached'. Use a 30 s connect budget for
the small metadata requests; the archive download keeps its low-speed
guard instead of an overall timeout.
```

Close issues with `Fixes #1234` or `Closes #1234` on its own line at the end,
or `Related: #1234` when the commit does not resolve the issue. In a series,
only the commit that completes the fix carries the closing keyword. When
porting an upstream darktable fix, cite it with its full repository reference
(`Related: darktable-org/darktable#23190`) and keep the fork issue separate. A
reference never replaces the explanation: "fix #1234" alone is useless to
anyone reading `git blame` without a browser, and the history outlives the
issue tracker.

Describe the change, not the process that produced it. "address review
comments" and "second attempt" mean nothing to a later reader who cannot see
the thread.

Commit trailers are rare here. Disclose AI assistance in the pull request
description instead of inventing a trailer convention.

## Build

The README's Compile section has the full dependency list and the `build.sh`
route. The fork's executable is `libre-dt-lab`, not `darktable`; the CLI is
`libre-dt-lab-cli`, and the installed prefix defaults to `/opt/libre-dt-lab`.

Direct cmake build:

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
./build/bin/libre-dt-lab
```

With `build.sh`:

```bash
./build.sh --build-type Release --build-generator Ninja --install --sudo
```

What the README does not say:

- `--enable-ai` and `-DUSE_AI=ON` are the same switch: `build.sh` uppercases
  the feature name and prefixes `USE_`. The fork's features are `ai`, `camera`,
  `colord`, `gmic`, `graphicsmagick`, `imagemagick`, `jxl`, `kwallet`,
  `libsecret`, `lua`, `mac_integration`, `map`, `mcp`, `opencl`, `openexr`,
  `openmp`, `unity` and `webp`. Left alone, cmake enables what it autodetects;
  a flag forces one feature either way
- `USE_AI` controls the ONNX modules (neural restore and segmentation) and is
  off by default. Enable it explicitly when working on those modules. The AI
  assistant is built independently and is gated at runtime by
  `plugins/assistant/enabled` and the consent keys, not by `USE_AI`
- to check that a change compiles you need neither prefix nor install: drop
  `--install --sudo`, or stop after `cmake --build`
- on Windows, build in the MSYS2 UCRT64 shell, not a plain Windows prompt. The
  toolchain and every dependency come from `mingw-w64-ucrt-x86_64-*`.
  `build.sh` works there with `--build-generator Ninja` and no `--sudo`
- the fork is not a continuous mirror of upstream. When porting upstream code,
  keep the fork branding for binaries, data and config paths, and read the
  local adaptation notes in `dev-doc/` (the MCP page has an example)
- if `AGENTS.local.md` gives its own build or run commands, use those instead:
  how a checkout is built is a local matter, not a project convention

Verify with a real build before proposing changes. A change that has only been
reasoned about is not finished. If you touch code behind an `#ifdef`, build
with that feature both on and off. The disabled path is where broken stubs
hide.

## Platform and packaging

The fork is autonomous: do not merge darktable upstream. Port a change
selectively when it is needed, and cite the upstream commit in the commit
message.

X11 is the reference for display color management. Wayland is prepared in
levels: native Wayland with correct SDR color first, screen-profile and
wide-gamut presentation later. Do not claim wide-gamut or HDR support on
Wayland before the presenter exists and has been validated on a compositor.

Keep platform code in `src/gui/gtk.c` and `src/common/colorspaces.c`, or in a
dedicated presenter layer. Modules, views and the pixelpipe must not branch on
the display backend.

The AppImage, .deb and .rpm artifacts bundle GTK3 and their libraries, so GTK3
source vendoring is not needed while they can. Packaging tools are pinned in
`tools/appimage-build-script.sh`; bump a pin deliberately and update its
checksum. The build base and the glibc floor live in
`.github/workflows/main.yml` and `tools/portable-package-build-script.sh`.

GTK4 preparation is frozen: do not add new `#if GTK_CHECK_VERSION(4, 0, 0)`
branches or convert working GTK3 code. Existing helpers stay; remove a dead
branch only when editing the surrounding code.

## Testing

Unit tests use cmocka and need `-DBUILD_TESTING=ON` plus `libcmocka-dev`:

```bash
cmake -S . -B build -G Ninja -DBUILD_TESTING=ON
cmake --build build
ctest --test-dir build --output-on-failure
```

Nothing in the project defines `BUILD_TESTING` itself: there is no top-level
`option()` and no `include(CTest)`, only `if(BUILD_TESTING)` guards. Without
`-DBUILD_TESTING=ON` at configure time no test target exists and `ctest` answers
"No tests were found", which reads like a green run.
`src/external/CMakeLists.txt` forces the flag off for third-party subprojects and
restores it afterwards (`:29-32`, `:77`).

The assistant also ships a headless bench harness, `bench_assistant`, which is
deliberately **not** registered with ctest: it needs a catalogue copy, the
source images and, for the vision stage, a model server. See
`dev-doc/AI_ASSISTANT.md`, section *Measuring a campaign*, for the procedure and
the `DT_BENCH_*` variables.

There is no reference-image integration suite in this fork: there is no
`src/tests/integration/` and no dE comparison harness. **When you touch the
pixelpipe or any `src/iop/` module, render the same image before and after and
compare the output yourself, with OpenCL both off and on.** The fork's modules
are CPU/OpenCL pairs; a change that builds and runs can still quietly alter
everyone's images.

`libre-dt-lab-cli` runs the pipeline headless. Options that belong to the core
go after `--core`:

```bash
build/bin/libre-dt-lab-cli input.raw output.jpg
build/bin/libre-dt-lab-cli input.raw output.jpg --core --disable-opencl
build/bin/libre-dt-lab-cli input.raw output.jpg --core -d perf
build/bin/libre-dt-lab-cli input.raw output.jpg --core --bench-module <module>
```

`--bench-module` repeats the module in the OpenCL path (50x on export, 100x on
full pipe) and reports the per-run time.

## Verify what you claim

The most common failure is confident output that was never executed.

- Read the code you are changing before changing it. Do not infer an API from
  its name
- When you state a fact about the codebase, cite the file and line you read it
  from
- Run the app, or at least the code path, when the change is user-visible.
  `libre-dt-lab-cli` runs the pipeline headless, but it cannot exercise the GUI:
  GUI changes need the application started
- Say plainly what you did not verify. "This builds but I have not run it" is
  useful; silence is not
- Do not invent file paths, function names, config keys or CMake options. If
  you are unsure whether something exists, check
- Do not claim something works because it should

## Code style

The rules are in the upstream
[Developer's guide](https://github.com/darktable-org/darktable/wiki/Developer's-guide),
and the file you are editing shows most of them. The parts you would not
infer:

- **There is no `.clang-format` for the project's own code, and no
  `tools/beautify_style.sh`.** Both were removed upstream deliberately
  (`46b054cf15`, `b734b014cf`), though the wiki still mentions the script. The
  `.clang-format` files under `src/external/` belong to vendored projects; do
  not apply them to Libre DT-Lab code
- **SQL is formatted by hand.** Do not reflow, re-indent or tidy a query
- parallel loops use darktable's macros (`DT_OMP_FOR`, `DT_OMP_FOR_SIMD`), not
  bare `#pragma omp`
- file-local functions are `static` and start with an underscore, as in
  `_version_compare()`; public ones take a `dt_` prefix
- the vim/kate modeline footer is maintained by `tools/update_modelines.py`.
  Keep it when editing and do not hand-write one
- the fork keeps the `dt_` prefixes and internal `darktable` identifiers for
  compatibility. The branding is in the executable name, install paths, config
  and cache directories, not in a mass rename of the API
- a new source file needs its CMake entry, and its translatable strings need
  `po/POTFILES.in`

Match the file you are editing, and do not reformat lines you did not
otherwise need to change.

## Comments

Comment the *why*, not the *what*. A comment restating the code is noise; a
comment explaining a non-obvious constraint saves the next person an hour.

- Record why a surprising choice was made, and what breaks without it
- Cite `file.c:line` when the reason lives in another file
- Do not narrate your process, leave TODO notes about your own work, or
  describe what the code "will" do
- Delete comments your change makes untrue. A stale comment is worse than none
- `FIXME` and `TODO` are established here, but use them for real pre-existing
  problems that outlive your change, not as a reminder to finish work you are
  in the middle of

Keep them short. If a comment needs five lines, usually the code needs
restructuring.

### Language and casing

**American English.** The tree uses `color`, never `colour`; likewise `center`,
`normalize`, `gray`, `canceled`. This covers comments and translatable strings
alike, and in strings it is not cosmetic: the `po/` catalogues translate from
American English, so a British spelling silently breaks the msgid that every
translation is keyed to.

**Comments and user-visible strings start lowercase, with no full stop at the
end:**

```c
// the encoder emits 1024x1024 regardless of the requested size
```

For strings this matters beyond style. `po/en@truecase.po` is a translation
whose whole purpose is to capitalize the interface for English users who want
that, and it works only because the source strings are lowercase. Capitalizing
at the source both duplicates and defeats it. Normal capitalization and
punctuation inside a longer comment are fine; the rule is about how it opens
and closes.

French translations live in `po/fr.po`; do not translate comments or strings in
the C source.

**Plain ASCII punctuation.** Write `-`, not `–` or `—`, and straight quotes,
not curly ones. A typographic dash is correct in a numeric range such as `2–4`
or `0°–360°`, but not as a general substitute for other punctuation. Long
em-dashed asides read as machine-written and make an agent's comments stand out
from the code around them. Each one is standing in for punctuation that reads
better:

- an explanation or expansion becomes a **colon**:
  `// bail out early: the pipe has no input buffer yet`
- an aside becomes **commas**, or **parentheses** for a real digression:
  `// the decoder, which always emits 1024x1024, ignores the requested size`
- a contrast or abrupt turn becomes a **semicolon** or two sentences:
  `// it builds; it crashes on the OpenCL path`
- an afterthought tacked onto the end becomes a **full stop**, or gets cut

If none of those fit, the sentence is carrying two ideas, so split it. Short
declarative comments age better anyway.

## GUI code

Read [`dev-doc/GUI.md`](dev-doc/GUI.md),
[`dev-doc/imageop_gui.md`](dev-doc/imageop_gui.md) and
[`dev-doc/GUI_Recipes.md`](dev-doc/GUI_Recipes.md) first, and prefer the
project's helpers (`dt_gui_*`, `dt_bauhaus_*`, `dt_ui_*`) over raw GTK: a
widget built the wrong way looks wrong under the themes.

**GTK3 is the target and stays the target.** There is no GTK4 migration in this
fork, so ordinary GTK3 code is correct here. Do not rewrite working
`"button-press-event"` handlers into gesture controllers, do not add a
`gtk4-prep:` change, and do not add new `#if GTK_CHECK_VERSION(4, 0, 0)`
branches. The few that exist were inherited from darktable and are never
compiled by this fork; say so if you touch one, and do not rely on it.

The GTK3/GTK4 wrappers in `src/gui/gtk.h` (`dt_gui_connect_*`,
`dt_gui_box_add()`, ...) are fine where the surrounding file already uses them,
but they are not a requirement. Do not destabilize a working handler just to
use one.

Traps that still apply on GTK3:

- `src/gui/gtk.h` redefines `g_signal_connect()` as a statement with a
  return-type check, so it returns no handler id. Use `g_signal_connect_data()`
  where you need one, or `g_signal_handlers_disconnect_by_data()`
- a controller on a widget without its own `GdkWindow`, such as a `GtkLabel` or
  a `GtkBox`, only hears events that reach one of its windowed children. Add a
  `GtkEventBox` only where GTK3 needs a window for the input at all
- a `dt_gui_connect_focus()` callback can be neither disconnected by function
  nor used to stop the event. An entry that ends itself both on enter or escape
  and on focus loss needs a "done" flag, as the rename entries in
  `src/develop/blend_gui.c` have
- popover menu labels are read with mnemonics: pass any name a user typed
  through `dt_str_unmnemonic()`, or its underscores disappear
- draw custom content only in a `GtkDrawingArea`, or a dtgtk widget built on
  one, not with a `"draw"` handler on a box or other container

## Pixelpipe code

Read [`dev-doc/IOP_Module_API.md`](dev-doc/IOP_Module_API.md) and
[`dev-doc/pixelpipe_architecture.md`](dev-doc/pixelpipe_architecture.md) first;
[`dev-doc/New_Module_Guide.md`](dev-doc/New_Module_Guide.md) walks through
adding a module.

Most `src/iop/*.c` modules have a C `process()` and an OpenCL `process_cl()`.
Keep both in sync, or explain why not. This includes the fork's own modules:
Tone & Texture, 3DCF, ACES 2.0, Spectral tone and the Basecurve scene modes.

- input and output are different buffers; no in-place pixel work
- flat indexing over nested loops, `restrict` on pointers, `const` where
  possible
- pixels are 4-channel RGBA; align on 64 bytes, use `DT_ALIGNED_PIXEL`
- no branches, casts or function calls in inner loops

`src/iop/useless.c` is the annotated boilerplate for a new module.

## AI and MCP

These are fork features. Read [`dev-doc/AI.md`](dev-doc/AI.md),
[`dev-doc/AI_Tasks.md`](dev-doc/AI_Tasks.md),
[`dev-doc/MCP.md`](dev-doc/MCP.md) and
[`dev-doc/AI_ASSISTANT.md`](dev-doc/AI_ASSISTANT.md) before changing them.

- the assistant sends text and numbers only by default. The preview image is
  opt-in, off by default, generated in memory and stripped of metadata. Do not
  add an implicit upload
- API keys live only in the system secure store, with no plaintext fallback.
  Keep it that way
- the assistant can only use the modules the user allows in Preferences. The
  default catalog and its parameter metadata are in
  `data/ai_assistant_modules.json`; keep the catalog and the docs in sync
- the MCP binary is `libre-dt-lab-mcp`, its tool list is
  `data/mcp_tools.json`, and it supports a read-only mode. Keep the fork
  branding and the local adaptations described in `dev-doc/MCP.md`

## Pitfalls

- `.lab.xmp` is the native sidecar and `.xmp` is a read-only fallback for
  darktable compatibility. Sidecar paths are built in `src/common/image.c`; do
  not hardcode `.xmp` in new code or change the fallback order
- configuration is `~/.config/libre-dt-lab/` and cache is
  `~/.cache/libre-dt-lab/`. Use `darktable.configdir`,
  `darktable.cachedir`, `dt_loc_get_user_config_dir()` and
  `dt_loc_get_user_cache_dir()`; do not hardcode darktable paths
- `library.db` and `data.db` live in the fork's config directory and their
  schema may diverge from upstream. Do not assume a darktable library is
  interchangeable; test migrations with both new and legacy edits
- the white balance and CAT pipeline has a legacy mode for existing edits. It
  must keep rendering them unchanged; do not change the history gating or the
  legacy switch without an explicit request
- Tone & Texture is the display name of the module implemented in
  `src/iop/contrast.c`. Its op id stays `contrast` because history refers to it
  by that name; renaming the file or the module id would break existing edits
- `dt_film_t` must be zeroed with `dt_film_init()` before `dt_film_new()`. It
  holds a mutex, and an uninitialised one SIGKILLs on macOS in a way that looks
  like OOM
- `synch_all` starts every pipeline node at its module's `default_enabled`
  before replaying history, so auto-applied modules run whether or not the
  history asked for them
- masks: raster masks are mutually exclusive with drawn and parametric ones in
  `blend.c`; they do not compose
- `piece->data` is sized by `params_size` unless the module implements
  `init_pipe()`. A `data_t` larger than the `params_t` then overflows the
  allocation, silently: `contrastntexture` shipped that way. Size the
  allocation by `sizeof(data_t)` rather than relying on the two structs
  staying in a fixed size relation
- pair the allocators: `free()` releases `malloc`/`calloc`, `dt_free_align()`
  releases the aligned family (`dt_alloc_aligned`, `dt_calloc1_align_type`,
  `dt_alloc_align_float`, ...). A mismatch does nothing on an ordinary Linux
  release build, where `dt_free_align` is a macro for `free()`, and is
  undefined on debug builds and Windows. Debug builds crash on purpose:
  `dt_alloc_aligned` returns an offset pointer so that plain `free()` fails
- the trap that follows: an `init_pipe()` using an aligned allocator must ship
  its own `cleanup_pipe()`. The default one calls `free(piece->data)`, which
  is the mismatch above
- a `params_t` is stored as raw bytes (database blob, XMP, embedded history in
  exports) and hashed whole for the pipe cache. Leave no byte indeterminate,
  padding included: `legacy_params()` should `calloc()` its result, not
  `malloc()` it
- CMake 4.x refuses `file()` writes into the source tree; write to
  `${CMAKE_BINARY_DIR}`
- data files copied with `FILE(COPY ...)` are only copied at configure time, so
  editing them does not refresh the build tree

## Pull requests

- One logical change per PR. A PR that fixes a bug *and* adds a feature *and*
  reformats a file cannot be reviewed or reverted cleanly
- Say in the description what you ran, and what you did not; keep it short
- Disclose that the change was written with AI assistance
- New user-visible strings need `_()`; new preferences need an entry in
  `data/darktableconfig.xml.in`
- There is no pull request template in this fork; the upstream one does not
  apply here

### Release notes

A change that alters what a user experiences needs an entry in
`RELEASE_NOTES.md`, in the same PR.

The file's sections are the guide to what qualifies: *The Big Ones*, *UI/UX
Improvements*, *Performance Improvements*, *Other Changes*, *Bug Fixes*, *Lua*,
*Changed Dependencies*. Put the entry under the heading that already fits
rather than adding one.

Nothing a user cannot observe needs an entry: refactors, test-only changes,
CI, comments, typos, translation updates. Neither does a regression fixed in
the same cycle that introduced it, since no release ever carried it. Leave the
upstream camera-support sections alone: *Base Support*, *White Balance Presets*
and *Noise Profiles* are darktable's, not entries for the fork.

Keep the entry in its own commit (`RELEASE_NOTES.md: <what changed>`), so a fix
cherry-picked to a release branch does not drag a note written for a different
version with it.

Write it to read like its neighbours, and say what the user gets rather than
how it was done:

```text
- Fixed the assistant aborting model metadata fetches on slow links, where a
  5 s timeout cut off the TLS handshake and reported a network error instead
  of listing the provider's models.
```

If you cannot tell whether an entry is needed, open the PR without one and
ask, rather than inventing one or skipping it quietly.

## Local instructions

If `AGENTS.local.md` exists in the repo root, read it too and follow it
alongside this file. It is untracked: one developer's own instructions for
this checkout, not the project's.

It can change how you work, the build and run commands above for instance. It
does not change what a PR may contain: the conventions in this file still
govern that.

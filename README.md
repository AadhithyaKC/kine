# kine-rs

A deterministic, GPU-accelerated motion graphics and procedural cinema engine written in Rust (`wgpu` + WGSL), with zero Python runtime dependencies.

Write declarative `.kinet` scripts—combining procedural raymarched shaders, vector/SVG graphics, kinetic typography, audio-reactive animation, and media plates—and render directly to 8-bit/10-bit video, inspect live with hot-reload, or export split-pass layers straight into Adobe After Effects.

## Showcase

| `black-hole` | `monolith` | `ocean` |
| :---: | :---: | :---: |
| ![Gargantua](media/gargantua.webp) | ![Monolith](media/monolith.webp) | ![Ocean](media/ocean.webp) |

---

## Key Features

### GPU-Resident HDR & Post-Processing (`wgpu` / Vulkan)
- **Linear HDR Pipeline:** `Rgba16Float` / float32 linear HDR rendering with NaN/Inf sanitization (`sanitize_hdr`).
- **Bloom & Anamorphic Flare:** 5-level Dual-Kawase downsample/upsample bloom pyramid (`1/2` → `1/32`) paired with a 4-level horizontal anamorphic streak flare (`--bloom-streak`).
- **Color & Optics:** AgX and ACES filmic tone mapping (`--tonemap agx|aces|reinhard|none`), exposure control (`--exposure`), `.cube` 3D LUT grading, subtle film halation, lateral chromatic aberration, vignette, and film grain.
- **180° Shutter Motion Blur:** Temporal sub-frame accumulation in `Rgba16Float` (`--motion-blur-samples N`, `--shutter-angle`).

### Built-In Procedural Cinema Shaders & Custom WGSL
- **Built-in Scenes (`--scene`):**
  - `black-hole`: Novikov–Thorne Schwarzschild geodesic raymarcher with Doppler beaming and lensed Keplerian plasma granulation.
  - `monolith`: Volumetric brutalist cathedral canyon with GGX microfacet PBR, soft penumbra shadows, and Rayleigh + Mie crepuscular god rays.
  - `ocean`: Stormy alien ocean with Gerstner/fBm swells, backlit cyan-teal SSS wave crests, twin-sun GGX glints, wave self-shadowing, and sea-spray mist.
- **Custom WGSL Shaders:** Load any `.wgsl` shader at runtime with `shader(path="my_shader.wgsl")` using the standard `BHUniforms` uniform layout—no Rust recompile required.
- **GPU Compute Particles (`--particles N`):** `@workgroup_size(256)` 3D curl-noise + central gravitational attractor simulation with instanced additive `Rgba16Float` rendering.

### Multi-Layer 2D Compositor, Animation & Audio
- **Vector, SVG & Typography:** `vello`, `vello_svg`, `cosmic-text`, `fontdue`, and `tiny-skia` for crisp rounded UI cards, SVG emblems, and sub-pixel animated typography.
- **Blend Modes & Color Spaces:** `normal`, `add`, `screen`, and `multiply` compositing in either linear HDR (`space="hdr"`) or post-tonemap display space (`space="display"`) so UI/text stays razor-sharp over bright HDR highlights.
- **Track Mattes:** `matte(target="...", mode="alpha" | "alpha_inv" | "luma" | "luma_inv")`.
- **Deterministic Animation:** Analytical underdamped/critically damped springs (`spring(stiffness=..., damping=...)`), `cubic_bezier(...)`, `EaseInOut`, `EaseOutExpo`, and `Linear` keyframe tracks evaluated cleanly at any `t`.
- **Media & Audio Reactivity:**
  - `image(...)` and `video(...)` plates with `fit="cover"|"contain"|"fill"`, start offsets, and looping.
  - `audio(...)` pure-Rust decoding (`symphonia` for WAV/MP3/FLAC) + FFmpeg AAC muxing, with FFT band/beat envelopes (`sub_bass`, `bass`, `mid`, `treble`, `rms`, `beat`) driving layer properties via `reactive(...)`.

### Live Preview, Hardware Export & After Effects Bridge
- **Live Preview Window (`preview`):** Interactive `winit` + `wgpu` viewport with `notify` file hot-reload, `--safe-zones` overlay, and frame stepping (`Space`, `Left`/`Right`, `Home`/`R`, `L`, `Esc`).
- **Async 3-Slot Staging Export (`render-video`):** Overlapped 3-slot `wgpu` readback piped to FFmpeg (`hevc_nvenc`, `h264_nvenc`, `av1_nvenc`, `libx264`, `libx265`, `prores_ks`), supporting 8-bit `yuv420p` and 10-bit `main10` (`p010le` / `yuv420p10le`).
- **After Effects Exporter (`export-ae`) + Universal Single-Pass MRT Splitting:**
  - Generates a portable bundle (`import_to_ae.jsx` in strict ES3 ExtendScript + `assets/`).
  - Dynamically inspects WGSL shaders via `naga` for `@fragment fn fs_mrt` (see `examples/mrt_shader_template.wgsl`). When present, renders **bg** (`hevc` `.mp4`, `BlendingMode.NORMAL`), **subject** (`prores_ks` 4444 `.mov` with `yuva444p10le` alpha, `BlendingMode.NORMAL`), and **emission** (`hevc` `.mp4`, `BlendingMode.ADD`) in a single GPU render pass, automatically pruning empty passes. Falls back cleanly to single-pass export when `fs_mrt` is absent or `--no-split-passes` is passed.
- **Declarative + Interactive Output Config:**
  - Configure defaults directly in `.kinet` via `output(aspect="16:9", res="1080p", fps=60, dur=5.0)`.
  - Strict precedence: **CLI flags (`--preset`/`--res`, `--fps`, `--dur`) > `.kinet` `output(...)` > built-in defaults (`1920x1080`, `60 fps`, `5.0s`)**.
  - Pass `-i` / `--interactive` on `render-video` or `export-ae` to launch the 4-step wizard (Aspect Ratio → Resolution → FPS → Duration, with custom `Other` input on every step, including `1.90:1` Digital IMAX and `1.43:1` 70mm IMAX).
- **Perceptual Diff & MCP Server:** Built-in SSIM/PSNR image comparison (`diff`) and a native stdio JSON-RPC 2.0 MCP server (`mcp`).

---

## Aspect Ratios & IMAX Resolutions

Every built-in aspect ratio scales cleanly to even pixel dimensions for `yuv420p` / `hevc_nvenc` / `libx265` compatibility—either via `output(aspect=..., res=...)` in `.kinet`, `--res WxH` / `--preset`, or the `-i` interactive wizard (which also accepts arbitrary `W:H` ratios and `WxH` dimensions):

| Aspect Ratio | Use Case | 1080p | 1440p | 4K |
| :--- | :--- | :---: | :---: | :---: |
| `16:9` Horizontal | Standard / YouTube | `1920x1080` | `2560x1440` | `3840x2160` |
| `9:16` Vertical | Reels / Shorts / TikTok (`--preset reel`) | `1080x1920` | `1440x2560` | `2160x3840` |
| `4:5` Portrait | Instagram / LinkedIn feed | `1080x1350` | `1440x1800` | `2160x2700` |
| `1:1` Square | Square social (`--preset square`) | `1080x1080` | `1440x1440` | `2160x2160` |
| `4:3` Classic | Classic academy / retro | `1440x1080` | `1920x1440` | `2880x2160` |
| `21:9` Ultrawide | Anamorphic / widescreen cinema | `2560x1080` | `3440x1440` | `5120x2160` |
| `1.90:1` Digital IMAX | Digital IMAX widescreen | `2052x1080` | `2736x1440` | `4104x2160` |
| `1.43:1` 70mm IMAX | Tall 70mm IMAX frame | `1544x1080` | `2060x1440` | `3088x2160` |

---

## Performance & Footprint

`kine-rs` compiles to a **single `14.7 MB` binary** (`kine-rs.exe`)—zero Python runtime, zero multi-GB GUI/daemon bloat, zero paid plugins.

| Metric | `kine-rs` (RTX 5050 Laptop GPU, Vulkan) |
| :--- | :--- |
| **Binary Size** | **`14.7 MB`** standalone executable |
| **1080p Warm Raymarch + Post-FX** | **`14.85 ms/frame` (`67.3 fps`)** (down from `3723 ms` in early CPU/Python → `17.61 ms` Python GPU-resident) |
| **Cold-Start to 4K PNG (`3840x2160`)** | **`109.8 ms`** (`ocean`) · **`150.7 ms`** (`monolith`) · **`246.9 ms`** (`black-hole` + 750k particles) |
| **Video Export** | GPU-resident `Rgba16Float` → 3-slot async `wgpu` staging → FFmpeg `stdin` (zero disk intermediates) |

Need manual timeline polish? `export-ae` exports pre-rendered split passes (`bg`, straight-alpha ProRes 4444 `subject`, `Add` `emission`) + editable text/track mattes straight to After Effects.

---

## Prerequisites

- **Rust** (stable toolchain, 1.80+)
- **FFmpeg & FFprobe** on `PATH` (optional `hevc_nvenc` / `h264_nvenc` for NVIDIA hardware encoding; falls back automatically to `libx265` / `libx264`)
- **Vulkan-capable GPU**

## Build & Test

```bash
cargo test
cargo build --release
```

---

## Quick Start

### 1. Render a Custom WGSL Shader (`eval` → `render-video`)
Start from a `.kinet` script referencing your own `.wgsl` shader (`layer("fx") { shader(path="my_shader.wgsl") }` or `layer("fx") | shader(path="my_shader.wgsl")`; see [examples/mrt_shader_template.wgsl](../examples/mrt_shader_template.wgsl)):

```bash
# Visually verify a single frame first
./target/release/kine-rs eval my_scene.kinet --t 1.5 --out preview.png

# Export full video (non-interactive by default; add -i for the 4-step wizard)
./target/release/kine-rs render-video my_scene.kinet --out out.mp4
```

### 2. Instant Built-In Demos (`--scene`)
The three pre-compiled cinema scenes (`ocean`, `monolith`, `black-hole`) can be rendered directly without writing a custom shader:

```bash
# Render a 4K hero frame
./target/release/kine-rs eval ../examples/gargantua_4k_cinema.kinet --t 2.2 --out hero.png

# Export a 4K60 10-bit ocean showcase clip
./target/release/kine-rs render-video --scene ocean --res 3840x2160 --fps 60 --dur 4 --tonemap agx --bloom-streak 0.65 --codec hevc_nvenc --cq 18 --bit-depth 10 --out ocean_4k60.mp4
```

### 3. Live Preview with Hot-Reload (`preview`)
```bash
./target/release/kine-rs preview ../examples/phase3_reveal.kinet --preset reel --safe-zones
```

### 4. Export to After Effects (`export-ae`)
```bash
# Automatic MRT split (bg + straight-alpha ProRes 4444 subject + additive emission + UI/text/SVG/audio)
./target/release/kine-rs export-ae ../examples/phase3_reveal.kinet --preset reel --dur 3.0 --out ./ae_bundle

# Force single-pass background export
./target/release/kine-rs export-ae ../examples/phase3_reveal.kinet --preset reel --no-split-passes --out ./ae_bundle_single
```
Then open After Effects and run `File -> Scripts -> Run Script File...` on `ae_bundle/import_to_ae.jsx`.

### 5. Perceptual Diff & MCP Server
```bash
./target/release/kine-rs diff ref.png cand.png --threshold-ssim 0.98 --json
./target/release/kine-rs mcp
```

---

## AI Agent / MCP Shader Selection Guide

- **Built-in demos:** Use `--scene ocean`, `--scene monolith`, or `--scene black-hole` only when you specifically want one of those three pre-compiled procedural demos.
- **Custom visual concepts:** Write a custom `.wgsl` shader matching the `BHUniforms` struct layout (see [examples/mrt_shader_template.wgsl](../examples/mrt_shader_template.wgsl)), and optionally implement `@fragment fn fs_mrt` when After Effects split-pass export (`export-ae`) is desired.
- **Verify before full export:** Always render and inspect a single frame first with `kine-rs eval <script.kinet> --t <seconds> --out preview.png` (or the `kine_eval_frame` MCP tool) before running a full `render-video` or `export-ae` job.

---

## CLI Subcommands

| Command | Description |
| :--- | :--- |
| `eval <script.kinet>` | Render a single frame (`.png`) or video clip (`.mp4`/`.webm`) from a `.kinet` script. |
| `render-video [script.kinet]` | Render a `.kinet` script or built-in `--scene` via 3-slot async GPU staging + FFmpeg pipe. |
| `preview <script.kinet>` | Open a real-time `wgpu` preview window with file hot-reload and safe-zone overlays. |
| `export-ae <script.kinet>` | Export an ES3 After Effects `.jsx` bundle with automatic `fs_mrt` pass splitting. |
| `render-gargantua` | Run the standalone black hole vertical-slice renderer / `--bench` benchmark. |
| `diff <ref.png> <cand.png>` | Compute SSIM, PSNR, and pixel delta between two PNGs (`--json` supported). |
| `mcp` | Start the native stdio JSON-RPC 2.0 MCP server. |

---

## License

MIT — see [LICENSE](LICENSE).

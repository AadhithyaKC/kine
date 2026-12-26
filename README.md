# kine-rs

A headless, deterministic, GPU-accelerated motion graphics and procedural cinema engine written in Rust (`wgpu` + WGSL), with zero Python runtime dependencies.

## Features

- **GPU-Resident HDR Pipeline (`wgpu` / Vulkan):** 32-bit/16-bit linear HDR rendering, separable Gaussian + anamorphic streak bloom, anamorphic flare, `.cube` 3D LUT grading, AgX & ACES filmic tone mapping, subtle film halation, and lateral chromatic aberration.
- **Built-in Procedural Cinema Scenes (`--scene`):**
  - `black-hole`: Novikov–Thorne Schwarzschild geodesic raymarcher with Doppler beaming and lensed Keplerian plasma granulation.
  - `monolith`: Volumetric brutalist cathedral canyon with GGX microfacet PBR, soft penumbra shadows, and 24-step Rayleigh + Mie crepuscular god rays.
  - `ocean`: Stormy alien ocean with trochoidal swells, backlit cyan-teal SSS wave crests, twin-sun GGX glints, and Beer–Lambert sea-spray mist.
- **GPU Compute Particle Engine (`--particles N`):** `@workgroup_size(256)` curl-noise + gravitational attractor simulation with instanced additive `Rgba16Float` rendering.
- **180° Shutter Motion Blur (`--motion-blur-samples N`):** Sub-frame temporal accumulation in `Rgba16Float`.
- **Async 3-Slot Staging & 10-Bit Cinema Export:** Pipelined `wgpu` readback to FFmpeg (`hevc_nvenc` / `h264_nvenc` / `libx264` / `libx265`), supporting 8-bit `yuv420p` and 10-bit `main10` (`p010le`).
- **Typography, SVG & MCP Server:** Pure-Rust `fontdue` text layout, `tiny-skia` SVG/trim-path compositing, perceptual SSIM/PSNR `diff`, and a native stdio JSON-RPC 2.0 `mcp` server.

## Prerequisites

- **Rust** (1.80+ / stable toolchain)
- **FFmpeg** on `PATH` (optional `hevc_nvenc` / `h264_nvenc` for hardware encoding)
- Vulkan-capable GPU

## Build & Test

```bash
cargo test
cargo build --release
```

## Quick Start

Render a 4K hero frame:

```bash
./target/release/kine-rs eval ../examples/gargantua_4k_cinema.kinet --t 2.2 --out hero.png
```

Export a 4K60 10-bit showcase clip:

```bash
./target/release/kine-rs render-video --scene ocean --res 3840x2160 --fps 60 --dur 4 --tonemap agx --bloom-streak 0.65 --codec hevc_nvenc --cq 18 --bit-depth 10 --out ocean_4k60.mp4
```

Compare two PNGs with perceptual SSIM/PSNR:

```bash
./target/release/kine-rs diff ref.png cand.png --threshold-ssim 0.98 --json
```

Run the stdio MCP server:

```bash
./target/release/kine-rs mcp
```

## License

MIT — see [LICENSE](LICENSE).

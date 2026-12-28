mod anim;
mod audio;
mod compositor;
mod diff;
mod engine;
mod export;
mod lut;
mod mcp;
mod media;
mod parser;
mod particles;
mod preview;
mod rng;
mod scene;
mod svg;
mod text;
mod uniforms;
mod video;

use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Instant;

use clap::{Parser, Subcommand};
use engine::{GargantuaEngine, RING_SLOTS};
use export::export_video_async;
use image::{ImageBuffer, Rgba};
use parser::parse_kinet_file;
use scene::{ParticlesConfig, Scene, ShaderScene};

#[derive(Parser)]
#[command(name = "kine-rs", about = "High-performance Rust/wgpu motion graphics engine")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Render the Gargantua geodesic black hole + HDR post-VFX + ACES tonemap vertical slice
    RenderGargantua {
        #[arg(long, default_value = "1920x1080")]
        res: String,
        #[arg(long, default_value_t = 2.2)]
        t: f32,
        #[arg(long, default_value = "out.png")]
        out: PathBuf,
        #[arg(long)]
        bench: bool,
        #[arg(long, default_value_t = 60)]
        frames: usize,
    },
    /// Render directly to MP4/WebM via async double-buffered FFmpeg pipe
    RenderVideo {
        script: Option<PathBuf>,
        #[arg(long, default_value = "1920x1080")]
        res: String,
        #[arg(long, default_value_t = 60.0)]
        fps: f32,
        #[arg(long, default_value_t = 4.0)]
        dur: f32,
        #[arg(long, default_value = "auto")]
        codec: String,
        #[arg(long, default_value_t = 18)]
        crf: u32,
        #[arg(long, default_value_t = 20)]
        cq: u32,
        #[arg(long, default_value_t = 8, value_parser = parse_bit_depth)]
        bit_depth: u8,
        #[arg(long)]
        tonemap: Option<String>,
        #[arg(long)]
        exposure: Option<f32>,
        #[arg(long)]
        bloom_streak: Option<f32>,
        #[arg(long)]
        particles: Option<u32>,
        #[arg(long)]
        motion_blur_samples: Option<u32>,
        #[arg(long)]
        shutter_angle: Option<f32>,
        #[arg(long)]
        scene: Option<String>,
        #[arg(long = "var")]
        vars: Vec<String>,
        #[arg(long, default_value = "out.mp4")]
        out: PathBuf,
    },
    /// Parse and render a .kinet script to PNG or MP4/WebM
    Eval {
        script: PathBuf,
        #[arg(long)]
        res: Option<String>,
        #[arg(long)]
        fps: Option<f32>,
        #[arg(long)]
        dur: Option<f32>,
        #[arg(long, default_value_t = 0.0)]
        t: f32,
        #[arg(long, default_value = "auto")]
        codec: String,
        #[arg(long, default_value_t = 18)]
        crf: u32,
        #[arg(long, default_value_t = 20)]
        cq: u32,
        #[arg(long, value_parser = parse_bit_depth)]
        bit_depth: Option<u8>,
        #[arg(long)]
        tonemap: Option<String>,
        #[arg(long)]
        exposure: Option<f32>,
        #[arg(long)]
        bloom_streak: Option<f32>,
        #[arg(long)]
        particles: Option<u32>,
        #[arg(long)]
        motion_blur_samples: Option<u32>,
        #[arg(long)]
        shutter_angle: Option<f32>,
        #[arg(long)]
        scene: Option<String>,
        #[arg(long = "var")]
        vars: Vec<String>,
        #[arg(long, default_value = "out.png")]
        out: PathBuf,
    },
    /// Open interactive GPU live-preview window with file hot-reload
    Preview {
        script: PathBuf,
        #[arg(long, default_value = "1280x720")]
        res: String,
        #[arg(long)]
        dur: Option<f32>,
        #[arg(long)]
        fps: Option<f32>,
        #[arg(long)]
        tonemap: Option<String>,
        #[arg(long)]
        exposure: Option<f32>,
        #[arg(long)]
        bloom_streak: Option<f32>,
        #[arg(long, hide = true)]
        smoke_frames: Option<u32>,
    },
    /// Compare two PNG images with perceptual SSIM and PSNR
    Diff {
        ref_path: PathBuf,
        cand_path: PathBuf,
        #[arg(long, default_value_t = 0.98)]
        threshold_ssim: f64,
        #[arg(long)]
        json: bool,
    },
    /// Run native stdio JSON-RPC 2.0 MCP server
    Mcp,
}

fn parse_res(res: &str) -> Result<(u32, u32), String> {
    let parts: Vec<&str> = res.split(['x', 'X']).collect();
    if parts.len() != 2 {
        return Err(format!("Invalid --res '{res}'; expected WxH"));
    }
    let w: u32 = parts[0].parse().map_err(|_| format!("Invalid width in '{res}'"))?;
    let h: u32 = parts[1].parse().map_err(|_| format!("Invalid height in '{res}'"))?;
    if w == 0 || h == 0 {
        return Err("--res dimensions must be positive".to_string());
    }
    Ok((w, h))
}

fn parse_bit_depth(s: &str) -> Result<u8, String> {
    match s.trim() {
        "8" => Ok(8),
        "10" => Ok(10),
        _ => Err(format!("Invalid --bit-depth '{s}'; expected 8 or 10")),
    }
}

fn parse_tonemap_mode(name: &str) -> Result<u32, String> {
    match name.trim().to_ascii_lowercase().as_str() {
        "none" => Ok(0),
        "aces" => Ok(1),
        "reinhard" => Ok(2),
        "agx" => Ok(3),
        _ => Err(format!("Invalid --tonemap '{name}'; expected none, aces, reinhard, or agx")),
    }
}

fn parse_shader_scene(name: &str) -> Result<ShaderScene, String> {
    match name.trim().to_ascii_lowercase().as_str() {
        "black-hole" | "black_hole" | "gargantua" => Ok(ShaderScene::BlackHole),
        "monolith" => Ok(ShaderScene::Monolith),
        "ocean" => Ok(ShaderScene::Ocean),
        _ => Err(format!("Invalid --scene '{name}'; expected black-hole, monolith, or ocean")),
    }
}

pub fn apply_render_flags(
    mut scene: Scene,
    bit_depth: Option<u8>,
    tonemap: Option<&str>,
    bloom_streak: Option<f32>,
    particles: Option<u32>,
    motion_blur_samples: Option<u32>,
    shutter_angle: Option<f32>,
    shader_scene: Option<&str>,
) -> Result<Scene, String> {
    if let Some(bd) = bit_depth {
        scene.comp.bit_depth = bd;
    }
    if let Some(tm) = tonemap {
        scene.comp.tonemap = parse_tonemap_mode(tm)?;
    }
    if let Some(streak) = bloom_streak {
        if let Some(ref mut bloom) = scene.post_fx.hdr_bloom {
            bloom.anamorphic_streak = streak.max(0.0);
        }
    }
    if let Some(n) = particles {
        if n == 0 {
            scene.particles = None;
        } else if let Some(ref mut p) = scene.particles {
            p.count = n;
        } else {
            let mut p = ParticlesConfig::default();
            p.count = n;
            scene.particles = Some(p);
        }
    }
    if let Some(mb) = motion_blur_samples {
        scene.comp.motion_blur_samples = mb.max(1);
    }
    if let Some(sa) = shutter_angle {
        scene.comp.shutter_angle = sa.clamp(0.0, 720.0);
    }
    if let Some(sc_name) = shader_scene {
        let parsed_sh = parse_shader_scene(sc_name)?;
        scene.comp.shader_scene = parsed_sh;
        for cl in &mut scene.composite_layers {
            if let compositor::Layer::Shader { ref mut scene } = cl.layer {
                *scene = parsed_sh;
            }
        }
    }
    Ok(scene)
}

fn parse_var_flags(items: &[String]) -> Result<HashMap<String, String>, String> {
    let mut map = HashMap::new();
    for item in items {
        let (k, v) = item
            .split_once('=')
            .ok_or_else(|| format!("Invalid --var '{item}'; expected key=value"))?;
        map.insert(k.trim().to_string(), v.to_string());
    }
    Ok(map)
}

pub fn apply_cli_overrides(
    mut scene: Scene,
    res: Option<&str>,
    fps: Option<f32>,
    dur: Option<f32>,
    is_video: bool,
) -> Result<Scene, String> {
    if let Some(r) = res {
        let (w, h) = parse_res(r)?;
        scene.comp.w = w;
        scene.comp.h = h;
    }
    if is_video {
        scene.comp.w += scene.comp.w % 2;
        scene.comp.h += scene.comp.h % 2;
    }
    if let Some(f) = fps {
        if f <= 0.0 {
            return Err("--fps must be positive".to_string());
        }
        scene.comp.fps = f;
    }
    if let Some(d) = dur {
        if d <= 0.0 {
            return Err("--dur must be positive".to_string());
        }
        scene.comp.dur = d;
    }
    Ok(scene)
}

fn save_png(out: &PathBuf, w: u32, h: u32, rgba: Vec<u8>) -> Result<(), String> {
    if let Some(parent) = out.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| format!("mkdir failed: {e}"))?;
        }
    }
    let img: ImageBuffer<Rgba<u8>, Vec<u8>> =
        ImageBuffer::from_raw(w, h, rgba).ok_or("RGBA buffer size mismatch")?;
    img.save(out).map_err(|e| format!("Failed to write PNG: {e}"))?;
    Ok(())
}

fn run() -> Result<(), String> {
    let cli = Cli::parse();
    match cli.command {
        Commands::RenderGargantua {
            res,
            t,
            out,
            bench,
            frames,
        } => {
            let (w, h) = parse_res(&res)?;
            let t_init = Instant::now();
            let mut engine = GargantuaEngine::new(w, h);
            let init_ms = t_init.elapsed().as_secs_f64() * 1000.0;

            let rgba = engine.render_single(t);
            save_png(&out, w, h, rgba)?;

            println!(
                "Rendered {}x{} @ t={:.2}s -> {} (adapter: {}, init: {:.2} ms)",
                w,
                h,
                t,
                out.display(),
                engine.adapter_name,
                init_ms
            );

            if bench {
                let mut host_buf = Vec::with_capacity((w as usize) * (h as usize) * 4);
                for _ in 0..3 {
                    engine.submit_frame(0, t);
                    engine.read_slot_into(0, &mut host_buf);
                }

                let sync_iters = frames.min(20).max(1);
                let t_sync = Instant::now();
                for i in 0..sync_iters {
                    engine.submit_frame(0, t + (i as f32) * (1.0 / 60.0));
                    engine.read_slot_into(0, &mut host_buf);
                }
                let sync_ms = (t_sync.elapsed().as_secs_f64() * 1000.0) / (sync_iters as f64);

                let pipe_iters = frames.max(3);
                let t_pipe = Instant::now();
                let prime = pipe_iters.min(RING_SLOTS - 1);
                for i in 0..prime {
                    engine.submit_frame(i % RING_SLOTS, t + (i as f32) * (1.0 / 60.0));
                }
                for i in prime..pipe_iters {
                    engine.submit_frame(i % RING_SLOTS, t + (i as f32) * (1.0 / 60.0));
                    engine.read_slot_into((i - prime) % RING_SLOTS, &mut host_buf);
                }
                for i in (pipe_iters - prime)..pipe_iters {
                    engine.read_slot_into(i % RING_SLOTS, &mut host_buf);
                }
                let pipe_ms = (t_pipe.elapsed().as_secs_f64() * 1000.0) / (pipe_iters as f64);

                println!(
                    "BENCH {}x{}: sync_ms/frame = {:.3} ms ({:.1} fps) | ring3_ms/frame = {:.3} ms ({:.1} fps) | Python baseline = 17.61 ms",
                    w,
                    h,
                    sync_ms,
                    1000.0 / sync_ms,
                    pipe_ms,
                    1000.0 / pipe_ms
                );
            }
        }
        Commands::RenderVideo {
            script,
            res,
            fps,
            dur,
            codec,
            crf,
            cq,
            bit_depth,
            tonemap,
            exposure,
            bloom_streak,
            particles,
            motion_blur_samples,
            shutter_angle,
            scene,
            vars,
            out,
        } => {
            let (mut w, mut h) = parse_res(&res)?;
            w += w % 2;
            h += h % 2;
            let eff_bd = bit_depth;
            let mut scene_obj = if let Some(ref script_path) = script {
                let overrides = parse_var_flags(&vars)?;
                let parsed = parse_kinet_file(script_path, &overrides)?;
                let res_str = format!("{w}x{h}");
                let sc_cli = apply_cli_overrides(parsed, Some(&res_str), Some(fps), Some(dur), true)?;
                apply_render_flags(
                    sc_cli,
                    Some(eff_bd),
                    tonemap.as_deref(),
                    bloom_streak,
                    particles,
                    motion_blur_samples,
                    shutter_angle,
                    scene.as_deref(),
                )?
            } else {
                let sc_name = scene.as_deref().unwrap_or("black-hole");
                let parsed_scene = parse_shader_scene(sc_name)?;
                let base = match parsed_scene {
                    ShaderScene::Monolith => Scene::default_monolith(w, h, fps.max(1.0), dur.max(0.01)),
                    ShaderScene::Ocean => Scene::default_ocean(w, h, fps.max(1.0), dur.max(0.01)),
                    ShaderScene::BlackHole => Scene::default_gargantua(w, h, fps.max(1.0), dur.max(0.01)),
                };
                apply_render_flags(
                    base,
                    Some(eff_bd),
                    tonemap.as_deref(),
                    bloom_streak,
                    particles,
                    motion_blur_samples,
                    shutter_angle,
                    Some(sc_name),
                )?
            };
            if let Some(ev) = exposure {
                scene_obj.comp.exposure_ev = ev;
            }
            scene_obj.validate_and_load_media()?;
            let mut engine = GargantuaEngine::from_scene(scene_obj);
            let stats = export_video_async(&mut engine, &out, &codec, crf, cq)?;
            println!(
                "Exported {} ({}x{}, {}-bit, {} frames @ {:.2} fps, encoder: {}, adapter: {}) in {:.1} ms ({:.2} ms/frame, {:.1} eff fps)",
                out.display(),
                w,
                h,
                eff_bd,
                stats.frames,
                fps,
                stats.encoder,
                engine.adapter_name,
                stats.elapsed_ms,
                stats.avg_ms_per_frame,
                stats.effective_fps
            );
        }
        Commands::Eval {
            script,
            res,
            fps,
            dur,
            t,
            codec,
            crf,
            cq,
            bit_depth,
            tonemap,
            exposure,
            bloom_streak,
            particles,
            motion_blur_samples,
            shutter_angle,
            scene,
            vars,
            out,
        } => {
            let overrides = parse_var_flags(&vars)?;
            let is_png = out
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| e.eq_ignore_ascii_case("png"))
                .unwrap_or(false);
            let parsed = parse_kinet_file(&script, &overrides)?;
            let eff_bit_depth = if is_png { Some(8) } else { bit_depth };
            let scene_cli = apply_cli_overrides(parsed, res.as_deref(), fps, dur, !is_png)?;
            let mut scene_obj = apply_render_flags(
                scene_cli,
                eff_bit_depth,
                tonemap.as_deref(),
                bloom_streak,
                particles,
                motion_blur_samples,
                shutter_angle,
                scene.as_deref(),
            )?;
            if let Some(ev) = exposure {
                scene_obj.comp.exposure_ev = ev;
            }
            scene_obj.validate_and_load_media()?;
            let (w, h, eff_fps, out_bd) = (
                scene_obj.comp.w,
                scene_obj.comp.h,
                scene_obj.comp.fps,
                scene_obj.comp.bit_depth,
            );
            let mut engine = GargantuaEngine::from_scene(scene_obj);
            if is_png {
                let t0 = Instant::now();
                let rgba = engine.render_single(t);
                save_png(&out, w, h, rgba)?;
                println!(
                    "Rendered {} ({}x{} @ t={:.2}s, adapter: {}) in {:.2} ms",
                    out.display(),
                    w,
                    h,
                    t,
                    engine.adapter_name,
                    t0.elapsed().as_secs_f64() * 1000.0
                );
            } else {
                let stats = export_video_async(&mut engine, &out, &codec, crf, cq)?;
                println!(
                    "Exported {} ({}x{}, {}-bit, {} frames @ {:.2} fps, encoder: {}, adapter: {}) in {:.1} ms ({:.2} ms/frame, {:.1} eff fps)",
                    out.display(),
                    w,
                    h,
                    out_bd,
                    stats.frames,
                    eff_fps,
                    stats.encoder,
                    engine.adapter_name,
                    stats.elapsed_ms,
                    stats.avg_ms_per_frame,
                    stats.effective_fps
                );
            }
        }
        Commands::Preview {
            script,
            res,
            dur,
            fps,
            tonemap,
            exposure,
            bloom_streak,
            smoke_frames,
        } => {
            preview::run_preview(preview::PreviewConfig {
                script,
                res,
                dur,
                fps,
                tonemap,
                exposure,
                bloom_streak,
                smoke_frames,
            })?;
        }
        Commands::Diff {
            ref_path,
            cand_path,
            threshold_ssim,
            json,
        } => {
            let res = diff::compare_png_files(&ref_path, &cand_path, threshold_ssim)?;
            if json {
                let payload = serde_json::json!({
                    "ok": res.ok,
                    "ssim": res.ssim,
                    "psnr": res.psnr,
                    "max_abs_diff": res.max_abs_diff,
                    "mean_abs_diff": res.mean_abs_diff,
                    "threshold_ssim": threshold_ssim,
                });
                println!("{payload}");
            } else {
                println!(
                    "ok={} ssim={:.6} psnr={:.2} dB max_abs_diff={:.1} mean_abs_diff={:.3}",
                    res.ok, res.ssim, res.psnr, res.max_abs_diff, res.mean_abs_diff
                );
            }
            if !res.ok {
                std::process::exit(1);
            }
        }
        Commands::Mcp => {
            mcp::serve_stdio()?;
        }
    }
    Ok(())
}

fn main() {
    if let Err(err) = run() {
        eprintln!("Error: {err}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::{apply_cli_overrides, apply_render_flags, parse_bit_depth};
    use crate::parser::parse_kinet;
    use std::collections::HashMap;

    #[test]
    fn cli_res_and_fps_overrides_update_scene() {
        let src = r##"
comp(w=1920, h=1080, fps=60, dur=4.0, bg="#020308")
layer("g") | black_hole(w=1920, h=1080) | pos(0, 0)
"##;
        let sc = parse_kinet(src, &HashMap::new()).unwrap();
        let overridden = apply_cli_overrides(sc, Some("2560x1440"), Some(165.0), Some(2.0), true).unwrap();
        assert_eq!(overridden.comp.w, 2560);
        assert_eq!(overridden.comp.h, 1440);
        assert_eq!(overridden.comp.fps, 165.0);
        assert_eq!(overridden.comp.dur, 2.0);
    }

    #[test]
    fn render_flags_set_bit_depth_agx_and_streak() {
        let src = r##"
comp(w=1920, h=1080, fps=60, dur=4.0, tonemap="aces")
layer("c") | adjustment() | hdr_bloom(threshold=0.75, radius=32, intensity=1.1, streak=0.4)
"##;
        let sc = parse_kinet(src, &HashMap::new()).unwrap();
        assert_eq!(sc.comp.tonemap, 1);
        assert_eq!(sc.post_fx.hdr_bloom.as_ref().unwrap().anamorphic_streak, 0.4);

        let ocean_sc = apply_render_flags(
            parse_kinet(include_str!("../../examples/ocean.kinet"), &HashMap::new()).unwrap(),
            Some(10),
            None,
            None,
            None,
            None,
            None,
            Some("ocean"),
        )
        .unwrap();
        assert_eq!(ocean_sc.comp.shader_scene, crate::scene::ShaderScene::Ocean);
        assert_eq!(ocean_sc.comp.bit_depth, 10);
        assert_eq!(
            ocean_sc
                .post_fx
                .film_grain
                .as_ref()
                .map(|g| g.amount)
                .unwrap_or(0.0),
            0.0
        );

        let updated = apply_render_flags(
            sc,
            Some(10),
            Some("agx"),
            Some(0.85),
            Some(500_000),
            Some(4),
            Some(180.0),
            Some("monolith"),
        )
        .unwrap();
        assert_eq!(updated.comp.bit_depth, 10);
        assert_eq!(updated.comp.tonemap, 3);
        assert_eq!(updated.comp.motion_blur_samples, 4);
        assert_eq!(updated.comp.shader_scene, crate::scene::ShaderScene::Monolith);
        assert_eq!(updated.post_fx.hdr_bloom.as_ref().unwrap().anamorphic_streak, 0.85);
        assert_eq!(updated.particles.as_ref().unwrap().count, 500_000);
        assert_eq!(parse_bit_depth("8").unwrap(), 8);
        assert_eq!(parse_bit_depth("10").unwrap(), 10);
        assert!(parse_bit_depth("12").is_err());
    }

    #[test]
    fn camera_rig_and_4k_cinema_kinet_parse_cleanly() {
        let src = include_str!("../../examples/gargantua_4k_cinema.kinet");
        let sc = parse_kinet(src, &HashMap::new()).unwrap();
        assert_eq!(sc.comp.w, 3840);
        assert_eq!(sc.comp.h, 2160);
        assert_eq!(sc.comp.bit_depth, 10);
        assert_eq!(sc.comp.tonemap, 3);
        assert_eq!(sc.particles.as_ref().unwrap().count, 750_000);
        assert!(sc.camera.is_some());

        let (_, cam_pos, fwd, _, _, fov_tan, _) = crate::engine::compute_camera_basis(
            sc.black_hole.as_ref(),
            sc.camera.as_ref(),
            2.0,
        );
        assert!((cam_pos[0] * cam_pos[0] + cam_pos[1] * cam_pos[1] + cam_pos[2] * cam_pos[2]).sqrt() > 10.0);
        let fwd_len = (fwd[0] * fwd[0] + fwd[1] * fwd[1] + fwd[2] * fwd[2]).sqrt();
        assert!((fwd_len - 1.0).abs() < 1e-4);
        assert!(fov_tan > 0.4 && fov_tan < 1.0);
    }

    #[test]
    fn particles_directive_parses_with_custom_params() {
        let src = r##"
comp(w=1920, h=1080, fps=60, dur=2.0)
particles(count=250000, gravity=1.2, swirl=2.4, curl=0.35, color="#ff9d4a")
"##;
        let sc = parse_kinet(src, &HashMap::new()).unwrap();
        let p = sc.particles.expect("expected particles config");
        assert_eq!(p.count, 250_000);
        assert!((p.gravity - 1.2).abs() < 1e-5);
        assert!((p.swirl - 2.4).abs() < 1e-5);
        assert!((p.curl - 0.35).abs() < 1e-5);
    }
}

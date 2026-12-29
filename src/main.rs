mod ae_export;
mod anim;
mod audio;
mod compositor;
mod diff;
mod engine;
mod export;
mod lut;
mod mcp;
mod media;
mod mrt;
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
use std::io::{self, BufRead, IsTerminal, Write};
use std::path::PathBuf;
use std::time::Instant;

use clap::{Parser, Subcommand};
use engine::{GargantuaEngine, RING_SLOTS};
use export::export_video_async;
use image::{ImageBuffer, Rgba};
use parser::parse_kinet_file;
use scene::{ParticlesConfig, Scene, ShaderLayerConfig, ShaderScene};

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
        #[arg(long)]
        res: Option<String>,
        #[arg(long)]
        preset: Option<String>,
        #[arg(long)]
        fps: Option<f32>,
        #[arg(long)]
        dur: Option<f32>,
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
        #[arg(short = 'y', long = "yes")]
        yes: bool,
        #[arg(short = 'i', long = "interactive")]
        interactive: bool,
        #[arg(long, default_value = "out.mp4")]
        out: PathBuf,
    },
    /// Parse and render a .kinet script to PNG or MP4/WebM
    Eval {
        script: PathBuf,
        #[arg(long)]
        res: Option<String>,
        #[arg(long)]
        preset: Option<String>,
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
        #[arg(long)]
        res: Option<String>,
        #[arg(long)]
        preset: Option<String>,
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
        #[arg(long)]
        safe_zones: bool,
        #[arg(long, hide = true)]
        smoke_frames: Option<u32>,
    },
    /// Export scene to a portable After Effects ES3 ExtendScript bundle (.jsx + assets/)
    ExportAe {
        script: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        preset: Option<String>,
        #[arg(long)]
        res: Option<String>,
        #[arg(long)]
        fps: Option<f32>,
        #[arg(long)]
        dur: Option<f32>,
        #[arg(long, default_value = "hevc")]
        video_codec: String,
        #[arg(long)]
        tonemap: Option<String>,
        #[arg(long)]
        exposure: Option<f32>,
        #[arg(long)]
        bloom_streak: Option<f32>,
        #[arg(long)]
        scene: Option<String>,
        #[arg(long = "split-passes", action = clap::ArgAction::SetTrue, conflicts_with = "no_split_passes")]
        split_passes: bool,
        #[arg(long = "no-split-passes", action = clap::ArgAction::SetTrue)]
        no_split_passes: bool,
        #[arg(short = 'y', long = "yes")]
        yes: bool,
        #[arg(short = 'i', long = "interactive")]
        interactive: bool,
        #[arg(long = "var")]
        vars: Vec<String>,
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

pub fn resolve_preset_res(name: &str) -> Result<(u32, u32), String> {
    match name.trim().to_ascii_lowercase().as_str() {
        "reel" | "reels" | "shorts" | "tiktok" | "story" => Ok((1080, 1920)),
        "square" => Ok((1080, 1080)),
        "1080p" | "hd" | "fhd" => Ok((1920, 1080)),
        "4k" | "uhd" => Ok((3840, 2160)),
        other => Err(format!(
            "Invalid --preset '{other}'; expected reel, shorts, tiktok, story, square, 1080p, or 4k"
        )),
    }
}

pub fn resolve_res_or_preset(
    res: Option<&str>,
    preset: Option<&str>,
) -> Result<Option<String>, String> {
    if let Some(r) = res {
        let (w, h) = parse_res(r)?;
        return Ok(Some(format!("{w}x{h}")));
    }
    if let Some(p) = preset {
        let (w, h) = resolve_preset_res(p)?;
        return Ok(Some(format!("{w}x{h}")));
    }
    Ok(None)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AspectRatioOption {
    Ratio16x9,
    Ratio9x16,
    Ratio4x5,
    Ratio1x1,
    Ratio4x3,
    Ratio21x9,
    Ratio190,
    Ratio143,
    Custom(f64),
}

impl AspectRatioOption {
    pub fn label(self) -> String {
        match self {
            Self::Ratio16x9 => "16:9 Horizontal".to_string(),
            Self::Ratio9x16 => "9:16 Vertical".to_string(),
            Self::Ratio4x5 => "4:5 Portrait".to_string(),
            Self::Ratio1x1 => "1:1 Square".to_string(),
            Self::Ratio4x3 => "4:3 Classic".to_string(),
            Self::Ratio21x9 => "21:9 Ultrawide".to_string(),
            Self::Ratio190 => "1.90:1 Digital IMAX".to_string(),
            Self::Ratio143 => "1.43:1 70mm IMAX".to_string(),
            Self::Custom(r) => format!("{r:.2}:1 Custom"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResolutionTier {
    P1080,
    P1440,
    K4,
}

impl ResolutionTier {
    pub fn label(self) -> &'static str {
        match self {
            Self::P1080 => "1080p",
            Self::P1440 => "1440p",
            Self::K4 => "4K",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AspectMenuChoice {
    Preset(AspectRatioOption),
    Other,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResolutionMenuChoice {
    Tier(ResolutionTier),
    Other,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FpsMenuChoice {
    Fixed(f32),
    Other,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DurMenuChoice {
    Fixed(f32),
    Other,
}

pub fn parse_aspect_selection(input: &str) -> Option<AspectRatioOption> {
    match input.trim() {
        "" | "1" => Some(AspectRatioOption::Ratio16x9),
        "2" => Some(AspectRatioOption::Ratio9x16),
        "3" => Some(AspectRatioOption::Ratio4x5),
        "4" => Some(AspectRatioOption::Ratio1x1),
        "5" => Some(AspectRatioOption::Ratio4x3),
        "6" => Some(AspectRatioOption::Ratio21x9),
        "7" => Some(AspectRatioOption::Ratio190),
        "8" => Some(AspectRatioOption::Ratio143),
        _ => None,
    }
}

pub fn parse_aspect_menu(input: &str) -> Option<AspectMenuChoice> {
    if input.trim() == "9" {
        Some(AspectMenuChoice::Other)
    } else {
        parse_aspect_selection(input).map(AspectMenuChoice::Preset)
    }
}

pub fn parse_custom_aspect_ratio(input: &str) -> Option<f64> {
    let s = input.trim();
    if s.is_empty() {
        return None;
    }
    let ratio = if let Some((a, b)) = s.split_once(':') {
        let w: f64 = a.trim().parse().ok()?;
        let h: f64 = b.trim().parse().ok()?;
        if !w.is_finite() || !h.is_finite() || w <= 0.0 || h <= 0.0 {
            return None;
        }
        w / h
    } else {
        let r: f64 = s.parse().ok()?;
        if !r.is_finite() || r <= 0.0 {
            return None;
        }
        r
    };
    if ratio.is_finite() && ratio > 0.05 && ratio < 20.0 {
        Some(ratio)
    } else {
        None
    }
}

pub fn parse_resolution_selection(input: &str) -> Option<ResolutionTier> {
    match input.trim() {
        "" | "1" => Some(ResolutionTier::P1080),
        "2" => Some(ResolutionTier::P1440),
        "3" => Some(ResolutionTier::K4),
        _ => None,
    }
}

pub fn parse_resolution_menu(input: &str) -> Option<ResolutionMenuChoice> {
    if input.trim() == "4" {
        Some(ResolutionMenuChoice::Other)
    } else {
        parse_resolution_selection(input).map(ResolutionMenuChoice::Tier)
    }
}

pub fn parse_custom_resolution(input: &str) -> Option<(u32, u32, bool)> {
    let normalized = input.trim().replace('×', "x");
    let parts: Vec<&str> = normalized.split(['x', 'X']).collect();
    if parts.len() != 2 {
        return None;
    }
    let rw: u32 = parts[0].trim().parse().ok()?;
    let rh: u32 = parts[1].trim().parse().ok()?;
    if rw == 0 || rh == 0 {
        return None;
    }
    let w = rw + (rw % 2);
    let h = rh + (rh % 2);
    Some((w, h, w != rw || h != rh))
}

pub fn parse_fps_menu(input: &str) -> Option<FpsMenuChoice> {
    match input.trim() {
        "1" => Some(FpsMenuChoice::Fixed(24.0)),
        "2" => Some(FpsMenuChoice::Fixed(30.0)),
        "" | "3" => Some(FpsMenuChoice::Fixed(60.0)),
        "4" => Some(FpsMenuChoice::Other),
        _ => None,
    }
}

pub fn parse_dur_menu(input: &str) -> Option<DurMenuChoice> {
    match input.trim() {
        "1" => Some(DurMenuChoice::Fixed(2.0)),
        "" | "2" => Some(DurMenuChoice::Fixed(5.0)),
        "3" => Some(DurMenuChoice::Fixed(10.0)),
        "4" => Some(DurMenuChoice::Fixed(15.0)),
        "5" => Some(DurMenuChoice::Other),
        _ => None,
    }
}

pub fn parse_positive_f32(input: &str) -> Option<f32> {
    let v: f32 = input.trim().parse().ok()?;
    if v.is_finite() && v > 0.0 {
        Some(v)
    } else {
        None
    }
}

fn round_nearest_even(val: f64) -> u32 {
    let rounded = ((val / 2.0).round() * 2.0).max(2.0);
    rounded as u32
}

pub fn map_aspect_and_res(aspect: AspectRatioOption, tier: ResolutionTier) -> (u32, u32) {
    match (aspect, tier) {
        (AspectRatioOption::Ratio16x9, ResolutionTier::P1080) => (1920, 1080),
        (AspectRatioOption::Ratio16x9, ResolutionTier::P1440) => (2560, 1440),
        (AspectRatioOption::Ratio16x9, ResolutionTier::K4) => (3840, 2160),
        (AspectRatioOption::Ratio9x16, ResolutionTier::P1080) => (1080, 1920),
        (AspectRatioOption::Ratio9x16, ResolutionTier::P1440) => (1440, 2560),
        (AspectRatioOption::Ratio9x16, ResolutionTier::K4) => (2160, 3840),
        (AspectRatioOption::Ratio4x5, ResolutionTier::P1080) => (1080, 1350),
        (AspectRatioOption::Ratio4x5, ResolutionTier::P1440) => (1440, 1800),
        (AspectRatioOption::Ratio4x5, ResolutionTier::K4) => (2160, 2700),
        (AspectRatioOption::Ratio1x1, ResolutionTier::P1080) => (1080, 1080),
        (AspectRatioOption::Ratio1x1, ResolutionTier::P1440) => (1440, 1440),
        (AspectRatioOption::Ratio1x1, ResolutionTier::K4) => (2160, 2160),
        (AspectRatioOption::Ratio4x3, ResolutionTier::P1080) => (1440, 1080),
        (AspectRatioOption::Ratio4x3, ResolutionTier::P1440) => (1920, 1440),
        (AspectRatioOption::Ratio4x3, ResolutionTier::K4) => (2880, 2160),
        (AspectRatioOption::Ratio21x9, ResolutionTier::P1080) => (2560, 1080),
        (AspectRatioOption::Ratio21x9, ResolutionTier::P1440) => (3440, 1440),
        (AspectRatioOption::Ratio21x9, ResolutionTier::K4) => (5120, 2160),
        (AspectRatioOption::Ratio190, ResolutionTier::P1080) => (2052, 1080),
        (AspectRatioOption::Ratio190, ResolutionTier::P1440) => (2736, 1440),
        (AspectRatioOption::Ratio190, ResolutionTier::K4) => (4104, 2160),
        (AspectRatioOption::Ratio143, ResolutionTier::P1080) => (1544, 1080),
        (AspectRatioOption::Ratio143, ResolutionTier::P1440) => (2060, 1440),
        (AspectRatioOption::Ratio143, ResolutionTier::K4) => (3088, 2160),
        (AspectRatioOption::Custom(ratio), tier) => {
            let base = match tier {
                ResolutionTier::P1080 => 1080.0,
                ResolutionTier::P1440 => 1440.0,
                ResolutionTier::K4 => 2160.0,
            };
            if ratio >= 1.0 {
                (round_nearest_even(base * ratio), base as u32)
            } else {
                (base as u32, round_nearest_even(base / ratio))
            }
        }
    }
}

struct InteractiveOutputChoice {
    w: u32,
    h: u32,
    fps: f32,
    dur: f32,
    aspect_desc: String,
    res_desc: String,
}

fn read_with_retry<R: BufRead, W: Write, T, F: FnMut(&str) -> Option<T>>(
    reader: &mut R,
    writer: &mut W,
    prompt: &str,
    retry_prompt: &str,
    fallback_msg: &str,
    default_val: T,
    mut parser: F,
) -> io::Result<T> {
    write!(writer, "{prompt}")?;
    writer.flush()?;
    let mut line = String::new();
    let _ = reader.read_line(&mut line)?;
    if let Some(v) = parser(&line) {
        return Ok(v);
    }
    write!(writer, "{retry_prompt}")?;
    writer.flush()?;
    line.clear();
    let _ = reader.read_line(&mut line)?;
    if let Some(v) = parser(&line) {
        return Ok(v);
    }
    writeln!(writer, "{fallback_msg}")?;
    Ok(default_val)
}

fn prompt_four_step_settings<R: BufRead, W: Write>(
    reader: &mut R,
    writer: &mut W,
    explicit_res: Option<(u32, u32, String)>,
    explicit_fps: Option<f32>,
    explicit_dur: Option<f32>,
    default_fps: f32,
    default_dur: f32,
) -> io::Result<InteractiveOutputChoice> {
    let (w, h, aspect_desc, res_desc) = if let Some((ew, eh, desc)) = explicit_res {
        (ew, eh, desc, "CLI".to_string())
    } else {
        writeln!(writer, "Choose aspect ratio:")?;
        writeln!(writer, "  [1] 16:9   Horizontal   (YouTube/standard) [default]")?;
        writeln!(writer, "  [2] 9:16   Vertical     (Reels/Shorts/TikTok)")?;
        writeln!(writer, "  [3] 4:5    Portrait     (Instagram/LinkedIn feed)")?;
        writeln!(writer, "  [4] 1:1    Square")?;
        writeln!(writer, "  [5] 4:3    Classic")?;
        writeln!(writer, "  [6] 21:9   Ultrawide    (Cinematic)")?;
        writeln!(writer, "  [7] 1.90:1 Digital IMAX (1.90:1 widescreen)")?;
        writeln!(writer, "  [8] 1.43:1 70mm IMAX    (1.43:1 tall frame)")?;
        writeln!(writer, "  [9] Other  (enter custom aspect ratio, e.g. 2.39:1 or 3:2)")?;

        let aspect_choice = read_with_retry(
            reader,
            writer,
            "Selection [1-9, Enter for 1]: ",
            "Invalid selection. Selection [1-9, Enter for 1]: ",
            "Invalid selection; defaulting to 16:9 Horizontal.",
            AspectMenuChoice::Preset(AspectRatioOption::Ratio16x9),
            parse_aspect_menu,
        )?;

        let aspect = match aspect_choice {
            AspectMenuChoice::Preset(a) => a,
            AspectMenuChoice::Other => {
                let r = read_with_retry(
                    reader,
                    writer,
                    "Enter custom aspect ratio (e.g. 2.39:1, 3:2, or 2.39): ",
                    "Invalid aspect ratio. Enter W:H or positive decimal (e.g. 2.39:1): ",
                    "Invalid aspect ratio; defaulting to 16:9 Horizontal.",
                    16.0 / 9.0,
                    parse_custom_aspect_ratio,
                )?;
                if (r - 16.0 / 9.0).abs() < 1e-4 {
                    AspectRatioOption::Ratio16x9
                } else {
                    AspectRatioOption::Custom(r)
                }
            }
        };

        let (w1080, h1080) = map_aspect_and_res(aspect, ResolutionTier::P1080);
        let (w1440, h1440) = map_aspect_and_res(aspect, ResolutionTier::P1440);
        let (w4k, h4k) = map_aspect_and_res(aspect, ResolutionTier::K4);
        writeln!(writer, "Choose resolution:")?;
        writeln!(writer, "  [1] 1080p ({w1080}x{h1080}) [default]")?;
        writeln!(writer, "  [2] 1440p ({w1440}x{h1440})")?;
        writeln!(writer, "  [3] 4K    ({w4k}x{h4k})")?;
        writeln!(writer, "  [4] Other (enter custom resolution, e.g. 1920x804 or 1280x720)")?;

        let res_choice = read_with_retry(
            reader,
            writer,
            "Selection [1-4, Enter for 1]: ",
            "Invalid selection. Selection [1-4, Enter for 1]: ",
            "Invalid selection; defaulting to 1080p.",
            ResolutionMenuChoice::Tier(ResolutionTier::P1080),
            parse_resolution_menu,
        )?;

        match res_choice {
            ResolutionMenuChoice::Tier(t) => {
                let (rw, rh) = map_aspect_and_res(aspect, t);
                (rw, rh, aspect.label(), t.label().to_string())
            }
            ResolutionMenuChoice::Other => {
                let (cw, ch, rounded) = read_with_retry(
                    reader,
                    writer,
                    "Enter custom resolution WxH (e.g. 1920x804): ",
                    "Invalid resolution. Enter positive WxH (e.g. 1920x804): ",
                    "Invalid resolution; defaulting to 1080p.",
                    (w1080, h1080, false),
                    parse_custom_resolution,
                )?;
                if rounded {
                    writeln!(
                        writer,
                        "[kine-rs] Note: rounded odd dimension(s) to {cw}x{ch} for codec compatibility."
                    )?;
                }
                (cw, ch, aspect.label(), "Custom".to_string())
            }
        }
    };

    let fps = if let Some(ef) = explicit_fps {
        ef
    } else {
        writeln!(writer, "Choose FPS:")?;
        writeln!(writer, "  [1] 24 fps (cinema)")?;
        writeln!(writer, "  [2] 30 fps (standard)")?;
        writeln!(writer, "  [3] 60 fps (smooth) [default]")?;
        writeln!(writer, "  [4] Other  (enter custom FPS, e.g. 120 or 23.976)")?;

        let fps_choice = read_with_retry(
            reader,
            writer,
            "Selection [1-4, Enter for 3]: ",
            "Invalid selection. Selection [1-4, Enter for 3]: ",
            "Invalid selection; defaulting to 60 fps.",
            FpsMenuChoice::Fixed(default_fps),
            parse_fps_menu,
        )?;
        match fps_choice {
            FpsMenuChoice::Fixed(f) => f,
            FpsMenuChoice::Other => read_with_retry(
                reader,
                writer,
                "Enter custom FPS (e.g. 120 or 23.976): ",
                "Invalid FPS. Enter a positive number (e.g. 120 or 23.976): ",
                "Invalid FPS; defaulting to 60 fps.",
                default_fps,
                parse_positive_f32,
            )?,
        }
    };

    let dur = if let Some(ed) = explicit_dur {
        ed
    } else {
        writeln!(writer, "Choose duration:")?;
        writeln!(writer, "  [1] 2s")?;
        writeln!(writer, "  [2] 5s  [default]")?;
        writeln!(writer, "  [3] 10s")?;
        writeln!(writer, "  [4] 15s")?;
        writeln!(writer, "  [5] Other (enter custom duration in seconds, e.g. 7.5 or 30)")?;

        let dur_choice = read_with_retry(
            reader,
            writer,
            "Selection [1-5, Enter for 2]: ",
            "Invalid selection. Selection [1-5, Enter for 2]: ",
            "Invalid selection; defaulting to 5.0s.",
            DurMenuChoice::Fixed(default_dur),
            parse_dur_menu,
        )?;
        match dur_choice {
            DurMenuChoice::Fixed(d) => d,
            DurMenuChoice::Other => read_with_retry(
                reader,
                writer,
                "Enter custom duration in seconds (e.g. 7.5 or 30): ",
                "Invalid duration. Enter a positive number in seconds (e.g. 7.5): ",
                "Invalid duration; defaulting to 5.0s.",
                default_dur,
                parse_positive_f32,
            )?,
        }
    };

    Ok(InteractiveOutputChoice {
        w,
        h,
        fps,
        dur,
        aspect_desc,
        res_desc,
    })
}

fn format_fps_display(fps: f32) -> String {
    if (fps - fps.round()).abs() < 1e-4 {
        format!("{}", fps.round() as u32)
    } else {
        format!("{fps:.3}")
    }
}

fn parse_aspect_string(s: &str) -> Option<AspectRatioOption> {
    let t = s.trim().to_ascii_lowercase();
    match t.as_str() {
        "16:9" | "horizontal" | "landscape" => Some(AspectRatioOption::Ratio16x9),
        "9:16" | "vertical" | "reel" | "reels" | "shorts" | "tiktok" | "story" => {
            Some(AspectRatioOption::Ratio9x16)
        }
        "4:5" | "portrait" => Some(AspectRatioOption::Ratio4x5),
        "1:1" | "square" => Some(AspectRatioOption::Ratio1x1),
        "4:3" | "classic" => Some(AspectRatioOption::Ratio4x3),
        "21:9" | "ultrawide" => Some(AspectRatioOption::Ratio21x9),
        "1.90:1" | "1.9:1" | "imax" | "digital-imax" => Some(AspectRatioOption::Ratio190),
        "1.43:1" | "70mm-imax" => Some(AspectRatioOption::Ratio143),
        _ => parse_custom_aspect_ratio(s).map(AspectRatioOption::Custom),
    }
}

fn parse_resolution_tier_string(s: &str) -> Option<ResolutionTier> {
    match s.trim().to_ascii_lowercase().as_str() {
        "1080p" | "hd" | "fhd" => Some(ResolutionTier::P1080),
        "1440p" | "qhd" | "2k" => Some(ResolutionTier::P1440),
        "4k" | "uhd" | "2160p" => Some(ResolutionTier::K4),
        _ => None,
    }
}

fn resolve_kinet_output_defaults(
    out_def: &scene::OutputDefaults,
) -> Result<Option<(u32, u32, String, String)>, String> {
    if out_def.aspect.is_none() && out_def.res.is_none() {
        return Ok(None);
    }

    let aspect = match out_def.aspect.as_deref() {
        Some(a) => parse_aspect_string(a)
            .ok_or_else(|| format!("Invalid aspect '{a}' in .kinet output() directive"))?,
        None => AspectRatioOption::Ratio16x9,
    };

    if let Some(ref r_str) = out_def.res {
        if let Some(tier) = parse_resolution_tier_string(r_str) {
            let (w, h) = map_aspect_and_res(aspect, tier);
            return Ok(Some((w, h, aspect.label(), tier.label().to_string())));
        }
        if let Some((w, h, _)) = parse_custom_resolution(r_str) {
            return Ok(Some((w, h, ".kinet output()".to_string(), format!("{w}x{h}"))));
        }
        if out_def.aspect.is_none() {
            if let Ok((w, h)) = resolve_preset_res(r_str) {
                return Ok(Some((w, h, format!("preset: {r_str}"), ".kinet".to_string())));
            }
        }
        return Err(format!("Invalid res '{r_str}' in .kinet output() directive"));
    }

    let (w, h) = map_aspect_and_res(aspect, ResolutionTier::P1080);
    Ok(Some((w, h, aspect.label(), ResolutionTier::P1080.label().to_string())))
}

fn resolve_output_settings(
    res: Option<&str>,
    preset: Option<&str>,
    fps: Option<f32>,
    dur: Option<f32>,
    interactive: bool,
    yes: bool,
    kinet_defaults: &scene::OutputDefaults,
    scene_fps: f32,
    scene_dur: f32,
) -> Result<(String, f32, f32), String> {
    if let Some(f) = fps {
        if !f.is_finite() || f <= 0.0 {
            return Err("--fps must be positive".to_string());
        }
    }
    if let Some(d) = dur {
        if !d.is_finite() || d <= 0.0 {
            return Err("--dur must be positive".to_string());
        }
    }

    let cli_res = if let Some(explicit) = resolve_res_or_preset(res, preset)? {
        let (mut w, mut h) = parse_res(&explicit)?;
        w += w % 2;
        h += h % 2;
        let desc = if let Some(p) = preset {
            format!("preset: {p}")
        } else {
            "explicit --res".to_string()
        };
        Some((w, h, desc))
    } else {
        None
    };

    let kinet_res = resolve_kinet_output_defaults(kinet_defaults)?;
    let eff_kinet_or_scene_fps = kinet_defaults
        .fps
        .unwrap_or(if scene_fps > 0.0 { scene_fps } else { 60.0 });
    let eff_kinet_or_scene_dur = kinet_defaults
        .dur
        .unwrap_or(if scene_dur > 0.0 { scene_dur } else { 5.0 });

    let need_prompt = interactive
        && !yes
        && io::stdin().is_terminal()
        && (cli_res.is_none() || fps.is_none() || dur.is_none());

    let choice = if need_prompt {
        let prompt_res = cli_res.or_else(|| {
            kinet_res
                .as_ref()
                .map(|(w, h, a, _)| (*w, *h, format!(".kinet {a}")))
        });
        let stdin = io::stdin();
        let stdout = io::stdout();
        let mut reader = stdin.lock();
        let mut writer = stdout.lock();
        prompt_four_step_settings(
            &mut reader,
            &mut writer,
            prompt_res,
            fps,
            dur,
            eff_kinet_or_scene_fps,
            if eff_kinet_or_scene_dur > 1.0 {
                eff_kinet_or_scene_dur
            } else {
                5.0
            },
        )
        .map_err(|e| format!("Interactive prompt failed: {e}"))?
    } else {
        let (w, h, aspect_desc, res_desc) = if let Some((ew, eh, desc)) = cli_res {
            (ew, eh, desc, "CLI".to_string())
        } else if let Some((kw, kh, a_desc, r_desc)) = kinet_res {
            (kw, kh, a_desc, r_desc)
        } else {
            (1920, 1080, "16:9 Horizontal".to_string(), "1080p".to_string())
        };
        InteractiveOutputChoice {
            w,
            h,
            fps: fps.unwrap_or(eff_kinet_or_scene_fps),
            dur: dur.unwrap_or(eff_kinet_or_scene_dur),
            aspect_desc,
            res_desc,
        }
    };

    println!(
        "[kine-rs] Output: {}x{} ({}, {}) @ {} fps, {:.2}s",
        choice.w,
        choice.h,
        choice.aspect_desc,
        choice.res_desc,
        format_fps_display(choice.fps),
        choice.dur
    );
    Ok((format!("{}x{}", choice.w, choice.h), choice.fps, choice.dur))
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
        scene.shader_config = Some(ShaderLayerConfig::for_builtin(parsed_sh));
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
            preset,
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
            yes,
            interactive,
            out,
        } => {
            let eff_bd = bit_depth;
            let mut scene_obj = if let Some(ref script_path) = script {
                let overrides = parse_var_flags(&vars)?;
                let parsed = parse_kinet_file(script_path, &overrides)?;
                let (eff_res, eff_fps, eff_dur) = resolve_output_settings(
                    res.as_deref(),
                    preset.as_deref(),
                    fps,
                    dur,
                    interactive,
                    yes,
                    &parsed.output_defaults,
                    parsed.comp.fps,
                    parsed.comp.dur,
                )?;
                let sc_cli =
                    apply_cli_overrides(parsed, Some(&eff_res), Some(eff_fps), Some(eff_dur), true)?;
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
                let empty_def = scene::OutputDefaults::default();
                let (eff_res, eff_fps, eff_dur) = resolve_output_settings(
                    res.as_deref(),
                    preset.as_deref(),
                    fps,
                    dur,
                    interactive,
                    yes,
                    &empty_def,
                    60.0,
                    5.0,
                )?;
                let (mut w, mut h) = parse_res(&eff_res)?;
                w += w % 2;
                h += h % 2;
                let sc_name = scene.as_deref().unwrap_or("black-hole");
                let parsed_scene = parse_shader_scene(sc_name)?;
                let base = match parsed_scene {
                    ShaderScene::Monolith => Scene::default_monolith(w, h, eff_fps.max(1.0), eff_dur.max(0.01)),
                    ShaderScene::Ocean => Scene::default_ocean(w, h, eff_fps.max(1.0), eff_dur.max(0.01)),
                    ShaderScene::BlackHole | ShaderScene::Custom => {
                        Scene::default_gargantua(w, h, eff_fps.max(1.0), eff_dur.max(0.01))
                    }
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
            let (w, h, eff_fps) = (scene_obj.comp.w, scene_obj.comp.h, scene_obj.comp.fps);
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
                eff_fps,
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
            preset,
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
            let eff_res = resolve_res_or_preset(res.as_deref(), preset.as_deref())?;
            let eff_bit_depth = if is_png { Some(8) } else { bit_depth };
            let scene_cli = apply_cli_overrides(parsed, eff_res.as_deref(), fps, dur, !is_png)?;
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
            preset,
            dur,
            fps,
            tonemap,
            exposure,
            bloom_streak,
            safe_zones,
            smoke_frames,
        } => {
            preview::run_preview(preview::PreviewConfig {
                script,
                res,
                preset,
                dur,
                fps,
                tonemap,
                exposure,
                bloom_streak,
                safe_zones,
                smoke_frames,
            })?;
        }
        Commands::ExportAe {
            script,
            out,
            preset,
            res,
            fps,
            dur,
            video_codec,
            tonemap,
            exposure,
            bloom_streak,
            scene,
            split_passes,
            no_split_passes,
            yes,
            interactive,
            vars,
        } => {
            let _ = split_passes;
            let split_passes_eff = !no_split_passes;
            let t0 = Instant::now();
            let overrides = parse_var_flags(&vars)?;
            let parsed = parse_kinet_file(&script, &overrides)?;
            let (eff_res, eff_fps, eff_dur) = resolve_output_settings(
                res.as_deref(),
                preset.as_deref(),
                fps,
                dur,
                interactive,
                yes,
                &parsed.output_defaults,
                parsed.comp.fps,
                parsed.comp.dur,
            )?;
            let scene_cli =
                apply_cli_overrides(parsed, Some(&eff_res), Some(eff_fps), Some(eff_dur), true)?;
            let mut scene_obj = apply_render_flags(
                scene_cli,
                None,
                tonemap.as_deref(),
                bloom_streak,
                None,
                None,
                None,
                scene.as_deref(),
            )?;
            if let Some(ev) = exposure {
                scene_obj.comp.exposure_ev = ev;
            }
            scene_obj.validate_and_load_media()?;
            let codec = ae_export::AeVideoCodec::from_str(&video_codec)?;
            let stats =
                ae_export::export_after_effects(&script, &scene_obj, &out, codec, split_passes_eff)?;
            println!(
                "Exported AE bundle -> {} ({}x{}, {:.2} fps, {:.2}s, {} layers, {} assets) in {:.1} ms",
                stats.jsx_path.display(),
                scene_obj.comp.w,
                scene_obj.comp.h,
                scene_obj.comp.fps,
                scene_obj.comp.dur,
                stats.layer_count,
                stats.asset_files.len(),
                t0.elapsed().as_secs_f64() * 1000.0
            );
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
    use super::{
        apply_cli_overrides, apply_render_flags, parse_bit_depth, resolve_preset_res,
        resolve_res_or_preset,
    };
    use crate::parser::parse_kinet;
    use std::collections::HashMap;

    #[test]
    fn preset_resolution_parsing_and_res_override() {
        assert_eq!(resolve_preset_res("reel").unwrap(), (1080, 1920));
        assert_eq!(resolve_preset_res("shorts").unwrap(), (1080, 1920));
        assert_eq!(resolve_preset_res("tiktok").unwrap(), (1080, 1920));
        assert_eq!(resolve_preset_res("story").unwrap(), (1080, 1920));
        assert_eq!(resolve_preset_res("square").unwrap(), (1080, 1080));
        assert_eq!(resolve_preset_res("1080p").unwrap(), (1920, 1080));
        assert_eq!(resolve_preset_res("4k").unwrap(), (3840, 2160));
        assert!(resolve_preset_res("unknown").is_err());

        // Explicit --res always overrides --preset
        assert_eq!(
            resolve_res_or_preset(Some("720x1280"), Some("4k")).unwrap(),
            Some("720x1280".to_string())
        );
        assert_eq!(
            resolve_res_or_preset(None, Some("reel")).unwrap(),
            Some("1080x1920".to_string())
        );
    }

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

    #[test]
    fn two_step_aspect_and_resolution_matrix_all_24_even() {
        use super::{
            map_aspect_and_res, parse_aspect_selection, parse_custom_aspect_ratio,
            parse_custom_resolution, parse_dur_menu, parse_fps_menu, parse_positive_f32,
            parse_resolution_selection, prompt_four_step_settings, AspectRatioOption,
            DurMenuChoice, FpsMenuChoice, ResolutionTier,
        };
        let expected = [
            ("1", AspectRatioOption::Ratio16x9, [(1920, 1080), (2560, 1440), (3840, 2160)]),
            ("2", AspectRatioOption::Ratio9x16, [(1080, 1920), (1440, 2560), (2160, 3840)]),
            ("3", AspectRatioOption::Ratio4x5, [(1080, 1350), (1440, 1800), (2160, 2700)]),
            ("4", AspectRatioOption::Ratio1x1, [(1080, 1080), (1440, 1440), (2160, 2160)]),
            ("5", AspectRatioOption::Ratio4x3, [(1440, 1080), (1920, 1440), (2880, 2160)]),
            ("6", AspectRatioOption::Ratio21x9, [(2560, 1080), (3440, 1440), (5120, 2160)]),
            ("7", AspectRatioOption::Ratio190, [(2052, 1080), (2736, 1440), (4104, 2160)]),
            ("8", AspectRatioOption::Ratio143, [(1544, 1080), (2060, 1440), (3088, 2160)]),
        ];
        let tiers = [
            ("1", ResolutionTier::P1080),
            ("2", ResolutionTier::P1440),
            ("3", ResolutionTier::K4),
        ];

        for (a_key, a_opt, dims) in expected {
            assert_eq!(parse_aspect_selection(a_key), Some(a_opt));
            for (idx, (r_key, r_tier)) in tiers.iter().enumerate() {
                assert_eq!(parse_resolution_selection(r_key), Some(*r_tier));
                let (w, h) = map_aspect_and_res(a_opt, *r_tier);
                assert_eq!((w, h), dims[idx]);
                assert_eq!(w % 2, 0, "width {w} must be even");
                assert_eq!(h % 2, 0, "height {h} must be even");
            }
        }

        // Custom aspect ratios & dynamic even-pixel calculation
        assert!((parse_custom_aspect_ratio("3:2").unwrap() - 1.5).abs() < 1e-6);
        assert!((parse_custom_aspect_ratio("2.39:1").unwrap() - 2.39).abs() < 1e-6);
        assert!((parse_custom_aspect_ratio("2.39").unwrap() - 2.39).abs() < 1e-6);
        assert!(parse_custom_aspect_ratio("0:1").is_none());
        assert!(parse_custom_aspect_ratio("-1.5").is_none());
        let (cw, ch) = map_aspect_and_res(AspectRatioOption::Custom(2.39), ResolutionTier::P1080);
        assert_eq!((cw % 2, ch % 2), (0, 0));
        assert_eq!((cw, ch), (2582, 1080));

        // Custom resolution parsing & odd-to-even rounding
        assert_eq!(parse_custom_resolution("1920x804"), Some((1920, 804, false)));
        assert_eq!(parse_custom_resolution("1281×721"), Some((1282, 722, true)));
        assert!(parse_custom_resolution("0x720").is_none());

        // FPS & duration parsers
        assert_eq!(parse_fps_menu("1"), Some(FpsMenuChoice::Fixed(24.0)));
        assert_eq!(parse_fps_menu("2"), Some(FpsMenuChoice::Fixed(30.0)));
        assert_eq!(parse_fps_menu(""), Some(FpsMenuChoice::Fixed(60.0)));
        assert_eq!(parse_fps_menu("4"), Some(FpsMenuChoice::Other));
        assert!((parse_positive_f32("23.976").unwrap() - 23.976).abs() < 1e-4);
        assert!((parse_positive_f32("120").unwrap() - 120.0).abs() < 1e-4);

        assert_eq!(parse_dur_menu("1"), Some(DurMenuChoice::Fixed(2.0)));
        assert_eq!(parse_dur_menu(""), Some(DurMenuChoice::Fixed(5.0)));
        assert_eq!(parse_dur_menu("3"), Some(DurMenuChoice::Fixed(10.0)));
        assert_eq!(parse_dur_menu("4"), Some(DurMenuChoice::Fixed(15.0)));
        assert_eq!(parse_dur_menu("5"), Some(DurMenuChoice::Other));
        assert!((parse_positive_f32("7.5").unwrap() - 7.5).abs() < 1e-4);

        // Empty / Enter defaults across all 4 steps -> 1920x1080 @ 60 fps, 5.0s
        let mut input = std::io::Cursor::new(b"\n\n\n\n".as_slice());
        let mut out = Vec::new();
        let c0 = prompt_four_step_settings(&mut input, &mut out, None, None, None, 60.0, 5.0).unwrap();
        assert_eq!((c0.w, c0.h, c0.fps, c0.dur), (1920, 1080, 60.0, 5.0));

        // Custom Other on all 4 steps + retry-once on invalid inputs
        let mut custom_in =
            std::io::Cursor::new(b"99\n9\n0:1\n2.39:1\n4\n1921x803\n4\n23.976\n5\n7.5\n".as_slice());
        let mut custom_out = Vec::new();
        let c1 =
            prompt_four_step_settings(&mut custom_in, &mut custom_out, None, None, None, 60.0, 5.0)
                .unwrap();
        assert_eq!((c1.w, c1.h), (1922, 804));
        assert!((c1.fps - 23.976).abs() < 1e-4);
        assert!((c1.dur - 7.5).abs() < 1e-4);
        let text = String::from_utf8(custom_out).unwrap();
        assert!(text.contains("rounded odd dimension(s) to 1922x804"));

        // Invalid twice on every step -> falls back to defaults
        let mut bad_in = std::io::Cursor::new(b"x\ny\na\nb\nc\nd\ne\nf\n".as_slice());
        let mut bad_out = Vec::new();
        let c2 =
            prompt_four_step_settings(&mut bad_in, &mut bad_out, None, None, None, 60.0, 5.0)
                .unwrap();
        assert_eq!((c2.w, c2.h, c2.fps, c2.dur), (1920, 1080, 60.0, 5.0));
    }

    #[test]
    fn kinet_output_defaults_and_cli_precedence_order() {
        use super::resolve_output_settings;

        let src = r##"
comp(w=3840, h=2160, fps=30, dur=4.0)
output(aspect="21:9", res="1440p", fps=24, dur=7.5)
"##;
        let sc = parse_kinet(src, &HashMap::new()).unwrap();
        assert_eq!(sc.output_defaults.aspect.as_deref(), Some("21:9"));
        assert_eq!(sc.output_defaults.res.as_deref(), Some("1440p"));
        assert_eq!(sc.output_defaults.fps, Some(24.0));
        assert_eq!(sc.output_defaults.dur, Some(7.5));

        // 2nd tier (.kinet output()) beats 3rd tier (built-ins) when CLI flags are absent
        let (r_kinet, f_kinet, d_kinet) = resolve_output_settings(
            None,
            None,
            None,
            None,
            false,
            false,
            &sc.output_defaults,
            sc.comp.fps,
            sc.comp.dur,
        )
        .unwrap();
        assert_eq!(r_kinet, "3440x1440");
        assert!((f_kinet - 24.0).abs() < 1e-4);
        assert!((d_kinet - 7.5).abs() < 1e-4);

        // 1st tier (CLI flags) beats 2nd tier (.kinet output())
        let (r_cli, f_cli, d_cli) = resolve_output_settings(
            Some("1280x720"),
            None,
            Some(120.0),
            Some(2.0),
            false,
            false,
            &sc.output_defaults,
            sc.comp.fps,
            sc.comp.dur,
        )
        .unwrap();
        assert_eq!(r_cli, "1280x720");
        assert!((f_cli - 120.0).abs() < 1e-4);
        assert!((d_cli - 2.0).abs() < 1e-4);

        // 3rd tier (built-ins) applies when both CLI and .kinet output() are absent
        let empty = crate::scene::OutputDefaults::default();
        let (r_def, f_def, d_def) =
            resolve_output_settings(None, None, None, None, false, false, &empty, 60.0, 5.0)
                .unwrap();
        assert_eq!(r_def, "1920x1080");
        assert!((f_def - 60.0).abs() < 1e-4);
        assert!((d_def - 5.0).abs() < 1e-4);
    }
}

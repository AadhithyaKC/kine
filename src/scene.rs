use std::path::{Path, PathBuf};

use crate::audio::AudioTrack;
use crate::compositor::CompositeLayer;
use crate::media::resolve_media_path;

#[derive(Clone, Debug)]
pub enum EaseKind {
    Linear,
    Hold,
    InQuad,
    OutQuad,
    InOutQuad,
    InCubic,
    OutCubic,
    InOutCubic,
    InExpo,
    OutExpo,
}

impl EaseKind {
    pub fn from_str(s: &str) -> Self {
        match s {
            "hold" => Self::Hold,
            "in_quad" => Self::InQuad,
            "out_quad" => Self::OutQuad,
            "in_out_quad" => Self::InOutQuad,
            "in_cubic" => Self::InCubic,
            "out_cubic" => Self::OutCubic,
            "in_out_cubic" => Self::InOutCubic,
            "in_expo" => Self::InExpo,
            "out_expo" => Self::OutExpo,
            _ => Self::Linear,
        }
    }

    pub fn eval(&self, u: f32) -> f32 {
        let x = u.clamp(0.0, 1.0);
        match self {
            Self::Linear => x,
            Self::Hold => {
                if x >= 1.0 {
                    1.0
                } else {
                    0.0
                }
            }
            Self::InQuad => x * x,
            Self::OutQuad => 1.0 - (1.0 - x) * (1.0 - x),
            Self::InOutQuad => {
                if x < 0.5 {
                    2.0 * x * x
                } else {
                    1.0 - (-2.0 * x + 2.0).powi(2) * 0.5
                }
            }
            Self::InCubic => x * x * x,
            Self::OutCubic => 1.0 - (1.0 - x).powi(3),
            Self::InOutCubic => {
                if x < 0.5 {
                    4.0 * x * x * x
                } else {
                    1.0 - (-2.0 * x + 2.0).powi(3) * 0.5
                }
            }
            Self::InExpo => {
                if x <= 0.0 {
                    0.0
                } else {
                    2.0f32.powf(10.0 * x - 10.0)
                }
            }
            Self::OutExpo => {
                if x >= 1.0 {
                    1.0
                } else {
                    1.0 - 2.0f32.powf(-10.0 * x)
                }
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct Keyframe {
    pub t: f32,
    pub value: f32,
    pub ease: EaseKind,
}

#[derive(Clone, Debug)]
pub struct ScalarTrack {
    pub keys: Vec<Keyframe>,
}

impl ScalarTrack {
    pub fn static_val(v: f32) -> Self {
        Self {
            keys: vec![Keyframe {
                t: 0.0,
                value: v,
                ease: EaseKind::Linear,
            }],
        }
    }

    pub fn transition(v0: f32, v1: f32, t0: f32, t1: f32, ease: EaseKind) -> Self {
        Self {
            keys: vec![
                Keyframe {
                    t: t0,
                    value: v0,
                    ease,
                },
                Keyframe {
                    t: t1,
                    value: v1,
                    ease: EaseKind::Linear,
                },
            ],
        }
    }

    pub fn eval(&self, t: f32) -> f32 {
        if self.keys.is_empty() {
            return 0.0;
        }
        if self.keys.len() == 1 || t <= self.keys[0].t {
            return self.keys[0].value;
        }
        let last = &self.keys[self.keys.len() - 1];
        if t >= last.t {
            return last.value;
        }
        for win in self.keys.windows(2) {
            let k0 = &win[0];
            let k1 = &win[1];
            if t >= k0.t && t <= k1.t {
                let dt = (k1.t - k0.t).max(1e-9);
                let u = k0.ease.eval((t - k0.t) / dt);
                return k0.value + (k1.value - k0.value) * u;
            }
        }
        last.value
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShaderScene {
    BlackHole,
    Monolith,
    Ocean,
    Custom,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShaderCameraPreset {
    Default,
    Ocean,
    Monolith,
}

#[derive(Clone, Debug)]
pub struct ShaderLayerConfig {
    pub wgsl_path: Option<String>,
    pub wgsl_source: Option<String>,
    pub exposure: f32,
    pub camera_preset: ShaderCameraPreset,
    pub enable_optics: bool,
}

impl ShaderLayerConfig {
    pub fn for_builtin(scene: ShaderScene) -> Self {
        match scene {
            ShaderScene::Ocean => Self {
                wgsl_path: None,
                wgsl_source: None,
                exposure: 1.35,
                camera_preset: ShaderCameraPreset::Ocean,
                enable_optics: true,
            },
            ShaderScene::Monolith => Self {
                wgsl_path: None,
                wgsl_source: None,
                exposure: 1.35,
                camera_preset: ShaderCameraPreset::Monolith,
                enable_optics: true,
            },
            ShaderScene::BlackHole | ShaderScene::Custom => Self {
                wgsl_path: None,
                wgsl_source: None,
                exposure: 1.5,
                camera_preset: ShaderCameraPreset::Default,
                enable_optics: false,
            },
        }
    }
}

#[derive(Clone, Debug)]
pub struct CompConfig {
    pub w: u32,
    pub h: u32,
    pub design_w: u32,
    pub design_h: u32,
    pub fps: f32,
    pub dur: f32,
    pub bg: String,
    pub tonemap: u32, // 0=none, 1=aces, 2=reinhard, 3=agx
    pub exposure: f32,
    pub exposure_ev: f32,
    pub linear_color: bool,
    pub seed: i64,
    pub bit_depth: u8, // 8 or 10
    pub motion_blur_samples: u32,
    pub shutter_angle: f32,
    pub shader_scene: ShaderScene,
}

impl Default for CompConfig {
    fn default() -> Self {
        Self {
            w: 1920,
            h: 1080,
            design_w: 1920,
            design_h: 1080,
            fps: 60.0,
            dur: 4.0,
            bg: "#020308".to_string(),
            tonemap: 1,
            exposure: 1.25,
            exposure_ev: 0.0,
            linear_color: false,
            seed: 0,
            bit_depth: 8,
            motion_blur_samples: 1,
            shutter_angle: 180.0,
            shader_scene: ShaderScene::BlackHole,
        }
    }
}

#[derive(Clone, Debug)]
pub struct BlackHoleConfig {
    pub w: u32,
    pub h: u32,
    pub mass: ScalarTrack,
    pub spin: f32,
    pub disk_inner: f32,
    pub disk_outer: f32,
    pub disk_tilt: ScalarTrack,
    pub doppler: bool,
    pub accretion_temp: f32,
    pub bg_mode: u32, // 0=none, 1=starfield, 2=nebula
    pub steps: u32,
    pub exposure: f32,
    pub rotation_speed: f32,
    pub cam_dist: ScalarTrack,
    pub cam_orbit: ScalarTrack,
}

impl Default for BlackHoleConfig {
    fn default() -> Self {
        Self {
            w: 1920,
            h: 1080,
            mass: ScalarTrack::static_val(1.0),
            spin: 0.92,
            disk_inner: 2.4,
            disk_outer: 11.0,
            disk_tilt: ScalarTrack::transition(78.0, 72.0, 0.0, 4.0, EaseKind::Linear),
            doppler: true,
            accretion_temp: 5400.0,
            bg_mode: 2,
            steps: 56,
            exposure: 1.5,
            rotation_speed: 1.35,
            cam_dist: ScalarTrack::transition(21.0, 15.5, 0.0, 4.0, EaseKind::Linear),
            cam_orbit: ScalarTrack::transition(-12.0, 18.0, 0.0, 4.0, EaseKind::Linear),
        }
    }
}

#[derive(Clone, Debug)]
pub struct HdrBloomConfig {
    pub threshold: f32,
    pub radius: f32,
    pub intensity: ScalarTrack,
    pub tint: [f32; 4],
    pub anamorphic_streak: f32,
}

#[derive(Clone, Debug)]
pub struct AnamorphicFlareConfig {
    pub threshold: f32,
    pub stretch: f32,
    pub radius: f32,
    pub intensity: ScalarTrack,
    pub tint: [f32; 4],
}

#[derive(Clone, Debug)]
pub struct VignetteConfig {
    pub amount: f32,
    pub softness: f32,
}

#[derive(Clone, Debug)]
pub struct FilmGrainConfig {
    pub layer_id: String,
    pub amount: f32,
    pub size: f32,
    pub monochrome: bool,
}

#[derive(Clone, Debug)]
pub struct CameraConfig {
    pub pos_x: Option<ScalarTrack>,
    pub pos_y: Option<ScalarTrack>,
    pub pos_z: Option<ScalarTrack>,
    pub target_x: ScalarTrack,
    pub target_y: ScalarTrack,
    pub target_z: ScalarTrack,
    pub fov: ScalarTrack,   // degrees; default ~71.508 => fov_tan = 0.72
    pub roll: ScalarTrack,  // degrees
    pub shake: ScalarTrack, // world-unit amplitude
    pub dist: Option<ScalarTrack>,
    pub orbit: Option<ScalarTrack>, // azimuth degrees
    pub tilt: Option<ScalarTrack>,  // elevation degrees
}

impl Default for CameraConfig {
    fn default() -> Self {
        Self {
            pos_x: None,
            pos_y: None,
            pos_z: None,
            target_x: ScalarTrack::static_val(0.0),
            target_y: ScalarTrack::static_val(0.0),
            target_z: ScalarTrack::static_val(0.0),
            fov: ScalarTrack::static_val(71.508),
            roll: ScalarTrack::static_val(0.0),
            shake: ScalarTrack::static_val(0.0),
            dist: None,
            orbit: None,
            tilt: None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct LutConfig {
    pub src: String,
    pub strength: ScalarTrack,
}

#[derive(Clone, Debug)]
pub struct ParticlesConfig {
    pub count: u32,
    pub gravity: f32,
    pub swirl: f32,
    pub curl: f32,
    pub color: [f32; 4],
    pub warmup_steps: u32,
    pub brightness: f32,
}

impl Default for ParticlesConfig {
    fn default() -> Self {
        Self {
            count: 262_144,
            gravity: 1.2,
            swirl: 2.4,
            curl: 0.35,
            color: parse_hex_rgba_f32("#ff9d4a"),
            warmup_steps: 60,
            brightness: 1.0,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct PostFxConfig {
    pub hdr_bloom: Option<HdrBloomConfig>,
    pub anamorphic_flare: Option<AnamorphicFlareConfig>,
    pub vignette: Option<VignetteConfig>,
    pub film_grain: Option<FilmGrainConfig>,
    pub lut: Option<LutConfig>,
}

#[derive(Clone, Debug)]
pub struct TextLayerMeta {
    pub id: String,
    pub text: String,
    pub size: f32,
    pub color: String,
    pub font: String,
    pub align: String,
    pub letter_spacing: f32,
    pub anchor: String,
    pub x: ScalarTrack,
    pub y: ScalarTrack,
    pub scale_x: ScalarTrack,
    pub scale_y: ScalarTrack,
    pub opacity: ScalarTrack,
    pub stagger_by: Option<String>,
    pub stagger_delay: f32,
    pub max_width: Option<f32>,
    pub line_height: f32,
}

#[derive(Clone, Debug)]
pub struct SvgLayerMeta {
    pub id: String,
    pub src: String,
    pub scale: f32,
    pub stroke_color: Option<String>,
    pub fill_color: Option<String>,
    pub anchor: String,
    pub x: ScalarTrack,
    pub y: ScalarTrack,
    pub scale_x: ScalarTrack,
    pub scale_y: ScalarTrack,
    pub opacity: ScalarTrack,
    pub trim_start: ScalarTrack,
    pub trim_end: ScalarTrack,
    pub trim_offset: ScalarTrack,
}

#[derive(Clone, Debug)]
pub struct AudioConfig {
    pub path: String,
    pub resolved_path: Option<PathBuf>,
    pub offset: f64,
    pub volume: f32,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct OutputDefaults {
    pub aspect: Option<String>,
    pub res: Option<String>,
    pub fps: Option<f32>,
    pub dur: Option<f32>,
}

#[derive(Clone, Debug)]
pub struct Scene {
    pub base_dir: String,
    pub comp: CompConfig,
    pub output_defaults: OutputDefaults,
    pub black_hole: Option<BlackHoleConfig>,
    pub shader_config: Option<ShaderLayerConfig>,
    pub camera: Option<CameraConfig>,
    pub post_fx: PostFxConfig,
    pub audio: Option<AudioConfig>,
    pub audio_track: Option<AudioTrack>,
    pub text_layers: Vec<TextLayerMeta>,
    pub svg_layers: Vec<SvgLayerMeta>,
    pub composite_layers: Vec<CompositeLayer>,
    pub particles: Option<ParticlesConfig>,
}

impl Scene {
    pub fn resolve_and_load_audio(&mut self) -> Result<(), String> {
        let Some(ref mut acfg) = self.audio else {
            return Ok(());
        };
        let resolved = resolve_media_path(Path::new(&self.base_dir), &acfg.path)?;
        acfg.resolved_path = Some(resolved.clone());
        if self.audio_track.is_none() {
            self.audio_track = Some(AudioTrack::load(&resolved)?);
        }
        Ok(())
    }

    pub fn validate_and_load_media(&mut self) -> Result<(), String> {
        self.resolve_and_load_audio()?;
        let base = Path::new(&self.base_dir);
        if let Some(ref mut scfg) = self.shader_config {
            if let Some(ref p) = scfg.wgsl_path {
                let resolved = resolve_media_path(base, p)?;
                let src = std::fs::read_to_string(&resolved)
                    .map_err(|e| format!("Failed to read WGSL '{}': {e}", resolved.display()))?;
                scfg.wgsl_source = Some(src);
            }
        }
        for cl in &self.composite_layers {
            match &cl.layer {
                crate::compositor::Layer::Image { path, .. }
                | crate::compositor::Layer::Video { path, .. } => {
                    let _ = resolve_media_path(base, path)?;
                }
                _ => {}
            }
        }
        Ok(())
    }

    pub fn default_gargantua(w: u32, h: u32, fps: f32, dur: f32) -> Self {
        Self {
            base_dir: ".".to_string(),
            comp: CompConfig {
                w,
                h,
                design_w: w,
                design_h: h,
                fps,
                dur,
                bg: "#020308".to_string(),
                tonemap: 1,
                exposure: 1.25,
                exposure_ev: 0.0,
                linear_color: false,
                seed: 0,
                bit_depth: 8,
                motion_blur_samples: 1,
                shutter_angle: 180.0,
                shader_scene: ShaderScene::BlackHole,
            },
            output_defaults: OutputDefaults::default(),
            black_hole: Some(BlackHoleConfig {
                w,
                h,
                ..BlackHoleConfig::default()
            }),
            shader_config: Some(ShaderLayerConfig::for_builtin(ShaderScene::BlackHole)),
            camera: None,
            post_fx: PostFxConfig {
                hdr_bloom: Some(HdrBloomConfig {
                    threshold: 0.75,
                    radius: 32.0,
                    intensity: ScalarTrack::static_val(1.15),
                    tint: [1.0, 220.0 / 255.0, 184.0 / 255.0, 1.0],
                    anamorphic_streak: 0.0,
                }),
                anamorphic_flare: Some(AnamorphicFlareConfig {
                    threshold: 1.1,
                    stretch: 8.0,
                    radius: 28.0,
                    intensity: ScalarTrack::static_val(0.65),
                    tint: [56.0 / 255.0, 189.0 / 255.0, 1.0, 1.0],
                }),
                vignette: Some(VignetteConfig {
                    amount: 0.45,
                    softness: 0.55,
                }),
                film_grain: Some(FilmGrainConfig {
                    layer_id: "cinema_grade".to_string(),
                    amount: 0.025,
                    size: 1.5,
                    monochrome: true,
                }),
                lut: None,
            },
            audio: None,
            audio_track: None,
            text_layers: Vec::new(),
            svg_layers: Vec::new(),
            composite_layers: Vec::new(),
            particles: None,
        }
    }

    pub fn default_monolith(w: u32, h: u32, fps: f32, dur: f32) -> Self {
        Self {
            base_dir: ".".to_string(),
            comp: CompConfig {
                w,
                h,
                design_w: w,
                design_h: h,
                fps,
                dur,
                bg: "#05070d".to_string(),
                tonemap: 3,
                exposure: 1.25,
                exposure_ev: 0.0,
                linear_color: false,
                seed: 0,
                bit_depth: 8,
                motion_blur_samples: 1,
                shutter_angle: 180.0,
                shader_scene: ShaderScene::Monolith,
            },
            output_defaults: OutputDefaults::default(),
            black_hole: None,
            shader_config: Some(ShaderLayerConfig::for_builtin(ShaderScene::Monolith)),
            camera: None,
            post_fx: PostFxConfig {
                hdr_bloom: Some(HdrBloomConfig {
                    threshold: 0.80,
                    radius: 30.0,
                    intensity: ScalarTrack::static_val(1.10),
                    tint: [1.0, 220.0 / 255.0, 184.0 / 255.0, 1.0],
                    anamorphic_streak: 0.65,
                }),
                anamorphic_flare: Some(AnamorphicFlareConfig {
                    threshold: 1.25,
                    stretch: 8.0,
                    radius: 28.0,
                    intensity: ScalarTrack::static_val(0.55),
                    tint: [245.0 / 255.0, 158.0 / 255.0, 11.0 / 255.0, 1.0],
                }),
                vignette: Some(VignetteConfig {
                    amount: 0.38,
                    softness: 0.58,
                }),
                film_grain: None,
                lut: None,
            },
            audio: None,
            audio_track: None,
            text_layers: Vec::new(),
            svg_layers: Vec::new(),
            composite_layers: Vec::new(),
            particles: None,
        }
    }

    pub fn default_ocean(w: u32, h: u32, fps: f32, dur: f32) -> Self {
        Self {
            base_dir: ".".to_string(),
            comp: CompConfig {
                w,
                h,
                design_w: w,
                design_h: h,
                fps,
                dur,
                bg: "#040810".to_string(),
                tonemap: 3,
                exposure: 1.25,
                exposure_ev: 0.0,
                linear_color: false,
                seed: 0,
                bit_depth: 8,
                motion_blur_samples: 1,
                shutter_angle: 180.0,
                shader_scene: ShaderScene::Ocean,
            },
            output_defaults: OutputDefaults::default(),
            black_hole: None,
            shader_config: Some(ShaderLayerConfig::for_builtin(ShaderScene::Ocean)),
            camera: None,
            post_fx: PostFxConfig {
                hdr_bloom: Some(HdrBloomConfig {
                    threshold: 0.80,
                    radius: 28.0,
                    intensity: ScalarTrack::static_val(1.05),
                    tint: [1.0, 220.0 / 255.0, 184.0 / 255.0, 1.0],
                    anamorphic_streak: 0.65,
                }),
                anamorphic_flare: Some(AnamorphicFlareConfig {
                    threshold: 1.30,
                    stretch: 8.0,
                    radius: 26.0,
                    intensity: ScalarTrack::static_val(0.50),
                    tint: [56.0 / 255.0, 189.0 / 255.0, 1.0, 1.0],
                }),
                vignette: Some(VignetteConfig {
                    amount: 0.32,
                    softness: 0.60,
                }),
                film_grain: None,
                lut: None,
            },
            audio: None,
            audio_track: None,
            text_layers: Vec::new(),
            svg_layers: Vec::new(),
            composite_layers: Vec::new(),
            particles: None,
        }
    }
}

pub fn parse_hex_rgba_f32(hex: &str) -> [f32; 4] {
    let s = hex.trim().trim_start_matches('#');
    let expand = |c: u8| -> f32 {
        let v = u8::from_str_radix(&format!("{}{}", c as char, c as char), 16).unwrap_or(255);
        (v as f32) / 255.0
    };
    let b = s.as_bytes();
    match b.len() {
        3 => [expand(b[0]), expand(b[1]), expand(b[2]), 1.0],
        6 => {
            let r = u8::from_str_radix(&s[0..2], 16).unwrap_or(255) as f32 / 255.0;
            let g = u8::from_str_radix(&s[2..4], 16).unwrap_or(255) as f32 / 255.0;
            let bl = u8::from_str_radix(&s[4..6], 16).unwrap_or(255) as f32 / 255.0;
            [r, g, bl, 1.0]
        }
        8 => {
            let r = u8::from_str_radix(&s[0..2], 16).unwrap_or(255) as f32 / 255.0;
            let g = u8::from_str_radix(&s[2..4], 16).unwrap_or(255) as f32 / 255.0;
            let bl = u8::from_str_radix(&s[4..6], 16).unwrap_or(255) as f32 / 255.0;
            let a = u8::from_str_radix(&s[6..8], 16).unwrap_or(255) as f32 / 255.0;
            [r, g, bl, a]
        }
        _ => [1.0, 1.0, 1.0, 1.0],
    }
}

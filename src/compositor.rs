use std::collections::HashMap;
use std::num::NonZeroUsize;
use std::path::Path;
use std::sync::Arc;

use bytemuck::bytes_of;
use cosmic_text::{Attrs, Buffer, Family, FontSystem, Metrics, Shaping, Weight, Wrap};
use vello::kurbo::{Affine, RoundedRect, Stroke};
use vello::peniko::{Blob, Color, Fill, Font as PenikoFont};
use vello::{AaConfig, AaSupport, Glyph, RenderParams, Renderer as VelloRenderer, RendererOptions, Scene as VelloScene};
use wgpu::util::DeviceExt;

use crate::anim::{Easing, KeyframeTrack};
use crate::audio::{AudioTrack, ReactiveBinding, ReactiveProp};
use crate::media::resolve_media_path;
use crate::scene::ShaderScene;
use crate::text::resolve_font_path;
use crate::uniforms::{BufToTexUniforms, CompositeUniforms};
use crate::video::VideoDecoder;

const COMPOSITE_WGSL: &str = include_str!("shaders/composite.wgsl");
const HDR_BUF_TO_TEX_WGSL: &str = include_str!("shaders/hdr_buf_to_tex.wgsl");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlendMode {
    Normal = 0,
    Add = 1,
    Screen = 2,
    Multiply = 3,
}

impl BlendMode {
    pub fn from_str(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "add" | "linear_dodge" => Self::Add,
            "screen" => Self::Screen,
            "multiply" => Self::Multiply,
            _ => Self::Normal,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextAlign {
    Left,
    Center,
    Right,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MatteMode {
    None = 0,
    Alpha = 1,
    Luma = 2,
    AlphaInv = 3,
    LumaInv = 4,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompositeSpace {
    Hdr,
    Display,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FitMode {
    Cover,
    Contain,
    Stretch,
}

impl FitMode {
    pub fn from_str(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "contain" => Self::Contain,
            "stretch" | "fill" => Self::Stretch,
            _ => Self::Cover,
        }
    }
}

impl CompositeSpace {
    pub fn from_str(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "hdr" => Self::Hdr,
            _ => Self::Display,
        }
    }
}

impl MatteMode {
    pub fn from_str(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "alpha" => Self::Alpha,
            "luma" => Self::Luma,
            "alpha_inv" | "alphainv" => Self::AlphaInv,
            "luma_inv" | "lumainv" => Self::LumaInv,
            _ => Self::None,
        }
    }
}

impl TextAlign {
    pub fn from_str(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "left" => Self::Left,
            "right" => Self::Right,
            _ => Self::Center,
        }
    }
}

#[derive(Clone, Debug)]
pub enum Layer {
    Shader {
        scene: ShaderScene,
    },
    Rect {
        width: f32,
        height: f32,
        radius: f32,
        fill_rgba: [f32; 4],
        stroke_rgba: [f32; 4],
        stroke_width: f32,
    },
    Text {
        content: String,
        font_size: f32,
        color_rgba: [f32; 4],
        tracking: f32,
        line_height: f32,
        align: TextAlign,
    },
    Svg {
        path: String,
        width: Option<f32>,
        height: Option<f32>,
        color_override: Option<[f32; 4]>,
    },
    Image {
        path: String,
        width: Option<f32>,
        height: Option<f32>,
        fit: FitMode,
    },
    Video {
        path: String,
        start_time: f32,
        loop_playback: bool,
        width: Option<f32>,
        height: Option<f32>,
        fit: FitMode,
    },
}

#[derive(Clone, Debug)]
pub struct CompositeLayer {
    pub id: String,
    pub layer: Layer,
    pub space: CompositeSpace,
    pub visible: bool,
    pub visible_explicit: bool,
    pub matte: Option<(String, MatteMode)>,
    pub font: String,
    pub max_width: Option<f32>,
    pub hdr_gain: f32,
    pub x: KeyframeTrack<f32>,
    pub y: KeyframeTrack<f32>,
    pub pos: Option<KeyframeTrack<[f32; 2]>>,
    pub scale_x: KeyframeTrack<f32>,
    pub scale_y: KeyframeTrack<f32>,
    pub scale_vec: Option<KeyframeTrack<[f32; 2]>>,
    pub rotation: KeyframeTrack<f32>,
    pub opacity: KeyframeTrack<f32>,
    pub reactive: Vec<ReactiveBinding>,
    pub anchor: [f32; 2],
    pub blend: BlendMode,
    pub in_time: f32,
    pub out_time: Option<f32>,
    pub stagger_by: Option<String>,
    pub stagger_delay: f32,
    pub stagger_t0: f32,
    pub stagger_dur: f32,
    pub stagger_y_offset: f32,
    pub stagger_ease: Easing,
}

impl CompositeLayer {
    pub fn new(id: String, layer: Layer) -> Self {
        let (default_anchor, default_space) = match &layer {
            Layer::Shader { .. } => ([0.0, 0.0], CompositeSpace::Hdr),
            Layer::Image { .. } | Layer::Video { .. } => ([0.5, 0.5], CompositeSpace::Hdr),
            _ => ([0.5, 0.5], CompositeSpace::Display),
        };
        Self {
            id,
            layer,
            space: default_space,
            visible: true,
            visible_explicit: false,
            matte: None,
            font: "Segoe UI".to_string(),
            max_width: None,
            hdr_gain: 1.0,
            x: KeyframeTrack::static_val(0.0),
            y: KeyframeTrack::static_val(0.0),
            pos: None,
            scale_x: KeyframeTrack::static_val(1.0),
            scale_y: KeyframeTrack::static_val(1.0),
            scale_vec: None,
            rotation: KeyframeTrack::static_val(0.0),
            opacity: KeyframeTrack::static_val(1.0),
            reactive: Vec::new(),
            anchor: default_anchor,
            blend: BlendMode::Normal,
            in_time: 0.0,
            out_time: None,
            stagger_by: None,
            stagger_delay: 0.04,
            stagger_t0: 0.0,
            stagger_dur: 0.5,
            stagger_y_offset: 0.0,
            stagger_ease: Easing::EaseOutExpo,
        }
    }

    pub fn eval_pos(&self, t: f32) -> [f32; 2] {
        if let Some(ref p) = self.pos {
            p.eval(t)
        } else {
            [self.x.eval(t), self.y.eval(t)]
        }
    }

    pub fn eval_scale(&self, t: f32) -> [f32; 2] {
        if let Some(ref s) = self.scale_vec {
            s.eval(t)
        } else {
            [self.scale_x.eval(t), self.scale_y.eval(t)]
        }
    }

    pub fn eval_effective_props(
        &self,
        t: f32,
        audio: Option<&AudioTrack>,
        audio_offset: f64,
    ) -> ([f32; 2], [f32; 2], f32, f32, f32) {
        let mut pos = self.eval_pos(t);
        let mut scale = self.eval_scale(t);
        let mut rot = self.rotation.eval(t);
        let mut op = self.opacity.eval(t);
        let mut hdr = self.hdr_gain;

        if let Some(track) = audio {
            for b in &self.reactive {
                let norm = track.sample_at_comp_time(t as f64, audio_offset, b.source, b.smoothing);
                let mapped = b.min + (b.max - b.min) * norm;
                match b.prop {
                    ReactiveProp::Scale => {
                        scale[0] = b.mode.apply(scale[0], mapped);
                        scale[1] = b.mode.apply(scale[1], mapped);
                    }
                    ReactiveProp::ScaleX => scale[0] = b.mode.apply(scale[0], mapped),
                    ReactiveProp::ScaleY => scale[1] = b.mode.apply(scale[1], mapped),
                    ReactiveProp::Opacity => op = b.mode.apply(op, mapped),
                    ReactiveProp::Hdr => hdr = b.mode.apply(hdr, mapped),
                    ReactiveProp::Rotation => rot = b.mode.apply(rot, mapped),
                    ReactiveProp::X => pos[0] = b.mode.apply(pos[0], mapped),
                    ReactiveProp::Y => pos[1] = b.mode.apply(pos[1], mapped),
                }
            }
        }
        (pos, scale, rot, op.clamp(0.0, 1.0), hdr.max(0.0))
    }
}

pub fn parse_anchor_pair(s: &str) -> [f32; 2] {
    match s.trim().to_ascii_lowercase().as_str() {
        "top_left" => [0.0, 0.0],
        "top_center" => [0.5, 0.0],
        "top_right" => [1.0, 0.0],
        "center_left" | "left" => [0.0, 0.5],
        "center_right" | "right" => [1.0, 0.5],
        "bottom_left" => [0.0, 1.0],
        "bottom_center" => [0.5, 1.0],
        "bottom_right" => [1.0, 1.0],
        _ => [0.5, 0.5],
    }
}

#[derive(Clone)]
struct ShapedGlyphItem {
    font_id: cosmic_text::fontdb::ID,
    glyph_id: u16,
    font_size: f32,
    x: f32,
    y: f32,
    char_idx: usize,
    word_idx: usize,
    line_idx: usize,
}

#[derive(Clone)]
struct ShapedText {
    glyphs: Vec<ShapedGlyphItem>,
    tex_w: u32,
    tex_h: u32,
}

struct CachedTex {
    tex: wgpu::Texture,
    view: wgpu::TextureView,
    width: u32,
    height: u32,
    stagger_complete: bool,
}

struct CachedVideo {
    decoder: VideoDecoder,
    uploaded_frame: Option<u64>,
    tex_key: String,
}

struct LayerSlotGpu {
    u_buf: wgpu::Buffer,
    last_views: Option<(usize, usize, usize)>,
    bg: Option<wgpu::BindGroup>,
}

pub struct GpuCompositor {
    vello: VelloRenderer,
    font_system: FontSystem,
    loaded_font_names: HashMap<String, String>,
    peniko_fonts: HashMap<cosmic_text::fontdb::ID, PenikoFont>,
    shaped_cache: HashMap<String, ShapedText>,
    tex_cache: HashMap<String, CachedTex>,
    video_cache: HashMap<String, CachedVideo>,

    _dummy_tex: wgpu::Texture,
    dummy_tex_view: wgpu::TextureView,
    shader_tex: wgpu::Texture,
    shader_tex_view: wgpu::TextureView,
    _u_buf_to_tex: wgpu::Buffer,
    bg_buf_to_tex: wgpu::BindGroup,

    pipe_buf_to_tex: wgpu::ComputePipeline,
    pipe_composite: wgpu::ComputePipeline,
    slot_pool: Vec<LayerSlotGpu>,
}

impl GpuCompositor {
    pub fn new(
        device: &wgpu::Device,
        dst_w: u32,
        dst_h: u32,
        hdr_scratch_buf: &wgpu::Buffer,
        hdr_dst_buf: &wgpu::Buffer,
    ) -> Self {
        let vello = VelloRenderer::new(
            device,
            RendererOptions {
                use_cpu: false,
                antialiasing_support: AaSupport::area_only(),
                num_init_threads: NonZeroUsize::new(1),
                pipeline_cache: None,
            },
        )
        .expect("Failed to initialize vello GPU renderer");

        let font_system = FontSystem::new();

        let pipe_buf_to_tex = create_comp_pipeline(device, "hdr_buf_to_tex", HDR_BUF_TO_TEX_WGSL);
        let pipe_composite = create_comp_pipeline(device, "composite_layer", COMPOSITE_WGSL);

        let shader_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("layer_shader_rgba16f"),
            size: wgpu::Extent3d {
                width: dst_w.max(1),
                height: dst_h.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let shader_tex_view = shader_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let u_buf_to_tex = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("u_buf_to_tex"),
            contents: bytes_of(&BufToTexUniforms {
                width: dst_w.max(1),
                height: dst_h.max(1),
                pad0: 0,
                pad1: 0,
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let bg_buf_to_tex = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_buf_to_tex"),
            layout: &pipe_buf_to_tex.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: u_buf_to_tex.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: hdr_scratch_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&shader_tex_view),
                },
            ],
        });

        let dummy_tex = create_vello_target(device, "dummy_matte_1x1", 1, 1);
        let dummy_tex_view = dummy_tex.create_view(&wgpu::TextureViewDescriptor::default());

        // Pre-verify hdr_dst_buf layout compatibility lazily per layer slot
        let _ = hdr_dst_buf;

        Self {
            vello,
            font_system,
            loaded_font_names: HashMap::new(),
            peniko_fonts: HashMap::new(),
            shaped_cache: HashMap::new(),
            tex_cache: HashMap::new(),
            video_cache: HashMap::new(),
            _dummy_tex: dummy_tex,
            dummy_tex_view,
            shader_tex,
            shader_tex_view,
            _u_buf_to_tex: u_buf_to_tex,
            bg_buf_to_tex,
            pipe_buf_to_tex,
            pipe_composite,
            slot_pool: Vec::new(),
        }
    }

    pub fn copy_hdr_buf_to_shader_tex(&self, enc: &mut wgpu::CommandEncoder, width: u32, height: u32) {
        let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("kine_hdr_buf_to_tex"),
            timestamp_writes: None,
        });
        cp.set_pipeline(&self.pipe_buf_to_tex);
        cp.set_bind_group(0, &self.bg_buf_to_tex, &[]);
        cp.dispatch_workgroups(width.div_ceil(8), height.div_ceil(8), 1);
    }

    pub fn composite_shader_tex(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        enc: &mut wgpu::CommandEncoder,
        hdr_dst_buf: &wgpu::Buffer,
        dst_w: u32,
        dst_h: u32,
        design_w: u32,
        design_h: u32,
        layer: &CompositeLayer,
        t: f32,
        slot_idx: usize,
        audio: Option<&AudioTrack>,
        audio_offset: f64,
    ) {
        let (pos, sc, rot_deg, op, hdr_gain) = layer.eval_effective_props(t, audio, audio_offset);
        if op <= 1e-5 {
            return;
        }
        let (sin_r, cos_r) = rot_deg.to_radians().sin_cos();
        let (mapped_pos, _) = map_design_pos(&layer.layer, pos, design_w, design_h, dst_w, dst_h);

        let tex_w = self.shader_tex.width();
        let tex_h = self.shader_tex.height();
        let uni = CompositeUniforms {
            dst_w,
            dst_h,
            src_w: tex_w,
            src_h: tex_h,
            pos_x: mapped_pos[0],
            pos_y: mapped_pos[1],
            scale_x: sc[0],
            scale_y: sc[1],
            rot_cos: cos_r,
            rot_sin: sin_r,
            anchor_x: layer.anchor[0],
            anchor_y: layer.anchor[1],
            opacity: op,
            blend_mode: layer.blend as u32,
            is_srgb_u8: 0,
            hdr_gain,
            override_rgba: [0.0; 4],
            matte_mode: 0,
            matte_src_w: 0,
            matte_src_h: 0,
            matte_is_srgb_u8: 1,
            matte_pos_x: 0.0,
            matte_pos_y: 0.0,
            matte_scale_x: 1.0,
            matte_scale_y: 1.0,
            matte_rot_cos: 1.0,
            matte_rot_sin: 0.0,
            matte_anchor_x: 0.5,
            matte_anchor_y: 0.5,
            matte_opacity: 0.0,
            pad0: 0.0,
            pad1: 0.0,
            pad2: 0.0,
        };
        self.dispatch_composite(
            device,
            queue,
            enc,
            hdr_dst_buf,
            dst_w,
            dst_h,
            slot_idx,
            &uni,
            true,
        );
    }

    pub fn prepare_vector_layer(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        base_dir: &Path,
        layer: &CompositeLayer,
        t: f32,
        design_w: u32,
        design_h: u32,
        dst_w: u32,
        dst_h: u32,
        audio: Option<&AudioTrack>,
        audio_offset: f64,
    ) -> Result<Option<(String, CompositeUniforms)>, String> {
        if t < layer.in_time {
            return Ok(None);
        }
        if let Some(out_t) = layer.out_time {
            if t > out_t {
                return Ok(None);
            }
        }
        let (pos, sc, rot_deg, op, hdr_gain) = layer.eval_effective_props(t, audio, audio_offset);
        if op <= 1e-5 {
            return Ok(None);
        }

        let (sin_r, cos_r) = rot_deg.to_radians().sin_cos();
        let (mapped_pos, render_scale) =
            map_design_pos(&layer.layer, pos, design_w, design_h, dst_w, dst_h);

        let (cache_key, override_rgba, fit_sx, fit_sy, clip_tex_w, clip_tex_h) = match &layer.layer {
            Layer::Rect {
                width,
                height,
                radius,
                fill_rgba,
                stroke_rgba,
                stroke_width,
            } => {
                let key = format!(
                    "rect|{}|{:.2}x{:.2}|r={:.2}|f={:?}|s={:?}|sw={:.2}|rs={:.4}",
                    layer.id, width, height, radius, fill_rgba, stroke_rgba, stroke_width, render_scale
                );
                if !self.tex_cache.contains_key(&key) {
                    let tex = self.rasterize_rect_vello(
                        device,
                        queue,
                        *width,
                        *height,
                        *radius,
                        *fill_rgba,
                        *stroke_rgba,
                        *stroke_width,
                        render_scale,
                    );
                    if self.tex_cache.len() >= 64 {
                        self.tex_cache.clear();
                    }
                    self.tex_cache.insert(key.clone(), tex);
                }
                (key, [0.0; 4], 1.0, 1.0, 0.0, 0.0)
            }
            Layer::Text {
                content,
                font_size,
                color_rgba,
                tracking,
                line_height,
                align,
            } => {
                let shape_key = format!(
                    "text|{}|{}|{:.2}|{:.2}|{:.2}|{:?}|{:?}|{:.4}",
                    content, layer.font, font_size, tracking, line_height, align, layer.max_width, render_scale
                );
                if !self.shaped_cache.contains_key(&shape_key) {
                    let shaped = self.shape_text(
                        content,
                        &layer.font,
                        *font_size,
                        *tracking,
                        *line_height,
                        *align,
                        layer.max_width,
                        layer.stagger_y_offset,
                        render_scale,
                    );
                    self.shaped_cache.insert(shape_key.clone(), shaped);
                }
                let shaped = self.shaped_cache.get(&shape_key).unwrap().clone();
                let count = match layer.stagger_by.as_deref() {
                    Some("word") => shaped.glyphs.iter().map(|g| g.word_idx).max().unwrap_or(0) + 1,
                    Some("line") => shaped.glyphs.iter().map(|g| g.line_idx).max().unwrap_or(0) + 1,
                    Some(_) => shaped.glyphs.iter().map(|g| g.char_idx).max().unwrap_or(0) + 1,
                    None => 0,
                };
                let stagger_end = if count > 0 {
                    layer.stagger_t0 + (count.saturating_sub(1) as f32) * layer.stagger_delay + layer.stagger_dur
                } else {
                    -1.0
                };
                let is_settled = layer.stagger_by.is_none() || t >= stagger_end;
                let tex_key = format!(
                    "tex|{}|{}|c={:?}|sb={:?}",
                    layer.id, shape_key, color_rgba, layer.stagger_by
                );

                let need_render = match self.tex_cache.get(&tex_key) {
                    Some(existing) => !(is_settled && existing.stagger_complete),
                    None => true,
                };

                if need_render {
                    let reuse = self
                        .tex_cache
                        .remove(&tex_key)
                        .filter(|c| c.width == shaped.tex_w && c.height == shaped.tex_h);
                    let tex = self.rasterize_text_vello(
                        device,
                        queue,
                        &shaped,
                        *color_rgba,
                        layer,
                        t,
                        render_scale,
                        is_settled,
                        reuse,
                    );
                    self.tex_cache.insert(tex_key.clone(), tex);
                }
                (tex_key, [0.0; 4], 1.0, 1.0, 0.0, 0.0)
            }
            Layer::Svg {
                path,
                width,
                height,
                color_override,
            } => {
                let key = format!(
                    "svg|{}|{}|{:?}x{:?}|rs={:.4}",
                    layer.id, path, width, height, render_scale
                );
                if !self.tex_cache.contains_key(&key) {
                    let tex = self.rasterize_svg_vello(
                        device,
                        queue,
                        base_dir,
                        path,
                        *width,
                        *height,
                        render_scale,
                    )?;
                    if self.tex_cache.len() >= 64 {
                        self.tex_cache.clear();
                    }
                    self.tex_cache.insert(key.clone(), tex);
                }
                (key, color_override.unwrap_or([0.0; 4]), 1.0, 1.0, 0.0, 0.0)
            }
            Layer::Image {
                path,
                width,
                height,
                fit,
            } => {
                let key = format!("img|{}|{}", layer.id, path);
                if !self.tex_cache.contains_key(&key) {
                    let resolved = resolve_media_path(base_dir, path)?;
                    let dyn_img = image::open(&resolved).map_err(|e| {
                        format!("Failed to decode image '{}': {e}", resolved.display())
                    })?;
                    let rgba = dyn_img.to_rgba8();
                    let (iw, ih) = rgba.dimensions();
                    let tex = create_rgba8_sampled_tex(device, "media_image_u8", iw, ih);
                    upload_rgba8_tex(queue, &tex, iw, ih, rgba.as_raw());
                    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
                    self.tex_cache.insert(
                        key.clone(),
                        CachedTex {
                            tex,
                            view,
                            width: iw,
                            height: ih,
                            stagger_complete: true,
                        },
                    );
                }
                let cached = self.tex_cache.get(&key).unwrap();
                let (fsx, fsy, cw, ch) = compute_fit_scale_and_crop(
                    cached.width,
                    cached.height,
                    *width,
                    *height,
                    *fit,
                    render_scale,
                    dst_w,
                    dst_h,
                );
                (key, [0.0; 4], fsx, fsy, cw, ch)
            }
            Layer::Video {
                path,
                start_time,
                loop_playback,
                width,
                height,
                fit,
            } => {
                let vkey = format!("vid|{}|{}", layer.id, path);
                if !self.video_cache.contains_key(&vkey) {
                    let resolved = resolve_media_path(base_dir, path)?;
                    let decoder = VideoDecoder::open(&resolved)?;
                    let tex_w = decoder.width.max(1);
                    let tex_h = decoder.height.max(1);
                    let tex = create_rgba8_sampled_tex(device, "media_video_u8", tex_w, tex_h);
                    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
                    self.tex_cache.insert(
                        vkey.clone(),
                        CachedTex {
                            tex,
                            view,
                            width: tex_w,
                            height: tex_h,
                            stagger_complete: true,
                        },
                    );
                    self.video_cache.insert(
                        vkey.clone(),
                        CachedVideo {
                            decoder,
                            uploaded_frame: None,
                            tex_key: vkey.clone(),
                        },
                    );
                }

                let cv = self.video_cache.get_mut(&vkey).unwrap();
                let Some((frame_idx, rgba)) =
                    cv.decoder.frame_at(t as f64, *start_time as f64, *loop_playback)?
                else {
                    return Ok(None);
                };
                if cv.uploaded_frame != Some(frame_idx) {
                    let tex_entry = self.tex_cache.get(&cv.tex_key).unwrap();
                    upload_rgba8_tex(
                        queue,
                        &tex_entry.tex,
                        tex_entry.width,
                        tex_entry.height,
                        rgba,
                    );
                    cv.uploaded_frame = Some(frame_idx);
                }
                let cached = self.tex_cache.get(&vkey).unwrap();
                let (fsx, fsy, cw, ch) = compute_fit_scale_and_crop(
                    cached.width,
                    cached.height,
                    *width,
                    *height,
                    *fit,
                    render_scale,
                    dst_w,
                    dst_h,
                );
                (vkey, [0.0; 4], fsx, fsy, cw, ch)
            }
            Layer::Shader { .. } => return Ok(None),
        };

        let Some(cached) = self.tex_cache.get(&cache_key) else {
            return Ok(None);
        };
        let uni = CompositeUniforms {
            dst_w,
            dst_h,
            src_w: cached.width,
            src_h: cached.height,
            pos_x: mapped_pos[0],
            pos_y: mapped_pos[1],
            scale_x: sc[0] * fit_sx,
            scale_y: sc[1] * fit_sy,
            rot_cos: cos_r,
            rot_sin: sin_r,
            anchor_x: layer.anchor[0],
            anchor_y: layer.anchor[1],
            opacity: op,
            blend_mode: layer.blend as u32,
            is_srgb_u8: 1,
            hdr_gain,
            override_rgba,
            matte_mode: 0,
            matte_src_w: 0,
            matte_src_h: 0,
            matte_is_srgb_u8: 1,
            matte_pos_x: 0.0,
            matte_pos_y: 0.0,
            matte_scale_x: 1.0,
            matte_scale_y: 1.0,
            matte_rot_cos: 1.0,
            matte_rot_sin: 0.0,
            matte_anchor_x: 0.5,
            matte_anchor_y: 0.5,
            matte_opacity: 0.0,
            pad0: clip_tex_w,
            pad1: clip_tex_h,
            pad2: 0.0,
        };
        Ok(Some((cache_key, uni)))
    }

    pub fn record_vector_composite(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        enc: &mut wgpu::CommandEncoder,
        hdr_dst_buf: &wgpu::Buffer,
        dst_w: u32,
        dst_h: u32,
        slot_idx: usize,
        cache_key: &str,
        mut uni: CompositeUniforms,
        matte: Option<(&str, MatteMode, &CompositeUniforms)>,
    ) {
        uni.dst_w = dst_w;
        uni.dst_h = dst_h;
        let matte_key = if let Some((mkey, mmode, muni)) = matte {
            uni.matte_mode = mmode as u32;
            uni.matte_src_w = muni.src_w;
            uni.matte_src_h = muni.src_h;
            uni.matte_is_srgb_u8 = muni.is_srgb_u8;
            uni.matte_pos_x = muni.pos_x;
            uni.matte_pos_y = muni.pos_y;
            uni.matte_scale_x = muni.scale_x;
            uni.matte_scale_y = muni.scale_y;
            uni.matte_rot_cos = muni.rot_cos;
            uni.matte_rot_sin = muni.rot_sin;
            uni.matte_anchor_x = muni.anchor_x;
            uni.matte_anchor_y = muni.anchor_y;
            uni.matte_opacity = muni.opacity;
            Some(mkey)
        } else {
            None
        };
        self.dispatch_composite_cached(
            device,
            queue,
            enc,
            hdr_dst_buf,
            dst_w,
            dst_h,
            slot_idx,
            &uni,
            cache_key,
            matte_key,
        );
    }

    fn dispatch_composite_cached(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        enc: &mut wgpu::CommandEncoder,
        hdr_dst_buf: &wgpu::Buffer,
        dst_w: u32,
        dst_h: u32,
        slot_idx: usize,
        uni: &CompositeUniforms,
        cache_key: &str,
        matte_key: Option<&str>,
    ) {
        while self.slot_pool.len() <= slot_idx {
            let u_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("u_composite_slot"),
                contents: bytes_of(uni),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
            self.slot_pool.push(LayerSlotGpu {
                u_buf,
                last_views: None,
                bg: None,
            });
        }

        let tex_view = &self.tex_cache.get(cache_key).unwrap().view;
        let matte_view = matte_key
            .and_then(|k| self.tex_cache.get(k))
            .map(|c| &c.view)
            .unwrap_or(&self.dummy_tex_view);
        let views_key = (
            (tex_view as *const wgpu::TextureView) as usize,
            (matte_view as *const wgpu::TextureView) as usize,
            (hdr_dst_buf as *const wgpu::Buffer) as usize,
        );
        let slot = &mut self.slot_pool[slot_idx];
        queue.write_buffer(&slot.u_buf, 0, bytes_of(uni));
        if slot.last_views != Some(views_key) || slot.bg.is_none() {
            slot.bg = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_composite_layer"),
                layout: &self.pipe_composite.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: slot.u_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(tex_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: hdr_dst_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(matte_view),
                    },
                ],
            }));
            slot.last_views = Some(views_key);
        }

        let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("kine_composite_pass"),
            timestamp_writes: None,
        });
        cp.set_pipeline(&self.pipe_composite);
        cp.set_bind_group(0, slot.bg.as_ref().unwrap(), &[]);
        cp.dispatch_workgroups(dst_w.div_ceil(8), dst_h.div_ceil(8), 1);
    }

    fn dispatch_composite(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        enc: &mut wgpu::CommandEncoder,
        hdr_dst_buf: &wgpu::Buffer,
        dst_w: u32,
        dst_h: u32,
        slot_idx: usize,
        uni: &CompositeUniforms,
        is_shader_tex: bool,
    ) {
        let _ = is_shader_tex;
        while self.slot_pool.len() <= slot_idx {
            let u_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("u_composite_slot"),
                contents: bytes_of(uni),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
            self.slot_pool.push(LayerSlotGpu {
                u_buf,
                last_views: None,
                bg: None,
            });
        }
        let views_key = (
            (&self.shader_tex_view as *const wgpu::TextureView) as usize,
            (&self.dummy_tex_view as *const wgpu::TextureView) as usize,
            (hdr_dst_buf as *const wgpu::Buffer) as usize,
        );
        let slot = &mut self.slot_pool[slot_idx];
        queue.write_buffer(&slot.u_buf, 0, bytes_of(uni));
        if slot.last_views != Some(views_key) || slot.bg.is_none() {
            slot.bg = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_composite_shader_layer"),
                layout: &self.pipe_composite.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: slot.u_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&self.shader_tex_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: hdr_dst_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&self.dummy_tex_view),
                    },
                ],
            }));
            slot.last_views = Some(views_key);
        }
        let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("kine_composite_shader_pass"),
            timestamp_writes: None,
        });
        cp.set_pipeline(&self.pipe_composite);
        cp.set_bind_group(0, slot.bg.as_ref().unwrap(), &[]);
        cp.dispatch_workgroups(dst_w.div_ceil(8), dst_h.div_ceil(8), 1);
    }

    fn rasterize_svg_vello(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        base_dir: &Path,
        svg_src_or_path: &str,
        req_width: Option<f32>,
        req_height: Option<f32>,
        render_scale: f32,
    ) -> Result<CachedTex, String> {
        let trimmed = svg_src_or_path.trim();
        let xml = if trimmed.starts_with('<') {
            trimmed.to_string()
        } else {
            let p = Path::new(trimmed);
            let resolved = if p.is_absolute() {
                p.to_path_buf()
            } else {
                base_dir.join(p)
            };
            std::fs::read_to_string(&resolved)
                .map_err(|e| format!("Failed to read SVG '{}': {e}", resolved.display()))?
        };

        let opt = vello_svg::usvg::Options::default();
        let tree = vello_svg::usvg::Tree::from_str(&xml, &opt)
            .map_err(|e| format!("Failed to parse SVG: {e}"))?;
        let svg_size = tree.size();
        let src_w = svg_size.width().max(1.0);
        let src_h = svg_size.height().max(1.0);

        let (target_w, target_h) = match (req_width, req_height) {
            (Some(w), Some(h)) => (w.max(1.0), h.max(1.0)),
            (Some(w), None) => (w.max(1.0), (w * src_h / src_w).max(1.0)),
            (None, Some(h)) => ((h * src_w / src_h).max(1.0), h.max(1.0)),
            (None, None) => (src_w, src_h),
        };
        let sx = (target_w * render_scale) / src_w;
        let sy = (target_h * render_scale) / src_h;
        let pad = 4.0f32;
        let tex_w = ((target_w * render_scale + 2.0 * pad).ceil() as u32).max(4);
        let tex_h = ((target_h * render_scale + 2.0 * pad).ceil() as u32).max(4);

        let rendered_tree = vello_svg::render_tree(&tree);
        let mut vello_scene = VelloScene::new();
        let xf = Affine::translate((pad as f64, pad as f64))
            * Affine::scale_non_uniform(sx as f64, sy as f64);
        vello_scene.append(&rendered_tree, Some(xf));

        let tex = create_vello_target(device, "vello_svg_u8", tex_w, tex_h);
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        self.vello
            .render_to_texture(
                device,
                queue,
                &vello_scene,
                &view,
                &RenderParams {
                    base_color: Color::TRANSPARENT,
                    width: tex_w,
                    height: tex_h,
                    antialiasing_method: AaConfig::Area,
                },
            )
            .map_err(|e| format!("vello svg render_to_texture failed: {e:?}"))?;

        Ok(CachedTex {
            tex,
            view,
            width: tex_w,
            height: tex_h,
            stagger_complete: true,
        })
    }

    fn rasterize_rect_vello(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: f32,
        height: f32,
        radius: f32,
        fill_rgba: [f32; 4],
        stroke_rgba: [f32; 4],
        stroke_width: f32,
        render_scale: f32,
    ) -> CachedTex {
        let w_px = (width * render_scale).max(1.0);
        let h_px = (height * render_scale).max(1.0);
        let r_px = (radius * render_scale).max(0.0);
        let sw_px = (stroke_width * render_scale).max(0.0);
        let pad = (sw_px * 0.5 + 4.0).ceil();

        let tex_w = ((w_px + 2.0 * pad).ceil() as u32).max(4);
        let tex_h = ((h_px + 2.0 * pad).ceil() as u32).max(4);

        let mut vello_scene = VelloScene::new();
        let shape = RoundedRect::new(
            pad as f64,
            pad as f64,
            (pad + w_px) as f64,
            (pad + h_px) as f64,
            r_px as f64,
        );
        if fill_rgba[3] > 1e-4 {
            vello_scene.fill(
                Fill::NonZero,
                Affine::IDENTITY,
                Color::new(fill_rgba),
                None,
                &shape,
            );
        }
        if sw_px > 0.01 && stroke_rgba[3] > 1e-4 {
            vello_scene.stroke(
                &Stroke::new(sw_px as f64),
                Affine::IDENTITY,
                Color::new(stroke_rgba),
                None,
                &shape,
            );
        }

        let tex = create_vello_target(device, "vello_rect_u8", tex_w, tex_h);
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        self.vello
            .render_to_texture(
                device,
                queue,
                &vello_scene,
                &view,
                &RenderParams {
                    base_color: Color::TRANSPARENT,
                    width: tex_w,
                    height: tex_h,
                    antialiasing_method: AaConfig::Area,
                },
            )
            .expect("vello rect render_to_texture failed");

        CachedTex {
            tex,
            view,
            width: tex_w,
            height: tex_h,
            stagger_complete: true,
        }
    }

    fn ensure_font_family(&mut self, font_name: &str) -> (String, Weight) {
        if let Some(fam) = self.loaded_font_names.get(font_name) {
            let bold = font_name.to_ascii_lowercase().contains("bold")
                || font_name.to_ascii_lowercase().ends_with("b");
            return (fam.clone(), if bold { Weight::BOLD } else { Weight::NORMAL });
        }
        let low = font_name.trim().to_ascii_lowercase();
        let want_bold = low.contains("bold") || low.ends_with("bd") || low == "segoeuib";
        if let Some(path) = resolve_font_path(font_name) {
            let before = self.font_system.db().faces().count();
            let _ = self.font_system.db_mut().load_font_file(&path);
            let fam = self
                .font_system
                .db()
                .faces()
                .skip(before)
                .next()
                .and_then(|f| f.families.first().map(|(n, _)| n.clone()))
                .unwrap_or_else(|| {
                    if low.contains("segoe") {
                        "Segoe UI".to_string()
                    } else if low.contains("consolas") {
                        "Consolas".to_string()
                    } else {
                        font_name.to_string()
                    }
                });
            self.loaded_font_names.insert(font_name.to_string(), fam.clone());
            return (fam, if want_bold { Weight::BOLD } else { Weight::NORMAL });
        }
        ("Segoe UI".to_string(), if want_bold { Weight::BOLD } else { Weight::NORMAL })
    }

    fn shape_text(
        &mut self,
        content: &str,
        font_name: &str,
        font_size: f32,
        tracking: f32,
        line_height: f32,
        align: TextAlign,
        max_width: Option<f32>,
        stagger_y_offset: f32,
        render_scale: f32,
    ) -> ShapedText {
        let fs_px = (font_size * render_scale).max(4.0);
        let lh_px = (font_size * line_height * render_scale).max(fs_px);
        let tr_px = tracking * render_scale;

        let (family_name, weight) = self.ensure_font_family(font_name);
        let mut buffer = Buffer::new(&mut self.font_system, Metrics::new(fs_px, lh_px));
        let wrap_w = max_width.map(|w| (w * render_scale).max(16.0));
        buffer.set_size(&mut self.font_system, wrap_w, None);
        if wrap_w.is_some() {
            buffer.set_wrap(&mut self.font_system, Wrap::WordOrGlyph);
        } else {
            buffer.set_wrap(&mut self.font_system, Wrap::None);
        }

        let attrs = Attrs::new()
            .family(Family::Name(&family_name))
            .weight(weight);
        buffer.set_text(&mut self.font_system, content, &attrs, Shaping::Advanced);
        buffer.shape_until_scroll(&mut self.font_system, false);

        struct RawLine {
            glyphs: Vec<ShapedGlyphItem>,
            line_w: f32,
        }

        let mut lines: Vec<RawLine> = Vec::new();
        let mut char_counter = 0usize;
        let mut word_counter = 0usize;
        let mut prev_space = true;

        for (line_idx, run) in buffer.layout_runs().enumerate() {
            let mut line_glyphs = Vec::new();
            let mut extra_x = 0.0f32;
            let mut max_right = 0.0f32;

            for (gi, g) in run.glyphs.iter().enumerate() {
                let slice = run.text.get(g.start..g.end).unwrap_or("");
                let is_ws = slice.chars().all(|c| c.is_whitespace());
                if !is_ws {
                    if prev_space && gi > 0 {
                        word_counter += 1;
                    }
                    prev_space = false;
                } else {
                    prev_space = true;
                }

                let gx = g.x + extra_x;
                let gy = run.line_y + g.y;
                max_right = max_right.max(gx + g.w);
                line_glyphs.push(ShapedGlyphItem {
                    font_id: g.font_id,
                    glyph_id: g.glyph_id,
                    font_size: g.font_size,
                    x: gx,
                    y: gy,
                    char_idx: char_counter,
                    word_idx: word_counter,
                    line_idx,
                });
                if !is_ws {
                    char_counter += 1;
                }
                extra_x += tr_px;
            }
            if !prev_space {
                word_counter += 1;
                prev_space = true;
            }
            lines.push(RawLine {
                glyphs: line_glyphs,
                line_w: max_right.max(run.line_w),
            });
        }

        let max_line_w = lines
            .iter()
            .map(|l| l.line_w)
            .fold(0.0f32, f32::max)
            .max(8.0);
        let pad_x = (fs_px * 0.25 + 12.0).ceil();
        let pad_y = ((stagger_y_offset.abs() * render_scale) + fs_px * 0.35 + 12.0).ceil();

        let total_lines_h = (lines.len().max(1) as f32) * lh_px;
        let tex_w = ((max_line_w + 2.0 * pad_x).ceil() as u32).max(16);
        let tex_h = ((total_lines_h + 2.0 * pad_y).ceil() as u32).max(16);
        // Shift baseline slightly down so cap-height centers visually inside `lh_px`
        let baseline_center_bias = (lh_px - fs_px * 0.72) * 0.28;

        let mut out_glyphs = Vec::new();
        for line in lines {
            let align_dx = match align {
                TextAlign::Left => 0.0,
                TextAlign::Center => 0.5 * (max_line_w - line.line_w),
                TextAlign::Right => max_line_w - line.line_w,
            };
            for mut g in line.glyphs {
                g.x += pad_x + align_dx;
                g.y += pad_y + baseline_center_bias;
                out_glyphs.push(g);
            }
        }

        ShapedText {
            glyphs: out_glyphs,
            tex_w,
            tex_h,
        }
    }

    fn get_peniko_font(&mut self, id: cosmic_text::fontdb::ID) -> Option<PenikoFont> {
        if let Some(f) = self.peniko_fonts.get(&id) {
            return Some(f.clone());
        }
        let font = self
            .font_system
            .db()
            .with_face_data(id, |bytes, face_index| {
                PenikoFont::new(Blob::new(Arc::new(bytes.to_vec())), face_index)
            })?;
        self.peniko_fonts.insert(id, font.clone());
        Some(font)
    }

    fn rasterize_text_vello(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        shaped: &ShapedText,
        color_rgba: [f32; 4],
        layer: &CompositeLayer,
        t: f32,
        render_scale: f32,
        is_settled: bool,
        reuse: Option<CachedTex>,
    ) -> CachedTex {
        let mut vello_scene = VelloScene::new();
        for g in &shaped.glyphs {
            let (alpha_mul, y_off) = if let Some(ref by) = layer.stagger_by {
                let idx = match by.as_str() {
                    "word" => g.word_idx,
                    "line" => g.line_idx,
                    _ => g.char_idx,
                };
                let start = layer.stagger_t0 + (idx as f32) * layer.stagger_delay;
                let u = ((t - start) / layer.stagger_dur.max(1e-4)).clamp(0.0, 1.0);
                let e = layer.stagger_ease.eval(u);
                (e, (1.0 - e) * layer.stagger_y_offset * render_scale)
            } else {
                (1.0, 0.0)
            };

            let eff_a = (color_rgba[3] * alpha_mul).clamp(0.0, 1.0);
            if eff_a <= 1e-4 {
                continue;
            }
            if let Some(pfont) = self.get_peniko_font(g.font_id) {
                let brush_col = Color::new([color_rgba[0], color_rgba[1], color_rgba[2], eff_a]);
                vello_scene
                    .draw_glyphs(&pfont)
                    .font_size(g.font_size)
                    .brush(brush_col)
                    .draw(
                        Fill::NonZero,
                        std::iter::once(Glyph {
                            id: g.glyph_id as u32,
                            x: g.x,
                            y: g.y + y_off,
                        }),
                    );
            }
        }

        let (tex, view) = match reuse {
            Some(c) => (c.tex, c.view),
            None => {
                let t = create_vello_target(device, "vello_text_u8", shaped.tex_w, shaped.tex_h);
                let v = t.create_view(&wgpu::TextureViewDescriptor::default());
                (t, v)
            }
        };
        self.vello
            .render_to_texture(
                device,
                queue,
                &vello_scene,
                &view,
                &RenderParams {
                    base_color: Color::TRANSPARENT,
                    width: shaped.tex_w,
                    height: shaped.tex_h,
                    antialiasing_method: AaConfig::Area,
                },
            )
            .expect("vello text render_to_texture failed");

        CachedTex {
            tex,
            view,
            width: shaped.tex_w,
            height: shaped.tex_h,
            stagger_complete: is_settled,
        }
    }
}

pub fn map_design_pos(
    layer: &Layer,
    pos: [f32; 2],
    design_w: u32,
    design_h: u32,
    dst_w: u32,
    dst_h: u32,
) -> ([f32; 2], f32) {
    let sx = (dst_w.max(1) as f32) / (design_w.max(1) as f32);
    let sy = (dst_h.max(1) as f32) / (design_h.max(1) as f32);
    let render_scale = sx.min(sy);
    let is_full_plate = matches!(layer, Layer::Shader { .. })
        || matches!(
            layer,
            Layer::Image {
                width: None,
                height: None,
                ..
            } | Layer::Video {
                width: None,
                height: None,
                ..
            }
        );
    if is_full_plate {
        ([pos[0] * sx, pos[1] * sy], render_scale)
    } else {
        let off_x = 0.5 * ((dst_w as f32) - (design_w as f32) * render_scale);
        let off_y = 0.5 * ((dst_h as f32) - (design_h as f32) * render_scale);
        (
            [pos[0] * render_scale + off_x, pos[1] * render_scale + off_y],
            render_scale,
        )
    }
}

pub fn compute_fit_scale_and_crop(
    src_w: u32,
    src_h: u32,
    req_w: Option<f32>,
    req_h: Option<f32>,
    fit: FitMode,
    render_scale: f32,
    dst_w: u32,
    dst_h: u32,
) -> (f32, f32, f32, f32) {
    let sw = (src_w.max(1)) as f32;
    let sh = (src_h.max(1)) as f32;
    let (tw_px, th_px) = match (req_w, req_h) {
        (Some(w), Some(h)) => ((w * render_scale).max(1.0), (h * render_scale).max(1.0)),
        (Some(w), None) => {
            let wp = (w * render_scale).max(1.0);
            (wp, (wp * sh / sw).max(1.0))
        }
        (None, Some(h)) => {
            let hp = (h * render_scale).max(1.0);
            ((hp * sw / sh).max(1.0), hp)
        }
        (None, None) => ((dst_w.max(1)) as f32, (dst_h.max(1)) as f32),
    };
    match fit {
        FitMode::Stretch => (tw_px / sw, th_px / sh, 0.0, 0.0),
        FitMode::Contain => {
            let s = (tw_px / sw).min(th_px / sh);
            (s, s, 0.0, 0.0)
        }
        FitMode::Cover => {
            let s = (tw_px / sw).max(th_px / sh);
            (s, s, tw_px / s.max(1e-6), th_px / s.max(1e-6))
        }
    }
}

fn create_rgba8_sampled_tex(device: &wgpu::Device, label: &str, width: u32, height: u32) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    })
}

fn upload_rgba8_tex(queue: &wgpu::Queue, tex: &wgpu::Texture, width: u32, height: u32, rgba: &[u8]) {
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        rgba,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(width.max(1) * 4),
            rows_per_image: Some(height.max(1)),
        },
        wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
    );
}

fn create_vello_target(device: &wgpu::Device, label: &str, width: u32, height: u32) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    })
}

fn create_comp_pipeline(device: &wgpu::Device, label: &str, wgsl: &str) -> wgpu::ComputePipeline {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    })
}

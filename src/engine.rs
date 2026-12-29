use std::collections::HashMap;
use std::path::Path;
use std::sync::{
    atomic::{AtomicU8, Ordering},
    Arc,
};

use bytemuck::bytes_of;
use wgpu::util::DeviceExt;

use crate::compositor::{CompositeLayer, CompositeSpace, GpuCompositor, Layer};
use crate::lut::{parse_cube_lut, CubeLut};
use crate::media::resolve_media_path;
use crate::mrt::{inspect_wgsl_mrt, MrtSpec};
use crate::particles::ParticleSystem;
use crate::rng::seed_key;
use crate::scene::{
    parse_hex_rgba_f32, BlackHoleConfig, CameraConfig, Scene, ShaderCameraPreset, ShaderScene,
};
use crate::svg::rasterize_svg_layer;
use crate::text::{rasterize_text_layer, FontCache, RasterizedOverlay};
use crate::uniforms::{
    AddUniforms, BhUniforms, BloomMipUniforms, BloomUniforms, CompositeUniforms, GrainUniforms,
    LutUniforms, MotionAccumUniforms, OverlayUniforms, TonemapPackUniforms, VignetteUniforms,
};

const BLACK_HOLE_WGSL: &str = include_str!("shaders/black_hole.wgsl");
const MONOLITH_WGSL: &str = include_str!("shaders/monolith.wgsl");
const OCEAN_WGSL: &str = include_str!("shaders/ocean.wgsl");
const BLOOM_EXTRACT_WGSL: &str = include_str!("shaders/bloom_extract.wgsl");
const BLOOM_DOWN_WGSL: &str = include_str!("shaders/bloom_down.wgsl");
const BLOOM_TENT_UP_WGSL: &str = include_str!("shaders/bloom_tent_up.wgsl");
const HORIZ_DOWN_WGSL: &str = include_str!("shaders/horiz_down.wgsl");
const HORIZ_UP_WGSL: &str = include_str!("shaders/horiz_up.wgsl");
const BLOOM_UPSAMPLE_ADD_WGSL: &str = include_str!("shaders/bloom_upsample_add.wgsl");
const VIGNETTE_WGSL: &str = include_str!("shaders/vignette.wgsl");
const FILM_GRAIN_WGSL: &str = include_str!("shaders/film_grain.wgsl");
const LUT3D_WGSL: &str = include_str!("shaders/lut3d.wgsl");
const OVERLAY_RECT_WGSL: &str = include_str!("shaders/composite_rect_u8.wgsl");
const TONEMAP_TO_DISPLAY_WGSL: &str = include_str!("shaders/tonemap_to_display.wgsl");
const TONEMAP_PACK_U8_WGSL: &str = include_str!("shaders/tonemap_pack_u8.wgsl");
const TONEMAP_PACK_U10_WGSL: &str = include_str!("shaders/tonemap_pack_u10.wgsl");
const MOTION_ACCUM_WGSL: &str = include_str!("shaders/motion_accum.wgsl");
const MOTION_RESOLVE_WGSL: &str = include_str!("shaders/motion_resolve.wgsl");
const VS_FULLSCREEN_WGSL: &str = include_str!("shaders/vs_fullscreen.wgsl");
const MRT_TONEMAP_PACK_WGSL: &str = include_str!("shaders/mrt_tonemap_pack.wgsl");

pub const RING_SLOTS: usize = 3;

struct CachedOverlayGpu {
    #[allow(dead_code)]
    src_buf: wgpu::Buffer,
    u_buf: wgpu::Buffer,
    bg_ab: [wgpu::BindGroup; 2],
}

struct MrtRunner {
    render_pipe: wgpu::RenderPipeline,
    bh_bg: wgpu::BindGroup,
    _tex_bg: wgpu::Texture,
    _tex_subj: wgpu::Texture,
    _tex_emit: wgpu::Texture,
    view_bg: wgpu::TextureView,
    view_subj: wgpu::TextureView,
    view_emit: wgpu::TextureView,
    pack_pipe_u8: wgpu::ComputePipeline,
    pack_pipe_u10: wgpu::ComputePipeline,
    _u_pack_bg: wgpu::Buffer,
    _u_pack_subj: wgpu::Buffer,
    _u_pack_emit: wgpu::Buffer,
    bg_pack_bg_u8: wgpu::BindGroup,
    bg_pack_subj_u8: wgpu::BindGroup,
    bg_pack_emit_u8: wgpu::BindGroup,
    bg_pack_bg_u10: wgpu::BindGroup,
    bg_pack_subj_u10: wgpu::BindGroup,
    bg_pack_emit_u10: wgpu::BindGroup,
    pack_out_bg: wgpu::Buffer,
    pack_out_subj: wgpu::Buffer,
    pack_out_emit: wgpu::Buffer,
    staging_bg: wgpu::Buffer,
    staging_subj: wgpu::Buffer,
    staging_emit: wgpu::Buffer,
}

impl MrtRunner {
    fn new(
        device: &wgpu::Device,
        shader_wgsl: &str,
        u_bh: &wgpu::Buffer,
        width: u32,
        height: u32,
        scene: &Scene,
    ) -> Self {
        let vs_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("vs_fullscreen"),
            source: wgpu::ShaderSource::Wgsl(VS_FULLSCREEN_WGSL.into()),
        });
        let fs_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fs_mrt"),
            source: wgpu::ShaderSource::Wgsl(shader_wgsl.into()),
        });
        let target_state = wgpu::ColorTargetState {
            format: wgpu::TextureFormat::Rgba16Float,
            blend: None,
            write_mask: wgpu::ColorWrites::ALL,
        };
        let render_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("mrt_render_pipe"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &vs_mod,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &fs_mod,
                entry_point: Some("fs_mrt"),
                targets: &[
                    Some(target_state.clone()),
                    Some(target_state.clone()),
                    Some(target_state),
                ],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let bh_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mrt_bh_bg"),
            layout: &render_pipe.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: u_bh.as_entire_binding(),
            }],
        });

        let make_mrt_tex = |label: &str| {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            (tex, view)
        };
        let (tex_bg, view_bg) = make_mrt_tex("mrt_tex_bg");
        let (tex_subj, view_subj) = make_mrt_tex("mrt_tex_subj");
        let (tex_emit, view_emit) = make_mrt_tex("mrt_tex_emit");

        let pack_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("mrt_tonemap_pack"),
            source: wgpu::ShaderSource::Wgsl(MRT_TONEMAP_PACK_WGSL.into()),
        });
        let pack_pipe_u8 = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("mrt_pack_u8"),
            layout: None,
            module: &pack_mod,
            entry_point: Some("main_u8"),
            compilation_options: Default::default(),
            cache: None,
        });
        let pack_pipe_u10 = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("mrt_pack_u10"),
            layout: None,
            module: &pack_mod,
            entry_point: Some("main_u10"),
            compilation_options: Default::default(),
            cache: None,
        });

        let eff_exposure = scene.comp.exposure * 2.0f32.powf(scene.comp.exposure_ev);
        let mk_uni = |label: &str, pad2: u32| {
            make_uniform_buf(
                device,
                label,
                &TonemapPackUniforms {
                    width,
                    height,
                    mode: scene.comp.tonemap,
                    exposure: eff_exposure,
                    is_linear: if scene.comp.linear_color { 1 } else { 0 },
                    halation: 0.0,
                    ca_strength: 0.0,
                    pad2,
                },
            )
        };
        let u_pack_bg = mk_uni("u_mrt_pack_bg", 0);
        let u_pack_subj = mk_uni("u_mrt_pack_subj", 1);
        let u_pack_emit = mk_uni("u_mrt_pack_emit", 2);

        let max_pack_bytes = (width as u64) * (height as u64) * 8;
        let mk_pack = |label: &str| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: max_pack_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        let pack_out_bg = mk_pack("mrt_pack_out_bg");
        let pack_out_subj = mk_pack("mrt_pack_out_subj");
        let pack_out_emit = mk_pack("mrt_pack_out_emit");

        let mk_stg = |label: &str| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: max_pack_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let staging_bg = mk_stg("mrt_staging_bg");
        let staging_subj = mk_stg("mrt_staging_subj");
        let staging_emit = mk_stg("mrt_staging_emit");

        let mk_pack_bg = |pipe: &wgpu::ComputePipeline,
                          label: &str,
                          u: &wgpu::Buffer,
                          tv: &wgpu::TextureView,
                          dst: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: u.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(tv),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: dst.as_entire_binding(),
                    },
                ],
            })
        };

        let bg_pack_bg_u8 = mk_pack_bg(&pack_pipe_u8, "bg_mrt_bg_u8", &u_pack_bg, &view_bg, &pack_out_bg);
        let bg_pack_subj_u8 = mk_pack_bg(&pack_pipe_u8, "bg_mrt_subj_u8", &u_pack_subj, &view_subj, &pack_out_subj);
        let bg_pack_emit_u8 = mk_pack_bg(&pack_pipe_u8, "bg_mrt_emit_u8", &u_pack_emit, &view_emit, &pack_out_emit);

        let bg_pack_bg_u10 = mk_pack_bg(&pack_pipe_u10, "bg_mrt_bg_u10", &u_pack_bg, &view_bg, &pack_out_bg);
        let bg_pack_subj_u10 = mk_pack_bg(&pack_pipe_u10, "bg_mrt_subj_u10", &u_pack_subj, &view_subj, &pack_out_subj);
        let bg_pack_emit_u10 = mk_pack_bg(&pack_pipe_u10, "bg_mrt_emit_u10", &u_pack_emit, &view_emit, &pack_out_emit);

        Self {
            render_pipe,
            bh_bg,
            _tex_bg: tex_bg,
            _tex_subj: tex_subj,
            _tex_emit: tex_emit,
            view_bg,
            view_subj,
            view_emit,
            pack_pipe_u8,
            pack_pipe_u10,
            _u_pack_bg: u_pack_bg,
            _u_pack_subj: u_pack_subj,
            _u_pack_emit: u_pack_emit,
            bg_pack_bg_u8,
            bg_pack_subj_u8,
            bg_pack_emit_u8,
            bg_pack_bg_u10,
            bg_pack_subj_u10,
            bg_pack_emit_u10,
            pack_out_bg,
            pack_out_subj,
            pack_out_emit,
            staging_bg,
            staging_subj,
            staging_emit,
        }
    }
}

fn create_compute_pipeline(device: &wgpu::Device, label: &str, wgsl: &str) -> wgpu::ComputePipeline {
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

fn make_uniform_buf<T: bytemuck::Pod>(device: &wgpu::Device, label: &str, init: &T) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytes_of(init),
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    })
}

fn bind_storage_pass(
    device: &wgpu::Device,
    pipe: &wgpu::ComputePipeline,
    label: &str,
    u_buf: &wgpu::Buffer,
    storage_bufs: &[&wgpu::Buffer],
) -> wgpu::BindGroup {
    let mut entries = Vec::with_capacity(1 + storage_bufs.len());
    entries.push(wgpu::BindGroupEntry {
        binding: 0,
        resource: u_buf.as_entire_binding(),
    });
    for (idx, b) in storage_bufs.iter().enumerate() {
        entries.push(wgpu::BindGroupEntry {
            binding: (idx + 1) as u32,
            resource: b.as_entire_binding(),
        });
    }
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout: &pipe.get_bind_group_layout(0),
        entries: &entries,
    })
}

fn zeroed_bloom() -> BloomUniforms {
    BloomUniforms {
        src_w: 1,
        src_h: 1,
        dst_w: 1,
        dst_h: 1,
        threshold: 0.0,
        pad0: 0.0,
        pad1: 0.0,
        pad2: 0.0,
        tint: [1.0; 4],
    }
}

fn zeroed_add() -> AddUniforms {
    AddUniforms {
        src_w: 1,
        src_h: 1,
        bloom_w: 1,
        bloom_h: 1,
        intensity: 1.0,
        pad0: 0.0,
        pad1: 0.0,
        pad2: 0.0,
    }
}

pub struct GargantuaEngine {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pub adapter_name: String,
    pub scene: Scene,
    pub width: u32,
    pub height: u32,
    pub mrt_spec: MrtSpec,
    render_scale: f32,
    active_shader_wgsl: String,
    mrt_runner: Option<MrtRunner>,

    bloom_w: u32,
    bloom_h: u32,
    bloom_mip_dims: [(u32, u32); 5],
    bloom_has_streak: bool,
    streak_mip_dims: [(u32, u32); 4],
    flare_w: u32,
    flare_h: u32,
    flare_mip_dims: [(u32, u32); 5],
    pack_bytes: u64,

    // Pipelines
    pipe_bh: wgpu::ComputePipeline,
    pipe_extract: wgpu::ComputePipeline,
    pipe_bloom_down: wgpu::ComputePipeline,
    pipe_bloom_up: wgpu::ComputePipeline,
    pipe_horiz_down: wgpu::ComputePipeline,
    pipe_horiz_up: wgpu::ComputePipeline,
    pipe_add: wgpu::ComputePipeline,
    pipe_vignette: wgpu::ComputePipeline,
    pipe_grain: wgpu::ComputePipeline,
    pipe_lut: wgpu::ComputePipeline,
    pipe_overlay: wgpu::ComputePipeline,
    pipe_tonemap_display: wgpu::ComputePipeline,
    pipe_tonemap: wgpu::ComputePipeline,

    // Buffers
    hdr_a: wgpu::Buffer,
    hdr_b: wgpu::Buffer,
    pack_out: wgpu::Buffer,
    staging: [wgpu::Buffer; RING_SLOTS],
    staging_state: [Arc<AtomicU8>; RING_SLOTS],
    bg_clear_bytes: Vec<u8>,

    // Uniforms
    u_bh: wgpu::Buffer,
    u_bloom_ext: wgpu::Buffer,
    u_bloom_add: wgpu::Buffer,
    u_flare_ext: wgpu::Buffer,
    u_flare_add: wgpu::Buffer,
    _u_vignette: wgpu::Buffer,
    u_grain: wgpu::Buffer,
    u_lut: wgpu::Buffer,
    _u_tonemap: wgpu::Buffer,
    _u_tonemap_pack_only: wgpu::Buffer,

    _u_bloom_down: Vec<wgpu::Buffer>,
    _u_bloom_up: Vec<wgpu::Buffer>,
    _bloom_mips: Vec<wgpu::Buffer>,
    _u_streak_down: Vec<wgpu::Buffer>,
    _u_streak_up: Vec<wgpu::Buffer>,
    _streak_mips: Vec<wgpu::Buffer>,
    _u_flare_down: Vec<wgpu::Buffer>,
    _u_flare_up: Vec<wgpu::Buffer>,
    _flare_mips: Vec<wgpu::Buffer>,

    // Ping-pong bind groups
    bg_bh: wgpu::BindGroup,
    bg_bh_b: wgpu::BindGroup,
    bg_bloom_ext: [wgpu::BindGroup; 2],
    bg_bloom_down: Vec<wgpu::BindGroup>,
    bg_bloom_up: Vec<wgpu::BindGroup>,
    bg_streak_down: Vec<wgpu::BindGroup>,
    bg_streak_up: Vec<wgpu::BindGroup>,
    bg_bloom_add: [wgpu::BindGroup; 2],
    bg_flare_ext: [wgpu::BindGroup; 2],
    bg_flare_down: Vec<wgpu::BindGroup>,
    bg_flare_up: Vec<wgpu::BindGroup>,
    bg_flare_add: [wgpu::BindGroup; 2],
    bg_vignette: [wgpu::BindGroup; 2],
    bg_grain: [wgpu::BindGroup; 2],
    bg_lut: Option<[wgpu::BindGroup; 2]>,
    lut_meta: Option<CubeLut>,
    bg_tm_display: [wgpu::BindGroup; 2],
    bg_tonemap: [wgpu::BindGroup; 2],
    bg_tonemap_pack_only: [wgpu::BindGroup; 2],

    // Cached CPU->GPU typography & SVG overlay textures
    font_cache: FontCache,
    overlay_cache: HashMap<String, CachedOverlayGpu>,
    compositor: Option<GpuCompositor>,

    // Optional GPU Compute Particle Engine
    particles: Option<ParticleSystem>,

    // Optional 180-deg shutter motion blur accumulation (Rgba16Float)
    pipe_accum: Option<wgpu::ComputePipeline>,
    pipe_resolve: Option<wgpu::ComputePipeline>,
    u_accum: Option<wgpu::Buffer>,
    bg_accum: Option<[wgpu::BindGroup; 2]>,
    bg_resolve: Option<[wgpu::BindGroup; 2]>,
}

impl GargantuaEngine {
    pub fn new(width: u32, height: u32) -> Self {
        Self::from_scene(Scene::default_gargantua(width, height, 60.0, 4.0))
    }

    pub fn from_scene(scene: Scene) -> Self {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN | wgpu::Backends::PRIMARY,
            ..Default::default()
        });
        let adapters = instance.enumerate_adapters(wgpu::Backends::VULKAN);
        let adapter = adapters
            .into_iter()
            .max_by_key(|a| {
                let inf = a.get_info();
                let disc = if inf.device_type == wgpu::DeviceType::DiscreteGpu { 10 } else { 0 };
                let nv = if inf.name.to_ascii_lowercase().contains("nvidia") { 5 } else { 0 };
                disc + nv
            })
            .or_else(|| {
                pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    compatible_surface: None,
                    force_fallback_adapter: false,
                }))
            })
            .expect("Failed to acquire wgpu GPU adapter");

        let info = adapter.get_info();
        let adapter_name = format!("{} ({:?})", info.name, info.backend);

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("kine-rs-device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .expect("Failed to create wgpu device");

        Self::from_scene_with_gpu(scene, device, queue, adapter_name)
    }

    pub fn from_scene_with_gpu(
        mut scene: Scene,
        device: wgpu::Device,
        queue: wgpu::Queue,
        adapter_name: String,
    ) -> Self {
        if scene.audio.is_some() && scene.audio_track.is_none() {
            if let Err(e) = scene.resolve_and_load_audio() {
                eprintln!("[kine-rs] Warning: {e}");
            }
        }
        if let Some(ref mut scfg) = scene.shader_config {
            if scfg.wgsl_source.is_none() {
                if let Some(ref p) = scfg.wgsl_path {
                    match resolve_media_path(Path::new(&scene.base_dir), p)
                        .and_then(|res| std::fs::read_to_string(&res).map_err(|e| format!("{e}")))
                    {
                        Ok(src) => scfg.wgsl_source = Some(src),
                        Err(e) => eprintln!("[kine-rs] Warning: failed to load custom shader '{p}': {e}"),
                    }
                }
            }
        }
        let width = scene.comp.w.max(1);
        let height = scene.comp.h.max(1);

        let scale_x = (width as f32) / (scene.comp.design_w.max(1) as f32);
        let scale_y = (height as f32) / (scene.comp.design_h.max(1) as f32);
        let render_scale = scale_x.min(scale_y);
        let bloom_w = (width / 2).max(2);
        let bloom_h = (height / 2).max(2);
        let mut bloom_mip_dims = [(bloom_w, bloom_h); 5];
        for i in 1..5 {
            let (pw, ph) = bloom_mip_dims[i - 1];
            bloom_mip_dims[i] = ((pw / 2).max(2), (ph / 2).max(2));
        }
        let bloom_has_streak = scene
            .post_fx
            .hdr_bloom
            .as_ref()
            .map(|b| b.anamorphic_streak > 0.001)
            .unwrap_or(false);
        let mut streak_mip_dims = [bloom_mip_dims[2]; 4];
        for i in 1..4 {
            let (pw, ph) = streak_mip_dims[i - 1];
            streak_mip_dims[i] = ((pw / 2).max(2), ph);
        }
        let flare_w = (width / 4).max(4);
        let flare_h = (height / 4).max(2);
        let mut flare_mip_dims = [(flare_w, flare_h); 5];
        for i in 1..5 {
            let (pw, ph) = flare_mip_dims[i - 1];
            flare_mip_dims[i] = ((pw / 2).max(2), ph);
        }

        let hdr_bytes = (width as u64) * (height as u64) * 16;
        let bloom_bytes = (bloom_w as u64) * (bloom_h as u64) * 16;
        let flare_bytes = (flare_w as u64) * (flare_h as u64) * 16;
        let bytes_per_px: u64 = if scene.comp.bit_depth == 10 { 8 } else { 4 };
        let pack_bytes = (width as u64) * (height as u64) * bytes_per_px;

        let make_storage = |label: &str, size: u64, extra: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::STORAGE | extra,
                mapped_at_creation: false,
            })
        };

        let hdr_a = make_storage("hdr_a", hdr_bytes, wgpu::BufferUsages::COPY_DST);
        let hdr_b = make_storage("hdr_b", hdr_bytes, wgpu::BufferUsages::empty());
        let bloom_a = make_storage("bloom_a", bloom_bytes, wgpu::BufferUsages::empty());
        let flare_a = make_storage("flare_a", flare_bytes, wgpu::BufferUsages::empty());
        let pack_out = make_storage("pack_out", pack_bytes, wgpu::BufferUsages::COPY_SRC);

        let make_staging = |label: &str| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: pack_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let staging = [
            make_staging("staging_0"),
            make_staging("staging_1"),
            make_staging("staging_2"),
        ];

        let custom_wgsl = scene
            .shader_config
            .as_ref()
            .and_then(|s| s.wgsl_source.as_deref());
        let (pipe_bh_label, active_shader_wgsl): (&str, String) = if let Some(src) = custom_wgsl {
            ("custom_shader", src.to_string())
        } else {
            let (lbl, wgsl) = match scene.comp.shader_scene {
                ShaderScene::Monolith => ("monolith", MONOLITH_WGSL),
                ShaderScene::Ocean => ("ocean", OCEAN_WGSL),
                ShaderScene::BlackHole | ShaderScene::Custom => ("black_hole", BLACK_HOLE_WGSL),
            };
            (lbl, wgsl.to_string())
        };
        let has_shader = scene.black_hole.is_some() || scene.shader_config.is_some();
        let mrt_spec = if has_shader {
            inspect_wgsl_mrt(&active_shader_wgsl).unwrap_or_else(|e| {
                eprintln!("[kine-rs] Warning: failed to inspect shader for MRT: {e}");
                MrtSpec::default()
            })
        } else {
            MrtSpec::default()
        };
        let pipe_bh = create_compute_pipeline(&device, pipe_bh_label, &active_shader_wgsl);
        let pipe_extract = create_compute_pipeline(&device, "bloom_extract", BLOOM_EXTRACT_WGSL);
        let pipe_bloom_down = create_compute_pipeline(&device, "bloom_down", BLOOM_DOWN_WGSL);
        let pipe_bloom_up = create_compute_pipeline(&device, "bloom_tent_up", BLOOM_TENT_UP_WGSL);
        let pipe_horiz_down = create_compute_pipeline(&device, "horiz_down", HORIZ_DOWN_WGSL);
        let pipe_horiz_up = create_compute_pipeline(&device, "horiz_up", HORIZ_UP_WGSL);
        let pipe_add = create_compute_pipeline(&device, "bloom_upsample_add", BLOOM_UPSAMPLE_ADD_WGSL);
        let pipe_vignette = create_compute_pipeline(&device, "vignette", VIGNETTE_WGSL);
        let pipe_grain = create_compute_pipeline(&device, "film_grain", FILM_GRAIN_WGSL);
        let pipe_lut = create_compute_pipeline(&device, "lut3d", LUT3D_WGSL);
        let pipe_overlay = create_compute_pipeline(&device, "overlay_rect_u8", OVERLAY_RECT_WGSL);
        let pipe_tonemap_display =
            create_compute_pipeline(&device, "tonemap_to_display", TONEMAP_TO_DISPLAY_WGSL);
        let pipe_tonemap = if scene.comp.bit_depth == 10 {
            create_compute_pipeline(&device, "tonemap_pack_u10", TONEMAP_PACK_U10_WGSL)
        } else {
            create_compute_pipeline(&device, "tonemap_pack_u8", TONEMAP_PACK_U8_WGSL)
        };

        let u_bh = make_uniform_buf(
            &device,
            "u_bh",
            &BhUniforms {
                width,
                height,
                steps: 56,
                bg_mode: 2,
                time: 0.0,
                mass: 1.0,
                spin: 0.92,
                disk_inner: 2.4,
                disk_outer: 11.0,
                tilt_rad: 0.0,
                cam_dist: 21.0,
                cam_orbit: 0.0,
                exposure: 1.5,
                rotation_speed: 1.35,
                accretion_temp: 5400.0,
                doppler: 1,
                cam_pos: [0.0, 0.0, -21.0, 0.72],
                cam_fwd: [0.0, 0.0, 1.0, 0.0],
                cam_right: [1.0, 0.0, 0.0, 0.0],
                cam_up: [0.0, 1.0, 0.0, 0.0],
            },
        );
        let u_bloom_ext = make_uniform_buf(&device, "u_bloom_ext", &zeroed_bloom());
        let u_bloom_add = make_uniform_buf(&device, "u_bloom_add", &zeroed_add());

        let u_flare_ext = make_uniform_buf(&device, "u_flare_ext", &zeroed_bloom());
        let u_flare_add = make_uniform_buf(&device, "u_flare_add", &zeroed_add());

        let vig = scene.post_fx.vignette.clone();
        let u_vignette = make_uniform_buf(
            &device,
            "u_vignette",
            &VignetteUniforms {
                width,
                height,
                amount: vig.as_ref().map(|v| v.amount).unwrap_or(0.0),
                softness: vig.as_ref().map(|v| v.softness).unwrap_or(0.5),
            },
        );
        let u_grain = make_uniform_buf(
            &device,
            "u_grain",
            &GrainUniforms {
                width,
                height,
                amount: 0.0,
                seed: 0.137,
                grain_size: 1.5,
                mono: 1,
                pad0: 0,
                pad1: 0,
            },
        );
        let u_lut = make_uniform_buf(
            &device,
            "u_lut",
            &LutUniforms {
                width,
                height,
                lut_size: 2,
                strength: 0.0,
                dom_min: [0.0; 4],
                dom_max: [1.0, 1.0, 1.0, 0.0],
            },
        );
        let optics_on = scene.comp.tonemap == 3
            || scene
                .shader_config
                .as_ref()
                .map(|s| s.enable_optics)
                .unwrap_or(false);
        let eff_exposure = scene.comp.exposure * 2.0f32.powf(scene.comp.exposure_ev);
        let u_tonemap = make_uniform_buf(
            &device,
            "u_tonemap",
            &TonemapPackUniforms {
                width,
                height,
                mode: scene.comp.tonemap,
                exposure: eff_exposure,
                is_linear: if scene.comp.linear_color { 1 } else { 0 },
                halation: if optics_on { 0.08 } else { 0.0 },
                ca_strength: if optics_on { 0.0016 } else { 0.0 },
                pad2: 0,
            },
        );
        let u_tonemap_pack_only = make_uniform_buf(
            &device,
            "u_tonemap_pack_only",
            &TonemapPackUniforms {
                width,
                height,
                mode: 0,
                exposure: 1.0,
                is_linear: 1,
                halation: 0.0,
                ca_strength: 0.0,
                pad2: 0,
            },
        );

        let bg_bh = bind_storage_pass(&device, &pipe_bh, "bg_bh", &u_bh, &[&hdr_a]);
        let bg_bh_b = bind_storage_pass(&device, &pipe_bh, "bg_bh_b", &u_bh, &[&hdr_b]);
        let bg_bloom_ext = [
            bind_storage_pass(&device, &pipe_extract, "bg_bloom_ext_a", &u_bloom_ext, &[&hdr_a, &bloom_a]),
            bind_storage_pass(&device, &pipe_extract, "bg_bloom_ext_b", &u_bloom_ext, &[&hdr_b, &bloom_a]),
        ];

        let mut bloom_mips = Vec::with_capacity(4);
        for (idx, &(mw, mh)) in bloom_mip_dims.iter().skip(1).enumerate() {
            let sz = (mw as u64) * (mh as u64) * 16;
            bloom_mips.push(make_storage(&format!("bloom_mip_{}", idx + 1), sz, wgpu::BufferUsages::empty()));
        }
        let mut _u_bloom_down = Vec::with_capacity(4);
        let mut bg_bloom_down = Vec::with_capacity(4);
        let mut _u_bloom_up = Vec::with_capacity(4);
        let mut bg_bloom_up = Vec::with_capacity(4);
        for lvl in 0..4 {
            let (sw, sh) = bloom_mip_dims[lvl];
            let (dw, dh) = bloom_mip_dims[lvl + 1];
            let src_b = if lvl == 0 { &bloom_a } else { &bloom_mips[lvl - 1] };
            let dst_b = &bloom_mips[lvl];
            let u_d = make_uniform_buf(
                &device,
                &format!("u_bloom_down_{lvl}"),
                &BloomMipUniforms { src_w: sw, src_h: sh, dst_w: dw, dst_h: dh },
            );
            bg_bloom_down.push(bind_storage_pass(
                &device,
                &pipe_bloom_down,
                &format!("bg_bloom_down_{lvl}"),
                &u_d,
                &[src_b, dst_b],
            ));
            _u_bloom_down.push(u_d);

            let u_u = make_uniform_buf(
                &device,
                &format!("u_bloom_up_{lvl}"),
                &BloomMipUniforms { src_w: dw, src_h: dh, dst_w: sw, dst_h: sh },
            );
            bg_bloom_up.push(bind_storage_pass(
                &device,
                &pipe_bloom_up,
                &format!("bg_bloom_up_{lvl}"),
                &u_u,
                &[dst_b, src_b],
            ));
            _u_bloom_up.push(u_u);
        }

        // Anisotropic horizontal streak pyramid on bloom mip[2] (1/8 -> 1/16 -> 1/32 -> 1/64 -> 1/8)
        let mut streak_mips = Vec::with_capacity(3);
        for (idx, &(mw, mh)) in streak_mip_dims.iter().skip(1).enumerate() {
            let sz = (mw as u64) * (mh as u64) * 16;
            streak_mips.push(make_storage(&format!("streak_mip_{}", idx + 1), sz, wgpu::BufferUsages::empty()));
        }
        let mut _u_streak_down = Vec::with_capacity(3);
        let mut bg_streak_down = Vec::with_capacity(3);
        let mut _u_streak_up = Vec::with_capacity(3);
        let mut bg_streak_up = Vec::with_capacity(3);
        let mip2_buf = &bloom_mips[1];
        for lvl in 0..3 {
            let (sw, sh) = streak_mip_dims[lvl];
            let (dw, dh) = streak_mip_dims[lvl + 1];
            let src_b = if lvl == 0 { mip2_buf } else { &streak_mips[lvl - 1] };
            let dst_b = &streak_mips[lvl];
            let u_d = make_uniform_buf(
                &device,
                &format!("u_streak_down_{lvl}"),
                &BloomMipUniforms { src_w: sw, src_h: sh, dst_w: dw, dst_h: dh },
            );
            bg_streak_down.push(bind_storage_pass(
                &device,
                &pipe_horiz_down,
                &format!("bg_streak_down_{lvl}"),
                &u_d,
                &[src_b, dst_b],
            ));
            _u_streak_down.push(u_d);

            let u_u = make_uniform_buf(
                &device,
                &format!("u_streak_up_{lvl}"),
                &BloomMipUniforms { src_w: dw, src_h: dh, dst_w: sw, dst_h: sh },
            );
            bg_streak_up.push(bind_storage_pass(
                &device,
                &pipe_horiz_up,
                &format!("bg_streak_up_{lvl}"),
                &u_u,
                &[dst_b, src_b],
            ));
            _u_streak_up.push(u_u);
        }

        let bg_bloom_add = [
            bind_storage_pass(&device, &pipe_add, "bg_bloom_add_ab", &u_bloom_add, &[&hdr_a, &bloom_a, &hdr_b]),
            bind_storage_pass(&device, &pipe_add, "bg_bloom_add_ba", &u_bloom_add, &[&hdr_b, &bloom_a, &hdr_a]),
        ];

        let bg_flare_ext = [
            bind_storage_pass(&device, &pipe_extract, "bg_flare_ext_a", &u_flare_ext, &[&hdr_a, &flare_a]),
            bind_storage_pass(&device, &pipe_extract, "bg_flare_ext_b", &u_flare_ext, &[&hdr_b, &flare_a]),
        ];
        let mut flare_mips = Vec::with_capacity(4);
        for (idx, &(mw, mh)) in flare_mip_dims.iter().skip(1).enumerate() {
            let sz = (mw as u64) * (mh as u64) * 16;
            flare_mips.push(make_storage(&format!("flare_mip_{}", idx + 1), sz, wgpu::BufferUsages::empty()));
        }
        let mut _u_flare_down = Vec::with_capacity(4);
        let mut bg_flare_down = Vec::with_capacity(4);
        let mut _u_flare_up = Vec::with_capacity(4);
        let mut bg_flare_up = Vec::with_capacity(4);
        for lvl in 0..4 {
            let (sw, sh) = flare_mip_dims[lvl];
            let (dw, dh) = flare_mip_dims[lvl + 1];
            let src_b = if lvl == 0 { &flare_a } else { &flare_mips[lvl - 1] };
            let dst_b = &flare_mips[lvl];
            let u_d = make_uniform_buf(
                &device,
                &format!("u_flare_down_{lvl}"),
                &BloomMipUniforms { src_w: sw, src_h: sh, dst_w: dw, dst_h: dh },
            );
            bg_flare_down.push(bind_storage_pass(
                &device,
                &pipe_horiz_down,
                &format!("bg_flare_down_{lvl}"),
                &u_d,
                &[src_b, dst_b],
            ));
            _u_flare_down.push(u_d);

            let u_u = make_uniform_buf(
                &device,
                &format!("u_flare_up_{lvl}"),
                &BloomMipUniforms { src_w: dw, src_h: dh, dst_w: sw, dst_h: sh },
            );
            bg_flare_up.push(bind_storage_pass(
                &device,
                &pipe_horiz_up,
                &format!("bg_flare_up_{lvl}"),
                &u_u,
                &[dst_b, src_b],
            ));
            _u_flare_up.push(u_u);
        }
        let bg_flare_add = [
            bind_storage_pass(&device, &pipe_add, "bg_flare_add_ab", &u_flare_add, &[&hdr_a, &flare_a, &hdr_b]),
            bind_storage_pass(&device, &pipe_add, "bg_flare_add_ba", &u_flare_add, &[&hdr_b, &flare_a, &hdr_a]),
        ];

        let bg_vignette = [
            bind_storage_pass(&device, &pipe_vignette, "bg_vig_ab", &u_vignette, &[&hdr_a, &hdr_b]),
            bind_storage_pass(&device, &pipe_vignette, "bg_vig_ba", &u_vignette, &[&hdr_b, &hdr_a]),
        ];
        let bg_grain = [
            bind_storage_pass(&device, &pipe_grain, "bg_grain_ab", &u_grain, &[&hdr_a, &hdr_b]),
            bind_storage_pass(&device, &pipe_grain, "bg_grain_ba", &u_grain, &[&hdr_b, &hdr_a]),
        ];

        let mut lut_meta = None;
        let mut bg_lut = None;
        if let Some(ref lcfg) = scene.post_fx.lut {
            let lp = {
                let raw = Path::new(&lcfg.src);
                if raw.is_absolute() { raw.to_path_buf() } else { Path::new(&scene.base_dir).join(raw) }
            };
            if lp.exists() {
                if let Ok(parsed_lut) = parse_cube_lut(&lp) {
                    let lut_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("lut3d_table"),
                        contents: bytemuck::cast_slice(&parsed_lut.table_rgba),
                        usage: wgpu::BufferUsages::STORAGE,
                    });
                    bg_lut = Some([
                        bind_storage_pass(&device, &pipe_lut, "bg_lut_ab", &u_lut, &[&hdr_a, &lut_buf, &hdr_b]),
                        bind_storage_pass(&device, &pipe_lut, "bg_lut_ba", &u_lut, &[&hdr_b, &lut_buf, &hdr_a]),
                    ]);
                    lut_meta = Some(parsed_lut);
                }
            }
        }

        let bg_tm_display = [
            bind_storage_pass(&device, &pipe_tonemap_display, "bg_tm_disp_ab", &u_tonemap, &[&hdr_a, &hdr_b]),
            bind_storage_pass(&device, &pipe_tonemap_display, "bg_tm_disp_ba", &u_tonemap, &[&hdr_b, &hdr_a]),
        ];
        let bg_tonemap = [
            bind_storage_pass(&device, &pipe_tonemap, "bg_tm_a", &u_tonemap, &[&hdr_a, &pack_out]),
            bind_storage_pass(&device, &pipe_tonemap, "bg_tm_b", &u_tonemap, &[&hdr_b, &pack_out]),
        ];
        let bg_tonemap_pack_only = [
            bind_storage_pass(&device, &pipe_tonemap, "bg_tmpk_a", &u_tonemap_pack_only, &[&hdr_a, &pack_out]),
            bind_storage_pass(&device, &pipe_tonemap, "bg_tmpk_b", &u_tonemap_pack_only, &[&hdr_b, &pack_out]),
        ];

        let particles = scene.particles.clone().map(|pcfg| {
            ParticleSystem::new(&device, width, height, scene.comp.seed, pcfg, &hdr_a)
        });

        let (pipe_accum, pipe_resolve, u_accum, bg_accum, bg_resolve) =
            if scene.comp.motion_blur_samples > 1 {
                let p_acc = create_compute_pipeline(&device, "motion_accum", MOTION_ACCUM_WGSL);
                let p_res = create_compute_pipeline(&device, "motion_resolve", MOTION_RESOLVE_WGSL);
                let make_accum_tex = |label: &str| {
                    device.create_texture(&wgpu::TextureDescriptor {
                        label: Some(label),
                        size: wgpu::Extent3d {
                            width,
                            height,
                            depth_or_array_layers: 1,
                        },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: wgpu::TextureFormat::Rgba16Float,
                        usage: wgpu::TextureUsages::TEXTURE_BINDING
                            | wgpu::TextureUsages::STORAGE_BINDING,
                        view_formats: &[],
                    })
                };
                let tex_a = make_accum_tex("mb_accum_a");
                let tex_b = make_accum_tex("mb_accum_b");
                let view_a = tex_a.create_view(&wgpu::TextureViewDescriptor::default());
                let view_b = tex_b.create_view(&wgpu::TextureViewDescriptor::default());
                let u_acc = make_uniform_buf(
                    &device,
                    "u_motion_accum",
                    &MotionAccumUniforms {
                        width,
                        height,
                        clear_prev: 1,
                        inv_n: 1.0 / (scene.comp.motion_blur_samples as f32),
                    },
                );
                let mk_acc_bg = |label: &str, prev: &wgpu::TextureView, next: &wgpu::TextureView| {
                    device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some(label),
                        layout: &p_acc.get_bind_group_layout(0),
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: u_acc.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: hdr_a.as_entire_binding() },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: wgpu::BindingResource::TextureView(prev),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: wgpu::BindingResource::TextureView(next),
                            },
                        ],
                    })
                };
                let mk_res_bg = |label: &str, tex_v: &wgpu::TextureView| {
                    device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some(label),
                        layout: &p_res.get_bind_group_layout(0),
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: u_acc.as_entire_binding() },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: wgpu::BindingResource::TextureView(tex_v),
                            },
                            wgpu::BindGroupEntry { binding: 2, resource: hdr_a.as_entire_binding() },
                        ],
                    })
                };
                let bg_a = [
                    mk_acc_bg("bg_macc_ba", &view_b, &view_a),
                    mk_acc_bg("bg_macc_ab", &view_a, &view_b),
                ];
                let bg_r = [
                    mk_res_bg("bg_mres_a", &view_a),
                    mk_res_bg("bg_mres_b", &view_b),
                ];
                (
                    Some(p_acc),
                    Some(p_res),
                    Some(u_acc),
                    Some(bg_a),
                    Some(bg_r),
                )
            } else {
                (None, None, None, None, None)
            };

        let bg_clear_bytes = if scene.black_hole.is_none() || !scene.composite_layers.is_empty() {
            let bg_rgba = if scene.comp.bg.eq_ignore_ascii_case("transparent") {
                [0.0f32; 4]
            } else {
                parse_hex_rgba_f32(&scene.comp.bg)
            };
            let px_bytes: [u8; 16] = *bytemuck::cast_ref(&bg_rgba);
            px_bytes.repeat((width as usize) * (height as usize))
        } else {
            Vec::new()
        };

        let compositor = if !scene.composite_layers.is_empty() {
            Some(GpuCompositor::new(&device, width, height, &hdr_b, &hdr_a))
        } else {
            None
        };

        let engine = Self {
            device,
            queue,
            adapter_name,
            scene,
            width,
            height,
            mrt_spec,
            render_scale,
            active_shader_wgsl,
            mrt_runner: None,
            bloom_w,
            bloom_h,
            bloom_mip_dims,
            bloom_has_streak,
            streak_mip_dims,
            flare_w,
            flare_h,
            flare_mip_dims,
            pack_bytes,
            pipe_bh,
            pipe_extract,
            pipe_bloom_down,
            pipe_bloom_up,
            pipe_horiz_down,
            pipe_horiz_up,
            pipe_add,
            pipe_vignette,
            pipe_grain,
            pipe_lut,
            pipe_overlay,
            pipe_tonemap_display,
            pipe_tonemap,
            hdr_a,
            hdr_b,
            pack_out,
            staging,
            staging_state: [
                Arc::new(AtomicU8::new(0)),
                Arc::new(AtomicU8::new(0)),
                Arc::new(AtomicU8::new(0)),
            ],
            bg_clear_bytes,
            u_bh,
            u_bloom_ext,
            u_bloom_add,
            u_flare_ext,
            u_flare_add,
            _u_vignette: u_vignette,
            u_grain,
            u_lut,
            _u_tonemap: u_tonemap,
            _u_tonemap_pack_only: u_tonemap_pack_only,
            _u_bloom_down,
            _u_bloom_up,
            _bloom_mips: bloom_mips,
            _u_streak_down,
            _u_streak_up,
            _streak_mips: streak_mips,
            _u_flare_down,
            _u_flare_up,
            _flare_mips: flare_mips,
            bg_bh,
            bg_bh_b,
            bg_bloom_ext,
            bg_bloom_down,
            bg_bloom_up,
            bg_streak_down,
            bg_streak_up,
            bg_bloom_add,
            bg_flare_ext,
            bg_flare_down,
            bg_flare_up,
            bg_flare_add,
            bg_vignette,
            bg_grain,
            bg_lut,
            lut_meta,
            bg_tm_display,
            bg_tonemap,
            bg_tonemap_pack_only,
            font_cache: FontCache::new(),
            overlay_cache: HashMap::new(),
            compositor,
            particles,
            pipe_accum,
            pipe_resolve,
            u_accum,
            bg_accum,
            bg_resolve,
        };
        engine.write_static_post_uniforms();
        engine
    }

    fn write_static_post_uniforms(&self) {
        let w = self.width;
        let h = self.height;

        if let Some(ref b) = self.scene.post_fx.hdr_bloom {
            self.queue.write_buffer(
                &self.u_bloom_ext,
                0,
                bytes_of(&BloomUniforms {
                    src_w: w,
                    src_h: h,
                    dst_w: self.bloom_w,
                    dst_h: self.bloom_h,
                    threshold: b.threshold,
                    pad0: 0.0,
                    pad1: 0.0,
                    pad2: 0.0,
                    tint: b.tint,
                }),
            );
        }

        if let Some(ref f) = self.scene.post_fx.anamorphic_flare {
            self.queue.write_buffer(
                &self.u_flare_ext,
                0,
                bytes_of(&BloomUniforms {
                    src_w: w,
                    src_h: h,
                    dst_w: self.flare_w,
                    dst_h: self.flare_h,
                    threshold: f.threshold,
                    pad0: 0.0,
                    pad1: 0.0,
                    pad2: 0.0,
                    tint: f.tint,
                }),
            );
        }
    }

    fn write_primary_uniforms(&self, t: f32) -> (f32, [f32; 3], [f32; 3], [f32; 3], [f32; 3], f32) {
        self.write_primary_uniforms_generic(t, true)
    }

    fn write_primary_uniforms_generic(
        &self,
        t: f32,
        clear_hdr_a_if_empty: bool,
    ) -> (f32, [f32; 3], [f32; 3], [f32; 3], [f32; 3], f32) {
        let cam_preset = self
            .scene
            .shader_config
            .as_ref()
            .map(|s| s.camera_preset)
            .unwrap_or(ShaderCameraPreset::Default);
        let cam = compute_camera_basis_for_preset(
            self.scene.black_hole.as_ref(),
            self.scene.camera.as_ref(),
            cam_preset,
            t,
        );
        if self.scene.black_hole.is_some()
            || self.scene.shader_config.is_some()
            || !self.scene.composite_layers.is_empty()
        {
            let mut bh_val = self.scene.black_hole.clone().unwrap_or_default();
            if self.scene.black_hole.is_none() {
                if let Some(ref scfg) = self.scene.shader_config {
                    bh_val.exposure = scfg.exposure;
                }
            }
            let mass = bh_val.mass.eval(t);
            let tilt_rad = (90.0 - bh_val.disk_tilt.eval(t)).to_radians();
            let cam_dist = bh_val.cam_dist.eval(t).max(cam.6);
            let cam_orbit = bh_val.cam_orbit.eval(t).to_radians();

            self.queue.write_buffer(
                &self.u_bh,
                0,
                bytes_of(&BhUniforms {
                    width: self.width,
                    height: self.height,
                    steps: bh_val.steps,
                    bg_mode: bh_val.bg_mode,
                    time: t,
                    mass,
                    spin: bh_val.spin,
                    disk_inner: bh_val.disk_inner,
                    disk_outer: bh_val.disk_outer,
                    tilt_rad,
                    cam_dist,
                    cam_orbit,
                    exposure: bh_val.exposure,
                    rotation_speed: bh_val.rotation_speed,
                    accretion_temp: bh_val.accretion_temp,
                    doppler: if bh_val.doppler { 1 } else { 0 },
                    cam_pos: [cam.1[0], cam.1[1], cam.1[2], cam.5],
                    cam_fwd: [cam.2[0], cam.2[1], cam.2[2], 0.0],
                    cam_right: [cam.3[0], cam.3[1], cam.3[2], 0.0],
                    cam_up: [cam.4[0], cam.4[1], cam.4[2], 0.0],
                }),
            );
        } else if clear_hdr_a_if_empty {
            self.queue.write_buffer(&self.hdr_a, 0, &self.bg_clear_bytes);
        }
        (cam.0, cam.1, cam.2, cam.3, cam.4, cam.5)
    }

    fn write_post_uniforms(&self, t: f32) {

        if let Some(ref b) = self.scene.post_fx.hdr_bloom {
            self.queue.write_buffer(
                &self.u_bloom_add,
                0,
                bytes_of(&AddUniforms {
                    src_w: self.width,
                    src_h: self.height,
                    bloom_w: self.bloom_w,
                    bloom_h: self.bloom_h,
                    intensity: b.intensity.eval(t),
                    pad0: 0.0,
                    pad1: 0.0,
                    pad2: 0.0,
                }),
            );
        }

        if let Some(ref f) = self.scene.post_fx.anamorphic_flare {
            self.queue.write_buffer(
                &self.u_flare_add,
                0,
                bytes_of(&AddUniforms {
                    src_w: self.width,
                    src_h: self.height,
                    bloom_w: self.flare_w,
                    bloom_h: self.flare_h,
                    intensity: f.intensity.eval(t),
                    pad0: 0.0,
                    pad1: 0.0,
                    pad2: 0.0,
                }),
            );
        }

        if let Some(ref g) = self.scene.post_fx.film_grain {
            let frame_idx = (t * self.scene.comp.fps.max(1.0)).round() as u64;
            let k = seed_key(self.scene.comp.seed, &g.layer_id, frame_idx);
            let seed = ((k % 10000) as f32) * 0.137 + 0.137;
            self.queue.write_buffer(
                &self.u_grain,
                0,
                bytes_of(&GrainUniforms {
                    width: self.width,
                    height: self.height,
                    amount: g.amount,
                    seed,
                    grain_size: g.size,
                    mono: if g.monochrome { 1 } else { 0 },
                    pad0: 0,
                    pad1: 0,
                }),
            );
        }

        if let (Some(ref lcfg), Some(ref lmeta)) = (&self.scene.post_fx.lut, &self.lut_meta) {
            self.queue.write_buffer(
                &self.u_lut,
                0,
                bytes_of(&LutUniforms {
                    width: self.width,
                    height: self.height,
                    lut_size: lmeta.size,
                    strength: lcfg.strength.eval(t),
                    dom_min: lmeta.dom_min,
                    dom_max: lmeta.dom_max,
                }),
            );
        }
    }

    fn prepare_overlay(&mut self, ov: RasterizedOverlay, opacity: f32) -> (String, u32, u32) {
        let rw = ov.rect_w;
        let rh = ov.rect_h;
        let uni = OverlayUniforms {
            dst_w: self.width,
            dst_h: self.height,
            src_w: ov.src_w,
            src_h: ov.src_h,
            rect_x: ov.rect_x,
            rect_y: ov.rect_y,
            rect_w: rw,
            rect_h: rh,
            opacity,
            pad0: 0.0,
            pad1: 0.0,
            pad2: 0.0,
        };
        if let Some(entry) = self.overlay_cache.get(&ov.cache_key) {
            self.queue.write_buffer(&entry.u_buf, 0, bytes_of(&uni));
            return (ov.cache_key, rw, rh);
        }
        let src_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("overlay_src_u8"),
            contents: &ov.rgba_u8,
            usage: wgpu::BufferUsages::STORAGE,
        });
        let u_buf = make_uniform_buf(&self.device, "u_overlay", &uni);
        let bg_ab = [
            bind_storage_pass(&self.device, &self.pipe_overlay, "bg_ov_a", &u_buf, &[&src_buf, &self.hdr_a]),
            bind_storage_pass(&self.device, &self.pipe_overlay, "bg_ov_b", &u_buf, &[&src_buf, &self.hdr_b]),
        ];
        if self.overlay_cache.len() >= 64 {
            self.overlay_cache.clear();
        }
        self.overlay_cache.insert(
            ov.cache_key.clone(),
            CachedOverlayGpu { src_buf, u_buf, bg_ab },
        );
        (ov.cache_key, rw, rh)
    }

    pub fn frame_bytes(&self) -> usize {
        self.pack_bytes as usize
    }

    fn render_primary_subframe(&mut self, sub_t: f32, frame_t: f32, enc: &mut wgpu::CommandEncoder) {
        let (horizon_r, cam_pos, cam_fwd, cam_right, cam_up, fov_tan) =
            self.write_primary_uniforms(sub_t);
        let gx_full = self.width.div_ceil(8);
        let gy_full = self.height.div_ceil(8);

        if self.scene.black_hole.is_some() || self.scene.shader_config.is_some() {
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("kine_bh_pass"),
                timestamp_writes: None,
            });
            cp.set_pipeline(&self.pipe_bh);
            cp.set_bind_group(0, &self.bg_bh, &[]);
            cp.dispatch_workgroups(gx_full, gy_full, 1);
        }

        if let Some(ref mut psys) = self.particles {
            psys.step_and_render(
                &self.device,
                &self.queue,
                enc,
                self.scene.comp.fps,
                frame_t,
                sub_t - frame_t,
                horizon_r,
                cam_pos,
                cam_fwd,
                cam_right,
                cam_up,
                fov_tan,
            );
        }
    }

    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    pub fn pack_out_buffer(&self) -> &wgpu::Buffer {
        &self.pack_out
    }

    pub fn render_mrt_frame(
        &mut self,
        t: f32,
        bit_depth_10: bool,
        bg_out: &mut Vec<u8>,
        subj_out: &mut Vec<u8>,
        emit_out: &mut Vec<u8>,
    ) -> Result<(), String> {
        if !self.mrt_spec.supported {
            return Err("Active shader does not export 3-target @fragment fn fs_mrt".to_string());
        }
        if self.mrt_runner.is_none() {
            let runner = MrtRunner::new(
                &self.device,
                &self.active_shader_wgsl,
                &self.u_bh,
                self.width,
                self.height,
                &self.scene,
            );
            self.mrt_runner = Some(runner);
        }

        let _ = self.write_primary_uniforms(t);
        let runner = self.mrt_runner.as_ref().unwrap();
        let gx_full = self.width.div_ceil(8);
        let gy_full = self.height.div_ceil(8);
        let read_bytes = (self.width as u64) * (self.height as u64) * if bit_depth_10 { 8 } else { 4 };

        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("mrt_frame_enc"),
        });

        {
            fn mk_att<'a>(view: &'a wgpu::TextureView) -> Option<wgpu::RenderPassColorAttachment<'a>> {
                Some(wgpu::RenderPassColorAttachment {
                    view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })
            }
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("kine_mrt_render_pass"),
                color_attachments: &[
                    mk_att(&runner.view_bg),
                    mk_att(&runner.view_subj),
                    mk_att(&runner.view_emit),
                ],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rp.set_pipeline(&runner.render_pipe);
            rp.set_bind_group(0, &runner.bh_bg, &[]);
            rp.draw(0..3, 0..1);
        }

        {
            let (pipe, b_bg, b_subj, b_emit) = if bit_depth_10 {
                (
                    &runner.pack_pipe_u10,
                    &runner.bg_pack_bg_u10,
                    &runner.bg_pack_subj_u10,
                    &runner.bg_pack_emit_u10,
                )
            } else {
                (
                    &runner.pack_pipe_u8,
                    &runner.bg_pack_bg_u8,
                    &runner.bg_pack_subj_u8,
                    &runner.bg_pack_emit_u8,
                )
            };
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("kine_mrt_pack_pass"),
                timestamp_writes: None,
            });
            cp.set_pipeline(pipe);
            cp.set_bind_group(0, b_bg, &[]);
            cp.dispatch_workgroups(gx_full, gy_full, 1);
            cp.set_bind_group(0, b_subj, &[]);
            cp.dispatch_workgroups(gx_full, gy_full, 1);
            cp.set_bind_group(0, b_emit, &[]);
            cp.dispatch_workgroups(gx_full, gy_full, 1);
        }

        enc.copy_buffer_to_buffer(&runner.pack_out_bg, 0, &runner.staging_bg, 0, read_bytes);
        enc.copy_buffer_to_buffer(&runner.pack_out_subj, 0, &runner.staging_subj, 0, read_bytes);
        enc.copy_buffer_to_buffer(&runner.pack_out_emit, 0, &runner.staging_emit, 0, read_bytes);
        self.queue.submit(Some(enc.finish()));

        let f_bg = Arc::new(AtomicU8::new(0));
        let f_subj = Arc::new(AtomicU8::new(0));
        let f_emit = Arc::new(AtomicU8::new(0));
        for (stg, flag) in [
            (&runner.staging_bg, f_bg.clone()),
            (&runner.staging_subj, f_subj.clone()),
            (&runner.staging_emit, f_emit.clone()),
        ] {
            stg.slice(0..read_bytes).map_async(wgpu::MapMode::Read, move |res| {
                flag.store(if res.is_ok() { 1 } else { 2 }, Ordering::Release);
            });
        }

        loop {
            let s0 = f_bg.load(Ordering::Acquire);
            let s1 = f_subj.load(Ordering::Acquire);
            let s2 = f_emit.load(Ordering::Acquire);
            if s0 == 2 || s1 == 2 || s2 == 2 {
                return Err("GPU staging buffer map_async failed during MRT readback".to_string());
            }
            if s0 == 1 && s1 == 1 && s2 == 1 {
                break;
            }
            self.device.poll(wgpu::Maintain::Wait);
        }

        for (stg, dst) in [
            (&runner.staging_bg, bg_out),
            (&runner.staging_subj, subj_out),
            (&runner.staging_emit, emit_out),
        ] {
            {
                let view = stg.slice(0..read_bytes).get_mapped_range();
                dst.resize(view.len(), 0);
                dst.copy_from_slice(&view);
            }
            stg.unmap();
        }
        Ok(())
    }

    pub fn submit_frame(&mut self, slot: usize, t: f32) {
        let mut enc = self.encode_frame(t);
        enc.copy_buffer_to_buffer(&self.pack_out, 0, &self.staging[slot], 0, self.pack_bytes);
        self.queue.submit(Some(enc.finish()));

        self.staging_state[slot].store(0, Ordering::Release);
        let state_flag = self.staging_state[slot].clone();
        self.staging[slot]
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |res| {
                state_flag.store(if res.is_ok() { 1 } else { 2 }, Ordering::Release);
            });
        // Progress GPU queue & pending readbacks non-blockingly while queuing next slot
        self.device.poll(wgpu::Maintain::Poll);
    }

    pub fn submit_preview_frame<F>(&mut self, t: f32, blit_into_surface: F)
    where
        F: FnOnce(&wgpu::Device, &wgpu::Queue, &mut wgpu::CommandEncoder, &wgpu::Buffer),
    {
        let mut enc = self.encode_frame(t);
        blit_into_surface(&self.device, &self.queue, &mut enc, &self.pack_out);
        self.queue.submit(Some(enc.finish()));
    }

    fn encode_frame(&mut self, t: f32) -> wgpu::CommandEncoder {
        let mb_samples = self.scene.comp.motion_blur_samples.max(1);
        let gx_full = self.width.div_ceil(8);
        let gy_full = self.height.div_ceil(8);
        let gx_bloom = self.bloom_w.div_ceil(8);
        let gy_bloom = self.bloom_h.div_ceil(8);
        let gx_flare = self.flare_w.div_ceil(8);
        let gy_flare = self.flare_h.div_ceil(8);

        if mb_samples > 1 && self.pipe_accum.is_some() {
            let fps = self.scene.comp.fps.max(1.0);
            let half_win = (1.0 / fps) * 0.5 * (self.scene.comp.shutter_angle.clamp(0.0, 720.0) / 360.0);
            let inv_n = 1.0 / (mb_samples as f32);
            for s in 0..mb_samples {
                let frac = ((s as f32) + 0.5) / (mb_samples as f32);
                let sub_t = t - half_win + frac * (2.0 * half_win);
                if let Some(ref u_acc) = self.u_accum {
                    self.queue.write_buffer(
                        u_acc,
                        0,
                        bytes_of(&MotionAccumUniforms {
                            width: self.width,
                            height: self.height,
                            clear_prev: if s == 0 { 1 } else { 0 },
                            inv_n,
                        }),
                    );
                }
                let mut sub_enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("kine_mb_subframe"),
                });
                self.render_primary_subframe(sub_t, t, &mut sub_enc);
                if let (Some(ref p_acc), Some(ref bg_acc)) = (&self.pipe_accum, &self.bg_accum) {
                    let mut cp = sub_enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("kine_mb_accum"),
                        timestamp_writes: None,
                    });
                    cp.set_pipeline(p_acc);
                    cp.set_bind_group(0, &bg_acc[(s as usize) % 2], &[]);
                    cp.dispatch_workgroups(gx_full, gy_full, 1);
                }
                self.queue.submit(Some(sub_enc.finish()));
            }
        }

        self.write_post_uniforms(t);

        // Rasterize/fetch cached text and SVG overlays
        let mut active_overlays: Vec<(String, u32, u32)> = Vec::new();
        let text_layers = self.scene.text_layers.clone();
        for tm in &text_layers {
            if let Ok(ov) = rasterize_text_layer(tm, t, self.render_scale, &mut self.font_cache) {
                active_overlays.push(self.prepare_overlay(ov, 1.0));
            }
        }
        let svg_layers = self.scene.svg_layers.clone();
        let base_dir = Path::new(&self.scene.base_dir).to_path_buf();
        for sm in &svg_layers {
            let op = sm.opacity.eval(t).clamp(0.0, 1.0);
            if op <= 1e-4 {
                continue;
            }
            if let Ok(ov) = rasterize_svg_layer(sm, &base_dir, t, self.render_scale) {
                active_overlays.push(self.prepare_overlay(ov, op));
            }
        }

        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("kine_frame_enc"),
        });

        let mut prepared_comp_layers: Vec<(usize, CompositeLayer, Option<(String, CompositeUniforms)>)> = Vec::new();
        let mut prepared_by_id = HashMap::new();
        let mut has_display_layers = false;
        let audio_track = self.scene.audio_track.as_ref();
        let audio_offset = self.scene.audio.as_ref().map(|a| a.offset).unwrap_or(0.0);

        if !self.scene.composite_layers.is_empty() && self.compositor.is_some() {
            if !self.bg_clear_bytes.is_empty() {
                self.queue.write_buffer(&self.hdr_a, 0, &self.bg_clear_bytes);
            }
            let layers = self.scene.composite_layers.clone();
            for (slot_idx, cl) in layers.into_iter().enumerate() {
                if cl.visible
                    && cl.space == CompositeSpace::Display
                    && matches!(
                        cl.layer,
                        Layer::Rect { .. }
                            | Layer::Text { .. }
                            | Layer::Svg { .. }
                            | Layer::Image { .. }
                            | Layer::Video { .. }
                    )
                {
                    has_display_layers = true;
                }
                let prep = match &cl.layer {
                    Layer::Shader { .. } => {
                        let _ = self.write_primary_uniforms_generic(t, false);
                        None
                    }
                    Layer::Rect { .. }
                    | Layer::Text { .. }
                    | Layer::Svg { .. }
                    | Layer::Image { .. }
                    | Layer::Video { .. } => {
                        let res = match self.compositor.as_mut().unwrap().prepare_vector_layer(
                            &self.device,
                            &self.queue,
                            &base_dir,
                            &cl,
                            t,
                            self.scene.comp.design_w,
                            self.scene.comp.design_h,
                            self.width,
                            self.height,
                            audio_track,
                            audio_offset,
                        ) {
                            Ok(opt) => opt,
                            Err(err) => {
                                eprintln!("[kine-rs] Media layer '{}' error: {err}", cl.id);
                                None
                            }
                        };
                        if let Some((ref k, ref u)) = res {
                            prepared_by_id.insert(cl.id.clone(), (k.clone(), *u));
                        }
                        res
                    }
                };
                prepared_comp_layers.push((slot_idx, cl, prep));
            }

            let mut comp = self.compositor.take().unwrap();
            for (slot_idx, cl, prep) in &prepared_comp_layers {
                if !cl.visible {
                    continue;
                }
                match &cl.layer {
                    Layer::Shader { .. } => {
                        if t >= cl.in_time && cl.out_time.map(|e| t <= e).unwrap_or(true) {
                            {
                                let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                                    label: Some("kine_shader_layer"),
                                    timestamp_writes: None,
                                });
                                cp.set_pipeline(&self.pipe_bh);
                                cp.set_bind_group(0, &self.bg_bh_b, &[]);
                                cp.dispatch_workgroups(gx_full, gy_full, 1);
                            }
                            comp.copy_hdr_buf_to_shader_tex(&mut enc, self.width, self.height);
                            comp.composite_shader_tex(
                                &self.device,
                                &self.queue,
                                &mut enc,
                                &self.hdr_a,
                                self.width,
                                self.height,
                                self.scene.comp.design_w,
                                self.scene.comp.design_h,
                                cl,
                                t,
                                *slot_idx,
                                audio_track,
                                audio_offset,
                            );
                        }
                    }
                    Layer::Image { .. } | Layer::Video { .. } if cl.space == CompositeSpace::Hdr => {
                        if let Some((key, uni)) = prep {
                            let matte_ref = cl.matte.as_ref().and_then(|(tgt, mode)| {
                                prepared_by_id
                                    .get(tgt)
                                    .map(|(mk, mu)| (mk.as_str(), *mode, mu))
                            });
                            comp.record_vector_composite(
                                &self.device,
                                &self.queue,
                                &mut enc,
                                &self.hdr_a,
                                self.width,
                                self.height,
                                *slot_idx,
                                key,
                                *uni,
                                matte_ref,
                            );
                        }
                    }
                    _ => {}
                }
            }
            self.compositor = Some(comp);
        } else if mb_samples > 1 && self.pipe_resolve.is_some() {
            if let (Some(ref p_res), Some(ref bg_res)) = (&self.pipe_resolve, &self.bg_resolve) {
                let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("kine_mb_resolve"),
                    timestamp_writes: None,
                });
                cp.set_pipeline(p_res);
                cp.set_bind_group(0, &bg_res[((mb_samples - 1) as usize) % 2], &[]);
                cp.dispatch_workgroups(gx_full, gy_full, 1);
            }
        } else {
            self.render_primary_subframe(t, t, &mut enc);
        }

        let mut cur_is_a = true;
        {
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("kine_post_bloom"),
                timestamp_writes: None,
            });

            if self.scene.post_fx.hdr_bloom.is_some() {
                let s = if cur_is_a { 0 } else { 1 };
                cp.set_pipeline(&self.pipe_extract);
                cp.set_bind_group(0, &self.bg_bloom_ext[s], &[]);
                cp.dispatch_workgroups(gx_bloom, gy_bloom, 1);

                cp.set_pipeline(&self.pipe_bloom_down);
                for lvl in 0..4 {
                    let (dw, dh) = self.bloom_mip_dims[lvl + 1];
                    cp.set_bind_group(0, &self.bg_bloom_down[lvl], &[]);
                    cp.dispatch_workgroups(dw.div_ceil(8), dh.div_ceil(8), 1);
                }

                if self.bloom_has_streak {
                    cp.set_pipeline(&self.pipe_horiz_down);
                    for lvl in 0..3 {
                        let (dw, dh) = self.streak_mip_dims[lvl + 1];
                        cp.set_bind_group(0, &self.bg_streak_down[lvl], &[]);
                        cp.dispatch_workgroups(dw.div_ceil(8), dh.div_ceil(8), 1);
                    }
                    cp.set_pipeline(&self.pipe_horiz_up);
                    for lvl in (0..3).rev() {
                        let (dw, dh) = self.streak_mip_dims[lvl];
                        cp.set_bind_group(0, &self.bg_streak_up[lvl], &[]);
                        cp.dispatch_workgroups(dw.div_ceil(8), dh.div_ceil(8), 1);
                    }
                }

                cp.set_pipeline(&self.pipe_bloom_up);
                for lvl in (0..4).rev() {
                    let (dw, dh) = self.bloom_mip_dims[lvl];
                    cp.set_bind_group(0, &self.bg_bloom_up[lvl], &[]);
                    cp.dispatch_workgroups(dw.div_ceil(8), dh.div_ceil(8), 1);
                }

                cp.set_pipeline(&self.pipe_add);
                cp.set_bind_group(0, &self.bg_bloom_add[s], &[]);
                cp.dispatch_workgroups(gx_full, gy_full, 1);
                cur_is_a = !cur_is_a;
            }

            if self.scene.post_fx.anamorphic_flare.is_some() {
                let s = if cur_is_a { 0 } else { 1 };
                cp.set_pipeline(&self.pipe_extract);
                cp.set_bind_group(0, &self.bg_flare_ext[s], &[]);
                cp.dispatch_workgroups(gx_flare, gy_flare, 1);

                cp.set_pipeline(&self.pipe_horiz_down);
                for lvl in 0..4 {
                    let (dw, dh) = self.flare_mip_dims[lvl + 1];
                    cp.set_bind_group(0, &self.bg_flare_down[lvl], &[]);
                    cp.dispatch_workgroups(dw.div_ceil(8), dh.div_ceil(8), 1);
                }

                cp.set_pipeline(&self.pipe_horiz_up);
                for lvl in (0..4).rev() {
                    let (dw, dh) = self.flare_mip_dims[lvl];
                    cp.set_bind_group(0, &self.bg_flare_up[lvl], &[]);
                    cp.dispatch_workgroups(dw.div_ceil(8), dh.div_ceil(8), 1);
                }

                cp.set_pipeline(&self.pipe_add);
                cp.set_bind_group(0, &self.bg_flare_add[s], &[]);
                cp.dispatch_workgroups(gx_full, gy_full, 1);
                cur_is_a = !cur_is_a;
            }
        }

        // Composite 2D HDR-space vector/text layers (space="hdr") AFTER background bloom/flare
        if !prepared_comp_layers.is_empty() && self.compositor.is_some() {
            let dst_hdr = if cur_is_a { &self.hdr_a } else { &self.hdr_b };
            let mut comp = self.compositor.take().unwrap();
            for (slot_idx, cl, prep) in &prepared_comp_layers {
                if !cl.visible {
                    continue;
                }
                if matches!(cl.layer, Layer::Rect { .. } | Layer::Text { .. } | Layer::Svg { .. }) {
                    if cl.space == CompositeSpace::Display {
                        continue;
                    }
                    if let Some((key, uni)) = prep {
                        let matte_ref = cl.matte.as_ref().and_then(|(tgt, mode)| {
                            prepared_by_id
                                .get(tgt)
                                .map(|(mk, mu)| (mk.as_str(), *mode, mu))
                        });
                        comp.record_vector_composite(
                            &self.device,
                            &self.queue,
                            &mut enc,
                            dst_hdr,
                            self.width,
                            self.height,
                            *slot_idx,
                            key,
                            *uni,
                            matte_ref,
                        );
                    }
                }
            }
            self.compositor = Some(comp);
        }

        {
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("kine_post_grade"),
                timestamp_writes: None,
            });

            if self.scene.post_fx.vignette.is_some() {
                let s = if cur_is_a { 0 } else { 1 };
                cp.set_pipeline(&self.pipe_vignette);
                cp.set_bind_group(0, &self.bg_vignette[s], &[]);
                cp.dispatch_workgroups(gx_full, gy_full, 1);
                cur_is_a = !cur_is_a;
            }

            if self.scene.post_fx.film_grain.is_some() {
                let s = if cur_is_a { 0 } else { 1 };
                cp.set_pipeline(&self.pipe_grain);
                cp.set_bind_group(0, &self.bg_grain[s], &[]);
                cp.dispatch_workgroups(gx_full, gy_full, 1);
                cur_is_a = !cur_is_a;
            }

            if let Some(ref bg_lut) = self.bg_lut {
                let s = if cur_is_a { 0 } else { 1 };
                cp.set_pipeline(&self.pipe_lut);
                cp.set_bind_group(0, &bg_lut[s], &[]);
                cp.dispatch_workgroups(gx_full, gy_full, 1);
                cur_is_a = !cur_is_a;
            }

            // Composite cached legacy text / SVG overlays
            let ov_idx = if cur_is_a { 0 } else { 1 };
            for (key, rw, rh) in &active_overlays {
                if let Some(entry) = self.overlay_cache.get(key) {
                    cp.set_pipeline(&self.pipe_overlay);
                    cp.set_bind_group(0, &entry.bg_ab[ov_idx], &[]);
                    cp.dispatch_workgroups(rw.div_ceil(8), rh.div_ceil(8), 1);
                }
            }

            if has_display_layers {
                cp.set_pipeline(&self.pipe_tonemap_display);
                cp.set_bind_group(0, &self.bg_tm_display[ov_idx], &[]);
                cp.dispatch_workgroups(gx_full, gy_full, 1);
                cur_is_a = !cur_is_a;
            } else {
                cp.set_pipeline(&self.pipe_tonemap);
                cp.set_bind_group(0, &self.bg_tonemap[ov_idx], &[]);
                cp.dispatch_workgroups(gx_full, gy_full, 1);
            }
        }

        if has_display_layers && self.compositor.is_some() {
            let dst_hdr = if cur_is_a { &self.hdr_a } else { &self.hdr_b };
            let mut comp = self.compositor.take().unwrap();
            for (slot_idx, cl, prep) in prepared_comp_layers {
                if !cl.visible || cl.space != CompositeSpace::Display {
                    continue;
                }
                if matches!(
                    cl.layer,
                    Layer::Rect { .. }
                        | Layer::Text { .. }
                        | Layer::Svg { .. }
                        | Layer::Image { .. }
                        | Layer::Video { .. }
                ) {
                    if let Some((key, uni)) = prep {
                        let matte_ref = cl.matte.as_ref().and_then(|(tgt, mode)| {
                            prepared_by_id
                                .get(tgt)
                                .map(|(mk, mu)| (mk.as_str(), *mode, mu))
                        });
                        comp.record_vector_composite(
                            &self.device,
                            &self.queue,
                            &mut enc,
                            dst_hdr,
                            self.width,
                            self.height,
                            slot_idx,
                            &key,
                            uni,
                            matte_ref,
                        );
                    }
                }
            }
            self.compositor = Some(comp);

            let pk_idx = if cur_is_a { 0 } else { 1 };
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("kine_pack_display"),
                timestamp_writes: None,
            });
            cp.set_pipeline(&self.pipe_tonemap);
            cp.set_bind_group(0, &self.bg_tonemap_pack_only[pk_idx], &[]);
            cp.dispatch_workgroups(gx_full, gy_full, 1);
        }

        enc
    }

    pub fn read_slot_into(&mut self, slot: usize, dst: &mut Vec<u8>) {
        loop {
            let st = self.staging_state[slot].load(Ordering::Acquire);
            if st == 1 {
                break;
            }
            if st == 2 {
                panic!("GPU staging buffer map_async failed on slot {slot}");
            }
            self.device.poll(wgpu::Maintain::Wait);
        }
        {
            let view = self.staging[slot].slice(..).get_mapped_range();
            dst.resize(view.len(), 0);
            dst.copy_from_slice(&view);
        }
        self.staging[slot].unmap();
    }

    pub fn render_single(&mut self, t: f32) -> Vec<u8> {
        let mut buf = Vec::with_capacity(self.pack_bytes as usize);
        self.submit_frame(0, t);
        self.read_slot_into(0, &mut buf);
        buf
    }
}

fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-6);
    [v[0] / len, v[1] / len, v[2] / len]
}

fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[allow(dead_code)]
pub fn compute_camera_basis(
    bh: Option<&BlackHoleConfig>,
    cam: Option<&CameraConfig>,
    t: f32,
) -> (f32, [f32; 3], [f32; 3], [f32; 3], [f32; 3], f32, f32) {
    compute_camera_basis_for_preset(bh, cam, ShaderCameraPreset::Default, t)
}

pub fn compute_camera_basis_for_preset(
    bh: Option<&BlackHoleConfig>,
    cam: Option<&CameraConfig>,
    cam_preset: ShaderCameraPreset,
    t: f32,
) -> (f32, [f32; 3], [f32; 3], [f32; 3], [f32; 3], f32, f32) {
    let horizon_r = if let Some(b) = bh {
        2.0 * b.mass.eval(t).max(0.2) * 1.04
    } else {
        2.08
    };

    if cam_preset == ShaderCameraPreset::Ocean && cam.is_none() {
        let cam_pos = [
            3.2 * (t * 0.35).sin(),
            5.2 + 0.55 * (t * 0.75).sin(),
            -18.0 + t * 4.2,
        ];
        let target = [
            cam_pos[0] + 5.5 + 1.8 * (t * 0.25).sin(),
            2.2,
            cam_pos[2] + 45.0,
        ];
        let fwd = normalize3([
            target[0] - cam_pos[0],
            target[1] - cam_pos[1],
            target[2] - cam_pos[2],
        ]);
        let right0 = normalize3(cross3(fwd, [0.0, 1.0, 0.0]));
        let up0 = cross3(right0, fwd);
        let roll = (-2.0 * (t * 0.45).cos()).to_radians();
        let (sr, cr) = roll.sin_cos();
        let right = [
            right0[0] * cr + up0[0] * sr,
            right0[1] * cr + up0[1] * sr,
            right0[2] * cr + up0[2] * sr,
        ];
        let up = [
            -right0[0] * sr + up0[0] * cr,
            -right0[1] * sr + up0[1] * cr,
            -right0[2] * sr + up0[2] * cr,
        ];
        let cam_dist = (cam_pos[0] * cam_pos[0] + cam_pos[1] * cam_pos[1] + cam_pos[2] * cam_pos[2]).sqrt();
        return (horizon_r, cam_pos, fwd, right, up, 0.65, cam_dist);
    }

    if cam_preset == ShaderCameraPreset::Monolith && cam.is_none() {
        let cam_pos = [
            1.45 * (t * 0.42).sin(),
            3.1 + 0.35 * (t * 0.5).cos(),
            -22.5 + t * 2.6,
        ];
        let target = [0.0, 3.6, 0.0];
        let fwd = normalize3([
            target[0] - cam_pos[0],
            target[1] - cam_pos[1],
            target[2] - cam_pos[2],
        ]);
        let right = normalize3(cross3(fwd, [0.0, 1.0, 0.0]));
        let up = cross3(right, fwd);
        let cam_dist = (cam_pos[0] * cam_pos[0] + cam_pos[1] * cam_pos[1] + cam_pos[2] * cam_pos[2]).sqrt();
        return (horizon_r, cam_pos, fwd, right, up, 0.62, cam_dist);
    }

    if let Some(c) = cam {
        let mut cam_pos = if c.pos_x.is_some() || c.pos_y.is_some() || c.pos_z.is_some() {
            [
                c.pos_x.as_ref().map(|tr| tr.eval(t)).unwrap_or(0.0),
                c.pos_y.as_ref().map(|tr| tr.eval(t)).unwrap_or(3.0),
                c.pos_z.as_ref().map(|tr| tr.eval(t)).unwrap_or(-20.0),
            ]
        } else {
            let dist = c.dist.as_ref().map(|tr| tr.eval(t)).unwrap_or_else(|| {
                bh.map(|b| b.cam_dist.eval(t)).unwrap_or(21.0)
            });
            let orbit = c
                .orbit
                .as_ref()
                .map(|tr| tr.eval(t))
                .unwrap_or_else(|| bh.map(|b| b.cam_orbit.eval(t)).unwrap_or(0.0))
                .to_radians();
            let tilt = c
                .tilt
                .as_ref()
                .map(|tr| tr.eval(t))
                .unwrap_or_else(|| bh.map(|b| 90.0 - b.disk_tilt.eval(t)).unwrap_or(12.0))
                .to_radians();
            [
                dist * tilt.cos() * orbit.sin(),
                dist * tilt.sin(),
                -dist * tilt.cos() * orbit.cos(),
            ]
        };

        let shake = c.shake.eval(t).max(0.0);
        if shake > 1e-6 {
            cam_pos[0] += shake * (0.6 * (t * 13.7 + 1.1).sin() + 0.4 * (t * 29.3).sin());
            cam_pos[1] += shake * (0.6 * (t * 17.1 + 2.3).cos() + 0.4 * (t * 31.7).cos());
            cam_pos[2] += shake * 0.3 * (t * 11.3).sin();
        }

        let target = [c.target_x.eval(t), c.target_y.eval(t), c.target_z.eval(t)];
        let fwd = normalize3([
            target[0] - cam_pos[0],
            target[1] - cam_pos[1],
            target[2] - cam_pos[2],
        ]);
        let right0 = normalize3(cross3(fwd, [0.0, 1.0, 0.0]));
        let up0 = cross3(right0, fwd);
        let roll = c.roll.eval(t).to_radians();
        let (sr, cr) = roll.sin_cos();
        let right = [
            right0[0] * cr + up0[0] * sr,
            right0[1] * cr + up0[1] * sr,
            right0[2] * cr + up0[2] * sr,
        ];
        let up = [
            -right0[0] * sr + up0[0] * cr,
            -right0[1] * sr + up0[1] * cr,
            -right0[2] * sr + up0[2] * cr,
        ];
        let fov_tan = (c.fov.eval(t).clamp(15.0, 140.0) * 0.5).to_radians().tan();
        let cam_dist = (cam_pos[0] * cam_pos[0] + cam_pos[1] * cam_pos[1] + cam_pos[2] * cam_pos[2]).sqrt();
        return (horizon_r, cam_pos, fwd, right, up, fov_tan, cam_dist);
    }

    let (cam_pos, cam_dist) = if let Some(b) = bh {
        let tilt_rad = (90.0 - b.disk_tilt.eval(t)).to_radians();
        let cam_dist = b.cam_dist.eval(t);
        let cam_orbit = b.cam_orbit.eval(t).to_radians();
        let cp = [
            cam_dist * tilt_rad.cos() * cam_orbit.sin(),
            cam_dist * tilt_rad.sin(),
            -cam_dist * tilt_rad.cos() * cam_orbit.cos(),
        ];
        (cp, cam_dist)
    } else {
        ([0.0, 3.8, -18.0], 18.4)
    };
    let fwd = normalize3([-cam_pos[0], -cam_pos[1], -cam_pos[2]]);
    let right = normalize3(cross3(fwd, [0.0, 1.0, 0.0]));
    let up = cross3(right, fwd);
    (horizon_r, cam_pos, fwd, right, up, 0.72, cam_dist)
}

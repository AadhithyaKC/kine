use std::collections::HashMap;
use std::path::Path;
use std::sync::{
    atomic::{AtomicU8, Ordering},
    Arc,
};

use bytemuck::bytes_of;
use wgpu::util::DeviceExt;

use crate::lut::{parse_cube_lut, CubeLut};
use crate::particles::ParticleSystem;
use crate::rng::seed_key;
use crate::scene::{parse_hex_rgba_f32, BlackHoleConfig, CameraConfig, Scene, ShaderScene};
use crate::svg::rasterize_svg_layer;
use crate::text::{rasterize_text_layer, FontCache, RasterizedOverlay};
use crate::uniforms::{
    AddUniforms, BhUniforms, BloomUniforms, BlurUniforms, GrainUniforms, LutUniforms,
    MotionAccumUniforms, OverlayUniforms, TonemapPackUniforms, VignetteUniforms,
};

const BLACK_HOLE_WGSL: &str = include_str!("shaders/black_hole.wgsl");
const MONOLITH_WGSL: &str = include_str!("shaders/monolith.wgsl");
const OCEAN_WGSL: &str = include_str!("shaders/ocean.wgsl");
const BLOOM_EXTRACT_WGSL: &str = include_str!("shaders/bloom_extract.wgsl");
const SEPARABLE_BLUR_WGSL: &str = include_str!("shaders/separable_blur.wgsl");
const BLOOM_UPSAMPLE_ADD_WGSL: &str = include_str!("shaders/bloom_upsample_add.wgsl");
const VIGNETTE_WGSL: &str = include_str!("shaders/vignette.wgsl");
const FILM_GRAIN_WGSL: &str = include_str!("shaders/film_grain.wgsl");
const LUT3D_WGSL: &str = include_str!("shaders/lut3d.wgsl");
const OVERLAY_RECT_WGSL: &str = include_str!("shaders/composite_rect_u8.wgsl");
const TONEMAP_PACK_U8_WGSL: &str = include_str!("shaders/tonemap_pack_u8.wgsl");
const TONEMAP_PACK_U10_WGSL: &str = include_str!("shaders/tonemap_pack_u10.wgsl");
const MOTION_ACCUM_WGSL: &str = include_str!("shaders/motion_accum.wgsl");
const MOTION_RESOLVE_WGSL: &str = include_str!("shaders/motion_resolve.wgsl");

pub const RING_SLOTS: usize = 3;

struct CachedOverlayGpu {
    #[allow(dead_code)]
    src_buf: wgpu::Buffer,
    u_buf: wgpu::Buffer,
    bg_ab: [wgpu::BindGroup; 2],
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

fn zeroed_blur() -> BlurUniforms {
    BlurUniforms {
        width: 1,
        height: 1,
        dir_x: 1,
        dir_y: 0,
        radius: 1.0,
        anamorphic_streak: 0.0,
        pad1: 0.0,
        pad2: 0.0,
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
    render_scale: f32,

    bloom_w: u32,
    bloom_h: u32,
    flare_w: u32,
    flare_h: u32,
    pack_bytes: u64,

    // Pipelines
    pipe_bh: wgpu::ComputePipeline,
    pipe_extract: wgpu::ComputePipeline,
    pipe_blur: wgpu::ComputePipeline,
    pipe_add: wgpu::ComputePipeline,
    pipe_vignette: wgpu::ComputePipeline,
    pipe_grain: wgpu::ComputePipeline,
    pipe_lut: wgpu::ComputePipeline,
    pipe_overlay: wgpu::ComputePipeline,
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
    u_bloom_bx: wgpu::Buffer,
    u_bloom_by: wgpu::Buffer,
    u_bloom_add: wgpu::Buffer,
    u_flare_ext: wgpu::Buffer,
    u_flare_bx: wgpu::Buffer,
    u_flare_by: wgpu::Buffer,
    u_flare_add: wgpu::Buffer,
    _u_vignette: wgpu::Buffer,
    u_grain: wgpu::Buffer,
    u_lut: wgpu::Buffer,
    _u_tonemap: wgpu::Buffer,

    // Ping-pong bind groups
    bg_bh: wgpu::BindGroup,
    bg_bloom_ext: [wgpu::BindGroup; 2],
    bg_bloom_bx: wgpu::BindGroup,
    bg_bloom_by: wgpu::BindGroup,
    bg_bloom_add: [wgpu::BindGroup; 2],
    bg_flare_ext: [wgpu::BindGroup; 2],
    bg_flare_bx: wgpu::BindGroup,
    bg_flare_by: wgpu::BindGroup,
    bg_flare_add: [wgpu::BindGroup; 2],
    bg_vignette: [wgpu::BindGroup; 2],
    bg_grain: [wgpu::BindGroup; 2],
    bg_lut: Option<[wgpu::BindGroup; 2]>,
    lut_meta: Option<CubeLut>,
    bg_tonemap: [wgpu::BindGroup; 2],

    // Cached CPU->GPU typography & SVG overlay textures
    font_cache: FontCache,
    overlay_cache: HashMap<String, CachedOverlayGpu>,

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
        let width = scene.comp.w.max(1);
        let height = scene.comp.h.max(1);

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

        let render_scale = (width as f32) / (scene.comp.design_w.max(1) as f32);
        let bloom_w = (width / 2).max(2);
        let bloom_h = (height / 2).max(2);
        let flare_stretch = scene
            .post_fx
            .anamorphic_flare
            .as_ref()
            .map(|f| f.stretch.max(1.0))
            .unwrap_or(8.0);
        let flare_w = ((width as f32 / flare_stretch) as u32).max(4);
        let flare_h = (height / 4).max(2);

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
        let bloom_b = make_storage("bloom_b", bloom_bytes, wgpu::BufferUsages::empty());
        let flare_a = make_storage("flare_a", flare_bytes, wgpu::BufferUsages::empty());
        let flare_b = make_storage("flare_b", flare_bytes, wgpu::BufferUsages::empty());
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

        let (pipe_bh_label, pipe_bh_wgsl) = match scene.comp.shader_scene {
            ShaderScene::Monolith => ("monolith", MONOLITH_WGSL),
            ShaderScene::Ocean => ("ocean", OCEAN_WGSL),
            ShaderScene::BlackHole => ("black_hole", BLACK_HOLE_WGSL),
        };
        let pipe_bh = create_compute_pipeline(&device, pipe_bh_label, pipe_bh_wgsl);
        let pipe_extract = create_compute_pipeline(&device, "bloom_extract", BLOOM_EXTRACT_WGSL);
        let pipe_blur = create_compute_pipeline(&device, "separable_blur", SEPARABLE_BLUR_WGSL);
        let pipe_add = create_compute_pipeline(&device, "bloom_upsample_add", BLOOM_UPSAMPLE_ADD_WGSL);
        let pipe_vignette = create_compute_pipeline(&device, "vignette", VIGNETTE_WGSL);
        let pipe_grain = create_compute_pipeline(&device, "film_grain", FILM_GRAIN_WGSL);
        let pipe_lut = create_compute_pipeline(&device, "lut3d", LUT3D_WGSL);
        let pipe_overlay = create_compute_pipeline(&device, "overlay_rect_u8", OVERLAY_RECT_WGSL);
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
        let u_bloom_bx = make_uniform_buf(&device, "u_bloom_bx", &zeroed_blur());
        let u_bloom_by = make_uniform_buf(&device, "u_bloom_by", &zeroed_blur());
        let u_bloom_add = make_uniform_buf(&device, "u_bloom_add", &zeroed_add());

        let u_flare_ext = make_uniform_buf(&device, "u_flare_ext", &zeroed_bloom());
        let u_flare_bx = make_uniform_buf(&device, "u_flare_bx", &zeroed_blur());
        let u_flare_by = make_uniform_buf(&device, "u_flare_by", &zeroed_blur());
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
            || scene.comp.shader_scene == ShaderScene::Monolith
            || scene.comp.shader_scene == ShaderScene::Ocean;
        let u_tonemap = make_uniform_buf(
            &device,
            "u_tonemap",
            &TonemapPackUniforms {
                width,
                height,
                mode: scene.comp.tonemap,
                exposure: scene.comp.exposure,
                is_linear: if scene.comp.linear_color { 1 } else { 0 },
                halation: if optics_on { 0.08 } else { 0.0 },
                ca_strength: if optics_on { 0.0016 } else { 0.0 },
                pad2: 0,
            },
        );

        let bg_bh = bind_storage_pass(&device, &pipe_bh, "bg_bh", &u_bh, &[&hdr_a]);
        let bg_bloom_ext = [
            bind_storage_pass(&device, &pipe_extract, "bg_bloom_ext_a", &u_bloom_ext, &[&hdr_a, &bloom_a]),
            bind_storage_pass(&device, &pipe_extract, "bg_bloom_ext_b", &u_bloom_ext, &[&hdr_b, &bloom_a]),
        ];
        let bg_bloom_bx = bind_storage_pass(&device, &pipe_blur, "bg_bloom_bx", &u_bloom_bx, &[&bloom_a, &bloom_b]);
        let bg_bloom_by = bind_storage_pass(&device, &pipe_blur, "bg_bloom_by", &u_bloom_by, &[&bloom_b, &bloom_a]);
        let bg_bloom_add = [
            bind_storage_pass(&device, &pipe_add, "bg_bloom_add_ab", &u_bloom_add, &[&hdr_a, &bloom_a, &hdr_b]),
            bind_storage_pass(&device, &pipe_add, "bg_bloom_add_ba", &u_bloom_add, &[&hdr_b, &bloom_a, &hdr_a]),
        ];

        let bg_flare_ext = [
            bind_storage_pass(&device, &pipe_extract, "bg_flare_ext_a", &u_flare_ext, &[&hdr_a, &flare_a]),
            bind_storage_pass(&device, &pipe_extract, "bg_flare_ext_b", &u_flare_ext, &[&hdr_b, &flare_a]),
        ];
        let bg_flare_bx = bind_storage_pass(&device, &pipe_blur, "bg_flare_bx", &u_flare_bx, &[&flare_a, &flare_b]);
        let bg_flare_by = bind_storage_pass(&device, &pipe_blur, "bg_flare_by", &u_flare_by, &[&flare_b, &flare_a]);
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

        let bg_tonemap = [
            bind_storage_pass(&device, &pipe_tonemap, "bg_tm_a", &u_tonemap, &[&hdr_a, &pack_out]),
            bind_storage_pass(&device, &pipe_tonemap, "bg_tm_b", &u_tonemap, &[&hdr_b, &pack_out]),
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

        let bg_clear_bytes = if scene.black_hole.is_none() {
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

        let engine = Self {
            device,
            queue,
            adapter_name,
            scene,
            width,
            height,
            render_scale,
            bloom_w,
            bloom_h,
            flare_w,
            flare_h,
            pack_bytes,
            pipe_bh,
            pipe_extract,
            pipe_blur,
            pipe_add,
            pipe_vignette,
            pipe_grain,
            pipe_lut,
            pipe_overlay,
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
            u_bloom_bx,
            u_bloom_by,
            u_bloom_add,
            u_flare_ext,
            u_flare_bx,
            u_flare_by,
            u_flare_add,
            _u_vignette: u_vignette,
            u_grain,
            u_lut,
            _u_tonemap: u_tonemap,
            bg_bh,
            bg_bloom_ext,
            bg_bloom_bx,
            bg_bloom_by,
            bg_bloom_add,
            bg_flare_ext,
            bg_flare_bx,
            bg_flare_by,
            bg_flare_add,
            bg_vignette,
            bg_grain,
            bg_lut,
            lut_meta,
            bg_tonemap,
            font_cache: FontCache::new(),
            overlay_cache: HashMap::new(),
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
        let rs = (w as f32) / 1920.0;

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
            let rad_half = (b.radius * rs * 0.5).max(1.0);
            self.queue.write_buffer(
                &self.u_bloom_bx,
                0,
                bytes_of(&BlurUniforms {
                    width: self.bloom_w,
                    height: self.bloom_h,
                    dir_x: 1,
                    dir_y: 0,
                    radius: rad_half,
                    anamorphic_streak: b.anamorphic_streak,
                    pad1: 0.0,
                    pad2: 0.0,
                }),
            );
            self.queue.write_buffer(
                &self.u_bloom_by,
                0,
                bytes_of(&BlurUniforms {
                    width: self.bloom_w,
                    height: self.bloom_h,
                    dir_x: 0,
                    dir_y: 1,
                    radius: rad_half,
                    anamorphic_streak: 0.0,
                    pad1: 0.0,
                    pad2: 0.0,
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
            let rad_half = (((f.radius * rs) / (f.stretch * 0.5).max(1.0)) * 0.5).max(1.0);
            self.queue.write_buffer(
                &self.u_flare_bx,
                0,
                bytes_of(&BlurUniforms {
                    width: self.flare_w,
                    height: self.flare_h,
                    dir_x: 1,
                    dir_y: 0,
                    radius: rad_half,
                    anamorphic_streak: 0.0,
                    pad1: 0.0,
                    pad2: 0.0,
                }),
            );
            self.queue.write_buffer(
                &self.u_flare_by,
                0,
                bytes_of(&BlurUniforms {
                    width: self.flare_w,
                    height: self.flare_h,
                    dir_x: 0,
                    dir_y: 1,
                    radius: rad_half,
                    anamorphic_streak: 0.0,
                    pad1: 0.0,
                    pad2: 0.0,
                }),
            );
        }
    }

    fn write_primary_uniforms(&self, t: f32) -> (f32, [f32; 3], [f32; 3], [f32; 3], [f32; 3], f32) {
        let cam = compute_camera_basis_for_scene(
            self.scene.black_hole.as_ref(),
            self.scene.camera.as_ref(),
            self.scene.comp.shader_scene,
            t,
        );
        if self.scene.black_hole.is_some()
            || matches!(self.scene.comp.shader_scene, ShaderScene::Monolith | ShaderScene::Ocean)
        {
            let mut bh_val = self.scene.black_hole.clone().unwrap_or_default();
            if matches!(self.scene.comp.shader_scene, ShaderScene::Monolith | ShaderScene::Ocean)
                && self.scene.black_hole.is_none()
            {
                bh_val.exposure = 1.35;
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
        } else {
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

        if self.scene.black_hole.is_some()
            || matches!(self.scene.comp.shader_scene, ShaderScene::Monolith | ShaderScene::Ocean)
        {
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

    pub fn submit_frame(&mut self, slot: usize, t: f32) {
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

        if mb_samples > 1 && self.pipe_resolve.is_some() {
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

        {
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("kine_post_passes"),
                timestamp_writes: None,
            });

            let mut cur_is_a = true;
            if self.scene.post_fx.hdr_bloom.is_some() {
                let s = if cur_is_a { 0 } else { 1 };
                cp.set_pipeline(&self.pipe_extract);
                cp.set_bind_group(0, &self.bg_bloom_ext[s], &[]);
                cp.dispatch_workgroups(gx_bloom, gy_bloom, 1);

                cp.set_pipeline(&self.pipe_blur);
                cp.set_bind_group(0, &self.bg_bloom_bx, &[]);
                cp.dispatch_workgroups(gx_bloom, gy_bloom, 1);

                cp.set_bind_group(0, &self.bg_bloom_by, &[]);
                cp.dispatch_workgroups(gx_bloom, gy_bloom, 1);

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

                cp.set_pipeline(&self.pipe_blur);
                cp.set_bind_group(0, &self.bg_flare_bx, &[]);
                cp.dispatch_workgroups(gx_flare, gy_flare, 1);

                cp.set_bind_group(0, &self.bg_flare_by, &[]);
                cp.dispatch_workgroups(gx_flare, gy_flare, 1);

                cp.set_pipeline(&self.pipe_add);
                cp.set_bind_group(0, &self.bg_flare_add[s], &[]);
                cp.dispatch_workgroups(gx_full, gy_full, 1);
                cur_is_a = !cur_is_a;
            }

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

            // Composite cached text / SVG overlays onto current active HDR buffer before tonemap
            let ov_idx = if cur_is_a { 0 } else { 1 };
            for (key, rw, rh) in &active_overlays {
                if let Some(entry) = self.overlay_cache.get(key) {
                    cp.set_pipeline(&self.pipe_overlay);
                    cp.set_bind_group(0, &entry.bg_ab[ov_idx], &[]);
                    cp.dispatch_workgroups(rw.div_ceil(8), rh.div_ceil(8), 1);
                }
            }

            cp.set_pipeline(&self.pipe_tonemap);
            cp.set_bind_group(0, &self.bg_tonemap[ov_idx], &[]);
            cp.dispatch_workgroups(gx_full, gy_full, 1);
        }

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
    compute_camera_basis_for_scene(bh, cam, ShaderScene::BlackHole, t)
}

pub fn compute_camera_basis_for_scene(
    bh: Option<&BlackHoleConfig>,
    cam: Option<&CameraConfig>,
    shader_scene: ShaderScene,
    t: f32,
) -> (f32, [f32; 3], [f32; 3], [f32; 3], [f32; 3], f32, f32) {
    let horizon_r = if let Some(b) = bh {
        2.0 * b.mass.eval(t).max(0.2) * 1.04
    } else {
        2.08
    };

    if shader_scene == ShaderScene::Ocean && cam.is_none() {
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

    if shader_scene == ShaderScene::Monolith && cam.is_none() {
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

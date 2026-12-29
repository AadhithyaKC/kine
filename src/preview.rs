use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant};

use bytemuck::bytes_of;
use notify::{Event, EventKind, RecursiveMode, Watcher};
use wgpu::util::DeviceExt;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, Modifiers, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{Key, NamedKey};
use winit::window::{Window, WindowAttributes, WindowId};

use crate::engine::GargantuaEngine;
use crate::parser::parse_kinet_file;
use crate::scene::Scene;
use crate::uniforms::BlitUniforms;
use crate::{apply_cli_overrides, apply_render_flags, parse_res, resolve_res_or_preset};

const BLIT_SURFACE_WGSL: &str = include_str!("shaders/blit_surface.wgsl");

pub struct PreviewConfig {
    pub script: PathBuf,
    pub res: Option<String>,
    pub preset: Option<String>,
    pub dur: Option<f32>,
    pub fps: Option<f32>,
    pub tonemap: Option<String>,
    pub exposure: Option<f32>,
    pub bloom_streak: Option<f32>,
    pub safe_zones: bool,
    pub smoke_frames: Option<u32>,
}

fn load_preview_scene(cfg: &PreviewConfig) -> Result<Scene, String> {
    let parsed = parse_kinet_file(&cfg.script, &HashMap::new())?;
    let eff_res = resolve_res_or_preset(cfg.res.as_deref(), cfg.preset.as_deref())?
        .unwrap_or_else(|| "1280x720".to_string());
    let mut sc = apply_cli_overrides(parsed, Some(&eff_res), cfg.fps, cfg.dur, false)?;
    // Force 8-bit packed output for swapchain blitting
    sc = apply_render_flags(
        sc,
        Some(8),
        cfg.tonemap.as_deref(),
        cfg.bloom_streak,
        None,
        None,
        None,
        None,
    )?;
    if let Some(ev) = cfg.exposure {
        sc.comp.exposure_ev = ev;
    }
    sc.validate_and_load_media()?;
    Ok(sc)
}

struct GpuSurfaceState {
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    is_srgb_surface: bool,
    pipe_blit: wgpu::RenderPipeline,
    u_blit: wgpu::Buffer,
    bg_blit: wgpu::BindGroup,
    engine: GargantuaEngine,
}

impl GpuSurfaceState {
    fn create_blit_bg(
        device: &wgpu::Device,
        pipe_blit: &wgpu::RenderPipeline,
        u_blit: &wgpu::Buffer,
        pack_buf: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_preview_blit"),
            layout: &pipe_blit.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: u_blit.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: pack_buf.as_entire_binding(),
                },
            ],
        })
    }
}

struct PreviewApp {
    cfg: PreviewConfig,
    script_name: String,
    watch_target: PathBuf,
    window: Option<Arc<Window>>,
    gpu: Option<GpuSurfaceState>,

    // Watch & hot-reload state
    _watcher: Option<notify::RecommendedWatcher>,
    rx_fs: Option<mpsc::Receiver<notify::Result<Event>>>,
    pending_reload_at: Option<Instant>,

    // Playback state
    playhead: f32,
    playing: bool,
    looping: bool,
    safe_zones: bool,
    modifiers: Modifiers,
    last_tick: Instant,
    last_title_update: Instant,

    // Telemetry / optional smoke exit
    rendered_frames: u32,
    frame_time_sum_ms: f64,
    avg_render_ms: f64,
}

impl PreviewApp {
    fn new(cfg: PreviewConfig) -> Self {
        let script_name = cfg
            .script
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("scene.kinet")
            .to_string();
        let watch_target = std::fs::canonicalize(&cfg.script).unwrap_or_else(|_| cfg.script.clone());

        let safe_zones = cfg.safe_zones;
        Self {
            cfg,
            script_name,
            watch_target,
            window: None,
            gpu: None,
            _watcher: None,
            rx_fs: None,
            pending_reload_at: None,
            playhead: 0.0,
            playing: true,
            looping: true,
            safe_zones,
            modifiers: Modifiers::default(),
            last_tick: Instant::now(),
            last_title_update: Instant::now() - Duration::from_secs(1),
            rendered_frames: 0,
            frame_time_sum_ms: 0.0,
            avg_render_ms: 0.0,
        }
    }

    fn init_watcher(&mut self) {
        let (tx, rx) = mpsc::channel();
        match notify::recommended_watcher(tx) {
            Ok(mut watcher) => {
                let watch_dir = self
                    .watch_target
                    .parent()
                    .unwrap_or_else(|| Path::new("."));
                if let Err(e) = watcher.watch(watch_dir, RecursiveMode::NonRecursive) {
                    eprintln!("[hot-reload] Warning: failed to watch {}: {e}", watch_dir.display());
                } else {
                    self._watcher = Some(watcher);
                    self.rx_fs = Some(rx);
                }
            }
            Err(e) => {
                eprintln!("[hot-reload] Warning: failed to initialize file watcher: {e}");
            }
        }
    }

    fn update_title(&mut self, force: bool) {
        if !force && self.last_title_update.elapsed() < Duration::from_millis(80) {
            return;
        }
        let (Some(win), Some(gpu)) = (&self.window, &self.gpu) else {
            return;
        };
        let dur = gpu.engine.scene.comp.dur.max(0.01);
        let fps = gpu.engine.scene.comp.fps.max(1.0);
        let status = if self.playing { "PLAYING" } else { "PAUSED" };
        let loop_tag = if self.looping { "" } else { " | ONCE" };
        let safe_tag = if self.safe_zones { " | SAFE" } else { "" };
        let title = format!(
            "kine-rs | {} | t={:.2}/{:.2}s | {:.0} fps | [{}]{}{}",
            self.script_name,
            self.playhead.clamp(0.0, dur),
            dur,
            fps,
            status,
            loop_tag,
            safe_tag
        );
        win.set_title(&title);
        self.last_title_update = Instant::now();
    }

    fn try_hot_reload(&mut self) {
        let Some(ref mut gpu) = self.gpu else {
            return;
        };
        match load_preview_scene(&self.cfg) {
            Ok(new_scene) => {
                let dev = gpu.engine.device().clone();
                let queue = gpu.engine.queue().clone();
                let adapter_name = gpu.engine.adapter_name.clone();
                dev.poll(wgpu::Maintain::Wait);
                let new_engine = GargantuaEngine::from_scene_with_gpu(new_scene, dev.clone(), queue, adapter_name);
                let new_bg = GpuSurfaceState::create_blit_bg(
                    &dev,
                    &gpu.pipe_blit,
                    &gpu.u_blit,
                    new_engine.pack_out_buffer(),
                );
                let new_dur = new_engine.scene.comp.dur.max(0.01);
                if self.playhead > new_dur {
                    self.playhead = 0.0;
                }
                gpu.engine = new_engine;
                gpu.bg_blit = new_bg;
                eprintln!(
                    "[hot-reload] Reloaded {} ({}x{}, {:.2}s)",
                    self.script_name, gpu.engine.width, gpu.engine.height, new_dur
                );
                self.update_title(true);
            }
            Err(err) => {
                eprintln!("[hot-reload] Parse error (keeping last valid scene): {err}");
            }
        }
    }

    fn render_and_present(&mut self, event_loop: &ActiveEventLoop) {
        let Some(ref mut gpu) = self.gpu else {
            return;
        };
        if gpu.config.width == 0 || gpu.config.height == 0 {
            return;
        }

        let t_start = Instant::now();
        let frame = match gpu.surface.get_current_texture() {
            Ok(f) => f,
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                gpu.surface.configure(gpu.engine.device(), &gpu.config);
                return;
            }
            Err(wgpu::SurfaceError::Timeout) => return,
            Err(e) => {
                eprintln!("Surface error: {e:?}");
                return;
            }
        };

        let view = frame.texture.create_view(&wgpu::TextureViewDescriptor::default());
        let dst_w = gpu.config.width;
        let dst_h = gpu.config.height;
        let src_w = gpu.engine.width;
        let src_h = gpu.engine.height;
        let is_srgb_surface = if gpu.is_srgb_surface { 1 } else { 0 };

        let blit_uni = BlitUniforms {
            src_w,
            src_h,
            dst_w,
            dst_h,
            is_srgb_surface,
            pad0: if self.safe_zones { 1 } else { 0 },
            pad1: 0,
            pad2: 0,
        };
        gpu.engine.queue().write_buffer(&gpu.u_blit, 0, bytes_of(&blit_uni));

        let pipe_blit = &gpu.pipe_blit;
        let bg_blit = &gpu.bg_blit;
        gpu.engine.submit_preview_frame(self.playhead, |_dev, _q, enc, _pack| {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("kine_preview_blit"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rp.set_pipeline(pipe_blit);
            rp.set_bind_group(0, bg_blit, &[]);
            rp.draw(0..3, 0..1);
        });
        frame.present();

        let ms = t_start.elapsed().as_secs_f64() * 1000.0;
        self.rendered_frames += 1;
        // Skip frame 0 shader/font warmup from steady-state average if > 1 frame rendered
        if self.rendered_frames > 1 {
            self.frame_time_sum_ms += ms;
            self.avg_render_ms = self.frame_time_sum_ms / ((self.rendered_frames - 1) as f64);
        } else {
            self.avg_render_ms = ms;
        }

        if let Some(limit) = self.cfg.smoke_frames {
            if self.rendered_frames >= limit {
                let fps = if self.avg_render_ms > 1e-4 { 1000.0 / self.avg_render_ms } else { 0.0 };
                println!(
                    "Preview smoke complete: {} frames rendered on {} | avg = {:.2} ms/frame ({:.1} fps)",
                    self.rendered_frames, gpu.engine.adapter_name, self.avg_render_ms, fps
                );
                event_loop.exit();
            }
        }
    }
}

impl ApplicationHandler for PreviewApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }

        let scene = match load_preview_scene(&self.cfg) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("Error loading {}: {e}", self.cfg.script.display());
                event_loop.exit();
                return;
            }
        };

        let res_str = resolve_res_or_preset(self.cfg.res.as_deref(), self.cfg.preset.as_deref())
            .ok()
            .flatten()
            .unwrap_or_else(|| "1280x720".to_string());
        let (win_w, win_h) = parse_res(&res_str).unwrap_or((1280, 720));
        let attrs = WindowAttributes::default()
            .with_title(format!("kine-rs | {} | loading...", self.script_name))
            .with_inner_size(LogicalSize::new(win_w as f64, win_h as f64));
        let window = Arc::new(
            event_loop
                .create_window(attrs)
                .expect("Failed to create preview window"),
        );

        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN | wgpu::Backends::PRIMARY,
            ..Default::default()
        });
        let surface = instance
            .create_surface(window.clone())
            .expect("Failed to create wgpu surface");

        let adapters = instance.enumerate_adapters(wgpu::Backends::VULKAN);
        let adapter = adapters
            .into_iter()
            .filter(|a| !surface.get_capabilities(a).formats.is_empty())
            .max_by_key(|a| {
                let inf = a.get_info();
                let disc = if inf.device_type == wgpu::DeviceType::DiscreteGpu { 10 } else { 0 };
                let nv = if inf.name.to_ascii_lowercase().contains("nvidia") { 5 } else { 0 };
                disc + nv
            })
            .or_else(|| {
                pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    compatible_surface: Some(&surface),
                    force_fallback_adapter: false,
                }))
            })
            .expect("Failed to acquire compatible wgpu adapter");

        let info = adapter.get_info();
        let adapter_name = format!("{} ({:?})", info.name, info.backend);

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("kine-rs-preview-device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .expect("Failed to create preview device");

        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| !f.is_srgb())
            .unwrap_or(caps.formats[0]);
        let is_srgb_surface = format.is_srgb();

        let present_mode = if self.cfg.smoke_frames.is_some()
            && caps.present_modes.contains(&wgpu::PresentMode::Immediate)
        {
            wgpu::PresentMode::Immediate
        } else if caps.present_modes.contains(&wgpu::PresentMode::Mailbox) {
            wgpu::PresentMode::Mailbox
        } else {
            wgpu::PresentMode::Fifo
        };

        let size = window.inner_size();
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);

        let engine = GargantuaEngine::from_scene_with_gpu(scene, device.clone(), queue, adapter_name);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("blit_surface"),
            source: wgpu::ShaderSource::Wgsl(BLIT_SURFACE_WGSL.into()),
        });
        let pipe_blit = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("pipe_preview_blit"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let u_blit = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("u_preview_blit"),
            contents: bytes_of(&BlitUniforms {
                src_w: engine.width,
                src_h: engine.height,
                dst_w: config.width,
                dst_h: config.height,
                is_srgb_surface: if is_srgb_surface { 1 } else { 0 },
                pad0: 0,
                pad1: 0,
                pad2: 0,
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let bg_blit = GpuSurfaceState::create_blit_bg(&device, &pipe_blit, &u_blit, engine.pack_out_buffer());

        self.window = Some(window);
        self.gpu = Some(GpuSurfaceState {
            surface,
            config,
            is_srgb_surface,
            pipe_blit,
            u_blit,
            bg_blit,
            engine,
        });
        self.init_watcher();
        self.last_tick = Instant::now();
        self.update_title(true);
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => {
                event_loop.exit();
            }
            WindowEvent::Resized(new_size) => {
                if new_size.width > 0 && new_size.height > 0 {
                    if let Some(ref mut gpu) = self.gpu {
                        gpu.config.width = new_size.width;
                        gpu.config.height = new_size.height;
                        gpu.surface.configure(gpu.engine.device(), &gpu.config);
                    }
                }
            }
            WindowEvent::ModifiersChanged(mods) => {
                self.modifiers = mods;
            }
            WindowEvent::KeyboardInput { event, .. } if event.state == ElementState::Pressed => {
                let dur = self.gpu.as_ref().map(|g| g.engine.scene.comp.dur.max(0.01)).unwrap_or(3.0);
                let fps = self.gpu.as_ref().map(|g| g.engine.scene.comp.fps.max(1.0)).unwrap_or(60.0);
                let step = if self.modifiers.state().shift_key() { 0.25 } else { 1.0 / fps };

                match event.logical_key.as_ref() {
                    Key::Named(NamedKey::Escape) => event_loop.exit(),
                    Key::Named(NamedKey::Space) => {
                        self.playing = !self.playing;
                        self.last_tick = Instant::now();
                        self.update_title(true);
                    }
                    Key::Named(NamedKey::ArrowLeft) => {
                        self.playhead = if self.looping {
                            (self.playhead - step).rem_euclid(dur)
                        } else {
                            (self.playhead - step).max(0.0)
                        };
                        self.update_title(true);
                    }
                    Key::Named(NamedKey::ArrowRight) => {
                        self.playhead = if self.looping {
                            (self.playhead + step).rem_euclid(dur)
                        } else {
                            (self.playhead + step).min(dur)
                        };
                        self.update_title(true);
                    }
                    Key::Named(NamedKey::Home) => {
                        self.playhead = 0.0;
                        self.update_title(true);
                    }
                    Key::Character(c) if c.eq_ignore_ascii_case("r") => {
                        self.playhead = 0.0;
                        self.update_title(true);
                    }
                    Key::Character(c) if c.eq_ignore_ascii_case("l") => {
                        self.looping = !self.looping;
                        self.update_title(true);
                    }
                    Key::Character(c) if c.eq_ignore_ascii_case("g") => {
                        self.safe_zones = !self.safe_zones;
                        self.update_title(true);
                    }
                    _ => {}
                }
            }
            WindowEvent::RedrawRequested => {
                self.render_and_present(event_loop);
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        // Check filesystem hot-reload events
        if let Some(ref rx) = self.rx_fs {
            while let Ok(ev_res) = rx.try_recv() {
                if let Ok(ev) = ev_res {
                    let is_relevant_kind = matches!(
                        ev.kind,
                        EventKind::Modify(_) | EventKind::Create(_) | EventKind::Any
                    );
                    if is_relevant_kind {
                        let matches_file = ev.paths.iter().any(|p| {
                            p.file_name() == self.watch_target.file_name()
                        });
                        if matches_file {
                            self.pending_reload_at = Some(Instant::now() + Duration::from_millis(60));
                        }
                    }
                }
            }
        }
        if let Some(deadline) = self.pending_reload_at {
            if Instant::now() >= deadline {
                self.pending_reload_at = None;
                self.try_hot_reload();
            }
        }

        let now = Instant::now();
        let dt = now.duration_since(self.last_tick).as_secs_f32().min(0.1);
        self.last_tick = now;

        if self.playing {
            let dur = self.gpu.as_ref().map(|g| g.engine.scene.comp.dur.max(0.01)).unwrap_or(3.0);
            self.playhead += dt;
            if self.playhead >= dur {
                if self.looping {
                    self.playhead %= dur;
                } else {
                    self.playhead = dur;
                    self.playing = false;
                }
            }
        }

        self.update_title(false);
        if let Some(ref win) = self.window {
            win.request_redraw();
        }
    }
}

pub fn run_preview(cfg: PreviewConfig) -> Result<(), String> {
    if !cfg.script.exists() {
        return Err(format!("Script not found: {}", cfg.script.display()));
    }
    let event_loop = EventLoop::new().map_err(|e| format!("Failed to create event loop: {e}"))?;
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = PreviewApp::new(cfg);
    event_loop
        .run_app(&mut app)
        .map_err(|e| format!("Preview event loop error: {e}"))?;
    Ok(())
}

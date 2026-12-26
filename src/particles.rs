use bytemuck::{bytes_of, Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::scene::ParticlesConfig;

const PARTICLES_SIM_WGSL: &str = include_str!("shaders/particles_sim.wgsl");
const PARTICLES_RENDER_WGSL: &str = include_str!("shaders/particles_render.wgsl");
const ADD_TEX_TO_HDR_WGSL: &str = include_str!("shaders/add_tex_to_hdr.wgsl");

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Particle {
    pub pos_life: [f32; 4],
    pub vel_size: [f32; 4],
    pub color: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct ParticleSimUniforms {
    pub count: u32,
    pub step_idx: u32,
    pub seed: u32,
    pub init_mode: u32,
    pub dt: f32,
    pub gravity: f32,
    pub swirl: f32,
    pub curl: f32,
    pub horizon_r: f32,
    pub spawn_inner: f32,
    pub spawn_outer: f32,
    pub pad0: f32,
    pub base_color: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct ParticleRenderUniforms {
    pub width: u32,
    pub height: u32,
    pub count: u32,
    pub horizon_r: f32,
    pub cam_pos: [f32; 4],
    pub cam_fwd: [f32; 4],
    pub cam_right: [f32; 4],
    pub cam_up: [f32; 4],
    pub aspect: f32,
    pub fov_tan: f32,
    pub brightness: f32,
    pub time_jitter: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AddTexUniforms {
    width: u32,
    height: u32,
    pad0: u32,
    pad1: u32,
}

pub struct ParticleSystem {
    pub cfg: ParticlesConfig,
    width: u32,
    height: u32,
    seed: u32,

    pipe_sim: wgpu::ComputePipeline,
    pipe_render: wgpu::RenderPipeline,
    pipe_add_tex: wgpu::ComputePipeline,

    _bufs: [wgpu::Buffer; 2],
    active_idx: usize,
    sim_step: u32,
    current_frame: Option<u64>,

    u_sim: wgpu::Buffer,
    u_render: wgpu::Buffer,
    _u_add: wgpu::Buffer,

    bg_sim: [wgpu::BindGroup; 2],
    bg_render: [wgpu::BindGroup; 2],
    bg_add_tex: wgpu::BindGroup,

    hdr_view: wgpu::TextureView,
}

impl ParticleSystem {
    pub fn new(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        seed: i64,
        cfg: ParticlesConfig,
        hdr_a: &wgpu::Buffer,
    ) -> Self {
        let count = cfg.count.max(1);
        let buf_bytes = (count as u64) * (std::mem::size_of::<Particle>() as u64);

        let sim_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("particles_sim_mod"),
            source: wgpu::ShaderSource::Wgsl(PARTICLES_SIM_WGSL.into()),
        });
        let pipe_sim = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("particles_sim"),
            layout: None,
            module: &sim_mod,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let render_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("particles_render_mod"),
            source: wgpu::ShaderSource::Wgsl(PARTICLES_RENDER_WGSL.into()),
        });
        let pipe_render = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("particles_render"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &render_mod,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &render_mod,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::SrcAlpha,
                            dst_factor: wgpu::BlendFactor::One,
                            operation: wgpu::BlendOperation::Add,
                        },
                        alpha: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::One,
                            dst_factor: wgpu::BlendFactor::One,
                            operation: wgpu::BlendOperation::Add,
                        },
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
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

        let add_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("add_tex_to_hdr_mod"),
            source: wgpu::ShaderSource::Wgsl(ADD_TEX_TO_HDR_WGSL.into()),
        });
        let pipe_add_tex = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("add_tex_to_hdr"),
            layout: None,
            module: &add_mod,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let make_pbuf = |label: &str| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: buf_bytes,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            })
        };
        let bufs = [make_pbuf("particles_a"), make_pbuf("particles_b")];

        let hdr_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("particles_hdr_tex"),
            size: wgpu::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let hdr_view = hdr_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let u_sim = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("u_particles_sim"),
            contents: bytes_of(&ParticleSimUniforms {
                count,
                step_idx: 0,
                seed: (seed as u32) ^ 0x517cc1b7,
                init_mode: 1,
                dt: 1.0 / 60.0,
                gravity: cfg.gravity,
                swirl: cfg.swirl,
                curl: cfg.curl,
                horizon_r: 2.15,
                spawn_inner: 2.75,
                spawn_outer: 9.2,
                pad0: 0.0,
                base_color: cfg.color,
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let aspect = (width as f32) / (height.max(1) as f32);
        let u_render = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("u_particles_render"),
            contents: bytes_of(&ParticleRenderUniforms {
                width,
                height,
                count,
                horizon_r: 2.15,
                cam_pos: [0.0, 2.0, -18.0, 1.0],
                cam_fwd: [0.0, 0.0, 1.0, 0.0],
                cam_right: [1.0, 0.0, 0.0, 0.0],
                cam_up: [0.0, 1.0, 0.0, 0.0],
                aspect,
                fov_tan: 0.72,
                brightness: cfg.brightness,
                time_jitter: 0.0,
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let u_add = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("u_add_tex_hdr"),
            contents: bytes_of(&AddTexUniforms {
                width,
                height,
                pad0: 0,
                pad1: 0,
            }),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let make_sim_bg = |label: &str, src: &wgpu::Buffer, dst: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &pipe_sim.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: u_sim.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: src.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: dst.as_entire_binding() },
                ],
            })
        };
        // bg_sim[0]: read bufs[0] -> write bufs[1]; bg_sim[1]: read bufs[1] -> write bufs[0]
        let bg_sim = [
            make_sim_bg("bg_psim_01", &bufs[0], &bufs[1]),
            make_sim_bg("bg_psim_10", &bufs[1], &bufs[0]),
        ];

        let make_render_bg = |label: &str, src: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &pipe_render.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: u_render.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: src.as_entire_binding() },
                ],
            })
        };
        let bg_render = [
            make_render_bg("bg_prend_0", &bufs[0]),
            make_render_bg("bg_prend_1", &bufs[1]),
        ];

        let bg_add_tex = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_padd_tex"),
            layout: &pipe_add_tex.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: u_add.as_entire_binding() },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&hdr_view),
                },
                wgpu::BindGroupEntry { binding: 2, resource: hdr_a.as_entire_binding() },
            ],
        });

        Self {
            cfg,
            width,
            height,
            seed: (seed as u32) ^ 0x517cc1b7,
            pipe_sim,
            pipe_render,
            pipe_add_tex,
            _bufs: bufs,
            active_idx: 0,
            sim_step: 0,
            current_frame: None,
            u_sim,
            u_render,
            _u_add: u_add,
            bg_sim,
            bg_render,
            bg_add_tex,
            hdr_view,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step_and_render(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        enc: &mut wgpu::CommandEncoder,
        fps: f32,
        frame_t: f32,
        time_jitter: f32,
        horizon_r: f32,
        cam_pos: [f32; 3],
        cam_fwd: [f32; 3],
        cam_right: [f32; 3],
        cam_up: [f32; 3],
        fov_tan: f32,
    ) {
        let fps_safe = fps.max(1.0);
        let dt = 1.0 / fps_safe;
        let target_frame = (frame_t.max(0.0) * fps_safe).round() as u64;
        let count = self.cfg.count.max(1);
        let wg_sim = count.div_ceil(256);

        let needs_reset = match self.current_frame {
            None => true,
            Some(prev) => target_frame < prev,
        };

        let mut steps_to_run: Vec<(bool, u32)> = Vec::new();
        if needs_reset {
            self.active_idx = 0;
            self.sim_step = 0;
            steps_to_run.push((true, 0));
            let total = (self.cfg.warmup_steps as u64) + target_frame;
            for s in 1..=total {
                steps_to_run.push((false, s as u32));
            }
        } else if let Some(prev) = self.current_frame {
            let delta = target_frame - prev;
            for _ in 0..delta {
                self.sim_step = self.sim_step.wrapping_add(1);
                steps_to_run.push((false, self.sim_step));
            }
        }
        self.current_frame = Some(target_frame);
        if needs_reset {
            self.sim_step = (self.cfg.warmup_steps as u32) + (target_frame as u32);
        }

        // Record each sim step with queue.write_buffer BEFORE submitting, or encode steps in order:
        // Since queue.write_buffer executes before command encoder submission, multi-step warmup/seek
        // submits each step cleanly when delta > 1, and uses zero extra submits in the 1-step hot path!
        if steps_to_run.len() > 1 {
            for (init_mode, step_idx) in steps_to_run {
                queue.write_buffer(
                    &self.u_sim,
                    0,
                    bytes_of(&ParticleSimUniforms {
                        count,
                        step_idx,
                        seed: self.seed,
                        init_mode: if init_mode { 1 } else { 0 },
                        dt,
                        gravity: self.cfg.gravity,
                        swirl: self.cfg.swirl,
                        curl: self.cfg.curl,
                        horizon_r,
                        spawn_inner: horizon_r * 1.32,
                        spawn_outer: horizon_r * 4.5,
                        pad0: 0.0,
                        base_color: self.cfg.color,
                    }),
                );
                let mut step_enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("particles_warmup_step"),
                });
                {
                    let mut cp = step_enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("particles_sim_pass"),
                        timestamp_writes: None,
                    });
                    cp.set_pipeline(&self.pipe_sim);
                    cp.set_bind_group(0, &self.bg_sim[self.active_idx], &[]);
                    cp.dispatch_workgroups(wg_sim, 1, 1);
                }
                queue.submit(Some(step_enc.finish()));
                self.active_idx ^= 1;
            }
        } else if let Some((init_mode, step_idx)) = steps_to_run.into_iter().next() {
            queue.write_buffer(
                &self.u_sim,
                0,
                bytes_of(&ParticleSimUniforms {
                    count,
                    step_idx,
                    seed: self.seed,
                    init_mode: if init_mode { 1 } else { 0 },
                    dt,
                    gravity: self.cfg.gravity,
                    swirl: self.cfg.swirl,
                    curl: self.cfg.curl,
                    horizon_r,
                    spawn_inner: horizon_r * 1.32,
                    spawn_outer: horizon_r * 4.5,
                    pad0: 0.0,
                    base_color: self.cfg.color,
                }),
            );
            {
                let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("particles_sim_pass"),
                    timestamp_writes: None,
                });
                cp.set_pipeline(&self.pipe_sim);
                cp.set_bind_group(0, &self.bg_sim[self.active_idx], &[]);
                cp.dispatch_workgroups(wg_sim, 1, 1);
            }
            self.active_idx ^= 1;
        }

        let aspect = (self.width as f32) / (self.height.max(1) as f32);
        queue.write_buffer(
            &self.u_render,
            0,
            bytes_of(&ParticleRenderUniforms {
                width: self.width,
                height: self.height,
                count,
                horizon_r: horizon_r * 1.02,
                cam_pos: [cam_pos[0], cam_pos[1], cam_pos[2], 1.0],
                cam_fwd: [cam_fwd[0], cam_fwd[1], cam_fwd[2], 0.0],
                cam_right: [cam_right[0], cam_right[1], cam_right[2], 0.0],
                cam_up: [cam_up[0], cam_up[1], cam_up[2], 0.0],
                aspect,
                fov_tan,
                brightness: self.cfg.brightness,
                time_jitter,
            }),
        );

        // Render particles into Linear Rgba16Float target with additive SrcAlpha + One blending
        {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("particles_hdr_render_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.hdr_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rp.set_pipeline(&self.pipe_render);
            rp.set_bind_group(0, &self.bg_render[self.active_idx], &[]);
            rp.draw(0..6, 0..count);
        }

        // Composite linear HDR particle texture into hdr_a before bloom/AgX
        {
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("particles_composite_hdr"),
                timestamp_writes: None,
            });
            cp.set_pipeline(&self.pipe_add_tex);
            cp.set_bind_group(0, &self.bg_add_tex, &[]);
            cp.dispatch_workgroups(self.width.div_ceil(8), self.height.div_ceil(8), 1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Particle, ParticleRenderUniforms, ParticleSimUniforms};

    #[test]
    fn particle_gpu_structs_are_compact_and_aligned() {
        assert_eq!(std::mem::size_of::<Particle>(), 48);
        assert_eq!(std::mem::size_of::<ParticleSimUniforms>() % 16, 0);
        assert_eq!(std::mem::size_of::<ParticleRenderUniforms>() % 16, 0);
    }
}

struct Particle {
    pos_life: vec4<f32>,
    vel_size: vec4<f32>,
    color: vec4<f32>,
};

struct ParticleRenderUniforms {
    width: u32,
    height: u32,
    count: u32,
    horizon_r: f32,
    cam_pos: vec4<f32>,
    cam_fwd: vec4<f32>,
    cam_right: vec4<f32>,
    cam_up: vec4<f32>,
    aspect: f32,
    fov_tan: f32,
    brightness: f32,
    time_jitter: f32,
};

@group(0) @binding(0) var<uniform> u: ParticleRenderUniforms;
@group(0) @binding(1) var<storage, read> particles: array<Particle>;

struct VsOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color_hdr: vec3<f32>,
    @location(2) alpha: f32,
};

@vertex
fn vs_main(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> VsOut {
    var out: VsOut;
    if (iid >= u.count) {
        out.position = vec4<f32>(2.0, 2.0, 0.0, 1.0);
        out.uv = vec2<f32>(0.0);
        out.color_hdr = vec3<f32>(0.0);
        out.alpha = 0.0;
        return out;
    }

    let pt = particles[iid];
    let pos = pt.pos_life.xyz + pt.vel_size.xyz * u.time_jitter;
    let life = clamp(pt.pos_life.w, 0.0, 1.0);

    let rel = pos - u.cam_pos.xyz;
    let vz = dot(rel, u.cam_fwd.xyz);
    if (vz <= 0.5) {
        out.position = vec4<f32>(2.0, 2.0, 0.0, 1.0);
        out.uv = vec2<f32>(0.0);
        out.color_hdr = vec3<f32>(0.0);
        out.alpha = 0.0;
        return out;
    }

    // Only occlude particles strictly behind the black hole center plane relative to the camera,
    // using a soft smoothstep fade matched to the lensed shadow radius (~2.15 * horizon_r).
    let center_vz = dot(-u.cam_pos.xyz, u.cam_fwd.xyz);
    var occ_fade: f32 = 1.0;
    if (vz > center_vz) {
        let ray_dir = normalize(rel);
        let proj = dot(-u.cam_pos.xyz, ray_dir);
        let perp_d = length(u.cam_pos.xyz + ray_dir * proj);
        let shadow_r = u.horizon_r * 2.15;
        occ_fade = smoothstep(shadow_r * 0.85, shadow_r * 1.15, perp_d);
        if (occ_fade <= 0.002) {
            out.position = vec4<f32>(2.0, 2.0, 0.0, 1.0);
            out.uv = vec2<f32>(0.0);
            out.color_hdr = vec3<f32>(0.0);
            out.alpha = 0.0;
            return out;
        }
    }

    let vx = dot(rel, u.cam_right.xyz);
    let vy = dot(rel, u.cam_up.xyz);
    let scale = vz * u.fov_tan;
    let ndc_x = vx / (scale * u.aspect);
    let ndc_y = vy / scale;

    if (abs(ndc_x) > 1.25 || abs(ndc_y) > 1.25) {
        out.position = vec4<f32>(2.0, 2.0, 0.0, 1.0);
        out.uv = vec2<f32>(0.0);
        out.color_hdr = vec3<f32>(0.0);
        out.alpha = 0.0;
        return out;
    }

    // Two-triangle quad corners
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0,  1.0)
    );
    let corner = corners[vid];

    // Clamp screen-space sprite half-size so particles stay crisp at 1080p & 4K
    let min_px_ndc = 1.0 / f32(max(u.height, 1u));
    let max_px_ndc = 9.0 / f32(max(u.height, 1u));
    let rad_y = clamp(pt.vel_size.w / scale, min_px_ndc, max_px_ndc);
    let rad_x = rad_y / u.aspect;

    let speed = length(pt.vel_size.xyz);
    let hdr_boost = (1.1 + 0.95 * pow(clamp(speed / 3.8, 0.0, 3.5), 1.65)) * u.brightness;
    let life_env = smoothstep(0.0, 0.14, life) * smoothstep(1.0, 0.65, life);
    let radial_fade = smoothstep(11.5, 4.5, length(pos));
    let density_norm = clamp(sqrt(50000.0 / f32(max(u.count, 1u))), 0.08, 1.0);

    out.position = vec4<f32>(ndc_x + corner.x * rad_x, ndc_y + corner.y * rad_y, 0.0, 1.0);
    out.uv = corner;
    out.color_hdr = pt.color.rgb * hdr_boost;
    out.alpha = pt.color.a * life_env * radial_fade * occ_fade * 0.24 * density_norm;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let r2 = dot(in.uv, in.uv);
    if (r2 >= 1.0) {
        discard;
    }
    let glow = exp(-r2 * 4.5) * (1.0 - r2);
    return vec4<f32>(in.color_hdr, in.alpha * glow);
}

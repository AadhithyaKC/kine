struct Particle {
    pos_life: vec4<f32>,
    vel_size: vec4<f32>,
    color: vec4<f32>,
};

struct ParticleSimUniforms {
    count: u32,
    step_idx: u32,
    seed: u32,
    init_mode: u32,
    dt: f32,
    gravity: f32,
    swirl: f32,
    curl: f32,
    horizon_r: f32,
    spawn_inner: f32,
    spawn_outer: f32,
    pad0: f32,
    base_color: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: ParticleSimUniforms;
@group(0) @binding(1) var<storage, read> src_particles: array<Particle>;
@group(0) @binding(2) var<storage, read_write> dst_particles: array<Particle>;

fn pcg_hash(v_in: u32) -> u32 {
    let state = v_in * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn rand01(seed_val: u32) -> f32 {
    return f32(pcg_hash(seed_val) & 0x00FFFFFFu) / 16777216.0;
}

fn spawn_particle(gid: u32, salt: u32, initial_stagger: bool) -> Particle {
    let s0 = pcg_hash(gid ^ (salt * 1973u) ^ (u.seed * 7919u + 17u));
    let u1 = rand01(s0);
    let u2 = rand01(s0 + 1u);
    let u3 = rand01(s0 + 2u);
    let u4 = rand01(s0 + 3u);
    let u5 = rand01(s0 + 4u);

    let r = mix(u.spawn_inner, u.spawn_outer, pow(u1, 1.35));
    let phi = u2 * 6.28318530718;
    let y = (u3 - 0.5) * (0.12 + 0.022 * r);
    let pos = vec3<f32>(r * cos(phi), y, r * sin(phi));

    // Circular Keplerian-like orbital velocity scaled by swirl
    let speed = sqrt(max(0.2, u.gravity) * 14.0 / max(r, 0.9)) * (0.55 + 0.25 * u.swirl);
    let tang = vec3<f32>(-sin(phi), (u4 - 0.5) * 0.06, cos(phi));
    let vel = tang * speed;

    let life = select(0.85 + 0.15 * u5, 0.25 + 0.75 * u5, initial_stagger);
    let size = 0.016 + 0.030 * (1.0 - u1 * 0.55) * u4;

    // Temperature gradient: deep fiery orange outer tendrils -> bright gold-amber inner orbit
    let heat = clamp(1.0 - (r - u.spawn_inner) / max(u.spawn_outer - u.spawn_inner, 1.0), 0.0, 1.0);
    let col_rgb = mix(u.base_color.rgb * 0.65, mix(u.base_color.rgb, vec3<f32>(1.0, 0.85, 0.55), 0.45), heat);

    return Particle(
        vec4<f32>(pos, life),
        vec4<f32>(vel, size),
        vec4<f32>(col_rgb, u.base_color.a),
    );
}

fn potential(p: vec3<f32>) -> vec3<f32> {
    let p1 = p * 0.55 + vec3<f32>(1.3, 2.7, 4.1);
    let p2 = p * 1.15 + vec3<f32>(5.2, 0.9, 2.3);
    return vec3<f32>(
        sin(p1.y) * cos(p1.z) + 0.5 * sin(p2.z) * cos(p2.y),
        sin(p1.z) * cos(p1.x) + 0.5 * sin(p2.x) * cos(p2.z),
        sin(p1.x) * cos(p1.y) + 0.5 * sin(p2.y) * cos(p2.x),
    );
}

fn curl_noise(p: vec3<f32>) -> vec3<f32> {
    let e = 0.08;
    let px1 = potential(p + vec3<f32>(e, 0.0, 0.0));
    let px0 = potential(p - vec3<f32>(e, 0.0, 0.0));
    let py1 = potential(p + vec3<f32>(0.0, e, 0.0));
    let py0 = potential(p - vec3<f32>(0.0, e, 0.0));
    let pz1 = potential(p + vec3<f32>(0.0, 0.0, e));
    let pz0 = potential(p - vec3<f32>(0.0, 0.0, e));
    let inv2e = 0.5 / e;
    return vec3<f32>(
        ((py1.z - py0.z) - (pz1.y - pz0.y)) * inv2e,
        ((pz1.x - pz0.x) - (px1.z - px0.z)) * inv2e,
        ((px1.y - px0.y) - (py1.x - py0.x)) * inv2e,
    );
}

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= u.count) {
        return;
    }

    if (u.init_mode != 0u) {
        dst_particles[idx] = spawn_particle(idx, 0u, true);
        return;
    }

    let cur = src_particles[idx];
    var pos = cur.pos_life.xyz;
    var life = cur.pos_life.w;
    var vel = cur.vel_size.xyz;
    let size = cur.vel_size.w;

    let r2 = dot(pos, pos);
    let r = sqrt(max(r2, 1e-4));

    if (life <= 0.0 || r <= u.horizon_r || r >= u.spawn_outer * 1.95) {
        dst_particles[idx] = spawn_particle(idx, u.step_idx + 1u, false);
        return;
    }

    let inv_r = 1.0 / r;
    let dir_in = -pos * inv_r;
    // Central inverse-square gravitational attractor
    let f_grav = dir_in * (u.gravity * 16.0 / max(r2, 0.35));
    // Gentle equatorial disk confinement
    let f_disk = vec3<f32>(0.0, -pos.y * (2.6 * u.gravity), 0.0);
    // Tangential orbital drive around the black hole axis
    let r_xz = max(length(pos.xz), 1e-4);
    let tang = vec3<f32>(-pos.z / r_xz, 0.0, pos.x / r_xz);
    let f_swirl = tang * (u.swirl * 3.2 / max(r, 1.0));
    // Divergence-free 3D curl-noise turbulence
    let f_curl = curl_noise(pos + vec3<f32>(f32(u.step_idx) * 0.01)) * (u.curl * 2.6);

    vel = vel + (f_grav + f_disk + f_swirl + f_curl - vel * 0.07) * u.dt;
    pos = pos + vel * u.dt;
    life = life - u.dt * 0.22;

    dst_particles[idx] = Particle(
        vec4<f32>(pos, life),
        vec4<f32>(vel, size),
        cur.color,
    );
}

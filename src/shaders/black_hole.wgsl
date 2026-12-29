// kine-mrt: bg=bg_starfield, subject=singularity, emission=accretion_disk
struct BHUniforms {
    width: u32,
    height: u32,
    steps: u32,
    bg_mode: u32,       // 0=none, 1=starfield, 2=nebula
    time: f32,
    mass: f32,
    spin: f32,
    disk_inner: f32,
    disk_outer: f32,
    tilt_rad: f32,
    cam_dist: f32,
    cam_orbit: f32,
    exposure: f32,
    rotation_speed: f32,
    accretion_temp: f32,
    doppler: u32,
    cam_pos: vec4<f32>,   // xyz = world pos, w = fov_tan
    cam_fwd: vec4<f32>,
    cam_right: vec4<f32>,
    cam_up: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: BHUniforms;
@group(0) @binding(1) var<storage, read_write> dst_buf: array<vec4<f32>>;

struct MrtOut {
    @location(0) bg: vec4<f32>,
    @location(1) subject: vec4<f32>,
    @location(2) emission: vec4<f32>,
};

fn sanitize_bh(c: vec3<f32>) -> vec3<f32> {
    let is_bad = any(!(c == c)) || any(abs(c) > vec3<f32>(1e4));
    let safe_col = select(c, vec3<f32>(0.0), is_bad);
    return clamp(safe_col, vec3<f32>(0.0), vec3<f32>(64.0));
}

// --- Procedural Hashing, fBm & Periodic Polar Cellular Voronoi ---

fn hash21(p: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(p.x, p.y, p.x) * 0.1031);
    p3 = p3 + dot(p3, vec3<f32>(p3.y, p3.z, p3.x) + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

fn hash22(p: vec2<f32>) -> vec2<f32> {
    var p3 = fract(vec3<f32>(p.x, p.y, p.x) * vec3<f32>(0.1031, 0.1030, 0.0973));
    p3 = p3 + dot(p3, p3.yzx + 33.33);
    return fract((p3.xx + p3.yz) * p3.zy);
}

fn hash33(p_in: vec3<f32>) -> vec3<f32> {
    var p = vec3<f32>(
        dot(p_in, vec3<f32>(127.1, 311.7, 74.7)),
        dot(p_in, vec3<f32>(269.5, 183.3, 246.1)),
        dot(p_in, vec3<f32>(113.5, 271.9, 124.6))
    );
    return fract(sin(p) * 43758.5453123);
}

fn hash31(p_in: vec3<f32>) -> f32 {
    var p = fract(p_in * 0.1031);
    p = p + dot(p, p.yzx + 33.33);
    return fract((p.x + p.y) * p.z);
}

fn noise2(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u2 = f * f * (3.0 - 2.0 * f);
    let a = hash21(i);
    let b = hash21(i + vec2<f32>(1.0, 0.0));
    let c = hash21(i + vec2<f32>(0.0, 1.0));
    let d = hash21(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u2.x), mix(c, d, u2.x), u2.y);
}

fn fbm2(p_in: vec2<f32>) -> f32 {
    var p = p_in;
    var val = 0.0;
    var amp = 0.5;
    let rot = mat2x2<f32>(vec2<f32>(0.8, 0.6), vec2<f32>(-0.6, 0.8));
    for (var i: i32 = 0; i < 4; i = i + 1) {
        val = val + amp * noise2(p);
        p = rot * p * 2.04 + vec2<f32>(17.1, 31.7);
        amp = amp * 0.5;
    }
    return val;
}

fn noise3(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u3 = f * f * (3.0 - 2.0 * f);
    let n000 = hash31(i + vec3<f32>(0.0, 0.0, 0.0));
    let n100 = hash31(i + vec3<f32>(1.0, 0.0, 0.0));
    let n010 = hash31(i + vec3<f32>(0.0, 1.0, 0.0));
    let n110 = hash31(i + vec3<f32>(1.0, 1.0, 0.0));
    let n001 = hash31(i + vec3<f32>(0.0, 0.0, 1.0));
    let n101 = hash31(i + vec3<f32>(1.0, 0.0, 1.0));
    let n011 = hash31(i + vec3<f32>(0.0, 1.0, 1.0));
    let n111 = hash31(i + vec3<f32>(1.0, 1.0, 1.0));
    let nx00 = mix(n000, n100, u3.x);
    let nx10 = mix(n010, n110, u3.x);
    let nx01 = mix(n001, n101, u3.x);
    let nx11 = mix(n011, n111, u3.x);
    let nxy0 = mix(nx00, nx10, u3.y);
    let nxy1 = mix(nx01, nx11, u3.y);
    return mix(nxy0, nxy1, u3.z);
}

fn fbm3(p_in: vec3<f32>) -> f32 {
    var p = p_in;
    var val = 0.0;
    var amp = 0.5;
    for (var i: i32 = 0; i < 3; i = i + 1) {
        val = val + amp * noise3(p);
        p = p * 2.03 + vec3<f32>(11.3, 27.9, 5.7);
        amp = amp * 0.5;
    }
    return val;
}

// Seamless cylindrical Voronoi in (radial_coord, wrapped_azimuth_cell) with elliptical orbital stretch.
// n_theta MUST be an integer so 0..n_theta wraps with zero branch-cut seam.
fn polar_voronoi_sparks(
    rad_coord: f32,
    ang_01: f32,
    n_theta: f32,
    stretch_az: f32,
    density_cut: f32,
    seed_off: f32,
) -> f32 {
    let u_theta = fract(ang_01) * n_theta;
    let ir = floor(rad_coord);
    let it = floor(u_theta);
    let fr = rad_coord - ir;
    let ft = u_theta - it;

    var min_d2: f32 = 10.0;
    var best_seed: f32 = 0.0;

    for (var dr: i32 = -1; dr <= 1; dr = dr + 1) {
        let nr = ir + f32(dr);
        for (var dt: i32 = -1; dt <= 1; dt = dt + 1) {
            var nt = it + f32(dt);
            if (nt < 0.0) {
                nt = nt + n_theta;
            } else if (nt >= n_theta) {
                nt = nt - n_theta;
            }
            let h = hash22(vec2<f32>(nr + seed_off, nt + seed_off * 1.7));
            if (h.x > density_cut) {
                let d_r = f32(dr) + (0.15 + 0.70 * h.x) - fr;
                let d_t = (f32(dt) + (0.15 + 0.70 * h.y) - ft) * stretch_az;
                let d2 = d_r * d_r + d_t * d_t;
                if (d2 < min_d2) {
                    min_d2 = d2;
                    best_seed = h.y;
                }
            }
        }
    }

    let d = sqrt(min_d2);
    let spark = exp(-d * d * 18.0) * smoothstep(0.45, 0.05, d);
    return spark * (0.45 + 0.95 * best_seed);
}

// --- Physical Blackbody Color ---

fn blackbody_rgb(temp_k: f32) -> vec3<f32> {
    let t = clamp(temp_k / 100.0, 10.0, 240.0);
    let t_hi = max(t - 60.0, 1.0);
    let t_lo = max(t - 10.0, 1.0);
    var r: f32 = 1.0;
    if (t > 66.0) {
        r = clamp(1.292936 * pow(t_hi, -0.1332047592), 0.0, 1.0);
    }
    var g: f32;
    if (t <= 66.0) {
        g = clamp(0.3900815787 * log(max(t, 1.0)) - 0.6318414437, 0.0, 1.0);
    } else {
        g = clamp(1.12989086 * pow(t_hi, -0.0755148492), 0.0, 1.0);
    }
    var b: f32 = 1.0;
    if (t <= 19.0) {
        b = 0.0;
    } else if (t < 66.0) {
        b = clamp(0.543206789 * log(t_lo) - 1.196254089, 0.0, 1.0);
    }
    return vec3<f32>(r, g, b);
}

// --- Isotropic 3D Spherical Starfield + Subtle Velvet Dust Band ---

fn star_layer(d: vec3<f32>, scale: f32, density_thresh: f32, intensity: f32) -> vec3<f32> {
    let p = d * scale;
    let cell = floor(p);
    let f = p - cell;
    let h = hash33(cell);
    if (h.x < density_thresh) {
        return vec3<f32>(0.0);
    }
    let center = vec3<f32>(0.28) + 0.44 * fract(h * 17.31);
    let dist = length(f - center);
    let edge_fade = smoothstep(0.20, 0.05, dist);
    if (edge_fade <= 0.0) {
        return vec3<f32>(0.0);
    }
    let core = exp(-dist * dist * 230.0) * edge_fade;
    let mag = pow((h.x - density_thresh) / max(1.0 - density_thresh, 1e-4), 1.8);
    let temp_col = mix(vec3<f32>(1.0, 0.76, 0.56), vec3<f32>(0.76, 0.88, 1.08), h.y);
    return temp_col * (core * (0.35 + 2.4 * mag) * intensity);
}

fn lensed_background(d: vec3<f32>, bg_mode: u32) -> vec3<f32> {
    if (bg_mode == 0u) {
        return vec3<f32>(0.0);
    }
    let stars_hero = star_layer(d, 76.0, 0.935, 1.35);
    let stars_mid = star_layer(d, 138.0, 0.962, 0.50);
    return stars_hero + stars_mid;
}

// --- Novikov-Thorne Relativistic Accretion Disk + Lensed Plasma Granulation ---

fn sample_disk(
    p: vec3<f32>,
    ray_dir: vec3<f32>,
    ds: f32,
    rs: f32,
    r_isco: f32,
    r_out: f32,
    col_acc: ptr<function, vec3<f32>>,
    trans_acc: ptr<function, f32>,
) {
    let r_xz = length(p.xz);
    // Allow gentle plunge-region taper from 1.2*rs up to ISCO (3.0*rs), extending out to r_out
    if (r_xz < 1.15 * rs || r_xz > r_out * 1.04) {
        return;
    }

    let rn = clamp((r_xz - r_isco) / max(r_out - r_isco, 1.0), 0.0, 1.0);
    // Sleek thin-disk vertical height flaring gently outward
    let disk_h = 0.032 + 0.095 * pow(rn, 0.9);
    let y_norm = p.y / disk_h;
    let vert = exp(-y_norm * y_norm * 2.5);
    if (vert < 0.01) {
        return;
    }

    // Gentle plunge-region taper inside r < r_isco (3.0*rs) down toward horizon + soft outer falloff
    let plunge_taper = smoothstep(1.22 * rs, r_isco * 1.08, r_xz);
    let outer_taper = pow(max(1.0 - (r_xz - r_isco) / max(r_out - r_isco, 1.0), 0.0), 1.55);

    // Novikov-Thorne radial temperature profile: T(r) ~ (r_in / r)^0.75 * (1 - sqrt(r_in / r))^0.25
    let r_clamp = max(r_xz, r_isco * 1.015);
    let ratio = r_isco / r_clamp;
    // Normalized so peak (at r ~ 1.361 * r_isco) ≈ 1.0
    let nt_profile = clamp(2.05 * pow(ratio, 0.75) * pow(max(1.0 - sqrt(ratio), 0.012), 0.25), 0.0, 1.15);
    // Keep faint ionized plunge-region glow transitioning cleanly into the ISCO
    let thermal_base = mix(0.28, nt_profile, smoothstep(r_isco * 0.85, r_isco * 1.15, r_xz));

    // Exact Keplerian angular speed: omega = sqrt(0.5 * rs) / pow(r, 1.5) (scaled by time & rotation_speed)
    let omega = (sqrt(0.5 * rs) / pow(max(r_xz, 1.05 * rs), 1.5)) * (u.rotation_speed * 4.5);
    let angle = omega * u.time;
    let ca = cos(angle);
    let sa = sin(angle);
    let p_rot = vec2<f32>(p.x * ca - p.z * sa, p.x * sa + p.z * ca);
    let dir_xz = p_rot / max(r_xz, 1e-4);

    // Wrapped polar angle [0, 1) for seamless periodic cellular plasma particles
    let phi = atan2(p.z, p.x) + angle;
    let ang_01 = fract(phi / 6.28318530718);
    let log_r = log(max(r_xz, 1.0));

    // 1) Flowing azimuthal domain-warped gas filaments (softened radial striping)
    let warp = fbm2(p_rot * 0.52 + vec2<f32>(log_r * 2.4, 0.0));
    let swirl_noise = fbm2(p_rot * 1.05 + vec2<f32>(warp * 2.6, -warp * 1.9));
    let streaks = fbm2(vec2<f32>(log_r * 10.5 + warp * 2.8, dir_xz.x * 2.2 - dir_xz.y * 1.8) + dir_xz * 1.6);
    let gentle_lanes = 0.5 + 0.5 * sin(r_xz * 4.2 + warp * 5.2 + swirl_noise * 2.4);
    let flow = smoothstep(0.12, 0.84, streaks * 0.50 + swirl_noise * 0.34 + gentle_lanes * 0.24);

    // 2) Geodesic-lensed cellular plasma knots & smooth micro-sparks
    let knots = polar_voronoi_sparks(log_r * 20.0, ang_01, 16.0, 0.55, 0.32, 3.1);
    let micro_sparks = polar_voronoi_sparks(log_r * 36.0, ang_01, 32.0, 0.48, 0.52, 19.7);

    let plasma_density = plunge_taper
        * outer_taper
        * vert
        * (0.32 + 0.78 * flow);

    let spark_density = plunge_taper * outer_taper * vert * (0.48 * knots + 0.55 * micro_sparks);
    let total_density = plasma_density + spark_density * 0.45;
    if (total_density <= 1e-4) {
        return;
    }

    // Relativistic gravitational + Doppler factor
    let spin_sign = select(-1.0, 1.0, u.spin >= 0.0);
    var g: f32 = sqrt(max(1.0 - rs / max(r_xz, 1.02 * rs), 0.02));
    if (u.doppler != 0u) {
        let beta = clamp(sqrt(0.5 * rs / max(r_xz, 1.05 * rs)), 0.0, 0.69);
        let v_dir = normalize(vec3<f32>(-spin_sign * p.z, 0.0, spin_sign * p.x) + vec3<f32>(1e-5, 0.0, 0.0));
        let cos_th = dot(v_dir, -ray_dir);
        let gamma = 1.0 / sqrt(max(1.0 - beta * beta, 0.1));
        g = g / (gamma * max(1.0 - beta * cos_th, 0.24));
    }

    // Warm golden-amber Novikov-Thorne temperature: approaching inner rim hits white-gold (~5800-6500K),
    // mid-disk glows golden-amber (~3400-4200K), receding outer tail cools to burnt orange/crimson (~1500-2400K)
    let t_emit = u.accretion_temp * 0.76 * thermal_base * (0.85 + 0.24 * flow + 0.18 * knots);
    let t_obs = g * t_emit;

    // Softly capped g^3.4 radiance so AgX preserves rich amber/gold saturation
    let g_pow = pow(clamp(g, 0.14, 2.05), 3.4);
    let rad_beam = g_pow / (1.0 + 0.14 * g_pow);
    let spark_boost = 1.0 + 1.25 * knots + 1.65 * micro_sparks;

    let emission = blackbody_rgb(t_obs) * (rad_beam * spark_boost * (0.45 + 1.25 * thermal_base) * u.exposure * 1.15);
    let sigma = total_density * (1.25 + 1.35 * plunge_taper * thermal_base);
    let alpha_step = 1.0 - exp(-sigma * ds);

    let tr = *trans_acc;
    *col_acc = *col_acc + tr * emission * alpha_step;
    *trans_acc = tr * (1.0 - alpha_step);
}

// --- Schwarzschild Null Geodesic Deflection ---

fn geodesic_accel(p: vec3<f32>, h2: f32, rs: f32) -> vec3<f32> {
    let r2 = max(dot(p, p), 1e-4);
    let r = sqrt(r2);
    return (-1.5 * rs * h2 / (r2 * r2 * r)) * p;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.height) { return; }

    let aspect = f32(u.width) / max(1.0, f32(u.height));
    let uvx = ((f32(gid.x) / max(1.0, f32(u.width - 1u))) * 2.0 - 1.0) * aspect;
    let uvy = -((f32(gid.y) / max(1.0, f32(u.height - 1u))) * 2.0 - 1.0);

    var p = u.cam_pos.xyz;
    let fov_tan = u.cam_pos.w;
    var d = normalize(u.cam_fwd.xyz + u.cam_right.xyz * (uvx * fov_tan) + u.cam_up.xyz * (uvy * fov_tan));

    let rs = max(0.2, u.mass);
    let horizon_r = rs;
    // Schwarzschild ISCO at r_in = 3.0 * rs
    let r_isco = 3.0 * rs;
    let r_out = max(14.0 * rs, u.disk_outer * rs);
    let max_escape_r = max(u.cam_dist, length(p)) * 2.4 + 16.0;
    let max_steps = max(u.steps, 200u);

    let h_vec = cross(p, d);
    let h2 = dot(h_vec, h_vec);

    var col = vec3<f32>(0.0);
    var trans: f32 = 1.0;
    var captured = false;

    for (var i: u32 = 0u; i < max_steps; i = i + 1u) {
        let r2 = dot(p, p);
        let r = sqrt(r2);

        if (r <= horizon_r) {
            captured = true;
            break;
        }
        if (r > max_escape_r && dot(p, d) > 0.0) {
            break;
        }

        let dt = clamp(0.055 * (r - horizon_r * 0.45), 0.018, 0.55);

        // RK2 geodesic integration
        let a0 = geodesic_accel(p, h2, rs);
        let p_mid = p + d * (0.5 * dt);
        let d_mid = normalize(d + a0 * (0.5 * dt));
        let a_mid = geodesic_accel(p_mid, h2, rs);
        let p_next = p + d_mid * dt;
        let d_next = normalize(d + a_mid * dt);

        // Volumetric slab sub-sampling whenever ray crosses/skims the thin equatorial slab
        let near_slab = (abs(p.y) < 0.42 || abs(p_next.y) < 0.42 || p.y * p_next.y <= 0.0);
        if (near_slab && r < r_out + 2.0) {
            let sub_n: u32 = 6u;
            let ds = dt / f32(sub_n);
            for (var s: u32 = 0u; s < sub_n; s = s + 1u) {
                let frac = (f32(s) + 0.5) / f32(sub_n);
                let ps = mix(p, p_next, frac);
                sample_disk(ps, d_mid, ds, rs, r_isco, r_out, &col, &trans);
            }
        }

        p = p_next;
        d = d_next;
        if (trans < 0.015) {
            break;
        }
    }

    if (!captured) {
        col = col + trans * lensed_background(d, u.bg_mode);
    }

    dst_buf[gid.y * u.width + gid.x] = vec4<f32>(col, 1.0);
}

@fragment
fn fs_mrt(@builtin(position) frag_pos: vec4<f32>) -> MrtOut {
    let gx = min(u32(max(frag_pos.x, 0.0)), max(u.width, 1u) - 1u);
    let gy = min(u32(max(frag_pos.y, 0.0)), max(u.height, 1u) - 1u);

    let aspect = f32(u.width) / max(1.0, f32(u.height));
    let uvx = ((f32(gx) / max(1.0, f32(u.width - 1u))) * 2.0 - 1.0) * aspect;
    let uvy = -((f32(gy) / max(1.0, f32(u.height - 1u))) * 2.0 - 1.0);

    var p = u.cam_pos.xyz;
    let fov_tan = u.cam_pos.w;
    var d = normalize(u.cam_fwd.xyz + u.cam_right.xyz * (uvx * fov_tan) + u.cam_up.xyz * (uvy * fov_tan));

    let rs = max(0.2, u.mass);
    let horizon_r = rs;
    let r_isco = 3.0 * rs;
    let r_out = max(14.0 * rs, u.disk_outer * rs);
    let max_escape_r = max(u.cam_dist, length(p)) * 2.4 + 16.0;
    let max_steps = max(u.steps, 200u);

    let h_vec = cross(p, d);
    let h2 = dot(h_vec, h_vec);

    var col = vec3<f32>(0.0);
    var trans: f32 = 1.0;
    var captured = false;
    var r_min: f32 = 1e6;

    for (var i: u32 = 0u; i < max_steps; i = i + 1u) {
        let r2 = dot(p, p);
        let r = sqrt(r2);
        r_min = min(r_min, r);

        if (r <= horizon_r) {
            captured = true;
            break;
        }
        if (r > max_escape_r && dot(p, d) > 0.0) {
            break;
        }

        let dt = clamp(0.055 * (r - horizon_r * 0.45), 0.018, 0.55);

        let a0 = geodesic_accel(p, h2, rs);
        let p_mid = p + d * (0.5 * dt);
        let d_mid = normalize(d + a0 * (0.5 * dt));
        let a_mid = geodesic_accel(p_mid, h2, rs);
        let p_next = p + d_mid * dt;
        let d_next = normalize(d + a_mid * dt);

        let near_slab = (abs(p.y) < 0.42 || abs(p_next.y) < 0.42 || p.y * p_next.y <= 0.0);
        if (trans >= 0.015 && near_slab && r < r_out + 2.0) {
            let sub_n: u32 = 6u;
            let ds = dt / f32(sub_n);
            for (var s: u32 = 0u; s < sub_n; s = s + 1u) {
                let frac = (f32(s) + 0.5) / f32(sub_n);
                let ps = mix(p, p_next, frac);
                sample_disk(ps, d_mid, ds, rs, r_isco, r_out, &col, &trans);
            }
        }

        p = p_next;
        d = d_next;
    }

    let bg_rgb = lensed_background(d, u.bg_mode);
    // Smoothly feather the photon-sphere shadow rim over escaping grazing geodesics.
    let subj_alpha = select(smoothstep(horizon_r * 2.45, horizon_r * 1.50, r_min), 1.0, captured);

    var out: MrtOut;
    out.bg = vec4<f32>(sanitize_bh(bg_rgb), 1.0);
    out.subject = vec4<f32>(0.0, 0.0, 0.0, clamp(subj_alpha, 0.0, 1.0));
    out.emission = vec4<f32>(sanitize_bh(col), 1.0);
    return out;
}

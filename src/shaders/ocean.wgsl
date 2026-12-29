// kine-mrt: bg=sky_atmosphere, subject=ocean_surface, emission=sun_glare_godrays
struct BHUniforms {
    width: u32,
    height: u32,
    steps: u32,
    bg_mode: u32,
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

const PI: f32 = 3.14159265;
const H_MAX: f32 = 3.8;

fn safe_normalize(v: vec3<f32>) -> vec3<f32> {
    let l2 = dot(v, v);
    return select(vec3<f32>(0.0, 1.0, 0.0), v * inverseSqrt(max(l2, 1e-12)), l2 > 1e-12);
}

fn hash21(p: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(p.x, p.y, p.x) * 0.1031);
    p3 = p3 + dot(p3, vec3<f32>(p3.y, p3.z, p3.x) + 33.33);
    return fract((p3.x + p3.y) * p3.z);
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
        p = rot * p * 2.03 + vec2<f32>(13.7, 29.1);
        amp = amp * 0.5;
    }
    return val;
}

// Sharp-crested directional trochoidal sea octave
fn sea_octave(uv: vec2<f32>, choppy: f32) -> f32 {
    let s = sin(uv.x + sin(uv.y * 0.5) * 0.65);
    let w = clamp(0.5 + 0.5 * s, 1e-5, 1.0);
    return pow(w, choppy);
}

// Macro rolling swells for ray-heightfield intersection
fn wave_height_base(xz: vec2<f32>) -> f32 {
    let t = u.time * 1.15;
    var h: f32 = 0.0;
    let d1 = vec2<f32>(0.88, 0.47);
    let d2 = vec2<f32>(-0.42, 0.91);
    let d3 = vec2<f32>(0.35, -0.94);
    let d4 = vec2<f32>(0.96, -0.28);

    h = h + (sea_octave(vec2<f32>(dot(xz, d1) * 0.19 + t * 1.05, dot(xz, vec2<f32>(-d1.y, d1.x)) * 0.11), 2.15) - 0.36) * 2.65;
    h = h + (sea_octave(vec2<f32>(dot(xz, d2) * 0.31 + t * 1.35, dot(xz, vec2<f32>(-d2.y, d2.x)) * 0.18), 1.85) - 0.38) * 1.45;
    h = h + (sea_octave(vec2<f32>(dot(xz, d3) * 0.56 - t * 1.65, dot(xz, vec2<f32>(-d3.y, d3.x)) * 0.32), 1.65) - 0.40) * 0.62;
    h = h + (sea_octave(vec2<f32>(dot(xz, d4) * 1.05 + t * 2.10, dot(xz, vec2<f32>(-d4.y, d4.x)) * 0.58), 1.45) - 0.42) * 0.26;
    return h;
}

// Macro swells + distance-faded fine capillary ripples (anti-aliased at horizon)
fn wave_height_detailed(xz: vec2<f32>, dist: f32) -> f32 {
    var h = wave_height_base(xz);
    let detail_fade = smoothstep(95.0, 10.0, dist);
    if (detail_fade > 0.005) {
        let t = u.time * 1.5;
        let r1 = vec2<f32>(0.72, 0.69);
        let r2 = vec2<f32>(-0.64, 0.77);
        let r3 = vec2<f32>(0.21, 0.98);
        let c1 = (sea_octave(vec2<f32>(dot(xz, r1) * 2.3 + t * 2.4, dot(xz, vec2<f32>(-r1.y, r1.x)) * 1.3), 1.25) - 0.45) * 0.16;
        let c2 = (sea_octave(vec2<f32>(dot(xz, r2) * 4.4 - t * 3.1, dot(xz, vec2<f32>(-r2.y, r2.x)) * 2.4), 1.15) - 0.45) * 0.075;
        let c3 = (noise2(xz * 3.2 + vec2<f32>(t * 1.2, -t * 0.9)) - 0.5) * 0.055;
        h = h + (c1 + c2 + c3) * detail_fade;
    }
    return h;
}

fn calc_ocean_normal(xz: vec2<f32>, dist: f32) -> vec3<f32> {
    let eps = 0.035 * max(1.0, dist * 0.032);
    let hc = wave_height_detailed(xz, dist);
    let hx = wave_height_detailed(xz + vec2<f32>(eps, 0.0), dist);
    let hz = wave_height_detailed(xz + vec2<f32>(0.0, eps), dist);
    return safe_normalize(vec3<f32>(hc - hx, eps, hc - hz));
}

// --- Atmospheric Optics: Rayleigh + Henyey-Greenstein Mie + Storm Clouds ---

fn hg_phase(cos_th: f32, g: f32) -> f32 {
    let g2 = g * g;
    return (1.0 - g2) / max(4.0 * PI * pow(max(1.0 + g2 - 2.0 * g * cos_th, 0.04), 1.5), 1e-4);
}

fn cloud_density_at(dir: vec3<f32>) -> f32 {
    if (dir.y <= 0.008) {
        return 0.0;
    }
    let cloud_t = min(42.0 / max(dir.y, 0.025), 650.0);
    let cloud_uv = dir.xz * cloud_t * 0.018 + vec2<f32>(u.time * 0.022, u.time * 0.009);
    let w = fbm2(cloud_uv * 0.75);
    let c_base = fbm2(cloud_uv * 1.45 + vec2<f32>(w * 1.6, -w * 0.9));
    let c_fine = fbm2(cloud_uv * 3.9 + vec2<f32>(c_base * 2.1, u.time * 0.035));
    let c_dens = c_base * 0.72 + c_fine * 0.28;
    return smoothstep(0.36, 0.80, c_dens) * smoothstep(0.008, 0.14, dir.y);
}

struct MrtOut {
    @location(0) bg: vec4<f32>,
    @location(1) subject: vec4<f32>,
    @location(2) emission: vec4<f32>,
};

struct SkyParts {
    base: vec3<f32>,
    emission: vec3<f32>,
};

fn sanitize_ocean(c: vec3<f32>) -> vec3<f32> {
    let is_bad = any(!(c == c)) || any(abs(c) > vec3<f32>(1e4));
    let safe_col = select(c, vec3<f32>(0.0), is_bad);
    return clamp(safe_col, vec3<f32>(0.0), vec3<f32>(12.0));
}

fn sky_atmosphere_parts(rd: vec3<f32>, sun1_dir: vec3<f32>, sun2_dir: vec3<f32>, include_discs: bool) -> SkyParts {
    let y = clamp(rd.y, 0.0, 1.0);
    let hor = max(exp(-abs(rd.y) * 6.5), 1e-5);
    let cos1 = dot(rd, sun1_dir);
    let cos2 = dot(rd, sun2_dir);

    // Rayleigh deep slate-obsidian storm zenith -> moody golden-slate horizon
    let zenith = vec3<f32>(0.006, 0.012, 0.032);
    let horizon = vec3<f32>(0.34, 0.19, 0.10);
    var sky = mix(zenith, horizon, pow(hor, 1.35) * 0.86 + (1.0 - y) * 0.14);

    // Rayleigh + HG Mie forward scattering (warm golden Mie1 always active for horizon/water glow; solar discs & blue Mie2 only in direct sky)
    let ray_term = 0.75 * (1.0 + cos1 * cos1) * vec3<f32>(0.020, 0.035, 0.082);
    let mie1_scale = select(0.90, 1.0, include_discs);
    let mie1 = vec3<f32>(1.0, 0.42, 0.10) * (hg_phase(cos1, 0.80) * 1.40) * mie1_scale;
    sky = sky + ray_term * 0.35 + mie1;

    var emit = vec3<f32>(0.0);
    if (include_discs) {
        let mie2 = vec3<f32>(0.12, 0.34, 0.90) * (hg_phase(cos2, 0.93) * 0.045);
        let sun1_disc = vec3<f32>(10.5, 5.4, 1.5) * pow(max(cos1, 1e-5), 480.0);
        let sun2_core = smoothstep(0.99975, 0.99994, cos2) * vec3<f32>(3.2, 5.8, 10.5);
        let sun2_corona = vec3<f32>(0.90, 1.85, 3.8) * (pow(max(cos2, 1e-5), 1800.0) * 0.65)
                        + vec3<f32>(0.35, 0.85, 2.2) * (pow(max(cos2, 1e-5), 180.0) * 0.14);
        sky = sky + mie2;
        emit = emit + sun1_disc + sun2_core + sun2_corona;
    } else {
        let broad_cool = vec3<f32>(0.06, 0.14, 0.32) * pow(max(cos2 * 0.5 + 0.5, 0.0), 2.5) * 0.20;
        sky = sky + broad_cool;
    }

    // Windswept multi-octave backlit storm cloud layer for rd.y > 0.008
    if (rd.y > 0.008) {
        let cloud_t = min(42.0 / max(rd.y, 0.025), 650.0);
        let cloud_uv = rd.xz * cloud_t * 0.018 + vec2<f32>(u.time * 0.022, u.time * 0.009);
        let w = fbm2(cloud_uv * 0.75);
        let c_base = fbm2(cloud_uv * 1.45 + vec2<f32>(w * 1.6, -w * 0.9));
        let c_fine = fbm2(cloud_uv * 3.9 + vec2<f32>(c_base * 2.1, u.time * 0.035));
        let c_dens = c_base * 0.72 + c_fine * 0.28;
        let cloud_mask = smoothstep(0.36, 0.80, c_dens) * smoothstep(0.008, 0.14, rd.y);
        let storm_base = vec3<f32>(0.007, 0.011, 0.025);
        let rim_scale = select(0.55, 1.0, include_discs);
        let rim_gold = vec3<f32>(1.10, 0.45, 0.14) * (0.18 + 0.82 * pow(max(cos1, 1e-5), 3.0)) * rim_scale;
        let rim_blue = vec3<f32>(0.12, 0.28, 0.58) * pow(max(cos2, 1e-5), 3.0) * rim_scale;
        let cloud_col = mix(storm_base + rim_blue * 0.22, rim_gold, smoothstep(0.76, 0.34, c_dens) * 0.55);
        sky = mix(sky, cloud_col, cloud_mask * 0.90);
    }

    // 8-step radial crepuscular god rays through cloud gaps toward sun1_dir
    if (include_discs && cos1 > 0.25) {
        let jitter = hash21(rd.xy * 1024.0 + vec2<f32>(u.time * 0.1, rd.z * 313.0));
        var shaft_acc = 0.0;
        for (var s: i32 = 0; s < 8; s = s + 1) {
            let frac = (f32(s) + 0.25 + 0.5 * jitter) / 8.0;
            let sample_dir = safe_normalize(mix(rd, sun1_dir, frac * 0.72));
            let occ = cloud_density_at(sample_dir);
            shaft_acc = shaft_acc + (1.0 - occ) * (1.0 - frac * 0.55);
        }
        let shaft = (shaft_acc / 8.0) * pow(max(cos1, 0.0), 3.2) * smoothstep(0.45, -0.02, rd.y);
        emit = emit + vec3<f32>(1.0, 0.52, 0.16) * (shaft * 0.20);
    }

    var parts: SkyParts;
    parts.base = sky;
    parts.emission = emit;
    return parts;
}

fn sky_atmosphere(rd: vec3<f32>, sun1_dir: vec3<f32>, sun2_dir: vec3<f32>, include_discs: bool) -> vec3<f32> {
    let parts = sky_atmosphere_parts(rd, sun1_dir, sun2_dir, include_discs);
    return parts.base + parts.emission;
}

// 5-step soft wave heightfield self-shadowing toward light_dir
fn ocean_shadow(pos: vec3<f32>, light_dir: vec3<f32>, dist: f32) -> f32 {
    if (dist > 180.0) {
        return 1.0;
    }
    var min_occ = 1.0;
    var step_t = 1.6;
    for (var i: i32 = 0; i < 5; i = i + 1) {
        let sp = pos + light_dir * step_t;
        let amp = smoothstep(380.0, 140.0, dist + step_t);
        let wh = wave_height_base(sp.xz) * amp;
        let clearance = sp.y - wh;
        let occ = clamp(0.5 + 0.5 * (clearance / max(0.32 * step_t, 0.25)), 0.0, 1.0);
        min_occ = min(min_occ, occ);
        step_t = step_t * 1.85;
    }
    let dist_fade = smoothstep(180.0, 95.0, dist);
    return mix(1.0, mix(0.15, 1.0, smoothstep(0.0, 1.0, min_occ)), dist_fade);
}

// --- GGX Ocean Specular Glint ---

fn eval_ocean_ggx(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, roughness: f32, sun_col: vec3<f32>) -> vec3<f32> {
    let n_dot_l = max(dot(n, l), 0.0);
    if (n_dot_l <= 0.0) {
        return vec3<f32>(0.0);
    }
    let n_dot_v = max(dot(n, v), 1e-4);
    let h = safe_normalize(v + l);
    let n_dot_h = max(dot(n, h), 0.0);
    let v_dot_h = max(dot(v, h), 0.0);

    let a = max(roughness * roughness, 1e-4);
    let a2 = a * a;
    let denom = (n_dot_h * n_dot_h) * (a2 - 1.0) + 1.0;
    let d = a2 / max(PI * denom * denom, 1e-14);

    let r = roughness + 1.0;
    let k = (r * r) / 8.0;
    let g = (n_dot_v / max(n_dot_v * (1.0 - k) + k, 1e-5)) * (n_dot_l / max(n_dot_l * (1.0 - k) + k, 1e-5));
    let f = 0.02 + 0.98 * pow(max(1.0 - v_dot_h, 1e-5), 5.0);

    let raw_spec = (d * g * f) / max(4.0 * n_dot_v * n_dot_l, 1e-4);
    let spec = raw_spec / (1.0 + raw_spec * 0.04);
    return sun_col * (spec * n_dot_l);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.height) { return; }

    let aspect = f32(u.width) / max(1.0, f32(u.height));
    let uvx = ((f32(gid.x) / max(1.0, f32(u.width - 1u))) * 2.0 - 1.0) * aspect;
    let uvy = -((f32(gid.y) / max(1.0, f32(u.height - 1u))) * 2.0 - 1.0);

    let ro = u.cam_pos.xyz;
    let fov_tan = u.cam_pos.w;
    let rd = safe_normalize(u.cam_fwd.xyz + u.cam_right.xyz * (uvx * fov_tan) + u.cam_up.xyz * (uvy * fov_tan));

    // Twin suns: low ~8 deg warm golden primary sun + cool cerulean companion star
    let sun1_dir = safe_normalize(vec3<f32>(0.30, 0.142, 0.943));
    let sun1_col = vec3<f32>(10.5, 5.0, 1.4);
    let sun2_dir = safe_normalize(vec3<f32>(-0.52, 0.235, 0.821));
    let sun2_col = vec3<f32>(0.85, 1.35, 2.8);

    var col = sky_atmosphere(rd, sun1_dir, sun2_dir, true);

    // Intersect camera ray with ocean heightfield (y <= H_MAX)
    var hit = false;
    var hit_t: f32 = 420.0;

    if (rd.y < -0.001 || ro.y < H_MAX) {
        var t_cur: f32 = 0.05;
        if (ro.y > H_MAX && rd.y < -0.001) {
            t_cur = max((H_MAX - ro.y) / rd.y, 0.05);
        }
        var t_prev = t_cur;
        let max_ocean_dist: f32 = 420.0;

        for (var i: i32 = 0; i < 96; i = i + 1) {
            let p = ro + rd * t_cur;
            let amp = smoothstep(380.0, 140.0, t_cur);
            let h = wave_height_base(p.xz) * amp;
            if (p.y <= h) {
                hit = true;
                break;
            }
            t_prev = t_cur;
            let clear_h = max(p.y - h, 0.14);
            let min_step = mix(0.18, 4.5, clamp(t_cur / 220.0, 0.0, 1.0));
            let step_cap = mix(2.4, 22.0, clamp(t_cur / 140.0, 0.0, 1.0));
            t_cur = t_cur + clamp(clear_h * 0.65, min_step, step_cap);
            if (t_cur > max_ocean_dist || (p.y > H_MAX + 0.5 && rd.y > 0.0)) {
                break;
            }
        }

        // Fall back to flat horizon sea plane for downward rays past max_ocean_dist
        var flat_horizon = false;
        if (!hit && rd.y < -0.001) {
            hit = true;
            flat_horizon = true;
            hit_t = min(max(ro.y / (-rd.y), max_ocean_dist), 650.0);
        }

        if (hit) {
            if (!flat_horizon) {
                // 8-step binary refinement locks onto exact wave surface without stepping seams
                var lo = t_prev;
                var hi = t_cur;
                for (var b: i32 = 0; b < 8; b = b + 1) {
                    let mid = 0.5 * (lo + hi);
                    let pm = ro + rd * mid;
                    let amp_m = smoothstep(380.0, 140.0, mid);
                    if (pm.y <= wave_height_base(pm.xz) * amp_m) {
                        hi = mid;
                    } else {
                        lo = mid;
                    }
                }
                hit_t = 0.5 * (lo + hi);
            }

            let hit_pos = ro + rd * hit_t;
            let nor = select(calc_ocean_normal(hit_pos.xz, hit_t), vec3<f32>(0.0, 1.0, 0.0), flat_horizon);
            let view_dir = -rd;

            // Schlick Fresnel (F0 = 0.02 for water, boosted grazing wrap)
            let n_dot_v = clamp(dot(nor, view_dir), 0.0, 1.0);
            let fresnel = 0.02 + 0.98 * pow(max(1.0 - n_dot_v, 1e-5), 4.2);

            // Wave heightfield self-shadowing toward primary sun
            let sun1_shadow = select(ocean_shadow(hit_pos, sun1_dir, hit_t), 1.0, flat_horizon);

            // Reflected sky + storm clouds
            var refl_dir = reflect(-view_dir, nor);
            refl_dir.y = max(refl_dir.y, 0.015);
            let refl_sky = sky_atmosphere(safe_normalize(refl_dir), sun1_dir, sun2_dir, false);

            // Distance-broadened GGX roughness: punchy golden shimmer path (sun1) + tight cerulean glints (sun2)
            let dist_t = clamp(hit_t / 120.0, 0.0, 1.0);
            let spec1_core = eval_ocean_ggx(nor, view_dir, sun1_dir, mix(0.025, 0.14, dist_t), sun1_col * 3.5);
            let spec1_trail = eval_ocean_ggx(nor, view_dir, sun1_dir, mix(0.11, 0.34, dist_t), sun1_col * 1.4);
            let spec1 = (spec1_core + spec1_trail) * sun1_shadow;
            let spec2 = eval_ocean_ggx(nor, view_dir, sun2_dir, mix(0.014, 0.09, dist_t), sun2_col);

            // Deep slate-obsidian navy troughs + translucent emerald/cyan-teal SSS strictly through thin backlit peaks
            let h_norm = clamp((hit_pos.y + 0.2) / 2.6, 0.0, 1.0);
            let slope = clamp(1.0 - nor.y, 0.0, 1.0);
            let deep_water = vec3<f32>(0.0007, 0.0028, 0.0075);
            let back_sun = pow(max(clamp(dot(view_dir, -(sun1_dir + nor * 0.35)), 0.0, 1.0), 1e-5), 3.0);
            let sss_crest = vec3<f32>(0.02, 0.44, 0.48)
                * (back_sun * sun1_shadow * 2.8 + 0.14)
                * pow(max(h_norm, 1e-4), 2.65)
                * (0.35 + 0.65 * slope);
            let scatter_rim = vec3<f32>(0.004, 0.032, 0.058) * (0.25 + 0.75 * max(dot(nor, sun2_dir), 0.0));
            let refracted = deep_water + sss_crest + scatter_rim;

            var water_col = mix(refracted, refl_sky * 0.64, fresnel) + spec1 + spec2;

            // Subtle lacy sea foam on steep storm wave crests (distance-faded)
            let foam_fade = smoothstep(135.0, 22.0, hit_t);
            if (foam_fade > 0.01 && !flat_horizon) {
                let foam_noise = fbm2(hit_pos.xz * 0.72 + vec2<f32>(u.time * 0.45, u.time * 0.22));
                let crest_mask = smoothstep(0.50, 0.92, h_norm * 0.62 + slope * 1.25);
                let foam = crest_mask * smoothstep(0.38, 0.74, foam_noise) * foam_fade * 0.55;
                let foam_lit = vec3<f32>(0.44, 0.40, 0.38) * (0.30 + 0.70 * max(dot(nor, sun1_dir), 0.0));
                water_col = mix(water_col, foam_lit, foam);
            }

            // Seamless Beer-Lambert sea-spray mist dissolving directly into the exact horizon sky color
            let mist_ext = vec3<f32>(0.0072, 0.0082, 0.0095);
            let mist_trans = exp(-mist_ext * (hit_t * exp(-max(hit_pos.y, 0.0) * 0.055)));
            let horizon_sky = sky_atmosphere(safe_normalize(vec3<f32>(rd.x, 0.002, rd.z)), sun1_dir, sun2_dir, false);
            col = water_col * mist_trans + horizon_sky * (vec3<f32>(1.0) - mist_trans);
        }
    }

    col = col * (u.exposure * 0.85);
    dst_buf[gid.y * u.width + gid.x] = vec4<f32>(sanitize_ocean(col), 1.0);
}

@fragment
fn fs_mrt(@builtin(position) frag_pos: vec4<f32>) -> MrtOut {
    let gx = min(u32(max(frag_pos.x, 0.0)), max(u.width, 1u) - 1u);
    let gy = min(u32(max(frag_pos.y, 0.0)), max(u.height, 1u) - 1u);

    let aspect = f32(u.width) / max(1.0, f32(u.height));
    let uvx = ((f32(gx) / max(1.0, f32(u.width - 1u))) * 2.0 - 1.0) * aspect;
    let uvy = -((f32(gy) / max(1.0, f32(u.height - 1u))) * 2.0 - 1.0);

    let ro = u.cam_pos.xyz;
    let fov_tan = u.cam_pos.w;
    let rd = safe_normalize(u.cam_fwd.xyz + u.cam_right.xyz * (uvx * fov_tan) + u.cam_up.xyz * (uvy * fov_tan));

    let sun1_dir = safe_normalize(vec3<f32>(0.30, 0.142, 0.943));
    let sun1_col = vec3<f32>(10.5, 5.0, 1.4);
    let sun2_dir = safe_normalize(vec3<f32>(-0.52, 0.235, 0.821));
    let sun2_col = vec3<f32>(0.85, 1.35, 2.8);

    // Continuous sky backdrop extending cleanly behind the horizon
    let bg_rd = select(safe_normalize(vec3<f32>(rd.x, 0.002, rd.z)), rd, rd.y > 0.002);
    let bg_parts = sky_atmosphere_parts(bg_rd, sun1_dir, sun2_dir, true);
    let bg_rgb = bg_parts.base;

    var subj_rgb = vec3<f32>(0.0);
    var subj_alpha: f32 = 0.0;
    var emit_rgb = select(vec3<f32>(0.0), bg_parts.emission, rd.y > -0.001);

    var hit = false;
    var hit_t: f32 = 420.0;
    if (rd.y < -0.001 || ro.y < H_MAX) {
        var t_cur: f32 = 0.05;
        if (ro.y > H_MAX && rd.y < -0.001) {
            t_cur = max((H_MAX - ro.y) / rd.y, 0.05);
        }
        var t_prev = t_cur;
        let max_ocean_dist: f32 = 420.0;
        for (var i: i32 = 0; i < 96; i = i + 1) {
            let p = ro + rd * t_cur;
            let amp = smoothstep(380.0, 140.0, t_cur);
            let h = wave_height_base(p.xz) * amp;
            if (p.y <= h) {
                hit = true;
                break;
            }
            t_prev = t_cur;
            let clear_h = max(p.y - h, 0.14);
            let min_step = mix(0.18, 4.5, clamp(t_cur / 220.0, 0.0, 1.0));
            let step_cap = mix(2.4, 22.0, clamp(t_cur / 140.0, 0.0, 1.0));
            t_cur = t_cur + clamp(clear_h * 0.65, min_step, step_cap);
            if (t_cur > max_ocean_dist || (p.y > H_MAX + 0.5 && rd.y > 0.0)) {
                break;
            }
        }

        if (hit) {
            var lo = t_prev;
            var hi = t_cur;
            for (var b: i32 = 0; b < 8; b = b + 1) {
                let mid = 0.5 * (lo + hi);
                let pm = ro + rd * mid;
                let amp_m = smoothstep(380.0, 140.0, mid);
                if (pm.y <= wave_height_base(pm.xz) * amp_m) {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            hit_t = 0.5 * (lo + hi);
            let hit_pos = ro + rd * hit_t;
            let nor = calc_ocean_normal(hit_pos.xz, hit_t);
            let view_dir = -rd;

            let n_dot_v = clamp(dot(nor, view_dir), 0.0, 1.0);
            let fresnel = 0.02 + 0.98 * pow(max(1.0 - n_dot_v, 1e-5), 4.2);
            let sun1_shadow = ocean_shadow(hit_pos, sun1_dir, hit_t);

            var refl_dir = reflect(-view_dir, nor);
            refl_dir.y = max(refl_dir.y, 0.015);
            let refl_sky = sky_atmosphere(safe_normalize(refl_dir), sun1_dir, sun2_dir, false);

            let dist_t = clamp(hit_t / 120.0, 0.0, 1.0);
            let spec1_core = eval_ocean_ggx(nor, view_dir, sun1_dir, mix(0.025, 0.14, dist_t), sun1_col * 3.5);
            let spec1_trail = eval_ocean_ggx(nor, view_dir, sun1_dir, mix(0.11, 0.34, dist_t), sun1_col * 1.4);
            let spec1 = (spec1_core + spec1_trail) * sun1_shadow;
            let spec2 = eval_ocean_ggx(nor, view_dir, sun2_dir, mix(0.014, 0.09, dist_t), sun2_col);

            let h_norm = clamp((hit_pos.y + 0.2) / 2.6, 0.0, 1.0);
            let slope = clamp(1.0 - nor.y, 0.0, 1.0);
            let deep_water = vec3<f32>(0.0007, 0.0028, 0.0075);
            let back_sun = pow(max(clamp(dot(view_dir, -(sun1_dir + nor * 0.35)), 0.0, 1.0), 1e-5), 3.0);
            let sss_crest = vec3<f32>(0.02, 0.44, 0.48)
                * (back_sun * sun1_shadow * 2.8 + 0.14)
                * pow(max(h_norm, 1e-4), 2.65)
                * (0.35 + 0.65 * slope);
            let scatter_rim = vec3<f32>(0.004, 0.032, 0.058) * (0.25 + 0.75 * max(dot(nor, sun2_dir), 0.0));
            let refracted = deep_water + sss_crest + scatter_rim;

            var water_surf = mix(refracted, refl_sky * 0.64, fresnel);
            let foam_fade = smoothstep(135.0, 22.0, hit_t);
            if (foam_fade > 0.01) {
                let foam_noise = fbm2(hit_pos.xz * 0.72 + vec2<f32>(u.time * 0.45, u.time * 0.22));
                let crest_mask = smoothstep(0.50, 0.92, h_norm * 0.62 + slope * 1.25);
                let foam = crest_mask * smoothstep(0.38, 0.74, foam_noise) * foam_fade * 0.55;
                let foam_lit = vec3<f32>(0.44, 0.40, 0.38) * (0.30 + 0.70 * max(dot(nor, sun1_dir), 0.0));
                water_surf = mix(water_surf, foam_lit, foam);
            }

            let mist_ext = vec3<f32>(0.0072, 0.0082, 0.0095);
            let mist_trans = exp(-mist_ext * (hit_t * exp(-max(hit_pos.y, 0.0) * 0.055)));
            let horizon_sky = sky_atmosphere(safe_normalize(vec3<f32>(rd.x, 0.002, rd.z)), sun1_dir, sun2_dir, false);
            subj_rgb = water_surf * mist_trans + horizon_sky * (vec3<f32>(1.0) - mist_trans);
            subj_alpha = smoothstep(380.0, 120.0, hit_t);
            emit_rgb = (spec1 + spec2) * mist_trans;
        }
    }

    let exp_mul = u.exposure * 0.85;
    var out: MrtOut;
    out.bg = vec4<f32>(sanitize_ocean(bg_rgb * exp_mul), 1.0);
    out.subject = vec4<f32>(sanitize_ocean(subj_rgb * exp_mul), clamp(subj_alpha, 0.0, 1.0));
    out.emission = vec4<f32>(sanitize_ocean(emit_rgb * exp_mul), 1.0);
    return out;
}

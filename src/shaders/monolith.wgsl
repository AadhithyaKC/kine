// kine-mrt: bg=bg_dunes, subject=monolith_body, emission=monolith_emission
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

struct MrtOut {
    @location(0) bg: vec4<f32>,
    @location(1) subject: vec4<f32>,
    @location(2) emission: vec4<f32>,
};

fn sanitize_monolith(c: vec3<f32>) -> vec3<f32> {
    let is_bad = any(!(c == c)) || any(abs(c) > vec3<f32>(1e4));
    let safe_col = select(c, vec3<f32>(0.0), is_bad);
    return clamp(safe_col, vec3<f32>(0.0), vec3<f32>(12.0));
}

// --- Utility & Procedural Noise ---

fn safe_normalize(v: vec3<f32>) -> vec3<f32> {
    let l2 = dot(v, v);
    return select(vec3<f32>(0.0, 1.0, 0.0), v * inverseSqrt(max(l2, 1e-12)), l2 > 1e-12);
}

fn hash31(p_in: vec3<f32>) -> f32 {
    var p = fract(p_in * 0.1031);
    p = p + dot(p, p.yzx + 33.33);
    return fract((p.x + p.y) * p.z);
}

fn noise3(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u3 = f * f * (3.0 - 2.0 * f);
    let nx00 = mix(hash31(i + vec3<f32>(0.0, 0.0, 0.0)), hash31(i + vec3<f32>(1.0, 0.0, 0.0)), u3.x);
    let nx10 = mix(hash31(i + vec3<f32>(0.0, 1.0, 0.0)), hash31(i + vec3<f32>(1.0, 1.0, 0.0)), u3.x);
    let nx01 = mix(hash31(i + vec3<f32>(0.0, 0.0, 1.0)), hash31(i + vec3<f32>(1.0, 0.0, 1.0)), u3.x);
    let nx11 = mix(hash31(i + vec3<f32>(0.0, 1.0, 1.0)), hash31(i + vec3<f32>(1.0, 1.0, 1.0)), u3.x);
    return mix(mix(nx00, nx10, u3.y), mix(nx01, nx11, u3.y), u3.z);
}

fn fbm3(p_in: vec3<f32>) -> f32 {
    var p = p_in;
    var val = 0.0;
    var amp = 0.5;
    for (var i: i32 = 0; i < 3; i = i + 1) {
        val = val + amp * noise3(p);
        p = p * 2.07 + vec3<f32>(13.1, 7.7, 19.3);
        amp = amp * 0.5;
    }
    return val;
}

// --- SDF Primitives & Smooth Combinators ---

fn sd_box(p: vec3<f32>, b: vec3<f32>, bevel: f32) -> f32 {
    let q = abs(p) - b + vec3<f32>(bevel);
    return length(max(q, vec3<f32>(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0) - bevel;
}

fn sd_torus(p: vec3<f32>, t: vec2<f32>) -> f32 {
    let q = vec2<f32>(length(p.xz) - t.x, p.y);
    return length(q) - t.y;
}

fn smin(a: f32, b: f32, k: f32) -> f32 {
    let h = clamp(0.5 + 0.5 * (b - a) / max(k, 1e-4), 0.0, 1.0);
    return mix(b, a, h) - k * h * (1.0 - h);
}

fn min_mat(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return select(b, a, a.x < b.x);
}

fn carved_grid_pattern(p: vec3<f32>) -> f32 {
    let g1 = abs(fract(p * 0.5) - 0.5);
    let g2 = abs(fract(p * 2.0) - 0.5);
    let seam1 = smoothstep(0.025, 0.0, min(g1.x, min(g1.y, g1.z)));
    let seam2 = smoothstep(0.03, 0.0, min(g2.x, g2.y)) * 0.45;
    return seam1 + seam2;
}

fn monolith_center() -> vec3<f32> {
    return vec3<f32>(0.0, 3.6 + 0.38 * sin(u.time * 0.85), 0.0);
}

// Returns vec2(signed_distance, material_id) for the floating monolith + ring + core only
fn map_monolith(p: vec3<f32>) -> vec2<f32> {
    let mc = monolith_center();
    let pm = p - mc;
    let rot_ang = 0.22 * sin(u.time * 0.45);
    let cr = cos(rot_ang);
    let sr = sin(rot_ang);
    let pmr = vec3<f32>(pm.x * cr - pm.z * sr, pm.y, pm.x * sr + pm.z * cr);

    let mono_body = sd_box(pmr, vec3<f32>(1.45, 4.6, 0.95), 0.09);
    let fissure_gap = sd_box(pmr - vec3<f32>(0.0, 0.35, 0.0), vec3<f32>(2.0, 0.24, 1.5), 0.02);
    let notch_v = sd_box(pmr, vec3<f32>(0.14, 3.4, 1.3), 0.02);
    let obsidian_shell = max(mono_body, -min(fissure_gap, notch_v));

    let p_ring = vec3<f32>(pmr.x, pmr.y * 0.85 - pmr.z * 0.52, pmr.z * 0.85 + pmr.y * 0.52);
    let halo_ring = sd_torus(p_ring, vec2<f32>(3.35, 0.14));
    let obsidian_d = min(obsidian_shell, halo_ring);

    let core_sphere = length(pmr - vec3<f32>(0.0, 0.35, 0.0)) - 0.55;
    let core_bars = sd_box(pmr - vec3<f32>(0.0, 0.35, 0.0), vec3<f32>(1.32, 0.09, 0.86), 0.02);
    let core_spine = sd_box(pmr, vec3<f32>(0.06, 3.1, 0.88), 0.01);
    let energy_d = smin(core_sphere, min(core_bars, core_spine), 0.12);

    return min_mat(vec2<f32>(obsidian_d, 2.0), vec2<f32>(energy_d, 3.0));
}

fn map_scene_bg(p: vec3<f32>) -> f32 {
    let floor_d = p.y + 4.2;
    let dais1 = sd_box(p - vec3<f32>(0.0, -3.9, 0.0), vec3<f32>(7.2, 0.45, 7.2), 0.08);
    let dais2 = sd_box(p - vec3<f32>(0.0, -3.45, 0.0), vec3<f32>(4.4, 0.35, 4.4), 0.06);
    var stone_d = smin(floor_d, dais1, 0.15);
    stone_d = min(stone_d, dais2);

    let cell_z = 14.0;
    let pz_rep = p.z - cell_z * round(p.z / cell_z);
    let px = abs(p.x);
    let taper = clamp((p.y + 4.0) * 0.045, 0.0, 1.3);
    let p_pil = vec3<f32>(px - (11.2 - taper * 0.55), p.y - 9.0, pz_rep);
    let pillar_main = sd_box(p_pil, vec3<f32>(2.1, 14.5, 2.3), 0.28);
    let p_rib = vec3<f32>(px - 8.6, p.y - 5.5, pz_rep);
    let pillar_rib = sd_box(p_rib, vec3<f32>(0.75, 10.5, 1.15), 0.10);
    let pillars = smin(pillar_main, pillar_rib, 0.35);
    stone_d = smin(stone_d, pillars, 0.28);

    let p_beam = vec3<f32>(px - 7.8, p.y - 16.5, pz_rep);
    let beam_side = sd_box(p_beam, vec3<f32>(4.8, 1.85, 1.55), 0.14);
    let arch_bridge = sd_box(vec3<f32>(p.x, p.y - 18.8, pz_rep), vec3<f32>(9.5, 1.25, 1.25), 0.12);
    let skylight_cut = sd_box(vec3<f32>(p.x, p.y - 18.5, p.z), vec3<f32>(3.6, 4.5, 5.2), 0.2);
    let ceiling = max(min(beam_side, arch_bridge), -skylight_cut);
    stone_d = smin(stone_d, ceiling, 0.3);

    let wall_wave = 1.4 * sin(p.z * 0.08);
    let outer_wall = (21.5 + wall_wave) - px;
    let wall_cut = p.y - 24.0;
    let canyon = max(outer_wall, wall_cut);
    stone_d = min(stone_d, canyon);

    let cam_dist = length(p - u.cam_pos.xyz);
    let groove = carved_grid_pattern(p) * (0.016 * smoothstep(36.0, 10.0, cam_dist));
    return stone_d + groove;
}

// Returns vec2(signed_distance, material_id)
// mat_id: 1.0 = brutalist stone, 2.0 = obsidian monolith, 3.0 = gold energy core
fn map_scene(p: vec3<f32>) -> vec2<f32> {
    // 1) Floor & stepped ceremonial dais under the monolith
    let floor_d = p.y + 4.2;
    let dais1 = sd_box(p - vec3<f32>(0.0, -3.9, 0.0), vec3<f32>(7.2, 0.45, 7.2), 0.08);
    let dais2 = sd_box(p - vec3<f32>(0.0, -3.45, 0.0), vec3<f32>(4.4, 0.35, 4.4), 0.06);
    var stone_d = smin(floor_d, dais1, 0.15);
    stone_d = min(stone_d, dais2);

    // 2) Infinite domain-repeated brutalist cathedral pillars & skylight ribs along Z
    let cell_z = 14.0;
    let pz_rep = p.z - cell_z * round(p.z / cell_z);
    let px = abs(p.x);

    // Main colossal tapered buttress pillars flanking the nave
    let taper = clamp((p.y + 4.0) * 0.045, 0.0, 1.3);
    let p_pil = vec3<f32>(px - (11.2 - taper * 0.55), p.y - 9.0, pz_rep);
    let pillar_main = sd_box(p_pil, vec3<f32>(2.1, 14.5, 2.3), 0.28);

    // Inner stepped colonnade ribs
    let p_rib = vec3<f32>(px - 8.6, p.y - 5.5, pz_rep);
    let pillar_rib = sd_box(p_rib, vec3<f32>(0.75, 10.5, 1.15), 0.10);
    let pillars = smin(pillar_main, pillar_rib, 0.35);
    stone_d = smin(stone_d, pillars, 0.28);

    // Suspended geometric overhead arches / beams with wide skylight gaps for god rays
    let p_beam = vec3<f32>(px - 7.8, p.y - 16.5, pz_rep);
    let beam_side = sd_box(p_beam, vec3<f32>(4.8, 1.85, 1.55), 0.14);
    let arch_bridge = sd_box(vec3<f32>(p.x, p.y - 18.8, pz_rep), vec3<f32>(9.5, 1.25, 1.25), 0.12);
    // Cut dramatic center skylight slit over the monolith
    let skylight_cut = sd_box(vec3<f32>(p.x, p.y - 18.5, p.z), vec3<f32>(3.6, 4.5, 5.2), 0.2);
    let ceiling = max(min(beam_side, arch_bridge), -skylight_cut);
    stone_d = smin(stone_d, ceiling, 0.3);

    // Distant canyon walls framing the cathedral depth
    let wall_wave = 1.4 * sin(p.z * 0.08);
    let outer_wall = (21.5 + wall_wave) - px;
    let wall_cut = p.y - 24.0;
    let canyon = max(outer_wall, wall_cut);
    stone_d = min(stone_d, canyon);

    // Subtle carved grid relief on stone (faded smoothly with distance to prevent temporal moire)
    let cam_dist = length(p - u.cam_pos.xyz);
    let groove = carved_grid_pattern(p) * (0.016 * smoothstep(36.0, 10.0, cam_dist));
    var res = vec2<f32>(stone_d + groove, 1.0);

    // 3) Central floating obsidian-and-gold energy monolith
    let mc = monolith_center();
    let pm = p - mc;
    let rot_ang = 0.22 * sin(u.time * 0.45);
    let cr = cos(rot_ang);
    let sr = sin(rot_ang);
    let pmr = vec3<f32>(pm.x * cr - pm.z * sr, pm.y, pm.x * sr + pm.z * cr);

    // Upper & lower floating obsidian halves separated by an intense energy fissure
    let mono_body = sd_box(pmr, vec3<f32>(1.45, 4.6, 0.95), 0.09);
    let fissure_gap = sd_box(pmr - vec3<f32>(0.0, 0.35, 0.0), vec3<f32>(2.0, 0.24, 1.5), 0.02);
    let notch_v = sd_box(pmr, vec3<f32>(0.14, 3.4, 1.3), 0.02);
    let obsidian_shell = max(mono_body, -min(fissure_gap, notch_v));

    // Orbiting obsidian sanctuary ring
    let p_ring = vec3<f32>(pmr.x, pmr.y * 0.85 - pmr.z * 0.52, pmr.z * 0.85 + pmr.y * 0.52);
    let halo_ring = sd_torus(p_ring, vec2<f32>(3.35, 0.14));
    let obsidian_d = min(obsidian_shell, halo_ring);
    res = min_mat(res, vec2<f32>(obsidian_d, 2.0));

    // Glowing gold-amber HDR energy core & inscribed seams
    let core_sphere = length(pmr - vec3<f32>(0.0, 0.35, 0.0)) - 0.55;
    let core_bars = sd_box(pmr - vec3<f32>(0.0, 0.35, 0.0), vec3<f32>(1.32, 0.09, 0.86), 0.02);
    let core_spine = sd_box(pmr, vec3<f32>(0.06, 3.1, 0.88), 0.01);
    let energy_d = smin(core_sphere, min(core_bars, core_spine), 0.12);
    res = min_mat(res, vec2<f32>(energy_d, 3.0));

    return res;
}

fn calc_normal(p: vec3<f32>, t_hit: f32) -> vec3<f32> {
    let e = 0.012 * max(1.0, t_hit * 0.04);
    let d1 = map_scene(p + vec3<f32>( e, -e, -e)).x;
    let d2 = map_scene(p + vec3<f32>(-e, -e,  e)).x;
    let d3 = map_scene(p + vec3<f32>(-e,  e, -e)).x;
    let d4 = map_scene(p + vec3<f32>( e,  e,  e)).x;
    var n = safe_normalize(vec3<f32>(d1 - d2 - d3 + d4, -d1 - d2 + d3 + d4, -d1 + d2 - d3 + d4));
    // Fade and skip expensive triplanar fbm3 bump beyond t > 28.0 to eliminate distant popping
    if (t_hit < 28.0) {
        let bw = smoothstep(28.0, 12.0, t_hit) * 0.075;
        let b = (fbm3(p * 1.4) - 0.5) * bw;
        n = safe_normalize(n + vec3<f32>(b, b * 0.5, -b));
    }
    return n;
}

fn calc_soft_shadow(ro: vec3<f32>, rd: vec3<f32>, tmin: f32, tmax: f32, k: f32) -> f32 {
    var res: f32 = 1.0;
    var t = tmin;
    for (var i: i32 = 0; i < 24; i = i + 1) {
        let h = map_scene(ro + rd * t).x;
        if (h < 0.008) {
            return 0.0;
        }
        res = min(res, k * h / max(t, 0.12));
        t = t + clamp(h, 0.12, 2.2);
        if (t > tmax) {
            break;
        }
    }
    return clamp(res, 0.0, 1.0);
}

// Fast 7-step soft shadow visibility check for band-free smooth volumetric fog shafts
fn shadow_coarse(ro: vec3<f32>, rd: vec3<f32>) -> f32 {
    var vis: f32 = 1.0;
    var ts: f32 = 0.45;
    for (var s: i32 = 0; s < 7; s = s + 1) {
        let sd = map_scene(ro + rd * ts).x;
        if (sd < 0.025) {
            return 0.0;
        }
        vis = min(vis, 4.5 * sd / max(ts, 0.25));
        ts = ts + max(sd * 1.25, 1.6);
        if (ts > 34.0) {
            break;
        }
    }
    return clamp(vis, 0.0, 1.0);
}

// Fast 5-tap Ambient Occlusion
fn calc_ao(pos: vec3<f32>, nor: vec3<f32>) -> f32 {
    var occ: f32 = 0.0;
    var sca: f32 = 1.0;
    for (var i: i32 = 0; i < 5; i = i + 1) {
        let h = 0.18 + 0.85 * f32(i);
        let d = map_scene(pos + nor * h).x;
        occ = occ + (h - d) * sca;
        sca = sca * 0.62;
    }
    return clamp(1.0 - 0.24 * occ, 0.05, 1.0);
}

const PI: f32 = 3.14159265;

fn distribution_ggx(n_dot_h: f32, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let denom = (n_dot_h * n_dot_h) * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 1e-5);
}

fn geometry_schlick_ggx(n_dot_v: f32, roughness: f32) -> f32 {
    let r = roughness + 1.0;
    let k = (r * r) / 8.0;
    return n_dot_v / max(n_dot_v * (1.0 - k) + k, 1e-5);
}

fn geometry_smith(n_dot_v: f32, n_dot_l: f32, roughness: f32) -> f32 {
    return geometry_schlick_ggx(n_dot_v, roughness) * geometry_schlick_ggx(n_dot_l, roughness);
}

fn fresnel_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    return f0 + (vec3<f32>(1.0) - f0) * pow(max(clamp(1.0 - cos_theta, 0.0, 1.0), 1e-5), 5.0);
}

fn eval_pbr(
    albedo: vec3<f32>,
    metallic: f32,
    roughness: f32,
    f0_base: vec3<f32>,
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    radiance: vec3<f32>,
) -> vec3<f32> {
    let raw_n_dot_l = dot(n, l);
    let n_dot_l = max(raw_n_dot_l, 0.0);
    // Soft wrap on rough dielectrics (stone) so grazing pillar bevels blend smoothly without a hard NdotL=0 seam
    let diff_wrap = select(n_dot_l, clamp((raw_n_dot_l + 0.16) / 1.16, 0.0, 1.0), metallic < 0.05);
    if (diff_wrap <= 0.0) {
        return vec3<f32>(0.0);
    }
    let n_dot_v = max(dot(n, v), 1e-4);
    let h = safe_normalize(v + l);
    let n_dot_h = max(dot(n, h), 0.0);
    let v_dot_h = max(dot(v, h), 0.0);

    let f0 = mix(f0_base, albedo, metallic);
    let d = distribution_ggx(n_dot_h, roughness);
    let g = geometry_smith(n_dot_v, max(n_dot_l, 1e-4), roughness);
    let f = fresnel_schlick(v_dot_h, f0);

    let spec = min((d * g * f) / max(4.0 * n_dot_v * max(n_dot_l, 1e-4), 1e-4), vec3<f32>(8.0)) * n_dot_l;
    let k_d = (vec3<f32>(1.0) - f) * (1.0 - metallic);
    let diff = ((k_d * albedo) / PI) * diff_wrap;
    return (diff + spec) * radiance;
}

fn hg_phase(cos_th: f32, g: f32) -> f32 {
    let g2 = g * g;
    return (1.0 - g2) / max(4.0 * 3.14159265 * pow(max(1.0 + g2 - 2.0 * g * cos_th, 0.04), 1.5), 1e-4);
}

fn sky_atmosphere(rd: vec3<f32>, sun_dir: vec3<f32>) -> vec3<f32> {
    let up_f = clamp(rd.y, 0.0, 1.0);
    let hor_f = max(exp(-abs(rd.y) * 5.2), 1e-5);
    let cos_th = dot(rd, sun_dir);
    let sun_dot = max(cos_th, 1e-5);

    // Rayleigh deep burnt-obsidian/slate sky + Mie Arrakis copper-amber horizon
    let zenith = vec3<f32>(0.015, 0.012, 0.024);
    let horizon = vec3<f32>(0.78, 0.24, 0.04);
    let rayleigh = 0.75 * (1.0 + cos_th * cos_th) * vec3<f32>(0.025, 0.032, 0.065);
    let mie_sky = vec3<f32>(1.0, 0.36, 0.07) * (hg_phase(cos_th, 0.78) * 1.35);

    var sky = mix(zenith, horizon, pow(hor_f, 1.25) * 0.90 + (1.0 - up_f) * 0.15);
    sky = sky + rayleigh * 0.35 + mie_sky;
    sky = sky + vec3<f32>(11.0, 5.2, 1.3) * pow(sun_dot, 160.0);
    return sky;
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

    let sun_dir = safe_normalize(vec3<f32>(0.48, 0.34, 0.81));
    let sun_col = vec3<f32>(18.0, 7.4, 1.8);
    let sun_vol_col = vec3<f32>(10.5, 4.3, 1.05);
    let mc = monolith_center();
    let core_pos = mc + vec3<f32>(0.0, 0.35, 0.0);

    // 1) Primary SDF Raymarch (stable distance-scaled hit threshold)
    var t: f32 = 0.05;
    var mat_id: f32 = 0.0;
    let max_dist: f32 = 115.0;
    var hit = false;

    for (var i: i32 = 0; i < 140; i = i + 1) {
        let p = ro + rd * t;
        let d = map_scene(p);
        if (d.x < 0.0015 * max(1.0, t)) {
            mat_id = d.y;
            hit = true;
            break;
        }
        t = t + d.x * 0.90;
        if (t > max_dist) {
            break;
        }
    }

    var col = sky_atmosphere(rd, sun_dir);
    let hit_t = select(max_dist, t, hit);

    if (hit) {
        let pos = ro + rd * t;
        let nor = calc_normal(pos, t);
        let view_dir = -rd;

        if (mat_id > 2.5) {
            // Molten-gold HDR energy core (capped cleanly inside HDR budget)
            let pulse = 0.90 + 0.14 * sin(u.time * 2.2 + pos.y * 2.0);
            col = vec3<f32>(11.5, 4.8, 0.95) * pulse;
        } else {
            let ao = calc_ao(pos, nor);
            let sh = calc_soft_shadow(pos + nor * 0.04, sun_dir, 0.10, 48.0, 4.5);

            // Microfacet PBR material parameters (stone vs polished dais vs metallic obsidian)
            let n_tex = fbm3(pos * 0.65);
            var albedo = vec3<f32>(0.095, 0.046, 0.022) * (0.62 + 0.68 * n_tex);
            var metallic: f32 = 0.0;
            var roughness: f32 = clamp(0.68 - 0.24 * n_tex, 0.36, 0.88);
            var f0_base = vec3<f32>(0.04);
            var is_stone = 1.0;

            if (mat_id > 1.5) {
                albedo = vec3<f32>(0.012, 0.010, 0.014);
                metallic = 0.35;
                roughness = 0.18;
                f0_base = vec3<f32>(0.06, 0.05, 0.045);
                is_stone = 0.15;
            } else if (pos.y < -4.05) {
                albedo = albedo * 0.55;
                roughness = clamp(0.28 + 0.14 * n_tex, 0.20, 0.46);
            }

            // Direct sunlit GGX + Smith + Schlick PBR
            let direct_pbr = eval_pbr(albedo, metallic, roughness, f0_base, nor, view_dir, sun_dir, sun_col * sh);

            // Local molten-gold GGX PBR illumination from floating monolith energy core
            let to_core = core_pos - pos;
            let core_d2 = dot(to_core, to_core);
            let core_dir = to_core / max(sqrt(max(core_d2, 1e-6)), 1e-3);
            let core_rad = vec3<f32>(24.0, 9.4, 1.8) / max(1.0 + 0.12 * core_d2, 1e-4);
            let core_pbr = eval_pbr(albedo, metallic, roughness, f0_base, nor, view_dir, core_dir, core_rad);

            // Crushed sky ambient + analytical copper-amber sand/stone bounce (color bleeding)
            let sky_fill = albedo * vec3<f32>(0.012, 0.014, 0.028) * (0.5 + 0.5 * nor.y) * ao;
            let back_bounce = 0.35 + 0.65 * max(dot(nor, -sun_dir), 0.0);
            let sand_bounce = albedo * vec3<f32>(0.65, 0.20, 0.04) * clamp(0.5 - 0.5 * nor.y + 0.25, 0.0, 1.0) * back_bounce * ao;

            // Cheap SSS approximation on sunlit stone edges & dust-rims
            let wrap_diff = max(0.0, (dot(nor, sun_dir) + 0.45) / 1.45);
            let back_lit = pow(max(clamp(dot(view_dir, -(sun_dir + nor * 0.35)), 0.0, 1.0), 1e-5), 4.0);
            let edge_thin = smoothstep(0.25, 1.0, 1.0 - ao * 0.65);
            let sss = vec3<f32>(0.95, 0.32, 0.05) * (back_lit * 0.55 + wrap_diff * 0.08) * edge_thin * (0.25 + 0.75 * sh) * is_stone;

            col = direct_pbr + core_pbr + sky_fill + sand_bounce + sss;
        }
    }

    // 2) Smooth 24-Step Fixed-Offset Volumetric Rayleigh + Mie God Rays (zero stipple noise!)
    let vol_max = min(hit_t, 72.0);
    let vol_steps: i32 = 24;
    let cos_th = dot(rd, sun_dir);
    let phase_mie = hg_phase(cos_th, 0.78);
    let phase_rayleigh = 0.75 * (1.0 + cos_th * cos_th);
    let scatter_mie = vec3<f32>(1.0, 0.36, 0.06) * (phase_mie * 2.1);
    let scatter_ray = vec3<f32>(0.022, 0.035, 0.075) * (phase_rayleigh * 0.12);
    let beta_r = vec3<f32>(0.0028, 0.0055, 0.0115);
    let ext_coeff = beta_r + vec3<f32>(0.009, 0.0105, 0.013);

    var vol_acc = vec3<f32>(0.0);
    var vol_trans = vec3<f32>(1.0);
    for (var v: i32 = 0; v < vol_steps; v = v + 1) {
        let u0 = f32(v) / f32(vol_steps);
        let u1 = f32(v + 1) / f32(vol_steps);
        let t0 = vol_max * (u0 * u0);
        let t1 = vol_max * (u1 * u1);
        let ds = max(t1 - t0, 1e-4);
        let tv = 0.5 * (t0 + t1);
        let vp = ro + rd * tv;

        let height_dust = exp(-max(vp.y + 4.0, 0.0) * 0.065);
        let dust = 0.0145 * height_dust;

        // Fast 7-step coarse shadow visibility check
        let sun_vis = shadow_coarse(vp, sun_dir);

        // Core volumetric aura around the floating energy monolith
        let d_core2 = dot(vp - core_pos, vp - core_pos);
        let core_aura = vec3<f32>(2.4, 0.92, 0.18) / max(1.0 + 0.28 * d_core2, 1e-4);

        let ray_in = sun_vol_col * sun_vis * (scatter_mie + scatter_ray);
        let step_trans = exp(-ext_coeff * (ds * (0.45 + 1.15 * height_dust)));
        vol_acc = vol_acc + vol_trans * ((ray_in + core_aura * 0.35) * (dust * ds));
        vol_trans = vol_trans * step_trans;
    }

    col = (col * vol_trans + vol_acc) * (u.exposure * 0.78);
    // Chiaroscuro shadow crush into deep burnt-espresso / obsidian
    let luma = dot(col, vec3<f32>(0.2126, 0.7152, 0.0722));
    let crush = smoothstep(0.0, 0.055, luma);
    col = col * mix(0.32, 1.0, crush);

    // Global NaN/Inf sanitizer + strict 12.0 linear HDR ceiling clamp
    let is_bad = any(!(col == col)) || any(abs(col) > vec3<f32>(1e4));
    let safe_col = select(col, vec3<f32>(0.0), is_bad);
    dst_buf[gid.y * u.width + gid.x] = vec4<f32>(clamp(safe_col, vec3<f32>(0.0), vec3<f32>(12.0)), 1.0);
}

fn shade_monolith_surface(
    pos: vec3<f32>,
    t: f32,
    mat_id: f32,
    view_dir: vec3<f32>,
    sun_dir: vec3<f32>,
    sun_col: vec3<f32>,
    core_pos: vec3<f32>,
) -> vec3<f32> {
    let nor = calc_normal(pos, t);
    let ao = calc_ao(pos, nor);
    let sh = calc_soft_shadow(pos + nor * 0.04, sun_dir, 0.10, 48.0, 4.5);

    let n_tex = fbm3(pos * 0.65);
    var albedo = vec3<f32>(0.095, 0.046, 0.022) * (0.62 + 0.68 * n_tex);
    var metallic: f32 = 0.0;
    var roughness: f32 = clamp(0.68 - 0.24 * n_tex, 0.36, 0.88);
    var f0_base = vec3<f32>(0.04);
    var is_stone = 1.0;

    if (mat_id > 1.5) {
        albedo = vec3<f32>(0.012, 0.010, 0.014);
        metallic = 0.35;
        roughness = 0.18;
        f0_base = vec3<f32>(0.06, 0.05, 0.045);
        is_stone = 0.15;
    } else if (pos.y < -4.05) {
        albedo = albedo * 0.55;
        roughness = clamp(0.28 + 0.14 * n_tex, 0.20, 0.46);
    }

    let direct_pbr = eval_pbr(albedo, metallic, roughness, f0_base, nor, view_dir, sun_dir, sun_col * sh);
    let to_core = core_pos - pos;
    let core_d2 = dot(to_core, to_core);
    let core_dir = to_core / max(sqrt(max(core_d2, 1e-6)), 1e-3);
    let core_rad = vec3<f32>(24.0, 9.4, 1.8) / max(1.0 + 0.12 * core_d2, 1e-4);
    let core_pbr = eval_pbr(albedo, metallic, roughness, f0_base, nor, view_dir, core_dir, core_rad);

    let sky_fill = albedo * vec3<f32>(0.012, 0.014, 0.028) * (0.5 + 0.5 * nor.y) * ao;
    let back_bounce = 0.35 + 0.65 * max(dot(nor, -sun_dir), 0.0);
    let sand_bounce = albedo * vec3<f32>(0.65, 0.20, 0.04) * clamp(0.5 - 0.5 * nor.y + 0.25, 0.0, 1.0) * back_bounce * ao;

    let wrap_diff = max(0.0, (dot(nor, sun_dir) + 0.45) / 1.45);
    let back_lit = pow(max(clamp(dot(view_dir, -(sun_dir + nor * 0.35)), 0.0, 1.0), 1e-5), 4.0);
    let edge_thin = smoothstep(0.25, 1.0, 1.0 - ao * 0.65);
    let sss = vec3<f32>(0.95, 0.32, 0.05) * (back_lit * 0.55 + wrap_diff * 0.08) * edge_thin * (0.25 + 0.75 * sh) * is_stone;
    return direct_pbr + core_pbr + sky_fill + sand_bounce + sss;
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

    let sun_dir = safe_normalize(vec3<f32>(0.48, 0.34, 0.81));
    let sun_col = vec3<f32>(18.0, 7.4, 1.8);
    let sun_vol_col = vec3<f32>(10.5, 4.3, 1.05);
    let mc = monolith_center();
    let core_pos = mc + vec3<f32>(0.0, 0.35, 0.0);

    var t: f32 = 0.05;
    var mat_id: f32 = 0.0;
    let max_dist: f32 = 115.0;
    var hit = false;
    var min_subj_d: f32 = 1e6;
    var min_subj_t: f32 = 1.0;

    for (var i: i32 = 0; i < 140; i = i + 1) {
        let p = ro + rd * t;
        let d = map_scene(p);
        if (length(p - mc) < 6.5) {
            let sm = map_monolith(p);
            if (sm.x < min_subj_d) {
                min_subj_d = sm.x;
                min_subj_t = t;
            }
        }
        if (d.x < 0.0015 * max(1.0, t)) {
            mat_id = d.y;
            hit = true;
            break;
        }
        t = t + d.x * 0.90;
        if (t > max_dist) {
            break;
        }
    }

    let hit_t = select(max_dist, t, hit);
    let view_dir = -rd;
    var bg_col = sky_atmosphere(rd, sun_dir);
    var subj_col = vec3<f32>(0.0);
    var subj_alpha: f32 = 0.0;
    var core_emit = vec3<f32>(0.0);

    if (hit && mat_id < 1.5) {
        bg_col = shade_monolith_surface(ro + rd * t, t, 1.0, view_dir, sun_dir, sun_col, core_pos);
    } else if (hit && mat_id >= 1.5) {
        // Trace cathedral stone/sky behind the floating monolith so bg_dunes stays seamless
        var tb = t + 0.35;
        var hit_bg = false;
        for (var ib: i32 = 0; ib < 90; ib = ib + 1) {
            let pb = ro + rd * tb;
            let db = map_scene_bg(pb);
            if (db < 0.002 * max(1.0, tb)) {
                hit_bg = true;
                break;
            }
            tb = tb + max(db * 0.90, 0.08);
            if (tb > max_dist) {
                break;
            }
        }
        if (hit_bg) {
            bg_col = shade_monolith_surface(ro + rd * tb, tb, 1.0, view_dir, sun_dir, sun_col, core_pos);
        }

        subj_alpha = 1.0;
        if (mat_id > 2.5) {
            let pos = ro + rd * t;
            let pulse = 0.90 + 0.14 * sin(u.time * 2.2 + pos.y * 2.0);
            core_emit = vec3<f32>(5.4, 2.25, 0.46) * pulse;
            subj_col = vec3<f32>(0.0);
        } else {
            subj_col = shade_monolith_surface(ro + rd * t, t, 2.0, view_dir, sun_dir, sun_col, core_pos);
        }
    }

    // SDF pixel-cone silhouette anti-aliasing for monolith_body against bg_dunes
    if ((!hit || mat_id < 1.5) && min_subj_d < 0.35) {
        let hit_eps = 0.0015 * max(1.0, min_subj_t);
        let px_rad = max(min_subj_t * fov_tan * 2.5 / max(f32(u.height), 1.0), 0.004);
        let aa = smoothstep(hit_eps + px_rad, hit_eps, min_subj_d);
        if (aa > 0.002) {
            subj_alpha = aa;
            subj_col = shade_monolith_surface(ro + rd * min_subj_t, min_subj_t, 2.0, view_dir, sun_dir, sun_col, core_pos);
        }
    }

    let vol_max = min(hit_t, 72.0);
    let vol_steps: i32 = 24;
    let cos_th = dot(rd, sun_dir);
    let phase_mie = hg_phase(cos_th, 0.78);
    let phase_rayleigh = 0.75 * (1.0 + cos_th * cos_th);
    let scatter_mie = vec3<f32>(1.0, 0.36, 0.06) * (phase_mie * 2.1);
    let scatter_ray = vec3<f32>(0.022, 0.035, 0.075) * (phase_rayleigh * 0.12);
    let beta_r = vec3<f32>(0.0028, 0.0055, 0.0115);
    let ext_coeff = beta_r + vec3<f32>(0.009, 0.0105, 0.013);

    var vol_acc = vec3<f32>(0.0);
    var vol_trans = vec3<f32>(1.0);
    for (var v: i32 = 0; v < vol_steps; v = v + 1) {
        let u0 = f32(v) / f32(vol_steps);
        let u1 = f32(v + 1) / f32(vol_steps);
        let t0 = vol_max * (u0 * u0);
        let t1 = vol_max * (u1 * u1);
        let ds = max(t1 - t0, 1e-4);
        let tv = 0.5 * (t0 + t1);
        let vp = ro + rd * tv;

        let height_dust = exp(-max(vp.y + 4.0, 0.0) * 0.065);
        let dust = 0.0145 * height_dust;
        let sun_vis = shadow_coarse(vp, sun_dir);
        let d_core2 = dot(vp - core_pos, vp - core_pos);
        let core_aura = vec3<f32>(2.4, 0.92, 0.18) / max(1.0 + 0.28 * d_core2, 1e-4);

        let ray_in = sun_vol_col * sun_vis * (scatter_mie + scatter_ray);
        let step_trans = exp(-ext_coeff * (ds * (0.45 + 1.15 * height_dust)));
        vol_acc = vol_acc + vol_trans * ((ray_in + core_aura * 0.35) * (dust * ds));
        vol_trans = vol_trans * step_trans;
    }

    let exp_mul = u.exposure * 0.78;
    var bg_fin = (bg_col * vol_trans) * exp_mul;
    let bg_luma = dot(bg_fin, vec3<f32>(0.2126, 0.7152, 0.0722));
    bg_fin = bg_fin * mix(0.32, 1.0, smoothstep(0.0, 0.055, bg_luma));

    var subj_fin = (subj_col * vol_trans) * exp_mul;
    let subj_luma = dot(subj_fin, vec3<f32>(0.2126, 0.7152, 0.0722));
    subj_fin = subj_fin * mix(0.32, 1.0, smoothstep(0.0, 0.055, subj_luma));

    let raw_emit = (core_emit * vol_trans + vol_acc * 0.85) * exp_mul;
    let emit_luma = dot(raw_emit, vec3<f32>(0.2126, 0.7152, 0.0722));
    let emit_soft = raw_emit / (1.0 + 0.14 * max(emit_luma, 0.0));
    let emit_fin = emit_soft * smoothstep(0.0, 0.008, emit_luma);

    var out: MrtOut;
    out.bg = vec4<f32>(sanitize_monolith(bg_fin), 1.0);
    out.subject = vec4<f32>(sanitize_monolith(subj_fin), clamp(subj_alpha, 0.0, 1.0));
    out.emission = vec4<f32>(sanitize_monolith(emit_fin), 1.0);
    return out;
}

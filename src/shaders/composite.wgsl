struct CompositeUniforms {
    dst_w: u32,
    dst_h: u32,
    src_w: u32,
    src_h: u32,
    pos_x: f32,
    pos_y: f32,
    scale_x: f32,
    scale_y: f32,
    rot_cos: f32,
    rot_sin: f32,
    anchor_x: f32,
    anchor_y: f32,
    opacity: f32,
    blend_mode: u32,
    is_srgb_u8: u32,
    hdr_gain: f32,
    override_rgba: vec4<f32>,
    matte_mode: u32,
    matte_src_w: u32,
    matte_src_h: u32,
    matte_is_srgb_u8: u32,
    matte_pos_x: f32,
    matte_pos_y: f32,
    matte_scale_x: f32,
    matte_scale_y: f32,
    matte_rot_cos: f32,
    matte_rot_sin: f32,
    matte_anchor_x: f32,
    matte_anchor_y: f32,
    matte_opacity: f32,
    pad0: f32,
    pad1: f32,
    pad2: f32,
};

@group(0) @binding(0) var<uniform> u: CompositeUniforms;
@group(0) @binding(1) var src_tex: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> dst_buf: array<vec4<f32>>;
@group(0) @binding(3) var matte_tex: texture_2d<f32>;

fn sanitize_hdr(c: vec3<f32>) -> vec3<f32> {
    let is_bad = any(!(c == c)) || any(abs(c) > vec3<f32>(65000.0));
    return select(clamp(c, vec3<f32>(0.0), vec3<f32>(64.0)), vec3<f32>(0.0), is_bad);
}

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let clamped = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    let low = clamped / 12.92;
    let high = pow(max((clamped + vec3<f32>(0.055)) / 1.055, vec3<f32>(0.0)), vec3<f32>(2.4));
    return select(high, low, clamped <= vec3<f32>(0.04045));
}

fn load_tex_tap(
    tex: texture_2d<f32>,
    ix: u32,
    iy: u32,
    is_srgb_u8: u32,
    hdr_gain: f32,
    ovr: vec4<f32>,
) -> vec4<f32> {
    let raw = textureLoad(tex, vec2<i32>(i32(ix), i32(iy)), 0);
    let a = clamp(select(raw.a, 0.0, !(raw.a == raw.a)), 0.0, 1.0);
    if (ovr.a > 0.0) {
        let ovr_lin = sanitize_hdr(srgb_to_linear(ovr.rgb) * hdr_gain);
        let eff_a = a * clamp(ovr.a, 0.0, 1.0);
        return vec4<f32>(ovr_lin * eff_a, eff_a);
    }
    if (is_srgb_u8 != 0u) {
        let lin = sanitize_hdr(srgb_to_linear(raw.rgb) * hdr_gain);
        return vec4<f32>(lin * a, a);
    }
    let lin = sanitize_hdr(raw.rgb * hdr_gain);
    return vec4<f32>(lin, a);
}

fn map_to_local(
    p: vec2<f32>,
    pos_x: f32,
    pos_y: f32,
    scale_x: f32,
    scale_y: f32,
    rot_cos: f32,
    rot_sin: f32,
    anchor_x: f32,
    anchor_y: f32,
    tex_w: u32,
    tex_h: u32,
) -> vec2<f32> {
    let sx_scale = select(scale_x, 1e-5, abs(scale_x) < 1e-5);
    let sy_scale = select(scale_y, 1e-5, abs(scale_y) < 1e-5);
    let d = p - vec2<f32>(pos_x, pos_y);
    let r = vec2<f32>(
        d.x * rot_cos + d.y * rot_sin,
        -d.x * rot_sin + d.y * rot_cos
    );
    return vec2<f32>(r.x / sx_scale, r.y / sy_scale)
         + vec2<f32>(anchor_x * f32(tex_w), anchor_y * f32(tex_h));
}

fn sample_bilinear_tex(
    tex: texture_2d<f32>,
    q: vec2<f32>,
    tw: u32,
    th: u32,
    is_srgb_u8: u32,
    hdr_gain: f32,
    ovr: vec4<f32>,
) -> vec4<f32> {
    let fx = clamp(q.x - 0.5, 0.0, f32(tw - 1u));
    let fy = clamp(q.y - 0.5, 0.0, f32(th - 1u));
    let x0 = u32(floor(fx));
    let y0 = u32(floor(fy));
    let x1 = min(x0 + 1u, tw - 1u);
    let y1 = min(y0 + 1u, th - 1u);
    let tx = fx - f32(x0);
    let ty = fy - f32(y0);

    let p00 = load_tex_tap(tex, x0, y0, is_srgb_u8, hdr_gain, ovr);
    let p10 = load_tex_tap(tex, x1, y0, is_srgb_u8, hdr_gain, ovr);
    let p01 = load_tex_tap(tex, x0, y1, is_srgb_u8, hdr_gain, ovr);
    let p11 = load_tex_tap(tex, x1, y1, is_srgb_u8, hdr_gain, ovr);
    return mix(mix(p00, p10, tx), mix(p01, p11, tx), ty);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.dst_w || gid.y >= u.dst_h) { return; }
    if (u.src_w == 0u || u.src_h == 0u) { return; }

    let op = clamp(u.opacity, 0.0, 1.0);
    if (op <= 1e-5) { return; }

    let p = vec2<f32>(f32(gid.x) + 0.5, f32(gid.y) + 0.5);
    let q = map_to_local(
        p, u.pos_x, u.pos_y, u.scale_x, u.scale_y, u.rot_cos, u.rot_sin,
        u.anchor_x, u.anchor_y, u.src_w, u.src_h
    );
    if (q.x < 0.0 || q.y < 0.0 || q.x > f32(u.src_w) || q.y > f32(u.src_h)) {
        return;
    }
    if (u.pad0 > 0.0 && u.pad1 > 0.0) {
        let min_x = u.anchor_x * (f32(u.src_w) - u.pad0);
        let min_y = u.anchor_y * (f32(u.src_h) - u.pad1);
        if (q.x < min_x || q.y < min_y || q.x > min_x + u.pad0 || q.y > min_y + u.pad1) {
            return;
        }
    }

    var s = sample_bilinear_tex(
        src_tex, q, u.src_w, u.src_h, u.is_srgb_u8, u.hdr_gain, u.override_rgba
    ) * op;
    if (s.a <= 1e-5) { return; }

    // Optional Alpha / Luma Track Matte
    if (u.matte_mode != 0u) {
        var m = vec4<f32>(0.0);
        if (u.matte_src_w > 0u && u.matte_src_h > 0u) {
            let qm = map_to_local(
                p, u.matte_pos_x, u.matte_pos_y, u.matte_scale_x, u.matte_scale_y,
                u.matte_rot_cos, u.matte_rot_sin, u.matte_anchor_x, u.matte_anchor_y,
                u.matte_src_w, u.matte_src_h
            );
            if (qm.x >= 0.0 && qm.y >= 0.0 && qm.x <= f32(u.matte_src_w) && qm.y <= f32(u.matte_src_h)) {
                m = sample_bilinear_tex(
                    matte_tex, qm, u.matte_src_w, u.matte_src_h, u.matte_is_srgb_u8,
                    1.0, vec4<f32>(0.0)
                ) * clamp(u.matte_opacity, 0.0, 1.0);
            }
        }
        let luma = clamp(dot(sanitize_hdr(m.rgb), vec3<f32>(0.2126, 0.7152, 0.0722)), 0.0, 1.0);
        var mf: f32;
        if (u.matte_mode == 1u) {
            mf = clamp(m.a, 0.0, 1.0);
        } else if (u.matte_mode == 2u) {
            mf = luma;
        } else if (u.matte_mode == 3u) {
            mf = 1.0 - clamp(m.a, 0.0, 1.0);
        } else {
            mf = 1.0 - luma;
        }
        s = s * mf;
        if (s.a <= 1e-5) { return; }
    }

    let idx = gid.y * u.dst_w + gid.x;
    let d_raw = dst_buf[idx];
    let d_rgb = sanitize_hdr(d_raw.rgb);
    let d_a = clamp(select(d_raw.a, 0.0, !(d_raw.a == d_raw.a)), 0.0, 1.0);

    var out_rgb: vec3<f32>;
    if (u.blend_mode == 1u) {
        out_rgb = d_rgb + s.rgb;
    } else if (u.blend_mode == 2u) {
        out_rgb = d_rgb + s.rgb - clamp(d_rgb, vec3<f32>(0.0), vec3<f32>(1.0)) * s.rgb;
    } else if (u.blend_mode == 3u) {
        let s_straight = s.rgb / max(s.a, 1e-5);
        out_rgb = d_rgb * (1.0 - s.a) + (d_rgb * s_straight) * s.a;
    } else {
        out_rgb = s.rgb + d_rgb * (1.0 - s.a);
    }

    let out_a = clamp(s.a + d_a * (1.0 - s.a), 0.0, 1.0);
    dst_buf[idx] = vec4<f32>(sanitize_hdr(out_rgb), out_a);
}

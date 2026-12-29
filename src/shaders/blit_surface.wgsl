struct BlitUniforms {
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    is_srgb_surface: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
};

@group(0) @binding(0) var<uniform> u: BlitUniforms;
@group(0) @binding(1) var<storage, read> pack_u32: array<u32>;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    // Fullscreen triangle covering clip space [-1..3]
    let x = f32((vid << 1u) & 2u) * 2.0 - 1.0;
    let y = f32(vid & 2u) * 2.0 - 1.0;
    var out: VsOut;
    out.pos = vec4<f32>(x, -y, 0.0, 1.0);
    out.uv = vec2<f32>((x + 1.0) * 0.5, (y + 1.0) * 0.5);
    return out;
}

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let cl = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    let low = cl / 12.92;
    let high = pow(max((cl + vec3<f32>(0.055)) / 1.055, vec3<f32>(0.0)), vec3<f32>(2.4));
    return select(high, low, cl <= vec3<f32>(0.04045));
}

fn load_u8(ix: u32, iy: u32) -> vec3<f32> {
    let idx = iy * u.src_w + ix;
    return unpack4x8unorm(pack_u32[idx]).rgb;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let fx = clamp(in.uv.x * f32(u.src_w) - 0.5, 0.0, f32(u.src_w - 1u));
    let fy = clamp(in.uv.y * f32(u.src_h) - 0.5, 0.0, f32(u.src_h - 1u));
    let x0 = u32(floor(fx));
    let y0 = u32(floor(fy));
    let x1 = min(x0 + 1u, u.src_w - 1u);
    let y1 = min(y0 + 1u, u.src_h - 1u);
    let tx = fx - f32(x0);
    let ty = fy - f32(y0);

    let c00 = load_u8(x0, y0);
    let c10 = load_u8(x1, y0);
    let c01 = load_u8(x0, y1);
    let c11 = load_u8(x1, y1);
    var rgb = mix(mix(c00, c10, tx), mix(c01, c11, tx), ty);

    // Optional Reels/Shorts/TikTok UI safe-zone preview overlay (u.pad0 != 0u)
    if (u.pad0 != 0u) {
        let top_band = in.uv.y < 0.14;
        let bot_band = in.uv.y > 0.80;
        let right_band = in.uv.x > 0.85 && !top_band && !bot_band;
        if (top_band || bot_band || right_band) {
            rgb = mix(rgb, vec3<f32>(0.02, 0.04, 0.08), 0.35);
        }
        let px = 1.5 / max(1.0, f32(u.dst_w));
        let py = 1.5 / max(1.0, f32(u.dst_h));
        let on_top = abs(in.uv.y - 0.14) < py;
        let on_bot = abs(in.uv.y - 0.80) < py;
        let on_right = abs(in.uv.x - 0.85) < px && in.uv.y >= 0.14 && in.uv.y <= 0.80;
        if (on_top || on_bot || on_right) {
            rgb = mix(rgb, vec3<f32>(0.22, 0.74, 0.97), 0.75);
        }
    }

    let out_rgb = select(rgb, srgb_to_linear(rgb), u.is_srgb_surface != 0u);
    return vec4<f32>(out_rgb, 1.0);
}

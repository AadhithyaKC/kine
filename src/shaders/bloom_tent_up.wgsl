struct BloomMipUniforms {
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
};

@group(0) @binding(0) var<uniform> u: BloomMipUniforms;
@group(0) @binding(1) var<storage, read> src_buf: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst_buf: array<vec4<f32>>;

fn sanitize_hdr(c: vec3<f32>) -> vec3<f32> {
    let is_bad = any(!(c == c)) || any(abs(c) > vec3<f32>(65000.0));
    return select(clamp(c, vec3<f32>(0.0), vec3<f32>(64.0)), vec3<f32>(0.0), is_bad);
}

fn load_clean(ix: i32, iy: i32) -> vec4<f32> {
    let cx = clamp(ix, 0, i32(u.src_w) - 1);
    let cy = clamp(iy, 0, i32(u.src_h) - 1);
    let tap = src_buf[u32(cy) * u.src_w + u32(cx)];
    return vec4<f32>(sanitize_hdr(tap.rgb), clamp(tap.a, 0.0, 1.0));
}

fn sample_bilinear(uv: vec2<f32>) -> vec4<f32> {
    let fx = clamp(uv.x * f32(u.src_w) - 0.5, 0.0, f32(u.src_w - 1u));
    let fy = clamp(uv.y * f32(u.src_h) - 0.5, 0.0, f32(u.src_h - 1u));
    let x0 = i32(floor(fx));
    let y0 = i32(floor(fy));
    let tx = fx - f32(x0);
    let ty = fy - f32(y0);
    let p00 = load_clean(x0, y0);
    let p10 = load_clean(x0 + 1, y0);
    let p01 = load_clean(x0, y0 + 1);
    let p11 = load_clean(x0 + 1, y0 + 1);
    return mix(mix(p00, p10, tx), mix(p01, p11, tx), ty);
}

// 9-tap 3x3 tent filter upsample accumulated onto the higher-res mip
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.dst_w || gid.y >= u.dst_h) { return; }
    let uv = (vec2<f32>(f32(gid.x), f32(gid.y)) + 0.5) / vec2<f32>(f32(u.dst_w), f32(u.dst_h));
    let texel = 1.0 / vec2<f32>(f32(u.src_w), f32(u.src_h));

    let a = sample_bilinear(uv + vec2<f32>(-1.0, -1.0) * texel);
    let b = sample_bilinear(uv + vec2<f32>( 0.0, -1.0) * texel);
    let c = sample_bilinear(uv + vec2<f32>( 1.0, -1.0) * texel);

    let d = sample_bilinear(uv + vec2<f32>(-1.0,  0.0) * texel);
    let e = sample_bilinear(uv);
    let f = sample_bilinear(uv + vec2<f32>( 1.0,  0.0) * texel);

    let g = sample_bilinear(uv + vec2<f32>(-1.0,  1.0) * texel);
    let h = sample_bilinear(uv + vec2<f32>( 0.0,  1.0) * texel);
    let i = sample_bilinear(uv + vec2<f32>( 1.0,  1.0) * texel);

    let tent = (a + c + g + i) * 0.0625 + (b + d + f + h) * 0.125 + e * 0.25;
    let idx = gid.y * u.dst_w + gid.x;
    let prev = dst_buf[idx];
    let out_rgb = sanitize_hdr(sanitize_hdr(prev.rgb) * 0.55 + tent.rgb * 0.65);
    let out_a = clamp(prev.a * 0.55 + tent.a * 0.65, 0.0, 1.0);
    dst_buf[idx] = vec4<f32>(out_rgb, out_a);
}

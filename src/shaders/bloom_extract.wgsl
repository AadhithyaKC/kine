struct BloomUniforms {
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    threshold: f32,
    pad0: f32,
    pad1: f32,
    pad2: f32,
    tint: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: BloomUniforms;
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

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.dst_w || gid.y >= u.dst_h) { return; }
    let uv = (vec2<f32>(f32(gid.x), f32(gid.y)) + 0.5) / vec2<f32>(f32(u.dst_w), f32(u.dst_h));
    let off = 0.25 / vec2<f32>(f32(u.dst_w), f32(u.dst_h));
    let t00 = sample_bilinear(uv + vec2<f32>(-off.x, -off.y));
    let t10 = sample_bilinear(uv + vec2<f32>( off.x, -off.y));
    let t01 = sample_bilinear(uv + vec2<f32>(-off.x,  off.y));
    let t11 = sample_bilinear(uv + vec2<f32>( off.x,  off.y));
    let rgb = 0.25 * (t00.rgb + t10.rgb + t01.rgb + t11.rgb);
    let a = clamp(0.25 * (t00.a + t10.a + t01.a + t11.a), 0.0, 1.0);
    let luma = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    let excess = max(0.0, luma - u.threshold) / max(luma, 1e-5);
    let out_rgb = sanitize_hdr(rgb * excess * u.tint.rgb);
    dst_buf[gid.y * u.dst_w + gid.x] = vec4<f32>(out_rgb, clamp(excess * a, 0.0, 1.0));
}

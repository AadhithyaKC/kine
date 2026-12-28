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
    var rgb = sanitize_hdr(tap.rgb);
    let luma = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    if (luma > 2.5) {
        let compressed = 2.5 + (luma - 2.5) / (1.0 + (luma - 2.5) * 0.45);
        rgb = rgb * (compressed / max(luma, 1e-5));
    }
    return vec4<f32>(rgb, clamp(tap.a, 0.0, 1.0));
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

// 13-tap energy-preserving CoD-style downsample (eliminates fireflies & striations)
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.dst_w || gid.y >= u.dst_h) { return; }
    let uv = (vec2<f32>(f32(gid.x), f32(gid.y)) + 0.5) / vec2<f32>(f32(u.dst_w), f32(u.dst_h));
    let texel = 1.0 / vec2<f32>(f32(u.src_w), f32(u.src_h));

    let a = sample_bilinear(uv + vec2<f32>(-2.0, -2.0) * texel);
    let b = sample_bilinear(uv + vec2<f32>( 0.0, -2.0) * texel);
    let c = sample_bilinear(uv + vec2<f32>( 2.0, -2.0) * texel);

    let d = sample_bilinear(uv + vec2<f32>(-1.0, -1.0) * texel);
    let e = sample_bilinear(uv + vec2<f32>( 0.0,  0.0) * texel);
    let f = sample_bilinear(uv + vec2<f32>( 1.0, -1.0) * texel);

    let g = sample_bilinear(uv + vec2<f32>(-2.0,  0.0) * texel);
    let h = sample_bilinear(uv + vec2<f32>( 2.0,  0.0) * texel);

    let i = sample_bilinear(uv + vec2<f32>(-1.0,  1.0) * texel);
    let j = sample_bilinear(uv + vec2<f32>( 1.0,  1.0) * texel);

    let k = sample_bilinear(uv + vec2<f32>(-2.0,  2.0) * texel);
    let l = sample_bilinear(uv + vec2<f32>( 0.0,  2.0) * texel);
    let m = sample_bilinear(uv + vec2<f32>( 2.0,  2.0) * texel);

    var res = e * 0.125;
    res = res + (a + c + k + m) * 0.03125;
    res = res + (b + g + h + l) * 0.0625;
    res = res + (d + f + i + j) * 0.125;

    dst_buf[gid.y * u.dst_w + gid.x] = vec4<f32>(sanitize_hdr(res.rgb), clamp(res.a, 0.0, 1.0));
}

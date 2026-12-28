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

// 7-tap binomial horizontal downsample with subtle 3-tap vertical smoothing (zero comb-aliasing)
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.dst_w || gid.y >= u.dst_h) { return; }
    let sx = i32(((f32(gid.x) + 0.5) / f32(u.dst_w)) * f32(u.src_w));
    let sy = i32(((f32(gid.y) + 0.5) / f32(u.dst_h)) * f32(u.src_h));

    var hsum = vec4<f32>(0.0);
    hsum = hsum + load_clean(sx - 3, sy) * (1.0 / 64.0);
    hsum = hsum + load_clean(sx - 2, sy) * (6.0 / 64.0);
    hsum = hsum + load_clean(sx - 1, sy) * (15.0 / 64.0);
    hsum = hsum + load_clean(sx,     sy) * (20.0 / 64.0);
    hsum = hsum + load_clean(sx + 1, sy) * (15.0 / 64.0);
    hsum = hsum + load_clean(sx + 2, sy) * (6.0 / 64.0);
    hsum = hsum + load_clean(sx + 3, sy) * (1.0 / 64.0);

    let v_up = load_clean(sx, sy - 1);
    let v_dn = load_clean(sx, sy + 1);
    let res = hsum * 0.76 + (v_up + v_dn) * 0.12;
    dst_buf[gid.y * u.dst_w + gid.x] = vec4<f32>(sanitize_hdr(res.rgb), clamp(res.a, 0.0, 1.0));
}

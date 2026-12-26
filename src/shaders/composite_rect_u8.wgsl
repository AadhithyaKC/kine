struct OverlayUniforms {
    dst_w: u32,
    dst_h: u32,
    src_w: u32,
    src_h: u32,
    rect_x: i32,
    rect_y: i32,
    rect_w: u32,
    rect_h: u32,
    opacity: f32,
    pad0: f32,
    pad1: f32,
    pad2: f32,
};

@group(0) @binding(0) var<uniform> u: OverlayUniforms;
@group(0) @binding(1) var<storage, read> overlay_u32: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst_buf: array<vec4<f32>>;

fn unpack_premul(packed: u32) -> vec4<f32> {
    let v = unpack4x8unorm(packed);
    return vec4<f32>(v.rgb * v.a, v.a);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.rect_w || gid.y >= u.rect_h) { return; }
    let dx = u.rect_x + i32(gid.x);
    let dy = u.rect_y + i32(gid.y);
    if (dx < 0 || dy < 0 || dx >= i32(u.dst_w) || dy >= i32(u.dst_h)) { return; }

    let fx = ((f32(gid.x) + 0.5) / max(1.0, f32(u.rect_w))) * f32(u.src_w) - 0.5;
    let fy = ((f32(gid.y) + 0.5) / max(1.0, f32(u.rect_h))) * f32(u.src_h) - 0.5;
    let fx_c = clamp(fx, 0.0, f32(u.src_w - 1u));
    let fy_c = clamp(fy, 0.0, f32(u.src_h - 1u));
    let x0 = u32(floor(fx_c));
    let y0 = u32(floor(fy_c));
    let x1 = min(x0 + 1u, u.src_w - 1u);
    let y1 = min(y0 + 1u, u.src_h - 1u);
    let tx = fx_c - f32(x0);
    let ty = fy_c - f32(y0);

    let p00 = unpack_premul(overlay_u32[y0 * u.src_w + x0]);
    let p10 = unpack_premul(overlay_u32[y0 * u.src_w + x1]);
    let p01 = unpack_premul(overlay_u32[y1 * u.src_w + x0]);
    let p11 = unpack_premul(overlay_u32[y1 * u.src_w + x1]);
    let s = mix(mix(p00, p10, tx), mix(p01, p11, tx), ty) * clamp(u.opacity, 0.0, 1.0);
    if (s.a <= 1e-5) { return; }

    let dst_idx = u32(dy) * u.dst_w + u32(dx);
    let d = dst_buf[dst_idx];
    let out_rgb = s.rgb + d.rgb * (1.0 - s.a);
    let out_a = clamp(s.a + d.a * (1.0 - s.a), 0.0, 1.0);
    dst_buf[dst_idx] = vec4<f32>(max(out_rgb, vec3<f32>(0.0)), out_a);
}

struct AddTexUniforms {
    width: u32,
    height: u32,
    pad0: u32,
    pad1: u32,
};

@group(0) @binding(0) var<uniform> u: AddTexUniforms;
@group(0) @binding(1) var particle_tex: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> hdr_buf: array<vec4<f32>>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.height) { return; }
    let idx = gid.y * u.width + gid.x;
    let p = textureLoad(particle_tex, vec2<i32>(i32(gid.x), i32(gid.y)), 0);
    let cur = hdr_buf[idx];
    hdr_buf[idx] = vec4<f32>(cur.rgb + p.rgb, clamp(cur.a + p.a * 0.25, 0.0, 1.0));
}

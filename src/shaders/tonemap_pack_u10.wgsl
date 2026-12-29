struct TonemapPackUniforms {
    width: u32,
    height: u32,
    mode: u32,      // 0=none, 1=aces, 2=reinhard, 3=agx
    exposure: f32,
    is_linear: u32,
    halation: f32,
    ca_strength: f32,
    pad2: u32,
};

@group(0) @binding(0) var<uniform> u: TonemapPackUniforms;
@group(0) @binding(1) var<storage, read> src_buf: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst_u64: array<vec2<u32>>;

fn lin_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let clamped = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    let lo = clamped * 12.92;
    let hi = 1.055 * pow(max(clamped, vec3<f32>(0.0031308)), vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(hi, lo, clamped <= vec3<f32>(0.0031308));
}

fn agx_filmic(rgb: vec3<f32>) -> vec3<f32> {
    let agx_mat = mat3x3<f32>(
        vec3<f32>(0.842479062253094, 0.0423282422610123, 0.0423756549057051),
        vec3<f32>(0.0784335999999992, 0.878468636469772, 0.0784336),
        vec3<f32>(0.0792237451477643, 0.0791661274605434, 0.879142973793104)
    );
    let agx_mat_inv = mat3x3<f32>(
        vec3<f32>(1.19687900512017, -0.0528968517574562, -0.0529716355144438),
        vec3<f32>(-0.0980208811401368, 1.15190312990417, -0.0980434501171241),
        vec3<f32>(-0.0990297440797205, -0.0989611768448433, 1.15107367264116)
    );
    let min_ev = -12.47393;
    let max_ev = 4.026069;
    var val = agx_mat * max(rgb, vec3<f32>(1e-10));
    val = clamp(log2(val), vec3<f32>(min_ev), vec3<f32>(max_ev));
    val = (val - min_ev) / (max_ev - min_ev);
    let x2 = val * val;
    let x4 = x2 * x2;
    val = 15.5 * x4 * x2
        - 40.14 * x4 * val
        + 31.96 * x4
        - 6.868 * x2 * val
        + 0.4298 * x2
        + 0.1191 * val
        - 0.00232;
    return clamp(agx_mat_inv * val, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn sanitize_hdr(c: vec3<f32>) -> vec3<f32> {
    let is_bad = any(!(c == c)) || any(abs(c) > vec3<f32>(65000.0));
    return select(clamp(c, vec3<f32>(0.0), vec3<f32>(64.0)), vec3<f32>(0.0), is_bad);
}

fn sample_hdr_uv(uv: vec2<f32>) -> vec3<f32> {
    let fx = clamp(uv.x * f32(u.width) - 0.5, 0.0, f32(u.width - 1u));
    let fy = clamp(uv.y * f32(u.height) - 0.5, 0.0, f32(u.height - 1u));
    let x0 = u32(floor(fx));
    let y0 = u32(floor(fy));
    let x1 = min(x0 + 1u, u.width - 1u);
    let y1 = min(y0 + 1u, u.height - 1u);
    let tx = fx - f32(x0);
    let ty = fy - f32(y0);
    let c00 = sanitize_hdr(src_buf[y0 * u.width + x0].rgb);
    let c10 = sanitize_hdr(src_buf[y0 * u.width + x1].rgb);
    let c01 = sanitize_hdr(src_buf[y1 * u.width + x0].rgb);
    let c11 = sanitize_hdr(src_buf[y1 * u.width + x1].rgb);
    return mix(mix(c00, c10, tx), mix(c01, c11, tx), ty);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.height) { return; }
    let idx = gid.y * u.width + gid.x;
    let px = src_buf[idx];
    let a = clamp(px.a, 0.0, 1.0);
    if (a <= 1e-6) {
        dst_u64[idx] = vec2<u32>(0u, 0u);
        return;
    }
    var src_rgb = sanitize_hdr(px.rgb);
    if (u.ca_strength > 1e-6) {
        let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / vec2<f32>(f32(u.width), f32(u.height));
        let centered = uv * 2.0 - 1.0;
        let shift = centered * (u.ca_strength * dot(centered, centered));
        src_rgb.r = sample_hdr_uv(uv + shift).r;
        src_rgb.b = sample_hdr_uv(uv - shift).b;
    }
    if (u.halation > 1e-5) {
        let rad = max(2.5, 4.5 * (min(f32(u.width), f32(u.height)) / 1080.0));
        var hal_sum = 0.0;
        var dirs = array<vec2<f32>, 8>(
            vec2<f32>(1.0, 0.0), vec2<f32>(-1.0, 0.0),
            vec2<f32>(0.0, 1.0), vec2<f32>(0.0, -1.0),
            vec2<f32>(0.7071, 0.7071), vec2<f32>(-0.7071, 0.7071),
            vec2<f32>(0.7071, -0.7071), vec2<f32>(-0.7071, -0.7071)
        );
        for (var k: i32 = 0; k < 8; k = k + 1) {
            let sx = clamp(i32(round(f32(gid.x) + dirs[k].x * rad)), 0, i32(u.width) - 1);
            let sy = clamp(i32(round(f32(gid.y) + dirs[k].y * rad)), 0, i32(u.height) - 1);
            let sc = sanitize_hdr(src_buf[u32(sy) * u.width + u32(sx)].rgb);
            let luma = dot(sc, vec3<f32>(0.2126, 0.7152, 0.0722));
            hal_sum = hal_sum + max(luma - 4.5, 0.0);
        }
        src_rgb = src_rgb + vec3<f32>(1.0, 0.16, 0.02) * ((hal_sum / 8.0) * u.halation * 0.22);
    }
    let rgb = max(src_rgb / a, vec3<f32>(0.0)) * u.exposure;
    var mapped: vec3<f32>;
    if (u.mode == 1u) {
        mapped = clamp((rgb * (2.51 * rgb + 0.03)) / (rgb * (2.43 * rgb + 0.59) + 0.14), vec3<f32>(0.0), vec3<f32>(1.0));
    } else if (u.mode == 2u) {
        mapped = rgb / (vec3<f32>(1.0) + rgb);
    } else if (u.mode == 3u) {
        mapped = agx_filmic(rgb);
    } else {
        mapped = clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    }
    if (u.is_linear != 0u && u.mode != 3u) {
        mapped = lin_to_srgb(mapped);
    }

    // Output packed rgba64le (16-bit unsigned LE per channel) for FFmpeg -> p010le 10-bit encode
    let r16 = u32(round(clamp(mapped.r, 0.0, 1.0) * 65535.0));
    let g16 = u32(round(clamp(mapped.g, 0.0, 1.0) * 65535.0));
    let b16 = u32(round(clamp(mapped.b, 0.0, 1.0) * 65535.0));
    let a16 = u32(round(a * 65535.0));
    dst_u64[idx] = vec2<u32>((g16 << 16u) | r16, (a16 << 16u) | b16);
}

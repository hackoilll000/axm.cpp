// AXM.cpp Phase 3 — Quantized Q4_K Superblock GEMV (WGSL Compute Shader)
// Exact GGML Q4_K layout: 256 elements / 144 bytes per superblock.
// Workgroup size: 128 threads with shared-memory tree reduction.

struct Params {
    rows: u32,
    cols: u32,
    n_superblocks: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> weights_u32: array<u32>;
@group(0) @binding(2) var<storage, read> x_vec: array<f32>;
@group(0) @binding(3) var<storage, read_write> y_out: array<f32>;

var<workgroup> sh_sum: array<f32, 128>;

fn read_u8(byte_off: u32) -> u32 {
    let word = weights_u32[byte_off >> 2u];
    return (word >> ((byte_off & 3u) * 8u)) & 0xFFu;
}

fn read_f16_le(byte_off: u32) -> f32 {
    let h = read_u8(byte_off) | (read_u8(byte_off + 1u) << 8u);
    let sign = (h & 0x8000u) << 16u;
    let exp = (h >> 10u) & 0x1Fu;
    let mant = h & 0x3FFu;
    if (exp == 0u) {
        let s = f32(mant) * 5.960464477539063e-8;
        return select(s, -s, sign != 0u);
    }
    return bitcast<f32>(sign | ((exp + 112u) << 23u) | (mant << 13u));
}

fn get_scale_min_k4(j: u32, sc_off: u32) -> vec2<u32> {
    if (j < 4u) {
        let d = read_u8(sc_off + j) & 63u;
        let m = read_u8(sc_off + j + 4u) & 63u;
        return vec2<u32>(d, m);
    }
    let a = read_u8(sc_off + j + 4u);
    let b = read_u8(sc_off + j - 4u);
    let c = read_u8(sc_off + j);
    let d = (a & 0x0Fu) | ((b >> 6u) << 4u);
    let m = (a >> 4u) | ((c >> 6u) << 4u);
    return vec2<u32>(d, m);
}

@compute @workgroup_size(128)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let row = wid.x;
    if (row >= params.rows) {
        return;
    }
    let tid = lid.x;
    let row_bytes = params.n_superblocks * 144u;
    let row_base = row * row_bytes;

    var acc: f32 = 0.0;
    var sb = tid;
    while (sb < params.n_superblocks) {
        let bo = row_base + sb * 144u;
        let d = read_f16_le(bo);
        let dmin = read_f16_le(bo + 2u);
        let sc_off = bo + 4u;
        let qs_off = bo + 16u;
        let xbase = sb * 256u;

        var is_idx: u32 = 0u;
        for (var g: u32 = 0u; g < 4u; g = g + 1u) {
            let sm0 = get_scale_min_k4(is_idx, sc_off);
            let sm1 = get_scale_min_k4(is_idx + 1u, sc_off);
            let d1 = d * f32(sm0.x);
            let m1 = dmin * f32(sm0.y);
            let d2 = d * f32(sm1.x);
            let m2 = dmin * f32(sm1.y);
            let qg = qs_off + g * 32u;
            let xg = xbase + g * 64u;
            for (var l: u32 = 0u; l < 32u; l = l + 1u) {
                let qbyte = read_u8(qg + l);
                let v0 = d1 * f32(qbyte & 0x0Fu) - m1;
                let v1 = d2 * f32(qbyte >> 4u) - m2;
                acc = acc + v0 * x_vec[xg + l] + v1 * x_vec[xg + l + 32u];
            }
            is_idx = is_idx + 2u;
        }
        sb = sb + 128u;
    }

    sh_sum[tid] = acc;
    workgroupBarrier();

    var stride: u32 = 64u;
    while (stride > 0u) {
        if (tid < stride) {
            sh_sum[tid] = sh_sum[tid] + sh_sum[tid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    if (tid == 0u) {
        y_out[row] = sh_sum[0];
    }
}

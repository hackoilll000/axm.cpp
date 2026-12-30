// AXM.cpp Phase 3 — Quantized Q4_0 Matrix-Vector Multiply (WGSL Compute Shader)
// Targets Vulkan, Metal, DirectX 12, and GLES 3.1 Compat via wgpu-native.
// Workgroup size: 128 threads with shared-memory tree reduction.

struct Params {
    rows: u32,
    cols: u32,
    n_blocks: u32,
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
    let lo = read_u8(byte_off);
    let hi = read_u8(byte_off + 1u);
    let h = lo | (hi << 8u);
    let sign = (h & 0x8000u) << 16u;
    let exp = (h >> 10u) & 0x1Fu;
    let mant = h & 0x3FFu;
    if (exp == 0u) {
        if (mant == 0u) {
            return bitcast<f32>(sign);
        }
        let s = f32(mant) * 5.960464477539063e-8;
        return select(s, -s, sign != 0u);
    }
    if (exp == 31u) {
        return bitcast<f32>(sign | 0x7F800000u | (mant << 13u));
    }
    let fbits = sign | ((exp + 112u) << 23u) | (mant << 13u);
    return bitcast<f32>(fbits);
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
    let row_bytes = params.n_blocks * 18u;
    let row_base = row * row_bytes;

    var acc: f32 = 0.0;
    var b = tid;
    while (b < params.n_blocks) {
        let bo = row_base + b * 18u;
        let d = read_f16_le(bo);
        let xbase = b * 32u;
        var bsum: f32 = 0.0;
        for (var j: u32 = 0u; j < 16u; j = j + 1u) {
            let packed = read_u8(bo + 2u + j);
            let q0 = f32(i32(packed & 0x0Fu) - 8);
            let q1 = f32(i32(packed >> 4u) - 8);
            bsum = bsum + q0 * x_vec[xbase + j] + q1 * x_vec[xbase + j + 16u];
        }
        acc = acc + d * bsum;
        b = b + 128u;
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

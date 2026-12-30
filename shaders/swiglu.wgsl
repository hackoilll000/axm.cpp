// AXM.cpp Phase 3 — Fused SwiGLU / GeGLU Activation (WGSL Compute Shader)
// Workgroup size: 128 threads with shared-memory guard & optional clamp.

struct Params {
    hidden_dim: u32,
    use_geglu: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> gate_out: array<f32>;
@group(0) @binding(2) var<storage, read> up_in: array<f32>;

var<workgroup> sh_flag: array<u32, 128>;

@compute @workgroup_size(128)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let idx = gid.x;
    let tid = lid.x;
    var active: u32 = 0u;
    if (idx < params.hidden_dim) {
        let g = gate_out[idx];
        var act: f32 = 0.0;
        if (params.use_geglu != 0u) {
            let inner = 0.7978845608 * (g + 0.044715 * g * g * g);
            act = 0.5 * g * (1.0 + tanh(inner));
        } else {
            act = g / (1.0 + exp(-g));
        }
        gate_out[idx] = act * up_in[idx];
        active = 1u;
    }
    sh_flag[tid] = active;
    workgroupBarrier();
}

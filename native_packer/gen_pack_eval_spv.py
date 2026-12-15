#!/usr/bin/env python3
"""
Generate SPIR-V 1.0 header `pack_eval_spv.h` from the exact logic of `pack_eval.comp`.
Requires only Python 3 stdlib (zero Vulkan SDK / glslc dependency!).
"""
import os


class SpvBuilder:
    def __init__(self):
        self._id = 1
        self.caps = []
        self.exts = []
        self.ext_imports = []
        self.mem_model = []
        self.entries = []
        self.exec_modes = []
        self.decs = []
        self.types = []
        self.code = []

    def nid(self):
        v = self._id
        self._id += 1
        return v

    @staticmethod
    def _enc_str(s):
        b = s.encode("utf-8") + b"\x00"
        while len(b) % 4 != 0:
            b += b"\x00"
        return [int.from_bytes(b[i:i+4], "little") for i in range(0, len(b), 4)]

    @staticmethod
    def inst(op, *args):
        wc = 1 + len(args)
        return [(wc << 16) | op, *args]

    def build_words(self):
        header = [0x07230203, 0x00010000, 0, self._id, 0]
        return (
            header
            + self.caps
            + self.exts
            + self.ext_imports
            + self.mem_model
            + self.entries
            + self.exec_modes
            + self.decs
            + self.types
            + self.code
        )


def build_pack_eval_spv():
    b = SpvBuilder()

    # SPIR-V 1.0 Opcodes
    OpExtInstImport = 11
    OpExtInst = 12
    OpMemoryModel = 14
    OpEntryPoint = 15
    OpExecutionMode = 16
    OpCapability = 17
    OpTypeVoid = 19
    OpTypeBool = 20
    OpTypeInt = 21
    OpTypeVector = 23
    OpTypeRuntimeArray = 29
    OpTypeStruct = 30
    OpTypePointer = 32
    OpTypeFunction = 33
    OpConstant = 43
    OpFunction = 54
    OpFunctionEnd = 56
    OpVariable = 59
    OpLoad = 61
    OpStore = 62
    OpAccessChain = 65
    OpDecorate = 71
    OpMemberDecorate = 72
    OpCompositeExtract = 81
    OpIAdd = 128
    OpISub = 130
    OpIMul = 132
    OpLogicalOr = 166
    OpLogicalAnd = 167
    OpSelect = 169
    OpIEqual = 170
    OpINotEqual = 171
    OpUGreaterThan = 172
    OpUGreaterThanEqual = 174
    OpULessThan = 176
    OpShiftRightLogical = 194
    OpShiftLeftLogical = 196
    OpBitwiseOr = 197
    OpBitwiseAnd = 199
    OpAtomicUMin = 237
    OpLoopMerge = 246
    OpSelectionMerge = 247
    OpLabel = 248
    OpBranch = 249
    OpBranchConditional = 250
    OpReturn = 253

    # Storage classes
    SC_Input = 1
    SC_Uniform = 2
    SC_Function = 7
    SC_PushConstant = 9

    # Decorations
    Dec_Block = 2
    Dec_BufferBlock = 3
    Dec_ArrayStride = 6
    Dec_BuiltIn = 11
    Dec_NonWritable = 24
    Dec_Binding = 33
    Dec_DescriptorSet = 34
    Dec_Offset = 35

    # GLSL.std.450 ext instructions
    GLSL_UMin = 38
    GLSL_UMax = 41

    # Capabilities & imports
    b.caps += b.inst(OpCapability, 1)  # Shader
    glsl_ext = b.nid()
    b.ext_imports += b.inst(OpExtInstImport, glsl_ext, *b._enc_str("GLSL.std.450"))
    b.mem_model += b.inst(OpMemoryModel, 0, 1)  # Logical, GLSL450

    main_fn = b.nid()
    gl_gid_var = b.nid()
    b.entries += b.inst(OpEntryPoint, 5, main_fn, *b._enc_str("main"), gl_gid_var)  # 5 = GLCompute
    b.exec_modes += b.inst(OpExecutionMode, main_fn, 17, 16, 16, 1)  # LocalSize 16x16x1

    # Core types
    t_void = b.nid(); b.types += b.inst(OpTypeVoid, t_void)
    t_fn = b.nid(); b.types += b.inst(OpTypeFunction, t_fn, t_void)
    t_bool = b.nid(); b.types += b.inst(OpTypeBool, t_bool)
    t_u32 = b.nid(); b.types += b.inst(OpTypeInt, t_u32, 32, 0)
    t_i32 = b.nid(); b.types += b.inst(OpTypeInt, t_i32, 32, 1)
    t_v3u32 = b.nid(); b.types += b.inst(OpTypeVector, t_v3u32, t_u32, 3)

    pt_in_v3u32 = b.nid(); b.types += b.inst(OpTypePointer, pt_in_v3u32, SC_Input, t_v3u32)
    pt_fn_u32 = b.nid(); b.types += b.inst(OpTypePointer, pt_fn_u32, SC_Function, t_u32)
    pt_uni_u32 = b.nid(); b.types += b.inst(OpTypePointer, pt_uni_u32, SC_Uniform, t_u32)
    pt_pc_u32 = b.nid(); b.types += b.inst(OpTypePointer, pt_pc_u32, SC_PushConstant, t_u32)

    # Runtime uint[] array + 4 BufferBlock structs (bindings 0..3)
    t_rt_u32 = b.nid(); b.types += b.inst(OpTypeRuntimeArray, t_rt_u32, t_u32)
    b.decs += b.inst(OpDecorate, t_rt_u32, Dec_ArrayStride, 4)

    def make_ssbo(binding, readonly=True):
        st = b.nid(); b.types += b.inst(OpTypeStruct, st, t_rt_u32)
        b.decs += b.inst(OpDecorate, st, Dec_BufferBlock)
        b.decs += b.inst(OpMemberDecorate, st, 0, Dec_Offset, 0)
        if readonly:
            b.decs += b.inst(OpMemberDecorate, st, 0, Dec_NonWritable)
        pt = b.nid(); b.types += b.inst(OpTypePointer, pt, SC_Uniform, st)
        var = b.nid(); b.types += b.inst(OpVariable, pt, var, SC_Uniform)
        b.decs += b.inst(OpDecorate, var, Dec_DescriptorSet, 0)
        b.decs += b.inst(OpDecorate, var, Dec_Binding, binding)
        return var

    var_occ = make_ssbo(0, readonly=True)
    var_masks = make_ssbo(1, readonly=True)
    var_meta = make_ssbo(2, readonly=True)
    var_out = make_ssbo(3, readonly=False)

    # PushConstant struct: 8 uint32s
    t_pc = b.nid(); b.types += b.inst(OpTypeStruct, t_pc, *([t_u32] * 8))
    b.decs += b.inst(OpDecorate, t_pc, Dec_Block)
    for i in range(8):
        b.decs += b.inst(OpMemberDecorate, t_pc, i, Dec_Offset, i * 4)
    pt_pc = b.nid(); b.types += b.inst(OpTypePointer, pt_pc, SC_PushConstant, t_pc)
    var_pc = b.nid(); b.types += b.inst(OpVariable, pt_pc, var_pc, SC_PushConstant)

    # Builtin gl_GlobalInvocationID
    b.types += b.inst(OpVariable, pt_in_v3u32, gl_gid_var, SC_Input)
    b.decs += b.inst(OpDecorate, gl_gid_var, Dec_BuiltIn, 28)  # GlobalInvocationId = 28

    # Constants
    def cu(val):
        cid = b.nid()
        b.types += b.inst(OpConstant, t_u32, cid, val)
        return cid

    def ci(val):
        cid = b.nid()
        b.types += b.inst(OpConstant, t_i32, cid, val)
        return cid

    c_u0 = cu(0); c_u1 = cu(1); c_u2 = cu(2); c_u3 = cu(3)
    c_u5 = cu(5); c_u9 = cu(9); c_u18 = cu(18); c_u31 = cu(31); c_u32 = cu(32)
    c_u511 = cu(511)
    c_i0 = ci(0); c_i1 = ci(1); c_i2 = ci(2); c_i3 = ci(3)
    c_i4 = ci(4); c_i5 = ci(5); c_i6 = ci(6); c_i7 = ci(7)
    # Scope Device = 1, MemorySemantics None = 0
    c_scope_dev = c_u1
    c_sem_none = c_u0

    # Helpers for emitting code
    def emit(op, *args):
        b.code += b.inst(op, *args)

    def op1(op, ty, *args):
        r = b.nid()
        emit(op, ty, r, *args)
        return r

    def load_pc(idx_c):
        p = op1(OpAccessChain, pt_pc_u32, var_pc, idx_c)
        return op1(OpLoad, t_u32, p)

    def ptr_ssbo(var_buf, idx_id):
        return op1(OpAccessChain, pt_uni_u32, var_buf, c_i0, idx_id)

    def load_ssbo(var_buf, idx_id):
        return op1(OpLoad, t_u32, ptr_ssbo(var_buf, idx_id))

    # --- Function main() ---
    emit(OpFunction, t_void, main_fn, 0, t_fn)
    lbl_entry = b.nid()
    emit(OpLabel, lbl_entry)

    # Local loop variables (must be in entry block!)
    v_ry = b.nid(); emit(OpVariable, pt_fn_u32, v_ry, SC_Function)
    v_w = b.nid(); emit(OpVariable, pt_fn_u32, v_w, SC_Function)

    gid = op1(OpLoad, t_v3u32, gl_gid_var)
    gx = op1(OpCompositeExtract, t_u32, gid, 0)
    gy = op1(OpCompositeExtract, t_u32, gid, 1)
    r_idx = op1(OpCompositeExtract, t_u32, gid, 2)

    w32 = load_pc(c_i1)
    border = load_pc(c_i2)
    lim_hi = load_pc(c_i3)
    heur = load_pc(c_i4)
    max_ux = load_pc(c_i5)
    max_uy = load_pc(c_i6)
    n_rots = load_pc(c_i7)

    # Guard 1: if (r_idx >= n_rots) return;
    cond_r = op1(OpUGreaterThanEqual, t_bool, r_idx, n_rots)
    lbl_r_ret = b.nid(); lbl_r_ok = b.nid()
    emit(OpSelectionMerge, lbl_r_ok, 0)
    emit(OpBranchConditional, cond_r, lbl_r_ret, lbl_r_ok)
    emit(OpLabel, lbl_r_ret)
    emit(OpReturn)
    emit(OpLabel, lbl_r_ok)

    x = op1(OpIAdd, t_u32, border, gx)
    y = op1(OpIAdd, t_u32, border, gy)

    m_off = op1(OpShiftLeftLogical, t_u32, r_idx, c_u2)
    bw = load_ssbo(var_meta, m_off)
    bh = load_ssbo(var_meta, op1(OpIAdd, t_u32, m_off, c_u1))
    mw = load_ssbo(var_meta, op1(OpIAdd, t_u32, m_off, c_u2))
    data_off = load_ssbo(var_meta, op1(OpIAdd, t_u32, m_off, c_u3))

    # Guard 2: if (bw == 0 || bh == 0 || (x + bw) > lim_hi || (y + bh) > lim_hi) return;
    x_end = op1(OpIAdd, t_u32, x, bw)
    y_end = op1(OpIAdd, t_u32, y, bh)
    c_bw0 = op1(OpIEqual, t_bool, bw, c_u0)
    c_bh0 = op1(OpIEqual, t_bool, bh, c_u0)
    c_xhi = op1(OpUGreaterThan, t_bool, x_end, lim_hi)
    c_yhi = op1(OpUGreaterThan, t_bool, y_end, lim_hi)
    c_oob = op1(OpLogicalOr, t_bool, op1(OpLogicalOr, t_bool, c_bw0, c_bh0), op1(OpLogicalOr, t_bool, c_xhi, c_yhi))

    lbl_oob_ret = b.nid(); lbl_oob_ok = b.nid()
    emit(OpSelectionMerge, lbl_oob_ok, 0)
    emit(OpBranchConditional, c_oob, lbl_oob_ret, lbl_oob_ok)
    emit(OpLabel, lbl_oob_ret)
    emit(OpReturn)
    emit(OpLabel, lbl_oob_ok)

    # Compute heuristic key (branchless!)
    nx = op1(OpExtInst, t_u32, glsl_ext, GLSL_UMax, max_ux, x_end)
    ny = op1(OpExtInst, t_u32, glsl_ext, GLSL_UMax, max_uy, y_end)
    box_s = op1(OpExtInst, t_u32, glsl_ext, GLSL_UMax, nx, ny)
    box_gt0 = op1(OpUGreaterThan, t_bool, box_s, c_u0)
    box_sub = op1(OpISub, t_u32, box_s, c_u1)
    box_clamped = op1(OpExtInst, t_u32, glsl_ext, GLSL_UMin, box_sub, c_u511)
    box_m1 = op1(OpSelect, t_u32, box_gt0, box_clamped, c_u0)

    y_sh9 = op1(OpShiftLeftLogical, t_u32, y, c_u9)
    x_sh9 = op1(OpShiftLeftLogical, t_u32, x, c_u9)
    k0 = op1(OpBitwiseOr, t_u32, y_sh9, x)
    k1 = op1(OpBitwiseOr, t_u32, x_sh9, y)
    k2 = op1(OpBitwiseOr, t_u32, op1(OpShiftLeftLogical, t_u32, box_m1, c_u18), k0)
    xy_sum = op1(OpIAdd, t_u32, x, y)
    k3 = op1(
        OpBitwiseOr, t_u32,
        op1(OpShiftLeftLogical, t_u32, xy_sum, c_u18),
        op1(OpBitwiseOr, t_u32, op1(OpShiftLeftLogical, t_u32, box_m1, c_u9), y),
    )

    key_23 = op1(OpSelect, t_u32, op1(OpIEqual, t_bool, heur, c_u2), k2, k3)
    key_123 = op1(OpSelect, t_u32, op1(OpIEqual, t_bool, heur, c_u1), k1, key_23)
    key = op1(OpSelect, t_u32, op1(OpIEqual, t_bool, heur, c_u0), k0, key_123)

    # Guard 3: Early-out prune if key >= rot_best[r_idx]!
    out_ptr = ptr_ssbo(var_out, r_idx)
    cur_best = op1(OpLoad, t_u32, out_ptr)
    cond_prune = op1(OpUGreaterThanEqual, t_bool, key, cur_best)
    lbl_pr_ret = b.nid(); lbl_pr_ok = b.nid()
    emit(OpSelectionMerge, lbl_pr_ok, 0)
    emit(OpBranchConditional, cond_prune, lbl_pr_ret, lbl_pr_ok)
    emit(OpLabel, lbl_pr_ret)
    emit(OpReturn)
    emit(OpLabel, lbl_pr_ok)

    # Bit-shift params
    w_off = op1(OpShiftRightLogical, t_u32, x, c_u5)
    b_sh = op1(OpBitwiseAnd, t_u32, x, c_u31)
    r_sh = op1(OpISub, t_u32, c_u32, b_sh)
    aligned = op1(OpIEqual, t_bool, b_sh, c_u0)

    # Outer loop: for (ry = 0; ry < bh; ++ry)
    emit(OpStore, v_ry, c_u0)
    lbl_ry_hdr = b.nid(); lbl_ry_body = b.nid(); lbl_ry_cont = b.nid(); lbl_ry_end = b.nid()
    emit(OpBranch, lbl_ry_hdr)

    emit(OpLabel, lbl_ry_hdr)
    ry_val = op1(OpLoad, t_u32, v_ry)
    cond_ry = op1(OpULessThan, t_bool, ry_val, bh)
    emit(OpLoopMerge, lbl_ry_end, lbl_ry_cont, 0)
    emit(OpBranchConditional, cond_ry, lbl_ry_body, lbl_ry_end)

    emit(OpLabel, lbl_ry_body)
    dst_base = op1(OpIAdd, t_u32, op1(OpIMul, t_u32, op1(OpIAdd, t_u32, y, ry_val), w32), w_off)
    src_base = op1(OpIAdd, t_u32, data_off, op1(OpIMul, t_u32, ry_val, mw))

    # Inner loop: for (w = 0; w < mw; ++w)
    emit(OpStore, v_w, c_u0)
    lbl_w_hdr = b.nid(); lbl_w_body = b.nid(); lbl_w_cont = b.nid(); lbl_w_end = b.nid()
    emit(OpBranch, lbl_w_hdr)

    emit(OpLabel, lbl_w_hdr)
    w_val = op1(OpLoad, t_u32, v_w)
    cond_w = op1(OpULessThan, t_bool, w_val, mw)
    emit(OpLoopMerge, lbl_w_end, lbl_w_cont, 0)
    emit(OpBranchConditional, cond_w, lbl_w_body, lbl_w_end)

    emit(OpLabel, lbl_w_body)
    v_bits = load_ssbo(var_masks, op1(OpIAdd, t_u32, src_base, w_val))
    c_v_nz = op1(OpINotEqual, t_bool, v_bits, c_u0)
    lbl_vnz_then = b.nid(); lbl_vnz_end = b.nid()
    emit(OpSelectionMerge, lbl_vnz_end, 0)
    emit(OpBranchConditional, c_v_nz, lbl_vnz_then, lbl_vnz_end)

    emit(OpLabel, lbl_vnz_then)
    occ_idx = op1(OpIAdd, t_u32, dst_base, w_val)
    occ_lo = load_ssbo(var_occ, occ_idx)

    lbl_al_yes = b.nid(); lbl_al_no = b.nid(); lbl_al_end = b.nid()
    emit(OpSelectionMerge, lbl_al_end, 0)
    emit(OpBranchConditional, aligned, lbl_al_yes, lbl_al_no)

    # Branch aligned: if ((occ_lo & v_bits) != 0) return;
    emit(OpLabel, lbl_al_yes)
    hit_al = op1(OpINotEqual, t_bool, op1(OpBitwiseAnd, t_u32, occ_lo, v_bits), c_u0)
    lbl_ha_ret = b.nid(); lbl_ha_ok = b.nid()
    emit(OpSelectionMerge, lbl_ha_ok, 0)
    emit(OpBranchConditional, hit_al, lbl_ha_ret, lbl_ha_ok)
    emit(OpLabel, lbl_ha_ret)
    emit(OpReturn)
    emit(OpLabel, lbl_ha_ok)
    emit(OpBranch, lbl_al_end)

    # Branch unaligned: check low word AND high carry word
    emit(OpLabel, lbl_al_no)
    v_lo = op1(OpShiftLeftLogical, t_u32, v_bits, b_sh)
    hit_lo = op1(OpINotEqual, t_bool, op1(OpBitwiseAnd, t_u32, occ_lo, v_lo), c_u0)
    lbl_hlo_ret = b.nid(); lbl_hlo_ok = b.nid()
    emit(OpSelectionMerge, lbl_hlo_ok, 0)
    emit(OpBranchConditional, hit_lo, lbl_hlo_ret, lbl_hlo_ok)
    emit(OpLabel, lbl_hlo_ret)
    emit(OpReturn)
    emit(OpLabel, lbl_hlo_ok)

    v_hi = op1(OpShiftRightLogical, t_u32, v_bits, r_sh)
    w_next = op1(OpIAdd, t_u32, op1(OpIAdd, t_u32, w_off, w_val), c_u1)
    c_chk_hi = op1(OpLogicalAnd, t_bool, op1(OpINotEqual, t_bool, v_hi, c_u0), op1(OpULessThan, t_bool, w_next, w32))
    lbl_chi_then = b.nid(); lbl_chi_end = b.nid()
    emit(OpSelectionMerge, lbl_chi_end, 0)
    emit(OpBranchConditional, c_chk_hi, lbl_chi_then, lbl_chi_end)

    emit(OpLabel, lbl_chi_then)
    occ_hi = load_ssbo(var_occ, op1(OpIAdd, t_u32, occ_idx, c_u1))
    hit_hi = op1(OpINotEqual, t_bool, op1(OpBitwiseAnd, t_u32, occ_hi, v_hi), c_u0)
    lbl_hhi_ret = b.nid(); lbl_hhi_ok = b.nid()
    emit(OpSelectionMerge, lbl_hhi_ok, 0)
    emit(OpBranchConditional, hit_hi, lbl_hhi_ret, lbl_hhi_ok)
    emit(OpLabel, lbl_hhi_ret)
    emit(OpReturn)
    emit(OpLabel, lbl_hhi_ok)
    emit(OpBranch, lbl_chi_end)

    emit(OpLabel, lbl_chi_end)
    emit(OpBranch, lbl_al_end)

    emit(OpLabel, lbl_al_end)
    emit(OpBranch, lbl_vnz_end)

    emit(OpLabel, lbl_vnz_end)
    emit(OpBranch, lbl_w_cont)

    emit(OpLabel, lbl_w_cont)
    emit(OpStore, v_w, op1(OpIAdd, t_u32, w_val, c_u1))
    emit(OpBranch, lbl_w_hdr)

    emit(OpLabel, lbl_w_end)
    emit(OpBranch, lbl_ry_cont)

    emit(OpLabel, lbl_ry_cont)
    emit(OpStore, v_ry, op1(OpIAdd, t_u32, ry_val, c_u1))
    emit(OpBranch, lbl_ry_hdr)

    # Zero collision across all rows -> atomicMin(rot_best[r_idx], key)!
    emit(OpLabel, lbl_ry_end)
    _old = op1(OpAtomicUMin, t_u32, out_ptr, c_scope_dev, c_sem_none, key)
    emit(OpReturn)
    emit(OpFunctionEnd)

    return b.build_words()


def write_spv_header(out_path):
    words = build_pack_eval_spv()
    lines = [
        "// Auto-generated SPIR-V 1.0 binary for pack_eval.comp (Better UV Phase 4 Vulkan Compute)",
        "// Regenerate with: python3 gen_pack_eval_spv.py  (or glslc -O pack_eval.comp -mfmt=c)",
        "#ifndef BUV_PACK_EVAL_SPV_H",
        "#define BUV_PACK_EVAL_SPV_H",
        "#include <stdint.h>",
        f"static const uint32_t kBuvPackEvalSpv[{len(words)}] = {{",
    ]
    for i in range(0, len(words), 8):
        chunk = ", ".join(f"0x{w:08x}u" for w in words[i:i+8])
        lines.append(f"    {chunk},")
    lines += [
        "};",
        "#endif // BUV_PACK_EVAL_SPV_H",
        "",
    ]
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return len(words)


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    n = write_spv_header(os.path.join(here, "pack_eval_spv.h"))
    print(f"Wrote pack_eval_spv.h ({n} uint32 words = {n * 4} bytes)")

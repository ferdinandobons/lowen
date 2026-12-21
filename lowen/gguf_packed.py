"""Metal source shared by the R1-B experiment and the optional prompt path.

One SIMD group computes RR rows for VV vectors. Each thread keeps the same
eight weights per block and the same reduction order as the scalar kernel.
"""
_PRE = """
    uint rg = threadgroup_position_in_grid.x;
    uint vec0 = threadgroup_position_in_grid.y * VV;
    uint t = thread_position_in_threadgroup.x;
    uint nb = n_blocks[0];
    uint nvec = n_vec[0];
    uint rows = n_rows[0];
    uint row0 = rg * RR;
    float accs[RR][VV];
    for (uint r = 0; r < RR; ++r) { for (uint v = 0; v < VV; ++v) { accs[r][v] = 0.0f; } }
"""
_POST = """
    for (uint r = 0; r < RR; ++r) {
        for (uint v = 0; v < VV; ++v) {
            float acc = simd_sum(accs[r][v]);
            if (t == 0 && row0 + r < rows && vec0 + v < nvec) {
                y[(ulong)(vec0 + v) * rows + row0 + r] = acc;
            }
        }
    }
"""
# x3: explicit IQ3_XXS, decode once per (row, block), x once per (vector, block). The expressions per output are the
# BODY's: v0 = float(grid byte), signed by the ksigns bit, sum += (+-v0) * x[j] + (+-v1) * x[4 + j], acc += db * sum.
_PACKED = _PRE + """
    uint s = t >> 2, g = t & 3;
    for (uint b = 0; b < nb; ++b) {
        float xr[VV][8];
        for (uint v = 0; v < VV; ++v) {
            uint vv = min(vec0 + v, nvec - 1);  // tails: a valid address, the result is not written
            LOAD_X
        }
        for (uint r = 0; r < RR; ++r) {
            if (row0 + r < rows) {
                const device uint8_t* blk = w + ((ulong)(row0 + r) * nb + b) * BB;
                UNPACK
                REDUCE
            }
        }
    }
""" + _POST
_PACKED_FP32 = """const device float4* xq = (const device float4*)(x + (ulong)vv * nb * 256 + b * 256 + 8 * t);
            float4 a = xq[0], c = xq[1];
            xr[v][0] = a.x; xr[v][1] = a.y; xr[v][2] = a.z; xr[v][3] = a.w;
            xr[v][4] = c.x; xr[v][5] = c.y; xr[v][6] = c.z; xr[v][7] = c.w;"""
_PACKED_BF16 = """
            const device ushort* xq = x + (ulong)vv * nb * 256 + b * 256 + 8 * t;
            for (uint j = 0; j < 8; ++j) { xr[v][j] = as_type<float>(uint(xq[j]) << 16); }
"""
_UNPACK = {
    "IQ2_XXS": """
                const device uint8_t* q = blk + 2 + 8 * s;
                uint aux = rd32(q + 4);
                uint idx = q[g];
                float db = rdh(blk) * (0.5f + float(aux >> 28)) * 0.25f;
                uint sg = ksigns[(aux >> (7 * g)) & 127];
                uint g0 = ((const device uint*)grid)[2 * idx];
                uint g1 = ((const device uint*)grid)[2 * idx + 1];
    """,
    "IQ2_XS": """
                uint q = rd16(blk + 2 + 2 * t);
                uint idx = q & 511;
                uint nib = (blk[66 + s] >> (4 * ((t >> 1) & 1))) & 15;
                float db = rdh(blk) * (0.5f + float(nib)) * 0.25f;
                uint sg = ksigns[q >> 9];
                uint g0 = ((const device uint*)grid)[2 * idx];
                uint g1 = ((const device uint*)grid)[2 * idx + 1];
    """,
    "IQ3_XXS": """
                uint aux = rd32(blk + 66 + 4 * s);
                float db = rdh(blk) * (0.5f + float(aux >> 28)) * 0.5f;
                uint sg = ksigns[(aux >> (7 * g)) & 127];
                uint ii = rd16(blk + 2 + 2 * t);
                uint g0 = ((const device uint*)grid)[ii & 255], g1 = ((const device uint*)grid)[ii >> 8];
    """,
    "IQ3_S": """
                uint nib = (blk[106 + (s >> 1)] >> (4 * (s & 1))) & 15;
                float db = rdh(blk) * float(1 + 2 * nib);
                uint sg = blk[74 + t];
                uint ii = rd16(blk + 2 + 2 * t);
                uint hi = blk[66 + s] >> (2 * g);
                uint g0 = ((const device uint*)grid)[(ii & 255) | ((hi & 1) << 8)];
                uint g1 = ((const device uint*)grid)[(ii >> 8) | ((hi & 2) << 7)];
    """,
    "IQ2_S": """
                uint idx = blk[2 + t] | (((blk[66 + s] >> (2 * g)) & 3) << 8);
                uint nib = (blk[74 + (t >> 2)] >> (4 * ((t >> 1) & 1))) & 15;
                float db = rdh(blk) * (0.5f + float(nib)) * 0.25f;
                uint sg = blk[34 + t];
                uint g0 = ((const device uint*)grid)[2 * idx];
                uint g1 = ((const device uint*)grid)[2 * idx + 1];
    """,
}
_SCALAR_SIGNS = """
                float w0[4], w1[4];
                for (uint j = 0; j < 4; ++j) {
                    float v0 = float((g0 >> (8 * j)) & 255), v1 = float((g1 >> (8 * j)) & 255);
                    w0[j] = (sg >> j) & 1 ? -v0 : v0;
                    w1[j] = (sg >> (4 + j)) & 1 ? -v1 : v1;
                }
"""

# Each grid byte is in [1, 127]. For a negative sign, 255 - g + 1 fits
# in a byte. A single unsigned addition cannot carry into its neighbour.
_WORD_SIGNS = """
                uint m0 = MASK0;
                uint m1 = MASK1;
                float4 w0 = float4(as_type<char4>((g0 ^ m0) + (m0 & 0x01010101u)));
                float4 w1 = float4(as_type<char4>((g1 ^ m1) + (m1 & 0x01010101u)));
"""
_MASKS = tuple(sum(255 << (8 * j) for j in range(4) if n & (1 << j)) for n in range(16))
_MASK_EXPR = "((((NIBBLE) * 0x204081u) & 0x01010101u) * 255u)"
_REDUCE = """
                for (uint v = 0; v < VV; ++v) {
                    float sum = 0.0f;
                    PRODUCTS
                    accs[r][v] += db * sum;
                }
"""
# IQ2 sums the first four products before the last four. Pairing them like IQ3 changes rounding.
_PAIR = "for (uint j = 0; j < 4; ++j) { sum += w0[j] * xr[v][j] + w1[j] * xr[v][4 + j]; }"
_SERIAL = """
                    for (uint j = 0; j < 4; ++j) { sum += w0[j] * xr[v][j]; }
                    for (uint j = 0; j < 4; ++j) { sum += w1[j] * xr[v][4 + j]; }
"""


def packed_source(kind, block_bytes, bf16=False, signs=None):
    prelude, apply = "", _SCALAR_SIGNS
    if signs is not None:
        if signs == "arithmetic":
            mask = _MASK_EXPR
        elif signs == "table":
            prelude = "constexpr uint masks[16] = {" + ",".join(hex(m) + "u" for m in _MASKS) + "};"
            mask = "masks[NIBBLE]"
        elif signs == "shuffle":
            prelude = "uint lane_mask = " + _MASK_EXPR.replace("NIBBLE", "thread_index_in_simdgroup & 15u") + ";"
            mask = "simd_shuffle(lane_mask, ushort(NIBBLE))"
        else:
            raise ValueError(f"Unknown sign variant {signs!r}")
        apply = (_WORD_SIGNS.replace("MASK0", mask.replace("NIBBLE", "sg & 15u"))
                 .replace("MASK1", mask.replace("NIBBLE", "sg >> 4")))
    reduce = apply + _REDUCE.replace("PRODUCTS", _SERIAL if kind.startswith("IQ2_") else _PAIR)
    return prelude + (_PACKED.replace("BB", str(block_bytes)).replace("UNPACK", _UNPACK[kind])
            .replace("REDUCE", reduce).replace("LOAD_X", _PACKED_BF16 if bf16 else _PACKED_FP32))

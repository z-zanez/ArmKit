#include <arm_sme.h>
#include <arm_sve.h>
#include <stdint.h>
#include <stdio.h>

__arm_locally_streaming __arm_new("za")
static uint64_t tile_product(const float *a, const float *b, float *out) {
    svbool_t p = svptrue_b32();
    uint64_t lanes = svcntw();
    svzero_za();
    svmopa_za32_f32_m(0, p, p, svld1_f32(p, a), svld1_f32(p, b));
    for (uint32_t row = 0; row < lanes; ++row) {
        svfloat32_t value = svread_hor_za32_f32_m(svdup_n_f32(0), p, 0, row);
        svst1_f32(p, out + row * lanes, value);
    }
    return lanes;
}

__arm_locally_streaming __arm_new("za")
static uint64_t integer_tile_product(const int8_t *a, const int8_t *b, int32_t *out) {
    svbool_t bytes = svptrue_b8(), words = svptrue_b32();
    uint64_t lanes = svcntw();
    svzero_za();
    svmopa_za32_s8_m(0, bytes, bytes, svld1_s8(bytes, a), svld1_s8(bytes, b));
    for (uint32_t row = 0; row < lanes; ++row) {
        svint32_t value = svread_hor_za32_s32_m(svdup_n_s32(0), words, 0, row);
        svst1_s32(words, out + row * lanes, value);
    }
    return lanes;
}

int main(void) {
    float a[64], b[64], out[4096];
    for (int i = 0; i < 64; ++i) { a[i] = i + 1; b[i] = i - 3; }
    for (int i = 0; i < 4096; ++i) out[i] = -999;
    uint64_t lanes = tile_product(a, b, out);
    if (lanes > 64 || lanes == 0) return 2;
    for (uint64_t i = 0; i < lanes; ++i) for (uint64_t j = 0; j < lanes; ++j)
        if (out[i * lanes + j] != a[i] * b[j]) return 1;
    printf("SME_ABI_PASS lanes=%lu\n", (unsigned long)lanes);
    int8_t ai[256], bi[256];
    int32_t oi[4096];
    for (int i = 0; i < 256; ++i) { ai[i] = i % 31 - 15; bi[i] = i % 29 - 14; }
    uint64_t integer_lanes = integer_tile_product(ai, bi, oi);
    if (integer_lanes != lanes) return 3;
    for (uint64_t i = 0; i < lanes; ++i) for (uint64_t j = 0; j < lanes; ++j) {
        int32_t expected = 0;
        for (int q = 0; q < 4; ++q) expected += (int32_t)ai[4*i+q] * bi[4*j+q];
        if (oi[i * lanes + j] != expected) return 4;
    }
    printf("SME_INT8_ABI_PASS lanes=%lu k_group=4\n", (unsigned long)lanes);
    return 0;
}

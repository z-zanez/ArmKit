#include <arm_sme.h>
#include <arm_sve.h>

/* Negative compile test. This operation is not legal in baseline streaming
 * mode; it must not silently enter an SME lowering without extra capability. */
__arm_locally_streaming __arm_new("za")
void illegal_gather(const float *input, float *output) {
    svbool_t p = svptrue_b32();
    svfloat32_t x = svld1_gather_s32index_f32(p, input, svindex_s32(0, 2));
    svst1_f32(p, output, x);
}

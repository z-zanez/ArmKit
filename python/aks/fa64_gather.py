"""FA64 streaming gathers for the BiSheng ACLE frontend, not an ISA fallback."""


def helpers():
    lines = []
    for name, vector, scalar, operation, scale in (
            ('f32', 'svfloat32_t', 'float', 'ld1w', 2),
            ('i32', 'svint32_t', 'int32_t', 'ld1w', 2),
            ('i8', 'svint32_t', 'int8_t', 'ld1sb', 0),
            ('u8', 'svint32_t', 'uint8_t', 'ld1b', 0),
            ('half', 'svuint32_t', 'uint16_t', 'ld1h', 1),
            ('words', 'svint32_t', 'int32_t', 'ld1w', 0)):
        shift = f' #{scale}' if scale else ''
        for bounded in (False, True):
            suffix = '_read' if bounded else ''
            extra = ', uint64_t bytes' if bounded else ''
            # Checked reference buffers are contiguous and active offsets have
            # already been proved in bounds. Describe a read of their complete
            # byte span instead of falsely clobbering all memory. General
            # signed-stride gathers keep the conservative memory clobber.
            memory = ', "m" (*(const unsigned char (*)[bytes])base)' if bounded else ' : "memory"'
            lines += [f'static inline __attribute__((always_inline)) {vector} aks_fa64_{name}{suffix}('
                      f'svbool_t pg, const {scalar} *base, svint32_t offsets{extra}) __arm_streaming __arm_inout("za") {{',
                      f'  {vector} result;',
                      f'  __asm__("{operation} %0.s, %1/z, [%2, %3.s, sxtw{shift}]"'
                      f' : "=w"(result) : "Upl"(pg), "r"(base), "w"(offsets){memory});',
                      '  return result;', '}']
    return lines


def operation(storage):
    return 'aks_fa64_' + {'f16': 'half', 'bf16': 'half', 'bool': 'u8'}.get(storage, storage)

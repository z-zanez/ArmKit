"""Native optimizer assumptions backed by exact nonstreaming runtime guards."""


def specialized_bits(program):
    # Only the LX2 length is qualified. Keep other lengths scalable, including
    # non-power-of-two lengths that LLVM vscale_range cannot describe exactly.
    if program.schedule.matrix_engine == 'sve' and program.sve_bits == 512:
        return 512
    return None


def c_flags(program):
    bits = specialized_bits(program)
    return [f'-msve-vector-bits={bits}'] if bits else []

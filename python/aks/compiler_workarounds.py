"""Narrow workarounds for reproduced native compiler miscompilations."""


def mixed_width_workspace_flags(program, identity):
    version = identity.get('version', '')
    if 'BiSheng' not in version or '17.0.6' not in version:
        return []

    def narrowed(block):
        return any(ins.op == 'arm_workspace_store_half_bits' or narrowed(ins.body)
                   for ins in block)

    # BiSheng's GEP commoning reuses a float row base for a half row store,
    # doubling the destination stride. Keep O3 and disable only this transform.
    return ['-mllvm', '-gep-common=false'] if narrowed(program.setup + program.body) else []

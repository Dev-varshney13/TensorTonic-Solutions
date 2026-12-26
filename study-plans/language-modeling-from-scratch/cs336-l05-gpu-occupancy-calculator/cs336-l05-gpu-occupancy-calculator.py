def gpu_occupancy(
    threads_per_block: int, registers_per_thread: int, shared_mem_per_block: int,
    max_threads_per_sm: int, max_warps_per_sm: int, max_blocks_per_sm: int,
    max_registers_per_sm: int, max_shared_mem_per_sm: int, warp_size: int = 32,
) -> dict:

    w = (threads_per_block + warp_size - 1) // warp_size

    effective_threads = w * warp_size

    blocks = min(
        max_threads_per_sm // effective_threads,
        max_warps_per_sm // w,
        max_blocks_per_sm
    )

    if registers_per_thread > 0:
        blocks = min(
            blocks,
            max_registers_per_sm // (registers_per_thread * effective_threads)
        )

    if shared_mem_per_block > 0:
        blocks = min(
            blocks,
            max_shared_mem_per_sm // shared_mem_per_block
        )

    resident_warps = blocks * w
    occupancy = resident_warps / max_warps_per_sm

    return {
        "blocks_per_sm": int(blocks),
        "resident_warps": int(resident_warps),
        "occupancy": float(occupancy)
    }
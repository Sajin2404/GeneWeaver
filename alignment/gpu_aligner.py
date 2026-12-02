import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from numba import cuda

from alignment.dask_gpu_aligner import detect_gpu_count, run_distributed_gpu_alignment

THREADS_PER_BLOCK = 256
MAX_GRNA_LEN = 64
SHARED_TILE_LEN = THREADS_PER_BLOCK + MAX_GRNA_LEN


@cuda.jit
def crispr_align_kernel(
    target,
    grna,
    max_mismatches,
    grna_len,
    target_len,
    out_mismatches,
    out_hits,
):
    """
    CUDA Kernel: Stages target window tiles and gRNA bases in shared memory,
    assigning 1 thread per sequence alignment position in the genome chunk.
    """
    tile_target = cuda.shared.array(SHARED_TILE_LEN, dtype=np.uint8)
    tile_grna = cuda.shared.array(MAX_GRNA_LEN, dtype=np.uint8)

    tid = cuda.threadIdx.x
    block_start = cuda.blockIdx.x * THREADS_PER_BLOCK
    idx = block_start + tid

    if grna_len <= 0 or grna_len > MAX_GRNA_LEN or target_len < grna_len:
        return

    # 1. Cooperatively load gRNA into shared memory
    if tid < grna_len:
        tile_grna[tid] = grna[tid]

    # 2. Cooperatively load sequence tile + (grna_len - 1) overlap halo into shared memory
    valid_tile_len = min(THREADS_PER_BLOCK + grna_len - 1, max(0, target_len - block_start))
    offset = tid
    while offset < SHARED_TILE_LEN:
        if offset < valid_tile_len:
            tile_target[offset] = target[block_start + offset]
        else:
            tile_target[offset] = 255
        offset += THREADS_PER_BLOCK

    cuda.syncthreads()

    # 3. Evaluate candidate alignment starting at idx from fast shared memory
    if idx <= (target_len - grna_len):
        mismatches = 0
        for j in range(grna_len):
            if tile_target[tid + j] != tile_grna[j]:
                mismatches += 1
                if mismatches > max_mismatches:
                    break

        if mismatches <= max_mismatches:
            out_mismatches[idx] = mismatches
            out_hits[idx] = 1
        else:
            out_mismatches[idx] = 255
            out_hits[idx] = 0


def is_cuda_available() -> bool:
    """Checks if an NVIDIA GPU and CUDA drivers are accessible."""
    try:
        return cuda.is_available()
    except Exception:
        return False


def run_gpu_alignment(
    target_seq: np.ndarray,
    grna_seq: np.ndarray,
    max_mismatches: int = 3,
) -> Tuple[List[Tuple[int, int]], float, str]:
    """
    Manages Host (CPU RAM) <-> Device (GPU VRAM) memory transfers and launches the CUDA kernel.
    Returns: (matches, elapsed_time, execution_mode)
    """
    if not is_cuda_available():
        raise RuntimeError(
            "No local NVIDIA GPU / CUDA driver detected. "
            "Run this script on Google Colab (T4 GPU runtime) to execute the @cuda.jit kernel."
        )

    target_arr = np.ascontiguousarray(target_seq, dtype=np.uint8)
    grna_arr = np.ascontiguousarray(grna_seq, dtype=np.uint8)

    target_len = len(target_arr)
    grna_len = len(grna_arr)
    num_positions = target_len - grna_len + 1

    if grna_len > MAX_GRNA_LEN:
        raise ValueError(
            f"gRNA length ({grna_len}) exceeds shared-memory buffer capacity ({MAX_GRNA_LEN})."
        )

    if num_positions <= 0:
        return [], 0.0, "CUDA"

    start_time = time.perf_counter()

    # 1. Allocate output buffers on Host (CPU RAM)
    out_mismatches_host = np.full(num_positions, 255, dtype=np.uint8)
    out_hits_host = np.zeros(num_positions, dtype=np.uint8)

    # 2. Transfer arrays from Host (RAM) to Device (GPU VRAM)
    d_target = cuda.to_device(target_arr)
    d_grna = cuda.to_device(grna_arr)
    d_out_mismatches = cuda.to_device(out_mismatches_host)
    d_out_hits = cuda.to_device(out_hits_host)

    # 3. Configure 1D CUDA Thread Block & Grid Dimensions
    threads_per_block = THREADS_PER_BLOCK
    blocks_per_grid = (num_positions + (threads_per_block - 1)) // threads_per_block

    # 4. Launch JIT-compiled shared-memory CUDA Kernel
    crispr_align_kernel[blocks_per_grid, threads_per_block](
        d_target,
        d_grna,
        max_mismatches,
        grna_len,
        target_len,
        d_out_mismatches,
        d_out_hits,
    )
    cuda.synchronize()  # Wait for all GPU threads to finish

    # 5. Transfer results back from Device (VRAM) to Host (RAM)
    out_mismatches_host = d_out_mismatches.copy_to_host()
    out_hits_host = d_out_hits.copy_to_host()

    # 6. Extract matching offsets
    hit_indices = np.where(out_hits_host == 1)[0]
    results = [(int(i), int(out_mismatches_host[i])) for i in hit_indices]

    elapsed_time = time.perf_counter() - start_time
    return results, elapsed_time, "CUDA"


def _single_gpu_slice_runner(
    seq_slice: np.ndarray,
    grna_encoded: np.ndarray,
    max_mismatches: int,
) -> List[Tuple[int, int]]:
    """Adapter around run_gpu_alignment for Dask worker slices."""
    matches, _, _ = run_gpu_alignment(seq_slice, grna_encoded, max_mismatches)
    return matches


def align_distributed(
    seq_encoded: np.ndarray,
    grna_encoded: np.ndarray,
    max_mismatches: int = 3,
    n_gpus: Optional[int] = None,
    partitions_per_worker: int = 1,
) -> Dict[str, Any]:
    """
    Coordinate GPU sequence alignment across available GPUs using Dask.
    Balances sequence slices evenly across 2 GPUs when two GPUs are present.
    """
    gpu_count = n_gpus if n_gpus is not None else detect_gpu_count()
    effective_gpus = max(1, gpu_count)

    return run_distributed_gpu_alignment(
        seq_encoded=seq_encoded,
        grna_encoded=grna_encoded,
        max_mismatches=max_mismatches,
        gpu_kernel_runner=_single_gpu_slice_runner,
        n_gpus=effective_gpus,
        partitions_per_worker=partitions_per_worker,
    )
import os


def get_rank() -> int:
    """Process rank under ``mpirun`` (Jittor's multi-GPU launcher) or 0."""
    try:
        import jittor as jt

        if jt.in_mpi:
            return jt.rank
    except Exception:  # pragma: no cover
        pass
    for key in ("OMPI_COMM_WORLD_RANK", "PMI_RANK", "RANK"):
        if key in os.environ:
            return int(os.environ[key])
    return 0


def get_world_size() -> int:
    try:
        import jittor as jt

        if jt.in_mpi:
            return jt.world_size
    except Exception:  # pragma: no cover
        pass
    return 1


def rank0_print(*args):
    if get_rank() == 0:
        print(*args, flush=True)

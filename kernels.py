"""PyKokkos kernels applied to the array shared by the C++ code through PDI.

Workunits must live in a real file: pykokkos reads their source back from the
file they are defined in, so they cannot be written inline in pdi.yaml.

Memory: the array handed over by pycall wraps the memory of the C++ View,
which is *device* memory when Kokkos is built with CUDA. pk.array() puts it in
the default memory space (CudaSpace on a CUDA build), so the workunits below
run on the GPU directly on that memory. But on a GPU build, never read the
numpy array on the host (print(array), array.sum(), ...): it would
dereference a device pointer and crash.
"""

import atexit

import numpy as np

import kokkos  # pykokkos-base bindings

# The C++ program has already initialized Kokkos and will finalize it itself
# (Kokkos::ScopeGuard). pykokkos' kokkos.initialize() is then a no-op, but
# pykokkos also registers kokkos.finalize() at interpreter exit, which pycall
# triggers in PDI_finalize(), i.e. *before* the C++ side is done with Kokkos.
_kokkos_owned_by_cpp = kokkos.is_initialized()

import pykokkos as pk  # noqa: E402

if _kokkos_owned_by_cpp:
    atexit.unregister(pk.finalize)


# One thread per column j, looping over the rows: with LayoutRight, threads
# of consecutive j access consecutive addresses (coalesced on GPU).
@pk.workunit
def col_sum(j: int, acc: pk.Acc[pk.double], a: pk.View2D[pk.double]):
    for i in range(a.extent(0)):
        acc += a[i][j]


@pk.workunit
def scale(j: int, a: pk.View2D[pk.double], factor: pk.double):
    for i in range(a.extent(0)):
        a[i][j] *= factor


def process(array: np.ndarray):
    """Run the workunits on the shared array, in place, without copying it."""

    # Only metadata: on a GPU build the data is not accessible from the host
    print(
        f"[Python] received array {array.dtype}, of shape {array.shape}, "
        f"ptr {array.__array_interface__['data'][0]:#x}"
    )

    # Unmanaged View on the same memory, in the default memory space
    # (CudaSpace on a CUDA build, HostSpace otherwise), with LayoutRight
    view = pk.array(array)
    n1 = view.extent(1)

    pk.parallel_for(n1, scale, a=view, factor=2.0)
    total = pk.parallel_reduce(n1, col_sum, a=view)
    print(f"[Python] sum computed by a pk.workunit = {total}")

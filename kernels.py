"""PyKokkos kernels applied to the array shared by the C++ code through PDI.

Workunits must live in a real file: pykokkos reads their source back from the
file they are defined in, so they cannot be written inline in pdi.yml.
"""

import atexit

import kokkos  # pykokkos-base bindings

# The C++ program has already initialized Kokkos and will finalize it itself
# (Kokkos::ScopeGuard). pykokkos' kokkos.initialize() is then a no-op, but
# pykokkos also registers kokkos.finalize() at interpreter exit, which pycall
# triggers in PDI_finalize(), i.e. *before* the C++ side is done with Kokkos.
_kokkos_owned_by_cpp = kokkos.is_initialized()

import pykokkos as pk  # noqa: E402

if _kokkos_owned_by_cpp:
    atexit.unregister(pk.finalize)


@pk.workunit
def row_sum(j: int, acc: pk.Acc[pk.double], a: pk.View2D[pk.double]):
    for i in range(a.extent(0)):
        acc += a[i][j]


@pk.workunit
def scale(j: int, a: pk.View2D[pk.double], factor: pk.double):
    for i in range(a.extent(0)):
        a[i][j] *= factor


def process(array: np.ndarray):
    """Run the workunits on a numpy array, in place, without copying it."""

    print(f"[Python] received array {array.dtype}, array of shape {array.shape}, ptr {array.__array_interface__['data'][0]}")

    view = pk.array(array)  # wraps the same memory as the C++ View, no copy
    n1 = view.extent(1)

    pk.parallel_for(n1, scale, a=view, factor=2.0)
    total = pk.parallel_reduce(n1, row_sum, a=view)
    print(f"[Python] sum computed by a pk.workunit = {total}")

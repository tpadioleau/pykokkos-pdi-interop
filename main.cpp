// Allocates a 2D Kokkos View, fills it in a Kokkos kernel, then shares it
// through PDI; the pycall plugin (configured in pdi.yaml) hands it to Python,
// where pykokkos workunits (kernels.py) compute on it and modify it in place.

#include <cstdio>

#include <Kokkos_Core.hpp>
#include <paraconf.h>
#include <pdi.h>

int main(int argc, char* argv[])
{
    Kokkos::ScopeGuard kokkos(argc, argv);

    PC_tree_t conf = PC_parse_path(argc > 1 ? argv[1] : "pdi.yaml");
    PDI_init(PC_get(conf, ".pdi"));

    PC_tree_t const params = PC_get(conf, ".params");

    long n0 = -1;
    long n1 = -1;
    if (PC_int(PC_get(params, ".n0"), &n0) != PC_OK || PC_int(PC_get(params, ".n1"), &n1) != PC_OK
        || n0 <= 0 || n1 <= 0) {
        std::fprintf(stderr, "[C++] invalid or missing .params.n0/.params.n1 in the configuration\n");
        PDI_finalize();
        PC_tree_destroy(&conf);
        return 1;
    }

    {
        // LayoutRight = row-major, which is how PDI describes arrays (C order).
        // In the default memory space: device memory on a GPU build.
        Kokkos::View<double**, Kokkos::LayoutRight> const array("array", n0, n1);

        Kokkos::parallel_for(
            "fill",
            Kokkos::MDRangePolicy<Kokkos::Rank<2, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>(
                {0, 0}, {n0, n1}),
            KOKKOS_LAMBDA(int i, int j) { array(i, j) = 10.0 * i + j; });

        // Host copy, only used to print values from C++ (no copy at all when
        // the View is already host-accessible)
        auto const array_host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, array);

        std::printf(
            "[C++] allocated array double, of shape (%ld, %ld), ptr %p\n",
            static_cast<long>(array.extent(0)),
            static_cast<long>(array.extent(1)),
            static_cast<void*>(array.data()));

        std::printf("[C++] array(%ld, %ld) before Python = %g\n", n0 - 1, n1 - 1, array_host(n0 - 1, n1 - 1));

        // Shares n0, n1 and the View's own memory (device memory on a GPU
        // build: pykokkos runs its kernels on it directly, see kernels.py),
        // triggers the "process_array" event while they are available, then
        // releases them. PDI_INOUT lets Python modify the array in place.
        PDI_multi_expose(
            "process_array",
            "n0", &n0, PDI_OUT,
            "n1", &n1, PDI_OUT,
            "array", array.data(), PDI_INOUT,
            NULL);

        // Copy Python's changes to the host copy, to print them (no-op when
        // the View is host-accessible). deep_copy also waits for the kernels.
        Kokkos::deep_copy(array_host, array);

        std::printf("[C++] array(%ld, %ld) after Python = %g\n", n0 - 1, n1 - 1, array_host(n0 - 1, n1 - 1));
    } // Views are destroyed here, before Kokkos is finalized

    PDI_finalize();
    PC_tree_destroy(&conf);
    return 0;
}

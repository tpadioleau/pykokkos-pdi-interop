// Allocates a 2D Kokkos View, fills it in a Kokkos kernel, then shares it
// through PDI; the pycall plugin (configured in pdi.yml) hands it to Python,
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
	PC_int(PC_get(params, ".n0"), &n0);
	long n1 = -1;
        PC_int(PC_get(params, ".n1"), &n1);

        // LayoutRight = row-major, which is how PDI describes arrays (C order)
        Kokkos::View<double**, Kokkos::LayoutRight> const array("array", n0, n1);

        Kokkos::parallel_for(
            "fill",
            Kokkos::MDRangePolicy<Kokkos::Rank<2, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>({0, 0}, {n0, n1}),
            KOKKOS_LAMBDA(int i, int j) { array(i, j) = 10.0 * i + j; });

        // PDI and Python read host memory: copy the View to the host if it
        // lives on a GPU (no copy at all when it is already host-accessible).
        auto const array_host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, array);

        std::printf("[C++] allocated array double, array of shape (%ld, %ld), ptr %ld\n", (long)array.extent(0), (long)array.extent(1), (long)array.data());

        std::printf("[C++] array(%ld, %ld) before Python = %g\n", n0 - 1, n1 - 1,
                    array_host(n0 - 1, n1 - 1));

        // Shares n0, n1 and the array, triggers the "process_array" event while
        // they are available, then releases them. PDI_INOUT lets Python modify
        // the array in place.
        PDI_multi_expose(
            "process_array",
            "n0", &n0, PDI_OUT,
            "n1", &n1, PDI_OUT,
            "array", array.data(), PDI_INOUT,
            NULL);

        // Bring Python's changes back to the original View (no-op on host)
        Kokkos::deep_copy(array_host, array);

        std::printf("[C++] array(%ld, %ld) after Python = %g\n", n0 - 1, n1 - 1,
                    array_host(n0 - 1, n1 - 1));

	PDI_finalize();
	PC_tree_destroy(&conf);
	return 0;
}

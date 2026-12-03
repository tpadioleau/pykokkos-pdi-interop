cmake_minimum_required(VERSION 3.22)
project(kokkos_pdi_pycall LANGUAGES CXX)

find_package(Kokkos REQUIRED)
find_package(paraconf REQUIRED COMPONENTS C)
# pycall is a run-time plugin: only the C API is needed at link time
find_package(PDI REQUIRED COMPONENTS C)

add_executable(kokkos_pdi_pycall main.cpp)
target_link_libraries(kokkos_pdi_pycall PRIVATE Kokkos::kokkos PDI::PDI_C paraconf::paraconf)

# # Keep pdi.yml and kernels.py next to the executable so it can be run from the
# # build directory
# configure_file(pdi.yaml pdi.yaml COPYONLY)
# configure_file(kernels.py kernels.py COPYONLY)

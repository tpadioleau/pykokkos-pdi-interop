# pykokkos-pdi-interop

A C++ program allocates a 2D `Kokkos::View`, fills it in a Kokkos kernel and
shares it through [PDI](https://pdi.dev). PDI's `pycall` plugin hands the array
to Python, where [pykokkos](https://github.com/kokkos/pykokkos) workunits
(`kernels.py`) scale it in place and compute its sum, without any copy. The
C++ side then sees the modified values.

On a CUDA build the array stays on the GPU: the C++ code exposes the View's
device memory and pykokkos runs its kernels on it directly.

## Contents

- `main.cpp`, `CMakeLists.txt`: the C++ program
- `pdi.yaml`: PDI configuration (array sizes, pycall event)
- `kernels.py`: the pykokkos workunits
- `spack/spack-{cpu,cuda}.yaml`: Spack environments (Kokkos, PDI, pykokkos)
- `spack_repo/patches`: Spack packages overriding or complementing Spack's
  builtin repository:
  - `py-pykokkos`, `py-pykokkos-base`: pykokkos and its `kokkos` bindings
  - `pdi`: builtin package allowing pybind11 3

## Build

```sh
spack env create pykokkos-pdi spack/spack-cpu.yaml    # or spack/spack-cuda.yaml
spack -e pykokkos-pdi concretize
spack -e pykokkos-pdi install
spack env activate pykokkos-pdi

cmake -S . -B build
cmake --build build
```

## Run

From the repository root, so that `pdi.yaml` and `kernels.py` are found:

```sh
./build/kokkos_pdi_pycall            # or: ./build/kokkos_pdi_pycall path/to/pdi.yaml
```

Expected output (n0 = 100, n1 = 200; the pointers vary):

```
[C++] allocated array double, of shape (100, 200), ptr 0x...
[C++] array(99, 199) before Python = 1189
[Python] received array float64, of shape (100, 200), ptr 0x...
[Python] sum computed by a pk.workunit = 23780000.0
[C++] array(99, 199) after Python = 2378
```

The first run is slower: pykokkos compiles the workunits and caches them in
`.pykokkos/` in the current directory.

## Notes

- **Kokkos ownership**: the C++ program initializes and finalizes Kokkos.
  pykokkos reuses it (it must be the same shared Kokkos library), and
  `kernels.py` unregisters pykokkos' `atexit` finalization, which would
  otherwise run in `PDI_finalize()`, before the C++ side is done with Kokkos.
- **GPU memory**: on a CUDA build the numpy array seen in Python wraps device
  memory. Only pass it to pykokkos, never read it with numpy, and don't give
  it to PDI plugins that read the data.
- **Errors in Python don't stop the program**: pycall logs the exception and
  the C++ code continues, with the array unchanged.

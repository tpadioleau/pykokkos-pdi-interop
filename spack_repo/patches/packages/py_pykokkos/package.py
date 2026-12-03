# Copyright Spack Project Developers. See COPYRIGHT file for details.
#
# SPDX-License-Identifier: (Apache-2.0 OR MIT)

from spack_repo.builtin.build_systems.python import PythonPackage

from spack.package import *


class PyPykokkos(PythonPackage):
    """PyKokkos: performance-portable Kokkos kernels written in Python.

    PyKokkos translates Python kernels into Kokkos C++ and JIT-compiles them
    at run time against Kokkos and the ``kokkos`` bindings from
    py-pykokkos-base.
    """

    homepage = "https://kokkos.org/pykokkos/"
    git = "https://github.com/kokkos/pykokkos.git"

    license("Apache-2.0 WITH LLVM-exception")

    # Upstream has no tagged releases yet (pyproject declares 0.1).
    version("main", branch="main")
    version("0.1.0-2026-12-01", commit="bbdb2d6117d9cde7ed56c12701464787d1563b29")

    variant("cupy", default=False, description="Enable CuPy array interoperability")

    depends_on("python@3.11:", type=("build", "run"))
    depends_on("py-setuptools@64:", type="build")
    depends_on("py-wheel", type="build")

    # The kokkos bindings are built from base/ of the same pykokkos commit
    depends_on(
        "py-pykokkos-base@0.1.0-2026-12-01", type=("build", "run"), when="@0.1.0-2026-12-01"
    )

    # Kernels are JIT-compiled at run time with CMake, against Kokkos and
    # pybind11. Kokkos must be shared so that the bindings and every kernel
    # module share a single Kokkos runtime instance.
    depends_on("cmake@3.18:", type="run")
    depends_on("gcc", type="run")
    depends_on("kokkos@5: +shared", type=("build", "run"))
    depends_on("py-pybind11@3", type="run")

    depends_on("py-numpy@2:", type=("build", "run"))
    # Used to retarget kernel modules in multi-GPU builds
    depends_on("patchelf", type="run")

    with when("+cupy"):
        depends_on("py-cupy+cuda", type="run")
        requires("^kokkos+cuda", msg="CuPy interoperability requires Kokkos with CUDA")

    import_modules = ["pykokkos"]

    def patch(self):
        if self.spec.satisfies("^python@3.14:"):
            # With this and the PYTHON_EXECUTABLE fix below, the test suite
            # gives the same results as on 3.13 (pip enforces requires-python).
            filter_file(
                'requires-python = ">=3.11,<3.14"',
                'requires-python = ">=3.11,<3.15"',
                "pyproject.toml",
                string=True,
            )
        if self.spec.satisfies("~cupy ^kokkos+cuda"):
            # With CUDA, every kernel compilation queried the GPU compute
            # capability through a bare `import cupy`, making CuPy mandatory,
            # but the value is never used: the architecture comes from Kokkos'
            # CMake config. Drop the call. (All other CuPy imports are optional:
            # try/except, or only used for CuPy arrays and streams.)
            filter_file(
                "compute_capability: str = self.get_cuda_compute_capability(compiler)",
                "# compute capability query removed by Spack (required CuPy, unused)",
                "pykokkos/core/cpp_setup.py",
                string=True,
            )
        filter_file(
            "find_package(pybind11 3.1.0 EXACT CONFIG REQUIRED)",
            "find_package(pybind11 CONFIG REQUIRED)",
            "pykokkos/core/CMakeLists.txt",
            string=True,
        )
        # When PK_KOKKOS_LIB_PATH is set (as it is below), upstream hardcodes
        # "g++" for host and HIP builds; use the compiler that was requested.
        filter_file(
            'compiler_path = Path("g++")',
            "compiler_path = Path(compiler)",
            "pykokkos/core/cpp_setup.py",
            string=True,
        )
        # Compile host kernels with the same compiler as Kokkos, not whatever
        # g++ happens to be first in PATH.
        filter_file(
            'return "g++"',
            f'return "{self.spec["kokkos"].package.kokkos_cxx}"',
            "pykokkos/core/compiler.py",
            string=True,
        )

    def _kokkos_libdir(self):
        kokkos = self.spec["kokkos"]
        libs = find_libraries("libkokkoscore", root=kokkos.prefix, shared=True, recursive=True)
        return libs.directories[0] if libs else kokkos.prefix.lib

    def setup_run_environment(self, env: EnvironmentModifications) -> None:
        # Point the kernel JIT at Spack's Kokkos; upstream otherwise searches
        # only pip/conda-style layouts and fails.
        env.set("PK_KOKKOS_LIB_PATH", self._kokkos_libdir())
        kokkos = self.spec["kokkos"]
        if kokkos.satisfies("+cuda"):
            # Kokkos' nvcc_wrapper must use the same host compiler as Kokkos
            env.set("NVCC_WRAPPER_DEFAULT_COMPILER", kokkos.package["cxx"].cxx)
        if kokkos.satisfies("+rocm"):
            env.prepend_path("PATH", kokkos["hip"].prefix.bin)

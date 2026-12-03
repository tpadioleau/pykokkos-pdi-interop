# Copyright Spack Project Developers. See COPYRIGHT file for details.
#
# SPDX-License-Identifier: (Apache-2.0 OR MIT)
#
# ----------------------------------------------------------------------------

from spack_repo.builtin.build_systems.cmake import CMakePackage
from spack_repo.builtin.build_systems.python import PythonExtension

from spack.package import *


class PyPykokkosBase(CMakePackage, PythonExtension):
    """Minimal set of bindings for Kokkos interoperability with Python
    (initialize, finalize, View, DynRankView, Kokkos-tools)"""

    homepage = "https://github.com/kokkos/pykokkos"
    git = "https://github.com/kokkos/pykokkos.git"
    maintainers("jrmadsen")

    license("Apache-2.0 WITH LLVM-exception")

    # Sourced from base/ in the pykokkos repository. pykokkos has no tagged
    # releases, so these track pykokkos commits (base/VERSION is 0.0.7).
    version("main", branch="main", submodules=False)
    version(
        "0.1.0-2026-12-01", commit="bbdb2d6117d9cde7ed56c12701464787d1563b29", submodules=False
    )

    variant(
        "layouts", default=True, description="Build Kokkos View/DynRankView with layout variants"
    )
    variant(
        "memory_traits",
        default=True,
        description="Build Kokkos View/DynRankView with memory trait variants",
    )
    variant(
        "view_ranks",
        default="4",
        description="Max Kokkos View dimensions",
        values=("1", "2", "3", "4", "5", "6", "7"),
        multi=False,
    )

    depends_on("c", type="build")
    depends_on("cxx", type="build")
    depends_on("cmake@3.16:", type="build")

    root_cmakelists_dir = "base"

    extends("python")
    depends_on("python@3.11:3.14", type=("build", "run"))
    depends_on("py-pybind11@3", type="build")
    depends_on("kokkos@5:", type=("build", "link", "run"))

    import_modules = ["kokkos"]

    def patch(self):
        # Never download pybind11: fail instead of falling back to
        # FetchContent when the Spack-provided version is not found.
        filter_file(
            "FIND_PACKAGE(pybind11 ${PYKOKKOS_PYBIND11_VERSION} EXACT CONFIG)",
            "FIND_PACKAGE(pybind11 CONFIG REQUIRED)",
            "base/CMakeLists.txt",
            string=True,
        )
        # Install into this package's prefix rather than into the
        # site-packages directory of the Python interpreter.
        filter_file(
            "${Python3_SITEARCH}",
            "${PYKOKKOS_SPACK_SITEARCH}",
            "base/CMakeLists.txt",
            string=True,
        )

    @run_before("cmake")
    def create_platlib(self):
        # base/CMakeLists.txt probes the install directory for writability
        mkdirp(python_platlib)

    def cmake_args(self):
        args = [
            # No bundled (submodule) or downloaded dependencies
            self.define("ENABLE_INTERNAL_KOKKOS", False),
            self.define("ENABLE_INTERNAL_PYBIND11", False),
            self.define_from_variant("ENABLE_VIEW_RANKS", "view_ranks"),
            self.define_from_variant("ENABLE_LAYOUTS", "layouts"),
            self.define_from_variant("ENABLE_MEMORY_TRAITS", "memory_traits"),
        ]

        args.extend(
            [
                self.define("FETCHCONTENT_FULLY_DISCONNECTED", True),
                self.define("Python3_EXECUTABLE", self["python"].command.path),
                # pybind11 is found first, via its legacy lookup: without this
                # it may use another python3 from PATH and cache its library,
                # which then makes FindPython3 fail
                self.define("PYTHON_EXECUTABLE", self["python"].command.path),
                self.define("PYKOKKOS_SPACK_SITEARCH", python_platlib),
                self.define("ENABLE_EXAMPLES", False),
                self.define("ENABLE_WERROR", False),
            ]
        )
        if self.spec.satisfies("^kokkos+wrapper"):
            args.append(
                self.define("CMAKE_CXX_COMPILER", self["kokkos"].kokkos_cxx)
            )

        return args

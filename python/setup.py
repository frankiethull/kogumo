# SPDX-License-Identifier: Apache-2.0
"""Build glue for the vendored hgb.cpp extension.

Project metadata lives in pyproject.toml; this file exists only to
declare the compiled extension with per-compiler flags. The core is
one header (kogumo/hgb.hpp, synced from cpp/hgb.hpp at the repo
root) plus a small Python C API binding. No pybind11, no third-party
boosting dependency. Source builds need a C++17 compiler.

OpenMP is enabled where the toolchain ships it (Linux gcc/clang,
MSVC). macOS clang ships without OpenMP by default, so Darwin builds
are serial; the core is deterministic either way and results do not
depend on thread count. No -march=native: wheels must run on
machines other than the builder's.
"""
import platform
import sys

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class HgbBuildExt(build_ext):
    def build_extensions(self):
        compiler = self.compiler.compiler_type
        for ext in self.extensions:
            if compiler == "msvc":
                ext.extra_compile_args = ["/O2", "/std:c++17", "/openmp"]
            else:
                ext.extra_compile_args = ["-O2", "-std=c++17"]
                if sys.platform.startswith("linux"):
                    ext.extra_compile_args.append("-fopenmp")
                    ext.extra_link_args = ["-fopenmp"]
                # Darwin: serial fallback, see module docstring.
            _ = platform.machine()
        super().build_extensions()


setup(
    ext_modules=[
        Extension(
            "kogumo._hgb",
            sources=["kogumo/_hgb_ext.cpp"],
            language="c++",
        )
    ],
    cmdclass={"build_ext": HgbBuildExt},
)

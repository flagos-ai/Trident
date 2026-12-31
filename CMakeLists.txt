cmake_minimum_required(VERSION 3.29)

project(Trident)

include(ExternalProject)

find_package(Python3 REQUIRED COMPONENTS Interpreter)

set(Python_EXECUTABLE ${Python3_EXECUTABLE})
set(PYTHON_EXECUTABLE ${Python3_EXECUTABLE})

set(_TRIDENT_ENABLE_CUDA_RUNNER ON)
if("$ENV{FLAGTREE_BACKEND}" STREQUAL "hcu")
  set(_TRIDENT_ENABLE_CUDA_RUNNER OFF)
endif()

# LLVM/MLIR resolution.
#
# Dedicated ``TRIDENT_*`` variables take precedence so that a host project can
# select the LLVM/MLIR tree for Trident explicitly, independently of the
# ``LLVM_SYSPATH`` convention it may use for itself. The environment variable
# is only consulted when Trident is configured on its own.
if(NOT DEFINED TRIDENT_MLIR_ROOT AND DEFINED ENV{TRIDENT_MLIR_ROOT})
  set(TRIDENT_MLIR_ROOT "$ENV{TRIDENT_MLIR_ROOT}")
endif()
if(NOT DEFINED TRIDENT_LLVM_SYSPATH AND DEFINED ENV{TRIDENT_LLVM_SYSPATH})
  set(TRIDENT_LLVM_SYSPATH "$ENV{TRIDENT_LLVM_SYSPATH}")
endif()

set(TRIDENT_LLVM_SYSPATH "${TRIDENT_LLVM_SYSPATH}" CACHE PATH
    "LLVM/MLIR installation used to build Trident (takes precedence over LLVM_SYSPATH)")
set(TRIDENT_MLIR_ROOT "${TRIDENT_MLIR_ROOT}" CACHE PATH
    "MLIR installation used to build Trident (takes precedence over TRIDENT_LLVM_SYSPATH)")

set(LLVM_SYSPATH "$ENV{LLVM_SYSPATH}" CACHE PATH
    "Path to system LLVM installation")

if(NOT MLIR_ROOT AND TRIDENT_MLIR_ROOT)
  set(MLIR_ROOT "${TRIDENT_MLIR_ROOT}")
elseif(NOT MLIR_ROOT AND TRIDENT_LLVM_SYSPATH)
  set(MLIR_ROOT "${TRIDENT_LLVM_SYSPATH}")
elseif(NOT MLIR_ROOT AND LLVM_SYSPATH)
  set(MLIR_ROOT "${LLVM_SYSPATH}")
endif()

# Python package the built ``core`` bindings are imported from. It is forwarded
# to the core project, which compiles it into the extensions.
set(TRIDENT_PYTHON_PACKAGE_PREFIX "trident" CACHE STRING
    "Python package containing the generated MLIR bindings (default: trident)")

find_package(MLIR QUIET CONFIG)

if(MLIR_FOUND)
  add_custom_target(llvm-project)
else()
  ExternalProject_Add(
    llvm-project
    GIT_REPOSITORY https://github.com/llvm/llvm-project.git
    GIT_TAG 10dbfc4863c9aea2fb237022c3f47fc24c02265e
    SOURCE_SUBDIR llvm
    INSTALL_DIR ${CMAKE_BINARY_DIR}/install/llvm-project
    CMAKE_ARGS -DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE}
               -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}
               -DCMAKE_CXX_COMPILER_LAUNCHER=${CMAKE_CXX_COMPILER_LAUNCHER}
               -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}
               -DCMAKE_C_COMPILER_LAUNCHER=${CMAKE_C_COMPILER_LAUNCHER}
               -DCMAKE_EXPORT_COMPILE_COMMANDS=${CMAKE_EXPORT_COMPILE_COMMANDS}
               -DCMAKE_INSTALL_PREFIX=<INSTALL_DIR>
               -DCMAKE_LINKER_TYPE=${CMAKE_LINKER_TYPE}
               -DLLVM_ENABLE_LLD=${LLVM_ENABLE_LLD}
               -DLLVM_ENABLE_PROJECTS=mlir
               -DLLVM_INCLUDE_UTILS=ON
               -DLLVM_INSTALL_UTILS=ON
               -DMLIR_ENABLE_BINDINGS_PYTHON=ON
               -DMLIR_ENABLE_CUDA_RUNNER=${_TRIDENT_ENABLE_CUDA_RUNNER}
               -DPYTHON_EXECUTABLE=${PYTHON_EXECUTABLE}
               -DPython3_EXECUTABLE=${Python3_EXECUTABLE}
               -DPython3_FIND_VIRTUALENV=ONLY
               -DPython_EXECUTABLE=${Python_EXECUTABLE}
               -DPython_FIND_VIRTUALENV=ONLY)
  ExternalProject_Get_Property(llvm-project INSTALL_DIR)
  set(LLVM_DIR "${INSTALL_DIR}/lib/cmake/llvm")
  set(MLIR_DIR "${INSTALL_DIR}/lib/cmake/mlir")
endif()

ExternalProject_Add(
  trident-core
  BUILD_ALWAYS TRUE
  SOURCE_DIR ${CMAKE_SOURCE_DIR}/core
  BINARY_DIR ${CMAKE_BINARY_DIR}/core
  INSTALL_DIR ${CMAKE_BINARY_DIR}/install/trident
  DEPENDS llvm-project
  CMAKE_ARGS -DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE}
             -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}
             -DCMAKE_CXX_COMPILER_LAUNCHER=${CMAKE_CXX_COMPILER_LAUNCHER}
             -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}
             -DCMAKE_C_COMPILER_LAUNCHER=${CMAKE_C_COMPILER_LAUNCHER}
             -DCMAKE_EXPORT_COMPILE_COMMANDS=${CMAKE_EXPORT_COMPILE_COMMANDS}
             -DCMAKE_INSTALL_PREFIX=${CMAKE_BINARY_DIR}/install/trident
             -DCMAKE_LINKER_TYPE=${CMAKE_LINKER_TYPE}
             -DCMAKE_PREFIX_PATH="${CMAKE_PREFIX_PATH}"
             -DLLVM_DIR=${LLVM_DIR}
             -DLLVM_ENABLE_LLD=${LLVM_ENABLE_LLD}
             -DMLIR_DIR=${MLIR_DIR}
             -DTRIDENT_PYTHON_PACKAGE_PREFIX=${TRIDENT_PYTHON_PACKAGE_PREFIX}
             -DPYTHON_EXECUTABLE=${PYTHON_EXECUTABLE}
             -DPython3_EXECUTABLE=${Python3_EXECUTABLE}
             -DPython3_FIND_VIRTUALENV=ONLY
             -DPython_EXECUTABLE=${Python_EXECUTABLE}
             -DPython_FIND_VIRTUALENV=ONLY)

ExternalProject_Add(
  trident-ffi
  BUILD_ALWAYS TRUE
  SOURCE_DIR ${CMAKE_SOURCE_DIR}/ffi
  BINARY_DIR ${CMAKE_BINARY_DIR}/ffi
  INSTALL_DIR ${CMAKE_BINARY_DIR}/install/trident
  CMAKE_ARGS -DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE}
             -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}
             -DCMAKE_CXX_COMPILER_LAUNCHER=${CMAKE_CXX_COMPILER_LAUNCHER}
             -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}
             -DCMAKE_C_COMPILER_LAUNCHER=${CMAKE_C_COMPILER_LAUNCHER}
             -DCMAKE_EXPORT_COMPILE_COMMANDS=${CMAKE_EXPORT_COMPILE_COMMANDS}
             -DCMAKE_INSTALL_PREFIX=${CMAKE_BINARY_DIR}/install/trident
             -DCMAKE_LINKER_TYPE=${CMAKE_LINKER_TYPE})

install(
  DIRECTORY ${CMAKE_BINARY_DIR}/install/trident/core
  DESTINATION .
  PATTERN "_mlirRegisterEverything*.so" EXCLUDE
  PATTERN "tvm_ffi.py" EXCLUDE
  PATTERN "_tvm_ffi_ops_gen.py" EXCLUDE
  PATTERN "_tvm_ffi.*.so" EXCLUDE)
install(DIRECTORY ${CMAKE_BINARY_DIR}/install/trident/ffi DESTINATION .)
install(DIRECTORY ${CMAKE_BINARY_DIR}/install/trident/lib DESTINATION .)

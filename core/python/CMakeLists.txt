set(MLIR_BINDINGS_PYTHON_NB_DOMAIN trident_core)
set(CMAKE_PLATFORM_NO_VERSIONED_SONAME ON)

set(TRIDENT_CORE_PYTHON_INSTALL_ROOT "core")
set(TRIDENT_CORE_PYTHON_OUTPUT_ROOT "${CMAKE_BINARY_DIR}/python_packages/core")

# Python package that the generated MLIR bindings are imported from. The
# compiled extensions resolve their Python wrappers at runtime through the
# `MLIR_PYTHON_PACKAGE_PREFIX` string they are compiled with, so the value has
# to match the location the ``core`` directory is installed to: ``trident.core``
# for a standalone install, e.g. ``flagtree.trident.core`` when bundled into
# another package.
set(TRIDENT_PYTHON_PACKAGE_PREFIX "trident" CACHE STRING
    "Python package that contains the generated ``core`` MLIR bindings (without the trailing ``.core``)")
if(TRIDENT_PYTHON_PACKAGE_PREFIX MATCHES "(^\\.|\\.$|\\.\\.)")
  message(FATAL_ERROR "TRIDENT_PYTHON_PACKAGE_PREFIX must be a dotted Python package name: "
                      "'${TRIDENT_PYTHON_PACKAGE_PREFIX}'")
endif()
add_compile_definitions("MLIR_PYTHON_PACKAGE_PREFIX=${TRIDENT_PYTHON_PACKAGE_PREFIX}.core.")

# Do not include MLIRPythonExtension.RegisterEverything here. Its module
# initializer registers every upstream MLIR pass globally, which conflicts
# with other MLIR-based Python extensions (for example Triton) in the same
# process. Trident registers its own dialects, passes, and LLVM translation
# interfaces explicitly.
set(TRIDENT_CORE_MLIR_SOURCE_COMPONENTS MLIRPythonExtension.Core
                                        MLIRPythonSources)

declare_mlir_python_sources(TridentCorePythonExtensions)

# LLVM versions before build_nanobind_lib was introduced select the binding
# implementation per extension. Newer versions use nanobind unconditionally
# and reject PYTHON_BINDINGS_LIBRARY as an unknown argument.
set(_trident_mlir_python_extension_args)
if(NOT COMMAND build_nanobind_lib)
  list(APPEND _trident_mlir_python_extension_args
       PYTHON_BINDINGS_LIBRARY nanobind)
endif()

declare_mlir_python_extension(
  TridentCorePythonExtensions.CoreRegister
  MODULE_NAME
  _trident
  ADD_TO_PARENT
  TridentCorePythonExtensions
  SOURCES
  RegistrationModules.cc
  EMBED_CAPI_LINK_LIBS
  TridentCoreCAPI
  PRIVATE_LINK_LIBS
  LLVMSupport
  MLIRToLLVMIRTranslationRegistration
  ${_trident_mlir_python_extension_args})

declare_mlir_python_extension(
  TridentCorePythonExtensions.TVMFFIABI
  MODULE_NAME
  _tvm_ffi_abi
  ADD_TO_PARENT
  TridentCorePythonExtensions
  SOURCES
  dialects/TVMFFIABITypes.cc
  EMBED_CAPI_LINK_LIBS
  TridentCoreCAPI
  ${_trident_mlir_python_extension_args})

declare_mlir_python_extension(
  TridentCorePythonExtensions.TVMFFIAPI
  MODULE_NAME
  _tvm_ffi_api
  ADD_TO_PARENT
  TridentCorePythonExtensions
  SOURCES
  dialects/TVMFFIAPITypes.cc
  EMBED_CAPI_LINK_LIBS
  TridentCoreCAPI
  ${_trident_mlir_python_extension_args})

declare_mlir_python_extension(
  TridentCorePythonExtensions.TVMFFIArith
  MODULE_NAME
  _tvm_ffi_arith
  ADD_TO_PARENT
  TridentCorePythonExtensions
  SOURCES
  dialects/TVMFFIArith.cc
  EMBED_CAPI_LINK_LIBS
  TridentCoreCAPI
  ${_trident_mlir_python_extension_args})

declare_mlir_python_extension(
  TridentCorePythonExtensions.TVMFFIMonad
  MODULE_NAME
  _tvm_ffi_monad
  ADD_TO_PARENT
  TridentCorePythonExtensions
  SOURCES
  dialects/TVMFFIMonadTypes.cc
  EMBED_CAPI_LINK_LIBS
  TridentCoreCAPI
  ${_trident_mlir_python_extension_args})

list(APPEND TRIDENT_CORE_MLIR_SOURCE_COMPONENTS TridentCorePythonExtensions)

add_mlir_python_common_capi_library(
  TridentCoreMLIRAggregateCAPI
  INSTALL_COMPONENT
  TridentCorePythonModules
  INSTALL_DESTINATION
  ${TRIDENT_CORE_PYTHON_INSTALL_ROOT}/_mlir_libs
  OUTPUT_DIRECTORY
  "${TRIDENT_CORE_PYTHON_OUTPUT_ROOT}/_mlir_libs"
  RELATIVE_INSTALL_ROOT
  ".."
  EMBED_LIBS
  MLIRCAPITransforms
  DECLARED_SOURCES
  ${TRIDENT_CORE_MLIR_SOURCE_COMPONENTS})

add_mlir_python_modules(
  TridentCoreMLIRPythonModules
  ROOT_PREFIX
  "${TRIDENT_CORE_PYTHON_OUTPUT_ROOT}"
  INSTALL_PREFIX
  "${TRIDENT_CORE_PYTHON_INSTALL_ROOT}"
  DECLARED_SOURCES
  ${TRIDENT_CORE_MLIR_SOURCE_COMPONENTS}
  COMMON_CAPI_LINK_LIBS
  TridentCoreMLIRAggregateCAPI)

declare_mlir_python_sources(TridentCorePythonSources)

declare_mlir_python_sources(
  TridentCorePythonSources.Core
  ROOT_DIR
  "${CMAKE_CURRENT_SOURCE_DIR}/trident_core"
  ADD_TO_PARENT
  TridentCorePythonSources
  SOURCES
  __init__.py
  dialects/tvm_ffi/__init__.py
  dialects/tvm_ffi/abi.py
  dialects/tvm_ffi/api.py
  dialects/tvm_ffi/arith.py
  dialects/tvm_ffi/monad.py)

declare_mlir_dialect_python_bindings(
  ADD_TO_PARENT
  TridentCorePythonSources.Core
  ROOT_DIR
  "${CMAKE_CURRENT_SOURCE_DIR}"
  TD_FILE
  dialects/TVMFFIABIOpsPyBind.td
  DIALECT_NAME
  tvm_ffi_abi)

declare_mlir_dialect_python_bindings(
  ADD_TO_PARENT
  TridentCorePythonSources.Core
  ROOT_DIR
  "${CMAKE_CURRENT_SOURCE_DIR}"
  TD_FILE
  dialects/TVMFFIAPIOpsPyBind.td
  DIALECT_NAME
  tvm_ffi_api)

declare_mlir_dialect_python_bindings(
  ADD_TO_PARENT
  TridentCorePythonSources.Core
  ROOT_DIR
  "${CMAKE_CURRENT_SOURCE_DIR}"
  TD_FILE
  dialects/TVMFFIArithOpsPyBind.td
  DIALECT_NAME
  tvm_ffi_arith)

declare_mlir_dialect_python_bindings(
  ADD_TO_PARENT
  TridentCorePythonSources.Core
  ROOT_DIR
  "${CMAKE_CURRENT_SOURCE_DIR}"
  TD_FILE
  dialects/TVMFFIMonadOpsPyBind.td
  DIALECT_NAME
  tvm_ffi_monad)

add_mlir_python_sources_target(
  TridentCorePythonSourcesTarget
  INSTALL_COMPONENT
  TridentCorePythonModules
  INSTALL_DIR
  ${TRIDENT_CORE_PYTHON_INSTALL_ROOT}
  OUTPUT_DIRECTORY
  ${TRIDENT_CORE_PYTHON_OUTPUT_ROOT}
  SOURCES_TARGETS
  TridentCorePythonSources.Core
  TridentCorePythonSources.Core.tvm_ffi_abi.ops_gen
  TridentCorePythonSources.Core.tvm_ffi_api.ops_gen
  TridentCorePythonSources.Core.tvm_ffi_arith.ops_gen
  TridentCorePythonSources.Core.tvm_ffi_monad.ops_gen)

set(_trident_nanobind_target)
if(COMMAND build_nanobind_lib)
  build_nanobind_lib(
    INSTALL_COMPONENT
    TridentCorePythonModules
    INSTALL_DESTINATION
    ${TRIDENT_CORE_PYTHON_INSTALL_ROOT}
    OUTPUT_DIRECTORY
    ${TRIDENT_CORE_PYTHON_OUTPUT_ROOT}
    MLIR_BINDINGS_PYTHON_NB_DOMAIN
    trident_core)
  set(_trident_nanobind_target ${NB_LIBRARY_TARGET_NAME})
endif()

file(GLOB _mlir_runtime_libs "${MLIR_DIR}/../../*_runtime.so*")
install(
  FILES ${_mlir_runtime_libs}
  DESTINATION lib
  COMPONENT TridentCorePythonModules)

add_custom_target(
  TridentCorePythonModules ALL
  DEPENDS ${_trident_nanobind_target} TridentCoreMLIRPythonModules
          TridentCorePythonSourcesTarget)

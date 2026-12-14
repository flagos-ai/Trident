//===----------------------------------------------------------------------===//
// Part of the Trident project, under the MIT License.
// SPDX-License-Identifier: MIT
//===----------------------------------------------------------------------===//

#include <c10/util/BFloat16.h>
#include <c10/util/Half.h>
#include <torch/csrc/inductor/aoti_torch/c/shim.h>
#include <tvm/ffi/any.h>
#include <tvm/ffi/container/array.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/function.h>
#include <tvm/ffi/reflection/registry.h>

#include <array>
#include <climits>
#include <cstring>
#include <dlfcn.h>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {
// ABI verified against /usr/local/cuda/include/cuda.h. CUDA headers and a
// link-time CUDA dependency are deliberately unnecessary for CPU builds.
using CUfunction = void *;
using CUstream = void *;
using CUresult = int;
union alignas(8) CUlaunchAttributeValue {
  char pad[64];
  int cooperative;
  int programmaticStreamSerializationAllowed;
  int clusterSchedulingPolicyPreference;
  struct {
    unsigned x, y, z;
  } clusterDim;
};
struct CUlaunchAttribute {
  int id;
  char pad[4];
  CUlaunchAttributeValue value;
};
struct CUlaunchConfig {
  unsigned gridDimX, gridDimY, gridDimZ;
  unsigned blockDimX, blockDimY, blockDimZ;
  unsigned sharedMemBytes;
  CUstream hStream;
  CUlaunchAttribute *attrs;
  unsigned numAttrs;
};
static_assert(sizeof(CUlaunchAttributeValue) == 64);
static_assert(sizeof(CUlaunchAttribute) == 72);
static_assert(sizeof(CUlaunchConfig) == 56);

struct Driver {
  CUresult (*launch)(CUfunction, unsigned, unsigned, unsigned, unsigned,
                     unsigned, unsigned, unsigned, CUstream, void **, void **);
  CUresult (*launchEx)(const CUlaunchConfig *, CUfunction, void **, void **);
  CUresult (*setAttribute)(CUfunction, int, int);
  CUresult (*errorString)(CUresult, const char **);
  Driver() {
    void *lib = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!lib)
      throw std::runtime_error("Cannot load libcuda.so.1");
    launch = reinterpret_cast<decltype(launch)>(dlsym(lib, "cuLaunchKernel"));
    launchEx =
        reinterpret_cast<decltype(launchEx)>(dlsym(lib, "cuLaunchKernelEx"));
    setAttribute = reinterpret_cast<decltype(setAttribute)>(
        dlsym(lib, "cuFuncSetAttribute"));
    errorString =
        reinterpret_cast<decltype(errorString)>(dlsym(lib, "cuGetErrorString"));
    if (!launch || !setAttribute || !errorString)
      throw std::runtime_error("CUDA driver launch API unavailable");
  }
  void check(CUresult status) const {
    if (!status)
      return;
    const char *message = nullptr;
    errorString(status, &message);
    throw std::runtime_error(std::string("CUDA kernel plan launch failed: ") +
                             (message ? message : "unknown CUDA error"));
  }
};
Driver &driver() {
  static std::once_flag once;
  static std::unique_ptr<Driver> value;
  std::call_once(once, [] { value = std::make_unique<Driver>(); });
  return *value;
}
struct PlanKey {
  std::array<uint64_t, 32> words{};
  std::vector<uint64_t> overflow;
  size_t size = 0, hash = 0;
  void push(uint64_t v) {
    if (size < words.size())
      words[size] = v;
    else
      overflow.push_back(v);
    ++size;
    hash ^= std::hash<uint64_t>{}(v) + 0x9e3779b97f4a7c15ULL + (hash << 6) +
            (hash >> 2);
  }
  uint64_t at(size_t i) const {
    return i < words.size() ? words[i] : overflow[i - words.size()];
  }
  bool operator==(const PlanKey &other) const {
    if (size != other.size || hash != other.hash)
      return false;
    for (size_t i = 0; i < size; ++i)
      if (at(i) != other.at(i))
        return false;
    return true;
  }
};
struct KeyHash {
  size_t operator()(const PlanKey &k) const { return k.hash; }
};
struct ParamSpec {
  bool constexprArg, noSpecialize, noAlignment;
};
struct TuningKeySpec {
  int32_t index, strategy;
};
struct ArgBinding {
  int32_t index, kind;
  uint64_t bits;
};
struct KernelPlan {
  CUfunction function;
  int32_t gridIndex;
  uint32_t block, ctas, shared;
  bool cooperative, pdl, python;
  tvm::ffi::Function pythonLaunch;
  std::vector<ArgBinding> bindings;
};
struct KernelPlanTable {
  int64_t numArgs, numGrids;
  std::vector<ParamSpec> specs;
  std::vector<TuningKeySpec> tuning;
  tvm::ffi::Function miss;
  std::shared_mutex mapMutex;
  std::mutex missMutex;
  std::unordered_map<PlanKey, std::unique_ptr<const KernelPlan>, KeyHash> plans;
  std::vector<std::pair<PlanKey, const KernelPlan *>> fastPlans;
};
std::shared_mutex tablesMutex;
std::vector<std::shared_ptr<KernelPlanTable>> tables(1);
int64_t nextId = 1;
thread_local std::string lastError;
uint64_t normalizedFloat(const TVMFFIAny &a) {
  uint64_t bits = static_cast<uint64_t>(a.v_int64);
  return bits == 0x8000000000000000ULL ? 0 : bits;
}
PlanKey makeKey(const KernelPlanTable &t, int32_t dev, const TVMFFIAny *args) {
  PlanKey k;
  k.push(static_cast<uint32_t>(dev));
  for (auto tk : t.tuning) {
    const auto &a = args[tk.index];
    uint64_t tag, bits;
    if (a.type_index == kTVMFFIInt) {
      int64_t v = a.v_int64;
      tag = 1ULL << 32;
      bits = static_cast<uint64_t>(v);
      if (tk.strategy != 0) {
        if (v < 0 || (v == 0 && tk.strategy == 1))
          tag |= 1;
        else {
          tag |= 2;
          if (v == 0)
            bits = 0;
          else if (tk.strategy == 2 && v >= 32)
            bits = ((bits + 31) / 32) * 32;
          else
            bits = v == 1 ? 1
                          : 1ULL << (64 - __builtin_clzll(
                                              static_cast<uint64_t>(v - 1)));
        }
      }
    } else if (a.type_index == kTVMFFIBool) {
      tag = 2ULL << 32;
      bits = a.v_int64 != 0;
    } else if (a.type_index == kTVMFFIFloat) {
      tag = 3ULL << 32;
      bits = normalizedFloat(a);
    } else {
      tag = static_cast<uint64_t>(static_cast<uint32_t>(a.type_index)) << 32;
      bits = a.v_int64;
    }
    k.push(tag);
    k.push(bits);
  }
  for (int64_t i = 0; i < t.numArgs; ++i) {
    const auto &a = args[i];
    const auto &p = t.specs[i];
    switch (a.type_index) {
    case kTVMFFITensor: {
      if (!a.v_obj)
        throw std::runtime_error("null tensor object in kernel_plan_launch");
      auto *tensor = reinterpret_cast<const tvm::ffi::TensorObj *>(a.v_obj);
      auto ptr = reinterpret_cast<uintptr_t>(tensor->data);
      k.push((1ULL << 56) | (uint64_t(tensor->dtype.code) << 32) |
             (uint64_t(tensor->dtype.bits) << 24) |
             (uint64_t(tensor->dtype.lanes) << 8) |
             (!p.noSpecialize && !p.noAlignment && (ptr & 15) == 0));
      break;
    }
    case kTVMFFIInt: {
      int64_t v = a.v_int64;
      if (p.constexprArg) {
        k.push((2ULL << 56) | 1);
        k.push(v);
      } else {
        bool one = !p.noSpecialize && v == 1;
        bool div = !p.noSpecialize && !one && !p.noAlignment &&
                   (uint64_t(v) & 15) == 0;
        k.push((2ULL << 56) |
               (uint64_t(v >= INT32_MIN && v <= INT32_MAX) << 3) |
               (uint64_t(one) << 2) | (uint64_t(div) << 1));
      }
      break;
    }
    case kTVMFFIBool:
      k.push((3ULL << 56) |
             (p.constexprArg ? 2ULL | uint64_t(a.v_int64 != 0) : 0));
      break;
    case kTVMFFIFloat:
      k.push((4ULL << 56) | p.constexprArg);
      if (p.constexprArg)
        k.push(normalizedFloat(a));
      break;
    case kTVMFFINone:
      k.push(5ULL << 56);
      break;
    default:
      throw std::runtime_error(
          "unsupported runtime argument type in kernel_plan_launch");
    }
  }
  return k;
}
tvm::ffi::Array<tvm::ffi::Any> copyArgs(int64_t n, const TVMFFIAny *args) {
  tvm::ffi::Array<tvm::ffi::Any> result;
  result.reserve(n);
  for (int64_t i = 0; i < n; ++i)
    result.push_back(tvm::ffi::AnyView::CopyFromTVMFFIAny(args[i]));
  return result;
}
uint32_t uint32Checked(int64_t value, const char *name, bool positive = false) {
  if (value < (positive ? 1 : 0) || uint64_t(value) > UINT32_MAX)
    throw std::runtime_error(std::string("invalid kernel plan ") + name);
  return static_cast<uint32_t>(value);
}
std::unique_ptr<const KernelPlan> parsePlan(const tvm::ffi::Any &desc,
                                            const KernelPlanTable &t) {
  auto d = desc.cast<tvm::ffi::Array<tvm::ffi::Any>>();
  if (d.size() != 10)
    throw std::runtime_error("invalid kernel plan descriptor");
  auto p = std::make_unique<KernelPlan>();
  p->function = reinterpret_cast<CUfunction>(
      static_cast<uintptr_t>(d[0].cast<int64_t>()));
  int64_t grid = d[1].cast<int64_t>();
  if (grid < 0 || grid >= t.numGrids || grid > INT32_MAX)
    throw std::runtime_error("invalid kernel plan grid index");
  p->gridIndex = grid;
  p->block = uint32Checked(d[2].cast<int64_t>(), "block size", true);
  p->ctas = uint32Checked(d[3].cast<int64_t>(), "CTA count", true);
  p->shared = uint32Checked(d[4].cast<int64_t>(), "shared memory");
  p->cooperative = d[5].cast<bool>();
  p->pdl = d[6].cast<bool>();
  p->python = d[7].cast<bool>();
  if (p->python)
    p->pythonLaunch = d[8].cast<tvm::ffi::Function>();
  auto bindings = d[9].cast<tvm::ffi::Array<int64_t>>();
  if (bindings.size() % 3)
    throw std::runtime_error("invalid kernel plan argument bindings");
  for (size_t i = 0; i < bindings.size(); i += 3) {
    if (bindings[i] < -1 || bindings[i] >= t.numArgs || bindings[i + 1] < 0 ||
        bindings[i + 1] > 12)
      throw std::runtime_error("invalid kernel plan argument binding");
    p->bindings.push_back({static_cast<int32_t>(bindings[i]),
                           static_cast<int32_t>(bindings[i + 1]),
                           static_cast<uint64_t>(bindings[i + 2])});
  }
  return p;
}
template <typename T> void store(uint64_t &slot, T value) {
  std::memcpy(&slot, &value, sizeof(value));
}
void launch(const KernelPlan &p, const KernelPlanTable &t, int32_t dev,
            const TVMFFIAny *args, const int64_t *grids) {
  int64_t offset = 3 * static_cast<int64_t>(p.gridIndex);
  int64_t gx = grids[offset], gy = grids[offset + 1], gz = grids[offset + 2];
  if (gx < 0 || gy < 0 || gz < 0)
    throw std::runtime_error("negative kernel plan grid dimension");
  if (p.python) {
    p.pythonLaunch(dev, copyArgs(t.numArgs, args), gx, gy, gz);
    return;
  }
  if (!gx || !gy || !gz)
    return;
  if (uint64_t(gx) > UINT32_MAX / p.ctas || uint64_t(gy) > UINT32_MAX ||
      uint64_t(gz) > UINT32_MAX)
    throw std::runtime_error("kernel plan grid dimension overflow");
  uint64_t inlineSlots[48]{};
  void *inlineParams[48];
  std::vector<uint64_t> heapSlots;
  std::vector<void *> heapParams;
  size_t count = p.bindings.size() + 2;
  if (count > 48) {
    heapSlots.resize(count);
    heapParams.resize(count);
  }
  auto *slots = count > 48 ? heapSlots.data() : inlineSlots;
  auto *params = count > 48 ? heapParams.data() : inlineParams;
  for (size_t i = 0; i < p.bindings.size(); ++i) {
    const auto &b = p.bindings[i];
    const TVMFFIAny *a = b.index < 0 ? nullptr : &args[b.index];
    if (b.kind == 0) {
      uint64_t ptr = b.bits;
      if (a) {
        if (a->type_index == kTVMFFINone)
          ptr = 0;
        else if (a->type_index == kTVMFFITensor && a->v_obj)
          ptr = reinterpret_cast<uintptr_t>(
              reinterpret_cast<const tvm::ffi::TensorObj *>(a->v_obj)->data);
        else
          throw std::runtime_error(
              "invalid pointer argument in kernel_plan_launch");
      }
      store(slots[i], ptr);
    } else if (b.kind <= 8) {
      if (a && a->type_index != kTVMFFIInt && a->type_index != kTVMFFIBool)
        throw std::runtime_error(
            "invalid integer argument in kernel_plan_launch");
      int64_t v = a ? a->v_int64 : static_cast<int64_t>(b.bits);
      switch (b.kind) {
      case 1:
        store(slots[i], static_cast<int8_t>(v));
        break;
      case 2:
        store(slots[i], static_cast<uint8_t>(v));
        break;
      case 3:
        store(slots[i], static_cast<int16_t>(v));
        break;
      case 4:
        store(slots[i], static_cast<uint16_t>(v));
        break;
      case 5:
        store(slots[i], static_cast<int32_t>(v));
        break;
      case 6:
        store(slots[i], static_cast<uint32_t>(v));
        break;
      case 7:
        store(slots[i], v);
        break;
      case 8:
        store(slots[i], static_cast<uint64_t>(v));
        break;
      }
    } else {
      double v;
      if (!a)
        std::memcpy(&v, &b.bits, sizeof(v));
      else if (a->type_index == kTVMFFIFloat)
        v = a->v_float64;
      else if (a->type_index == kTVMFFIInt || a->type_index == kTVMFFIBool)
        v = static_cast<double>(a->v_int64);
      else
        throw std::runtime_error(
            "invalid floating argument in kernel_plan_launch");
      switch (b.kind) {
      case 9:
        store(slots[i], c10::Half(static_cast<float>(v)).x);
        break;
      case 10:
        store(slots[i], c10::BFloat16(static_cast<float>(v)).x);
        break;
      case 11:
        store(slots[i], static_cast<float>(v));
        break;
      case 12:
        store(slots[i], v);
        break;
      }
    }
    params[i] = &slots[i];
  }
  slots[count - 2] = slots[count - 1] = 0;
  params[count - 2] = &slots[count - 2];
  params[count - 1] = &slots[count - 1];
  auto &d = driver();
  auto stream = TVMFFIEnvGetStream(kDLCUDA, dev);
  if (p.ctas == 1 && !p.cooperative && !p.pdl)
    d.check(d.launch(p.function, gx, gy, gz, p.block, 1, 1, p.shared, stream,
                     params, nullptr));
  else {
    if (!d.launchEx)
      throw std::runtime_error("CUDA driver cuLaunchKernelEx unavailable");
    CUlaunchAttribute attrs[4]{};
    unsigned n = 0;
    if (p.pdl) {
      attrs[n].id = 6;
      attrs[n++].value.programmaticStreamSerializationAllowed = 1;
    }
    if (p.cooperative) {
      attrs[n].id = 2;
      attrs[n++].value.cooperative = 1;
    }
    if (p.ctas != 1) {
      attrs[n].id = 4;
      attrs[n++].value.clusterDim = {p.ctas, 1, 1};
      attrs[n].id = 5;
      attrs[n++].value.clusterSchedulingPolicyPreference = 1;
      if (p.ctas == 16)
        d.check(d.setAttribute(p.function, 14, 1));
    }
    CUlaunchConfig config{static_cast<unsigned>(gx * p.ctas),
                          static_cast<unsigned>(gy),
                          static_cast<unsigned>(gz),
                          p.block,
                          1,
                          1,
                          p.shared,
                          stream,
                          attrs,
                          n};
    d.check(d.launchEx(&config, p.function, params, nullptr));
  }
}
void dispatch(int64_t id, int64_t numArgs, const TVMFFIAny *args,
              int64_t numGrids, const int64_t *grids) {
  std::shared_lock<std::shared_mutex> tableLock(tablesMutex);
  KernelPlanTable *rawTable =
      (id > 0 && static_cast<size_t>(id) < tables.size()) ? tables[id].get()
                                                          : nullptr;
  if (!rawTable)
    throw std::runtime_error("unknown kernel plan table");
  if (numArgs != rawTable->numArgs || numGrids != rawTable->numGrids * 3)
    throw std::runtime_error("kernel plan operand count mismatch");
  int32_t dev;
  if (aoti_torch_get_current_device_index(&dev))
    throw std::runtime_error("cannot resolve CUDA device for kernel plan");
  auto key = makeKey(*rawTable, dev, args);
  // Callers hold mapMutex while looking up immutable, stable plan pointers.
  auto find = [&]() -> const KernelPlan * {
    if (rawTable->fastPlans.size() <= 8 &&
        rawTable->plans.size() == rawTable->fastPlans.size()) {
      for (const auto &entry : rawTable->fastPlans)
        if (entry.first.hash == key.hash && entry.first == key)
          return entry.second;
      return nullptr;
    }
    auto it = rawTable->plans.find(key);
    return it == rawTable->plans.end() ? nullptr : it->second.get();
  };
  std::shared_lock<std::shared_mutex> mapLock(rawTable->mapMutex);
  const KernelPlan *plan = find();
  if (plan && !plan->python) {
    mapLock.unlock();
    // Keep the table alive without a shared_ptr refcount on C++ warm launches.
    launch(*plan, *rawTable, dev, args, grids);
    return;
  }
  auto table = tables[id];
  mapLock.unlock();
  tableLock.unlock();
  // Python callbacks may create or destroy tables, so release both locks first.
  if (plan) {
    launch(*plan, *table, dev, args, grids);
    return;
  }
  std::unique_lock missLock(table->missMutex);
  mapLock.lock();
  plan = find();
  mapLock.unlock();
  if (plan) {
    missLock.unlock();
    launch(*plan, *table, dev, args, grids);
    return;
  }
  tvm::ffi::Array<int64_t> ffiGrids;
  ffiGrids.reserve(numGrids);
  for (int64_t i = 0; i < numGrids; ++i)
    ffiGrids.push_back(grids[i]);
  auto p =
      parsePlan(table->miss(dev, copyArgs(numArgs, args), ffiGrids), *table);
  std::unique_lock lock(table->mapMutex);
  auto [it, inserted] = table->plans.emplace(key, std::move(p));
  if (inserted && table->fastPlans.size() < 8)
    table->fastPlans.emplace_back(std::move(key), it->second.get());
  // The resolver has already executed this invocation.
}
} // namespace

extern "C" int32_t trident_c_kernel_plan_launch(int64_t id, int64_t numArgs,
                                                const TVMFFIAny *args,
                                                int64_t numGrids,
                                                const int64_t *grids) {
  try {
    dispatch(id, numArgs, args, numGrids, grids);
    return 0;
  } catch (const std::exception &e) {
    lastError = e.what();
  } catch (...) {
    lastError = "unknown kernel plan launch error";
  }
  TVMFFIObjectHandle error = nullptr;
  TVMFFIErrorMoveFromRaised(&error);
  if (error)
    TVMFFIObjectDecRef(error);
  return -1;
}

TVM_FFI_STATIC_INIT_BLOCK() {
  tvm::ffi::reflection::GlobalDef()
      .def("trident.runtime.create_kernel_plan_table",
           [](int64_t numArgs, tvm::ffi::Array<int64_t> specs,
              tvm::ffi::Array<int64_t> tuning, int64_t numGrids,
              tvm::ffi::Function miss) {
             if (numArgs < 0 || numArgs > INT32_MAX ||
                 specs.size() != uint64_t(numArgs) * 3 || tuning.size() % 2 ||
                 numGrids <= 0 || numGrids > INT32_MAX)
               throw std::runtime_error("invalid kernel plan table metadata");
             auto t = std::make_shared<KernelPlanTable>();
             t->numArgs = numArgs;
             t->numGrids = numGrids;
             t->miss = std::move(miss);
             for (size_t i = 0; i < specs.size(); i += 3)
               t->specs.push_back(
                   {specs[i] != 0, specs[i + 1] != 0, specs[i + 2] != 0});
             for (size_t i = 0; i < tuning.size(); i += 2) {
               if (tuning[i] < 0 || tuning[i] >= numArgs || tuning[i + 1] < 0 ||
                   tuning[i + 1] > 2)
                 throw std::runtime_error("invalid kernel plan tuning key");
               t->tuning.push_back({static_cast<int32_t>(tuning[i]),
                                    static_cast<int32_t>(tuning[i + 1])});
             }
             std::unique_lock lock(tablesMutex);
             if (nextId == INT64_MAX)
               throw std::runtime_error("kernel plan table ID space exhausted");
             int64_t id = nextId;
             tables.push_back(std::move(t));
             ++nextId;
             return id;
           })
      .def("trident.runtime.destroy_kernel_plan_table",
           [](int64_t id) {
             std::shared_ptr<KernelPlanTable> retired;
             {
               std::unique_lock lock(tablesMutex);
               if (id > 0 && static_cast<size_t>(id) < tables.size()) {
                 retired = std::move(tables[id]);
                 tables[id].reset();
               }
             }
           })
      .def("trident.runtime.consume_kernel_plan_error",
           []() -> tvm::ffi::String {
             std::string message;
             message.swap(lastError);
             return tvm::ffi::String(message);
           });
}

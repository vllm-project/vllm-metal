// SPDX-License-Identifier: Apache-2.0
// Keeps the shared KV pool resident from its first use while a cache storage
// binds it.

#include "ops_internal.h"

#include <cstddef>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>

namespace nb = nanobind;

namespace {

// One set for every live pool, created by the first bind and kept for the
// process. MLX encodes on the thread that evaluates, with the GIL released, so
// binds, releases and dispatches share one lock.
std::mutex kv_mutex;
NS::SharedPtr<MTL::ResidencySet> kv_set;
size_t kv_owners = 0;
bool kv_requested = false;
// Bytes the set may hold across all pools. Every command buffer that declares
// the set needs all of it resident, so a set past Metal's working set fails
// with an out-of-memory error instead of running slowly.
size_t kv_budget = std::numeric_limits<size_t>::max();
size_t kv_resident_bytes = 0;

MTL::Buffer* buffer_of(array& region) {
  return static_cast<MTL::Buffer*>(region.buffer().ptr());
}

NS::SharedPtr<MTL::ResidencySet> new_residency_set() {
  auto desc = NS::TransferPtr(MTL::ResidencySetDescriptor::alloc()->init());
  NS::Error* error = nullptr;
  auto set = NS::TransferPtr(
      metal::device(Device::gpu).mtl_device()->newResidencySet(desc.get(), &error));
  if (!set) {
    throw std::runtime_error(
        std::string("Metal could not create the KV residency set: ") +
        (error ? error->localizedDescription()->utf8String() : "unknown error"));
  }
  return set;
}

class KVCacheResidency {
 public:
  explicit KVCacheResidency(std::vector<array> regions) {
    if (regions.empty() || !metal::device(Device::gpu).residency_sets().enabled()) {
      return;
    }
    std::lock_guard lock(kv_mutex);
    if (!kv_set) {
      kv_set = new_residency_set();
    }
    // Add the longest prefix that fits the budget. Each decode step reads every
    // layer, so which regions stay out matters less than how many bytes do.
    size_t room = kv_budget > kv_resident_bytes ? kv_budget - kv_resident_bytes : 0;
    size_t count = 0;
    size_t bytes = 0;
    while (count < regions.size() && regions[count].nbytes() <= room - bytes) {
      bytes += regions[count].nbytes();
      ++count;
    }
    regions.erase(regions.begin() + count, regions.end());
    if (regions.empty()) {
      return;
    }
    // Owners remove their own buffers on release, so a buffer must not be
    // registered twice.
    for (size_t i = 0; i < regions.size(); ++i) {
      auto* buffer = buffer_of(regions[i]);
      if (kv_set->containsAllocation(buffer)) {
        for (size_t j = 0; j < i; ++j) {
          kv_set->removeAllocation(buffer_of(regions[j]));
        }
        throw std::invalid_argument("KV cache regions must be distinct Metal buffers");
      }
      kv_set->addAllocation(buffer);
    }
    kv_set->commit();
    kv_resident_bytes += bytes;
    resident_bytes_ = bytes;
    // A pool bound after the first request joins the live residency.
    if (kv_requested) {
      kv_set->requestResidency();
    }
    ++kv_owners;
    regions_ = std::move(regions);
  }

  ~KVCacheResidency() {
    if (regions_.empty()) {
      return;
    }
    std::lock_guard lock(kv_mutex);
    for (auto& region : regions_) {
      kv_set->removeAllocation(buffer_of(region));
    }
    kv_set->commit();
    kv_resident_bytes -= resident_bytes_;
    if (--kv_owners == 0 && kv_requested) {
      kv_set->endResidency();
      kv_requested = false;
    }
  }

  KVCacheResidency(const KVCacheResidency&) = delete;
  KVCacheResidency& operator=(const KVCacheResidency&) = delete;

  bool active() const { return !regions_.empty(); }
  size_t resident_bytes() const { return resident_bytes_; }

 private:
  // Holding the imports keeps their buffers alive while they are in the set.
  std::vector<array> regions_;
  size_t resident_bytes_ = 0;
};

size_t kv_residency_allocation_count() {
  std::lock_guard lock(kv_mutex);
  return kv_set ? kv_set->allocationCount() : 0;
}

bool kv_residency_requested() {
  std::lock_guard lock(kv_mutex);
  return kv_requested;
}

void set_kv_residency_budget(size_t bytes) {
  std::lock_guard lock(kv_mutex);
  kv_budget = bytes;
}

void request_kv_residency() {
  std::lock_guard lock(kv_mutex);
  if (kv_owners && !kv_requested) {
    kv_set->requestResidency();
    kv_requested = true;
  }
}

}  // namespace

// Declares the set on each command buffer that runs a KV kernel. A requested
// set alone can be evicted by another process's GPU memory; a declared one
// must be resident before the command buffer runs, as MLX's own sets are.
metal::CommandEncoder& kv_cache_command_encoder(Stream stream) {
  auto& encoder = metal::get_command_encoder(stream);
  std::lock_guard lock(kv_mutex);
  if (kv_owners) {
    if (!kv_requested) {
      kv_set->requestResidency();
      kv_requested = true;
    }
    encoder.get_command_buffer()->useResidencySet(kv_set.get());
  }
  return encoder;
}

void register_kv_residency(nb::module_& m) {
  nb::class_<KVCacheResidency>(m, "KVCacheResidency")
      .def(nb::init<std::vector<array>>(), nb::arg("regions"))
      .def_prop_ro("active", &KVCacheResidency::active)
      .def_prop_ro("resident_bytes", &KVCacheResidency::resident_bytes);
  m.def("kv_residency_allocation_count", &kv_residency_allocation_count,
        "Buffers in the shared KV residency set across all bound pools.");
  m.def("set_kv_residency_budget", &set_kv_residency_budget, nb::arg("bytes"),
        "Cap the bytes later binds add to the set; pools already bound keep theirs.");
  m.def("request_kv_residency", &request_kv_residency,
        "Make the bound KV pools resident; does nothing once requested.");
  m.def("kv_residency_requested", &kv_residency_requested,
        "Whether residency has been requested since the first pool was bound.");
}

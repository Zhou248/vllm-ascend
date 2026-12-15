// SPDX-License-Identifier: Apache-2.0
// CPU packing has no device calls; stream submission stays on the caller.
#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <thread>

#ifndef EXPERT_BATCH_CPU_TEST
  #include <dlfcn.h>
  #include <torch_npu/csrc/core/npu/NPUStream.h>
#endif

#ifdef _WIN32
  #define EXPERT_BATCH_EXPORT __declspec(dllexport)
#else
  #define EXPERT_BATCH_EXPORT
#endif

namespace {
constexpr size_t CACHE_LINE_BYTES = 64;

struct Job {
  const uintptr_t* sources = nullptr;
  const uintptr_t* targets = nullptr;
  const size_t* sizes = nullptr;
  size_t count = 0;
  size_t begin = 0;
  size_t end = 0;
};

void copy_range(const Job& job) {
  size_t position = 0;
  for (size_t i = 0; i < job.count; ++i) {
    const size_t begin = std::max(job.begin, position);
    const size_t end = std::min(job.end, position + job.sizes[i]);
    if (begin < end) {
      const size_t offset = begin - position;
      std::memmove(reinterpret_cast<void*>(job.targets[i] + offset),
                   reinterpret_cast<const void*>(job.sources[i] + offset), end - begin);
    }
    position += job.sizes[i];
    if (position >= job.end) break;
  }
}

class BatchCopy {
 public:
  BatchCopy() {
#ifndef EXPERT_BATCH_CPU_TEST
    library_ = dlopen("libascendcl.so", RTLD_NOW | RTLD_LOCAL);
    if (!library_) throw "Cannot load libascendcl.so";
    memcpy_async_ = reinterpret_cast<MemcpyAsync>(dlsym(library_, "aclrtMemcpyAsync"));
    if (!memcpy_async_) {
      dlclose(library_);
      throw "Cannot resolve aclrtMemcpyAsync";
    }
#endif
    try {
      worker_ = std::thread([this] { work(); });
    } catch (...) {
#ifndef EXPERT_BATCH_CPU_TEST
      dlclose(library_);
#endif
      throw;
    }
  }

  ~BatchCopy() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stopped_ = true;
    }
    work_cv_.notify_one();
    worker_.join();
#ifndef EXPERT_BATCH_CPU_TEST
    dlclose(library_);
#endif
  }

  BatchCopy(const BatchCopy&) = delete;
  BatchCopy& operator=(const BatchCopy&) = delete;

  void pack(const uintptr_t* sources, const uintptr_t* targets, const size_t* sizes, size_t count) {
    size_t total = 0;
    for (size_t i = 0; i < count; ++i) total += sizes[i];
    size_t split = total / 2;
    size_t position = 0;
    for (size_t i = 0; i < count; ++i) {
      if (split >= position && split < position + sizes[i]) {
        const uintptr_t cut = targets[i] + split - position;
        const uintptr_t aligned = cut / CACHE_LINE_BYTES * CACHE_LINE_BYTES;
        if (aligned >= targets[i]) split = position + aligned - targets[i];
        break;
      }
      position += sizes[i];
    }
    if (!split || split == total) {
      copy_range(Job{sources, targets, sizes, count, 0, total});
      return;
    }
    {
      std::lock_guard<std::mutex> lock(mutex_);
      job_ = Job{sources, targets, sizes, count, split, total};
      done_ = false;
      ready_ = true;
    }
    work_cv_.notify_one();
    copy_range(Job{sources, targets, sizes, count, 0, split});
    std::unique_lock<std::mutex> lock(mutex_);
    done_cv_.wait(lock, [this] { return done_; });
  }

  int submit(const uintptr_t* sources, const uintptr_t* targets, const size_t* sizes, const int* directions,
             size_t count, void* stream) {
#ifndef EXPERT_BATCH_CPU_TEST
    // Drain torch-npu's CPU launch queue before mixing direct ACL and events.
    // Python selects the requested stream on this thread before entering.
    if (c10_npu::getCurrentNPUStream().stream(true) != stream) return -2;
#else
    (void)stream;
#endif
    for (size_t i = 0; i < count; ++i) {
#ifndef EXPERT_BATCH_CPU_TEST
      const int error = memcpy_async_(reinterpret_cast<void*>(targets[i]), sizes[i],
                                      reinterpret_cast<const void*>(sources[i]), sizes[i], directions[i], stream);
      if (error) return error;
#else
      if (directions[i] != 1 && directions[i] != 3) return -3;
      std::memmove(reinterpret_cast<void*>(targets[i]), reinterpret_cast<const void*>(sources[i]), sizes[i]);
#endif
    }
    return 0;
  }

 private:
  void work() {
    std::unique_lock<std::mutex> lock(mutex_);
    for (;;) {
      work_cv_.wait(lock, [this] { return ready_ || stopped_; });
      if (stopped_) return;
      const Job job = job_;
      ready_ = false;
      lock.unlock();
      copy_range(job);
      lock.lock();
      done_ = true;
      done_cv_.notify_one();
    }
  }

#ifndef EXPERT_BATCH_CPU_TEST
  using MemcpyAsync = int (*)(void*, size_t, const void*, size_t, int, void*);
  void* library_ = nullptr;
  MemcpyAsync memcpy_async_ = nullptr;
#endif
  std::mutex mutex_;
  std::condition_variable work_cv_, done_cv_;
  bool ready_ = false, done_ = false, stopped_ = false;
  Job job_;
  std::thread worker_;
};
}  // namespace

extern "C" {
EXPERT_BATCH_EXPORT void* expert_batch_create() {
  try {
    return new BatchCopy();
  } catch (...) {
    return nullptr;
  }
}
EXPERT_BATCH_EXPORT void expert_batch_destroy(void* context) { delete static_cast<BatchCopy*>(context); }
EXPERT_BATCH_EXPORT int expert_batch_pack(void* context, const uintptr_t* sources, const uintptr_t* targets,
                                          const size_t* sizes, size_t count) {
  if (!context) return -1;
  try {
    static_cast<BatchCopy*>(context)->pack(sources, targets, sizes, count);
  } catch (...) {
    return -1;
  }
  return 0;
}
EXPERT_BATCH_EXPORT int expert_batch_submit(void* context, const uintptr_t* sources, const uintptr_t* targets,
                                            const size_t* sizes, const int* directions, size_t count, void* stream) {
  if (!context) return -1;
  try {
    return static_cast<BatchCopy*>(context)->submit(sources, targets, sizes, directions, count, stream);
  } catch (...) {
    return -1;
  }
}
}

// SPDX-License-Identifier: Apache-2.0
// CPU packing has no device calls; stream submission stays on the caller.
#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <thread>

#ifdef __linux__
  #include <sched.h>
  #include <sys/resource.h>
  #include <sys/syscall.h>
  #include <unistd.h>
#endif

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

constexpr size_t THREADS = 4;  // The calling packer and three resident helpers.
using Clock = std::chrono::steady_clock;

// Mirrors _PackStats in staged_transfer.py. Slots are indexed by worker, caller first.
struct PackStats {
  int64_t pack_ns;
  int64_t start_ns[THREADS];
  int64_t copy_ns[THREADS];
  int64_t minor_faults[THREADS];
  int64_t cpu[THREADS];
};

int64_t minor_faults() {
#ifdef __linux__
  rusage usage{};
  if (getrusage(RUSAGE_THREAD, &usage) == 0) return usage.ru_minflt;
#endif
  return -1;
}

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

void run_copy(const Job& job, size_t index, PackStats* stats) {
  if (!stats) {
    copy_range(job);
    return;
  }
  const auto before = minor_faults();
  const auto start = Clock::now();
  copy_range(job);
  const auto end = Clock::now();
  const auto after = minor_faults();
  stats->start_ns[index] = std::chrono::duration_cast<std::chrono::nanoseconds>(start.time_since_epoch()).count();
  stats->copy_ns[index] = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  stats->minor_faults[index] = before < 0 || after < 0 ? -1 : after - before;
#ifdef __linux__
  stats->cpu[index] = sched_getcpu();
#else
  stats->cpu[index] = -1;
#endif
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
      for (size_t i = 1; i < THREADS; ++i) {
        workers_[i - 1] = std::thread([this, i] { work(i); });
      }
    } catch (...) {
      stop();
#ifndef EXPERT_BATCH_CPU_TEST
      dlclose(library_);
#endif
      throw;
    }
  }

  ~BatchCopy() {
    stop();
#ifndef EXPERT_BATCH_CPU_TEST
    dlclose(library_);
#endif
  }

  BatchCopy(const BatchCopy&) = delete;
  BatchCopy& operator=(const BatchCopy&) = delete;

  // Called once on the resident packer. Match the slot order of PackStats.
  int thread_ids(int64_t* ids, size_t count) {
#ifdef __linux__
    if (!ids || count != THREADS) return -1;
    std::unique_lock<std::mutex> lock(mutex_);
    done_cv_.wait(lock, [this] { return started_ == workers_.size(); });
    ids[0] = ::syscall(SYS_gettid);
    std::copy(helper_ids_.begin(), helper_ids_.end(), ids + 1);
    return 0;
#else
    (void)ids;
    (void)count;
    return -1;
#endif
  }

  void pack(const uintptr_t* sources, const uintptr_t* targets, const size_t* sizes, size_t count,
            PackStats* stats) {
    const auto start = stats ? Clock::now() : Clock::time_point{};
    size_t total = 0;
    for (size_t i = 0; i < count; ++i) total += sizes[i];

    // fill() lays out one contiguous destination even for disjoint source spans.
    // Keep tiny tails on the caller and never split a target cache line.
    Job first{sources, targets, sizes, count, 0, total};
    if (total < THREADS * CACHE_LINE_BYTES) {
      if (stats) std::fill_n(stats->cpu, THREADS, -1);
      run_copy(first, 0, stats);
    } else {
      {
        std::lock_guard<std::mutex> lock(mutex_);
        size_t begin = 0;
        for (size_t i = 0; i < THREADS; ++i) {
          size_t end = total;
          if (i + 1 < THREADS) {
            const size_t cut = total / THREADS * (i + 1);
            end = cut - (targets[0] + cut) % CACHE_LINE_BYTES;
          }
          jobs_[i] = Job{sources, targets, sizes, count, begin, end};
          begin = end;
        }
        first = jobs_[0];
        stats_ = stats;
        remaining_ = THREADS - 1;
        ++generation_;
      }
      work_cv_.notify_all();
      run_copy(first, 0, stats);
      std::unique_lock<std::mutex> lock(mutex_);
      done_cv_.wait(lock, [this] { return remaining_ == 0; });
    }
    if (stats) {
      stats->pack_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
    }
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
  void stop() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stopped_ = true;
    }
    work_cv_.notify_all();
    for (auto& worker : workers_) {
      if (worker.joinable()) worker.join();
    }
  }

  void work(size_t index) {
    size_t seen = 0;
    std::unique_lock<std::mutex> lock(mutex_);
#ifdef __linux__
    helper_ids_[index - 1] = ::syscall(SYS_gettid);
    if (++started_ == workers_.size()) done_cv_.notify_one();
#endif
    for (;;) {
      work_cv_.wait(lock, [&] { return stopped_ || seen != generation_; });
      if (stopped_) return;
      seen = generation_;
      const Job job = jobs_[index];
      auto* stats = stats_;
      lock.unlock();
      run_copy(job, index, stats);
      lock.lock();
      if (--remaining_ == 0) done_cv_.notify_one();
    }
  }

#ifndef EXPERT_BATCH_CPU_TEST
  using MemcpyAsync = int (*)(void*, size_t, const void*, size_t, int, void*);
  void* library_ = nullptr;
  MemcpyAsync memcpy_async_ = nullptr;
#endif
  std::mutex mutex_;
  std::condition_variable work_cv_, done_cv_;
#ifdef __linux__
  size_t started_ = 0;
  std::array<int64_t, THREADS - 1> helper_ids_{};
#endif
  bool stopped_ = false;
  size_t generation_ = 0, remaining_ = 0;
  std::array<Job, THREADS> jobs_;
  PackStats* stats_ = nullptr;
  std::array<std::thread, THREADS - 1> workers_;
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
EXPERT_BATCH_EXPORT int expert_batch_thread_ids(void* context, int64_t* ids, size_t count) {
  if (!context) return -1;
  try {
    return static_cast<BatchCopy*>(context)->thread_ids(ids, count);
  } catch (...) {
    return -1;
  }
}
EXPERT_BATCH_EXPORT int expert_batch_pack_v2(void* context, const uintptr_t* sources, const uintptr_t* targets,
                                          const size_t* sizes, size_t count, PackStats* stats) {
  if (!context) return -1;
  try {
    static_cast<BatchCopy*>(context)->pack(sources, targets, sizes, count, stats);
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

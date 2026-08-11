#pragma once

// Correctness-only host runtime for the KernelForge CUDA prototype.
//
// This deliberately is not a performance simulator. Clang compiles the
// learner's kernel as ordinary C++, then this header invokes every work item in
// a block on a host thread. It models CUDA index builtins, fixed-size block-local
// shared memory, reusable block barriers, and basic atomics for KernelForge's
// small deterministic fixtures. It remains a correctness checker, not a GPU
// timing or warp-scheduling model.

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

// CUDA exposes this through its runtime math constants. Mirror it so model
// kernels use the same robust sentinel in the local compatibility checker.
inline constexpr float CUDART_INF_F = std::numeric_limits<float>::infinity();

struct dim3 {
    unsigned int x;
    unsigned int y;
    unsigned int z;

    constexpr dim3(unsigned int x_value = 1, unsigned int y_value = 1, unsigned int z_value = 1)
        : x(x_value), y(y_value), z(z_value) {}
};

using uint3 = dim3;

// Each emulated CUDA work item runs on a host thread. CUDA built-ins therefore
// need thread-local storage rather than process-global variables.
inline thread_local dim3 threadIdx{};
inline thread_local dim3 blockIdx{};
inline thread_local dim3 blockDim{};
inline thread_local dim3 gridDim{};

// CUDA spelling accepted by a regular host C++ compiler.
#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __noinline__
#define __restrict__
#define __launch_bounds__(...)

inline float __expf(float value) { return std::exp(value); }
inline float __logf(float value) { return std::log(value); }
inline float __sinf(float value) { return std::sin(value); }
inline float __cosf(float value) { return std::cos(value); }
inline float rsqrtf(float value) { return 1.0F / std::sqrt(value); }
inline double rsqrt(double value) { return 1.0 / std::sqrt(value); }

template <typename T>
constexpr T min(T left, T right) {
    return left < right ? left : right;
}

template <typename T>
constexpr T max(T left, T right) {
    return left > right ? left : right;
}

namespace kf_cuda {

inline std::atomic<unsigned int> schedule_seed{0};
inline std::mutex atomic_registry_mutex;
inline std::unordered_map<const void*, std::unique_ptr<std::mutex>> atomic_locks;

inline std::mutex& atomic_lock_for(const void* address) {
    std::lock_guard<std::mutex> registry_lock(atomic_registry_mutex);
    auto& entry = atomic_locks[address];
    if (entry == nullptr) {
        entry = std::make_unique<std::mutex>();
    }
    return *entry;
}

template <typename T>
void poison_shared_value(T& value, unsigned int seed) {
    if constexpr (std::is_floating_point_v<T>) {
        value = std::numeric_limits<T>::quiet_NaN();
    } else if constexpr (std::is_same_v<T, bool>) {
        value = true;
    } else if constexpr (std::is_integral_v<T>) {
        using unsigned_type = std::make_unsigned_t<T>;
        value = static_cast<T>(
            static_cast<unsigned_type>(0xA5A5A5A5ULL ^ static_cast<unsigned long long>(seed))
        );
    } else {
        for (auto& element : value) {
            poison_shared_value(element, seed);
            seed = seed * 1664525U + 1013904223U;
        }
    }
}

struct shared_allocation_base {
    virtual ~shared_allocation_base() = default;
};

template <typename T>
struct shared_allocation final : shared_allocation_base {
    explicit shared_allocation(unsigned int seed) {
        // Real CUDA shared memory is uninitialized. Deterministic poison is
        // safer than host-language undefined behaviour while still making
        // read-before-write bugs visible to the correctness checker.
        poison_shared_value(value, seed);
    }

    T value;
};

struct block_state {
    block_state(
        std::ptrdiff_t work_items,
        std::size_t dynamic_bytes,
        unsigned int poison_seed
    )
        : synchronization(work_items),
          dynamic_storage(
              (dynamic_bytes + sizeof(std::max_align_t) - 1) / sizeof(std::max_align_t)
          ),
          dynamic_size_bytes(dynamic_bytes),
          shared_poison_seed(poison_seed),
          work_item_count(static_cast<std::size_t>(work_items)) {}

    std::barrier<> synchronization;
    std::mutex shared_mutex;
    std::unordered_map<std::size_t, std::unique_ptr<shared_allocation_base>> shared;
    std::vector<std::max_align_t> dynamic_storage;
    std::size_t dynamic_size_bytes;
    unsigned int shared_poison_seed;
    std::once_flag dynamic_initialization;
    std::size_t work_item_count;
    std::mutex warp_mutex;
    std::unordered_map<std::uint64_t, std::shared_ptr<std::barrier<>>> warp_barriers;

    template <typename T>
    T& allocation(std::size_t slot) {
        std::lock_guard<std::mutex> lock(shared_mutex);
        auto iterator = shared.find(slot);
        if (iterator == shared.end()) {
            auto allocation = std::make_unique<shared_allocation<T>>(
                shared_poison_seed ^ static_cast<unsigned int>(slot * 0x9E3779B9U)
            );
            auto* result = allocation.get();
            shared.emplace(slot, std::move(allocation));
            return result->value;
        }
        auto* typed = dynamic_cast<shared_allocation<T>*>(iterator->second.get());
        if (typed == nullptr) {
            throw std::runtime_error("shared-memory slot was requested with inconsistent types");
        }
        return typed->value;
    }

    template <typename T>
    T* dynamic_array() {
        if (dynamic_size_bytes == 0) {
            throw std::runtime_error(
                "extern __shared__ storage requires a non-zero third kernel-launch argument"
            );
        }
        if (dynamic_size_bytes % sizeof(T) != 0) {
            throw std::runtime_error(
                "dynamic shared-memory byte count is not aligned to its element type"
            );
        }
        auto* result = reinterpret_cast<T*>(dynamic_storage.data());
        std::call_once(dynamic_initialization, [&] {
            const std::size_t count = dynamic_size_bytes / sizeof(T);
            unsigned int seed = shared_poison_seed;
            for (std::size_t index = 0; index < count; ++index) {
                poison_shared_value(result[index], seed);
                seed = seed * 1664525U + 1013904223U;
            }
        });
        return result;
    }

    void synchronize_warp(unsigned int requested_mask) {
        const unsigned int linear_thread =
            threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
        const unsigned int warp = linear_thread / 32U;
        const unsigned int lane = linear_thread % 32U;
        const unsigned int remaining = static_cast<unsigned int>(
            work_item_count - std::min<std::size_t>(work_item_count, warp * 32U)
        );
        const unsigned int active_lanes = std::min(32U, remaining);
        const unsigned int active_mask = active_lanes == 32U
            ? 0xFFFFFFFFU
            : ((1U << active_lanes) - 1U);
        const unsigned int mask = requested_mask & active_mask;
        if ((mask & (1U << lane)) == 0U) {
            throw std::runtime_error("__syncwarp caller is not included in its mask");
        }
        const unsigned int participants = static_cast<unsigned int>(__builtin_popcount(mask));
        const std::uint64_t key = (static_cast<std::uint64_t>(warp) << 32U) | mask;
        std::shared_ptr<std::barrier<>> barrier;
        {
            std::lock_guard<std::mutex> lock(warp_mutex);
            auto& entry = warp_barriers[key];
            if (entry == nullptr) {
                entry = std::make_shared<std::barrier<>>(
                    static_cast<std::ptrdiff_t>(participants)
                );
            }
            barrier = entry;
        }
        barrier->arrive_and_wait();
    }
};

inline thread_local block_state* active_block = nullptr;

struct launch_record {
    dim3 grid;
    dim3 block;
    std::size_t dynamic_shared_bytes;
};

// solve() executes on the main emulator thread, so a thread-local history keeps
// each correctness case isolated while worker threads execute the kernel body.
inline thread_local std::vector<launch_record> launch_records;

inline void clear_launch_records() {
    launch_records.clear();
}

inline const std::vector<launch_record>& recorded_launches() {
    return launch_records;
}

inline void set_schedule(unsigned int seed) {
    schedule_seed.store(seed, std::memory_order_relaxed);
}

template <typename T, std::size_t Size>
std::array<T, Size>& shared_array(std::size_t slot) {
    if (active_block == nullptr) {
        throw std::runtime_error("__shared__ storage is only available inside a kernel launch");
    }
    return active_block->allocation<std::array<T, Size>>(slot);
}

template <typename T>
T& shared_scalar(std::size_t slot) {
    if (active_block == nullptr) {
        throw std::runtime_error("__shared__ storage is only available inside a kernel launch");
    }
    return active_block->allocation<T>(slot);
}

template <typename T>
T* dynamic_shared_array() {
    if (active_block == nullptr) {
        throw std::runtime_error("dynamic shared storage is only available inside a kernel launch");
    }
    return active_block->dynamic_array<T>();
}

inline void synchronize_block() {
    if (active_block == nullptr) {
        throw std::runtime_error("__syncthreads() is only available inside a kernel launch");
    }
    active_block->synchronization.arrive_and_wait();
}

inline void synchronize_warp(unsigned int mask) {
    if (active_block == nullptr) {
        throw std::runtime_error("__syncwarp() is only available inside a kernel launch");
    }
    active_block->synchronize_warp(mask);
}

template <typename T>
T atomic_add(T* address, T value) {
    std::lock_guard<std::mutex> lock(atomic_lock_for(address));
    const T old = *address;
    *address = static_cast<T>(old + value);
    return old;
}

template <typename T>
T atomic_min(T* address, T value) {
    std::lock_guard<std::mutex> lock(atomic_lock_for(address));
    const T old = *address;
    *address = std::min(old, value);
    return old;
}

template <typename T>
T atomic_max(T* address, T value) {
    std::lock_guard<std::mutex> lock(atomic_lock_for(address));
    const T old = *address;
    *address = std::max(old, value);
    return old;
}

template <typename T>
T atomic_exchange(T* address, T value) {
    std::lock_guard<std::mutex> lock(atomic_lock_for(address));
    const T old = *address;
    *address = value;
    return old;
}

template <typename T>
T atomic_compare_exchange(T* address, T compare, T value) {
    std::lock_guard<std::mutex> lock(atomic_lock_for(address));
    const T old = *address;
    if (old == compare) {
        *address = value;
    }
    return old;
}


template <typename T>
T atomic_and(T* address, T value) {
    static_assert(std::is_integral_v<T>, "atomicAnd requires an integral type");
    std::lock_guard<std::mutex> lock(atomic_lock_for(address));
    const T old = *address;
    *address = static_cast<T>(old & value);
    return old;
}

template <typename T>
T atomic_or(T* address, T value) {
    static_assert(std::is_integral_v<T>, "atomicOr requires an integral type");
    std::lock_guard<std::mutex> lock(atomic_lock_for(address));
    const T old = *address;
    *address = static_cast<T>(old | value);
    return old;
}

template <typename T>
T atomic_xor(T* address, T value) {
    static_assert(std::is_integral_v<T>, "atomicXor requires an integral type");
    std::lock_guard<std::mutex> lock(atomic_lock_for(address));
    const T old = *address;
    *address = static_cast<T>(old ^ value);
    return old;
}

template <typename Kernel>
void launch(dim3 grid, dim3 block, std::size_t dynamic_shared_bytes, Kernel&& kernel) {
    const std::size_t threads_per_block =
        static_cast<std::size_t>(block.x) * block.y * block.z;
    if (threads_per_block == 0) {
        throw std::invalid_argument("simulated CUDA block dimensions must be non-zero");
    }
    if (threads_per_block > 1024) {
        throw std::invalid_argument("simulated CUDA blocks are limited to 1024 threads");
    }
    launch_records.push_back({grid, block, dynamic_shared_bytes});

    struct coordinate { unsigned int x; unsigned int y; unsigned int z; };
    std::vector<coordinate> blocks;
    for (unsigned int bz = 0; bz < grid.z; ++bz) {
        for (unsigned int by = 0; by < grid.y; ++by) {
            for (unsigned int bx = 0; bx < grid.x; ++bx) {
                blocks.push_back({bx, by, bz});
            }
        }
    }

    const unsigned int seed = schedule_seed.load(std::memory_order_relaxed);
    if (blocks.size() > 1) {
        std::mt19937 block_random(seed ^ 0xB10C5EEDU);
        std::shuffle(blocks.begin(), blocks.end(), block_random);
    }

    for (const coordinate block_coordinate : blocks) {
        std::vector<coordinate> work_items;
        work_items.reserve(threads_per_block);
        for (unsigned int tz = 0; tz < block.z; ++tz) {
            for (unsigned int ty = 0; ty < block.y; ++ty) {
                for (unsigned int tx = 0; tx < block.x; ++tx) {
                    work_items.push_back({tx, ty, tz});
                }
            }
        }
        if (work_items.size() > 1) {
            const unsigned int coordinate_seed =
                block_coordinate.x * 73856093U ^
                block_coordinate.y * 19349663U ^
                block_coordinate.z * 83492791U;
            std::mt19937 work_item_random(seed ^ coordinate_seed ^ 0x7A11CE55U);
            std::shuffle(work_items.begin(), work_items.end(), work_item_random);
        }

        const unsigned int block_poison_seed =
            seed ^ block_coordinate.x * 73856093U ^
            block_coordinate.y * 19349663U ^ block_coordinate.z * 83492791U;
        block_state state(
            static_cast<std::ptrdiff_t>(threads_per_block),
            dynamic_shared_bytes,
            block_poison_seed
        );
        std::mutex failure_mutex;
        std::exception_ptr first_failure;
        std::vector<std::thread> workers;
        workers.reserve(threads_per_block);

        for (const coordinate item : work_items) {
            workers.emplace_back([&, item, block_coordinate] {
                threadIdx = dim3(item.x, item.y, item.z);
                blockIdx = dim3(block_coordinate.x, block_coordinate.y, block_coordinate.z);
                blockDim = block;
                gridDim = grid;
                active_block = &state;
                try {
                    const unsigned int linear_thread =
                        item.x + block.x * (item.y + block.y * item.z);
                    for (unsigned int turn = 0; turn < ((seed + linear_thread) % 4U); ++turn) {
                        std::this_thread::yield();
                    }
                    kernel();
                } catch (...) {
                    {
                        std::lock_guard<std::mutex> lock(failure_mutex);
                        if (first_failure == nullptr) {
                            first_failure = std::current_exception();
                        }
                    }
                    // Let the other work items escape a barrier if this one
                    // failed before reaching it.
                    state.synchronization.arrive_and_drop();
                }
                active_block = nullptr;
            });
        }
        for (auto& worker : workers) {
            worker.join();
        }
        if (first_failure != nullptr) {
            std::rethrow_exception(first_failure);
        }
    }
}

template <typename Kernel>
void launch(dim3 grid, dim3 block, Kernel&& kernel) {
    launch(grid, block, 0, std::forward<Kernel>(kernel));
}

}  // namespace kf_cuda

inline void __syncthreads() {
    kf_cuda::synchronize_block();
}

inline void __syncwarp(unsigned int mask = 0xffffffffU) {
    kf_cuda::synchronize_warp(mask);
}

inline void __threadfence_block() {
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

inline void __threadfence() {
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

inline void __threadfence_system() {
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

template <typename T>
T atomicAdd(T* address, T value) {
    return kf_cuda::atomic_add(address, value);
}

template <typename T>
T atomicSub(T* address, T value) {
    return kf_cuda::atomic_add(address, static_cast<T>(-value));
}

template <typename T>
T atomicMin(T* address, T value) {
    return kf_cuda::atomic_min(address, value);
}

template <typename T>
T atomicMax(T* address, T value) {
    return kf_cuda::atomic_max(address, value);
}

template <typename T>
T atomicExch(T* address, T value) {
    return kf_cuda::atomic_exchange(address, value);
}

template <typename T>
T atomicCAS(T* address, T compare, T value) {
    return kf_cuda::atomic_compare_exchange(address, compare, value);
}


template <typename T>
T atomicAnd(T* address, T value) {
    return kf_cuda::atomic_and(address, value);
}

template <typename T>
T atomicOr(T* address, T value) {
    return kf_cuda::atomic_or(address, value);
}

template <typename T>
T atomicXor(T* address, T value) {
    return kf_cuda::atomic_xor(address, value);
}

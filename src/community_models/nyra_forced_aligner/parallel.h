#pragma once

#include <algorithm>
#include <cstdint>
#include <exception>
#include <thread>
#include <vector>

namespace engine::community_models::nyra_forced_aligner {

// Runs fn(begin, end) over [0, count) in contiguous blocks on up to max_workers threads.
template <typename Fn>
void parallel_ranges(int64_t count, int64_t min_block, int max_workers, Fn && fn) {
    const int64_t workers =
        std::clamp<int64_t>(count / std::max<int64_t>(1, min_block), 1, std::max<int64_t>(1, max_workers));
    if (workers <= 1) {
        if (count > 0) {
            fn(int64_t{0}, count);
        }
        return;
    }
    const int64_t block = (count + workers - 1) / workers;
    std::vector<std::thread> threads;
    std::vector<std::exception_ptr> errors(static_cast<size_t>(workers));
    for (int64_t w = 0; w < workers; ++w) {
        const int64_t begin = w * block;
        const int64_t end = std::min(count, begin + block);
        if (begin >= end) {
            break;
        }
        threads.emplace_back([&, w, begin, end]() {
            try {
                fn(begin, end);
            } catch (...) {
                errors[static_cast<size_t>(w)] = std::current_exception();
            }
        });
    }
    for (auto & thread : threads) {
        thread.join();
    }
    for (const auto & error : errors) {
        if (error) {
            std::rethrow_exception(error);
        }
    }
}

}  // namespace engine::community_models::nyra_forced_aligner

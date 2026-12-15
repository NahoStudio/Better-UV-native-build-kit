// Better UV Native Engine — Internal Shared Cancel Token
// Copyright (c) 2026 Naho Studio. Licensed under GPL-3.0-or-later.

#ifndef BUV_CANCEL_INTERNAL_H
#define BUV_CANCEL_INTERNAL_H

#include <atomic>

namespace buv_internal {

struct CancelToken {
    std::atomic<bool> cancelled{false};
};

inline bool is_cancelled(const void* tok) {
    return tok != nullptr &&
           static_cast<const CancelToken*>(tok)->cancelled.load(std::memory_order_relaxed);
}

} // namespace buv_internal

#endif // BUV_CANCEL_INTERNAL_H

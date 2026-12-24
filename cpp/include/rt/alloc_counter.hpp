// Heap-allocation counter for proving "no allocation in the loop" mechanically.
// src/alloc_counter.cpp replaces the global operator new/delete (all forms) and
// counts every call PER THREAD. Link it into a binary, read the count before and
// after the loop on the loop thread: the difference must be 0.
// (Covers C++ new: std::vector, std::string, std::function, ... Plain malloc is not
// counted; Eigen's own heap path is covered by EIGEN_RUNTIME_NO_MALLOC in rt_tests.)
#pragma once

#include <cstddef>

namespace rt {
std::size_t thread_alloc_count();  // operator new calls made by the calling thread so far
}

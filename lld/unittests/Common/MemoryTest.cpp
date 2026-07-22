//===- MemoryTest.cpp -----------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lld/Common/Memory.h"
#include "lld/Common/CommonLinkerContext.h"
#include "gtest/gtest.h"

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

using namespace lld;

namespace {
struct DestructorCounter {
  ~DestructorCounter() { ++destructorCount; }

  static std::atomic<unsigned> destructorCount;
};

std::atomic<unsigned> DestructorCounter::destructorCount;
} // namespace

TEST(MemoryTest, ThreadLocalAllocationOutlivesAllocatingThread) {
  DestructorCounter::destructorCount = 0;
  {
    CommonLinkerContext context;
    std::thread([] { makeThreadLocal<DestructorCounter>(); }).join();
    EXPECT_EQ(DestructorCounter::destructorCount, 0u);
  }
  EXPECT_EQ(DestructorCounter::destructorCount, 1u);
}

TEST(MemoryTest, ThreadLocalAllocationFollowsContextLifetime) {
  DestructorCounter::destructorCount = 0;
  {
    CommonLinkerContext context;
    makeThreadLocal<DestructorCounter>();
  }
  EXPECT_EQ(DestructorCounter::destructorCount, 1u);
  {
    CommonLinkerContext context;
    makeThreadLocal<DestructorCounter>();
  }
  EXPECT_EQ(DestructorCounter::destructorCount, 2u);
}

// Many worker threads allocate concurrently, then all exit before the link
// (context) ends. Exercises the thread-safe paths added by the fix: the shared
// instances map insert (getOrCreateThreadSafe) and the per-arena vector push
// (createArena). Without the locks this races; run under TSan to catch it.
// Every allocation must survive its worker and be destroyed exactly once when
// the context is torn down.
TEST(MemoryTest, ConcurrentThreadLocalAllocationsSurviveWorkers) {
  constexpr unsigned numThreads = 8;
  constexpr unsigned perThread = 64;
  DestructorCounter::destructorCount = 0;
  {
    CommonLinkerContext context;
    std::vector<std::thread> threads;
    for (unsigned i = 0; i < numThreads; ++i)
      threads.emplace_back([] {
        for (unsigned j = 0; j < perThread; ++j)
          makeThreadLocal<DestructorCounter>();
      });
    for (std::thread &t : threads)
      t.join();
    // Workers have exited; the context owns the arenas, so nothing is freed
    // yet.
    EXPECT_EQ(DestructorCounter::destructorCount, 0u);
  }
  EXPECT_EQ(DestructorCounter::destructorCount, numThreads * perThread);
}

// A single worker thread is reused across two linker contexts. Its arena must
// reset per context: each context's allocation is destroyed when that context
// is torn down, even though the worker (and its thread-local cache) outlives
// both. Pre-fix the worker owned its arena via thread_local storage, so the
// allocation would survive context teardown and only die when the worker exits;
// this test fails without the fix and passes with it.
TEST(MemoryTest, WorkerThreadArenaResetsPerContext) {
  DestructorCounter::destructorCount = 0;

  // Minimal synchronous command channel to a persistent worker: main posts a
  // request and blocks until the worker reports it done (ping-pong, so request
  // and done never overlap).
  enum Request { kIdle, kAllocate, kQuit };
  std::mutex m;
  std::condition_variable cv;
  Request request = kIdle;
  bool done = false;

  auto submit = [&](Request req) {
    {
      std::lock_guard<std::mutex> lock(m);
      request = req;
      done = false;
    }
    cv.notify_one();
    std::unique_lock<std::mutex> lock(m);
    cv.wait(lock, [&] { return done; });
  };

  std::thread worker([&] {
    for (;;) {
      Request req;
      {
        std::unique_lock<std::mutex> lock(m);
        cv.wait(lock, [&] { return request != kIdle; });
        req = request;
        request = kIdle;
      }
      if (req == kAllocate)
        makeThreadLocal<DestructorCounter>();
      {
        std::lock_guard<std::mutex> lock(m);
        done = true;
      }
      cv.notify_one();
      if (req == kQuit)
        return;
    }
  });

  {
    CommonLinkerContext context;
    submit(kAllocate); // worker allocates within context #1
  }
  // Context #1 destroyed while the worker is still alive: its allocation must
  // be gone because the context owned the arena.
  EXPECT_EQ(DestructorCounter::destructorCount, 1u);

  {
    CommonLinkerContext context;
    submit(
        kAllocate); // same worker allocates within context #2 (new generation)
  }
  EXPECT_EQ(DestructorCounter::destructorCount, 2u);

  submit(kQuit);
  worker.join();
  // Worker exit destroys nothing further; both arenas were context-owned.
  EXPECT_EQ(DestructorCounter::destructorCount, 2u);
}

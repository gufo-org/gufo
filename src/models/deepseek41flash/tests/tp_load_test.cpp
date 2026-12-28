// The shared expert load of a TP2 pair over a loopback pair: two ranks with
// simulated SSDs of unequal speeds, each on its own two threads as in
// runtime/expert_load.cpp. Every rank must end with exactly its rows, whoever
// read them, and the faster one must have read for the other.

#include "runtime/tp_load.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

using Batch = ds41_load_queue::Batch;
constexpr uint64_t kRow = 1000, kEach = 4; /* bytes, rows of a batch */

int failures = 0;

void Check(bool pass, const char* label) {
  if (!pass) {
    std::fprintf(stderr, "tp_load check failed: %s\n", label);
    ++failures;
  }
}

/* The model file: a byte of it. */
uint8_t FileByte(uint64_t at) {
  return static_cast<uint8_t>(at * 31 + at / 251);
}

class Link {
public:
  bool Transfer(int rank, const void* send, size_t send_bytes, void* receive,
                size_t receive_bytes) {
    std::unique_lock lock(mutex_);
    const auto* bytes = static_cast<const uint8_t*>(send);
    queues_[rank].emplace_back(bytes, bytes + send_bytes);
    changed_.notify_all();
    changed_.wait(lock, [&] { return broken_ || !queues_[1 - rank].empty(); });
    if (broken_)
      return false;
    const std::vector<uint8_t> message = std::move(queues_[1 - rank].front());
    queues_[1 - rank].pop_front();
    if (message.size() != receive_bytes)
      return false;
    if (receive_bytes)
      std::memcpy(receive, message.data(), receive_bytes);
    return true;
  }
  void Break() {
    std::lock_guard lock(mutex_);
    broken_ = true;
    changed_.notify_all();
  }

private:
  std::mutex mutex_;
  std::condition_variable changed_;
  std::deque<std::vector<uint8_t>> queues_[2];
  bool broken_ = false;
};

/* One rank: its rows are every second one of the file, `rows` of them. */
struct Rank {
  Rank(uint64_t rank, uint64_t rows, std::chrono::microseconds batch_time)
      : first(rank * kRow),
        memory(rows * kRow),
        times(rows),
        read_time(batch_time),
        queue(Batches(rows)) {}

  static std::deque<Batch> Batches(uint64_t rows) {
    std::deque<Batch> all;
    for (uint64_t at = 0; at < rows; at += kEach) {
      const uint64_t n = std::min(kEach, rows - at);
      all.push_back({0, at, n, n * kRow});
    }
    return all;
  }
  ds41_load_rows Rows(const Batch& b) const {
    return {first + b.first * 2 * kRow, b.experts, 2 * kRow, kRow};
  }
  /* One SSD: its reads wait for each other. */
  void ReadFile(const ds41_load_rows& rows, uint8_t* to) {
    std::lock_guard lock(ssd);
    std::this_thread::sleep_for(read_time);
    for (uint64_t r = 0; r < rows.experts; r++)
      for (uint64_t i = 0; i < rows.bytes; i++)
        to[r * rows.bytes + i] = FileByte(rows.offset + r * rows.stride + i);
  }
  void LoadOwn() {
    while (const auto batch = queue.TakeOwn()) {
      ReadFile(Rows(*batch), memory.data() + batch->first * kRow);
      Place(*batch);
      queue.Read(batch->bytes);
    }
  }
  void Place(const Batch& b) {
    for (uint64_t r = 0; r < b.experts; r++)
      ++times[b.first + r];
  }
  static uint64_t Sum(const uint8_t* rows, uint64_t bytes) {
    uint64_t sum = 0;
    for (uint64_t i = 0; i < bytes; i++)
      sum += rows[i] * (2 * i + 1);
    return sum;
  }

  ds41_load_note Note() { return queue.Note(ds41_load_queue::Clock::now()); }
  bool Waiting() const { return !queue.Empty(); }
  ds41_load_rows Ask(const ds41_load_note& peer) {
    const auto batch = queue.TakeForPeer(peer);
    if (!batch)
      return {};
    asked.push_back(*batch);
    return Rows(*batch);
  }
  bool Start(size_t slot, const ds41_load_rows& rows) {
    queue.Serve(rows.total());
    sent[slot].resize(rows.total());
    ReadFile(rows, sent[slot].data());
    return true;
  }
  const void* Finish(size_t slot, const ds41_load_rows& rows, uint64_t* sum) {
    *sum = Sum(sent[slot].data(), rows.total());
    if (++served == damage)
      sent[slot][7] ^= 1;
    queue.Read(rows.total());
    return sent[slot].data();
  }
  void* Landing(const ds41_load_rows&) {
    return memory.data() + asked.front().first * kRow;
  }
  bool Arrived(const ds41_load_rows& rows, uint64_t sum) {
    const Batch batch = asked.front();
    asked.pop_front();
    if (Sum(memory.data() + batch.first * kRow, rows.total()) != sum)
      damaged.push_back(batch);
    else
      Place(batch);
    return true;
  }

  bool Run(Link* link, int rank) {
    bool shared = false;
    {
      std::jthread exchange([&] {
        std::string error;
        shared = ds41_tp_share_load(
            [&](const void* send, size_t send_bytes, void* receive,
                size_t receive_bytes, bool, std::string*) {
              return link->Transfer(rank, send, send_bytes, receive,
                                    receive_bytes);
            },
            *this, &error);
      });
      LoadOwn();
    }
    for (const Batch& batch : damaged)
      queue.Return(batch);
    LoadOwn();
    return shared;
  }
  bool Complete() const {
    for (uint64_t r = 0; r < times.size(); r++) {
      if (times[r] != 1)
        return false;
      for (uint64_t i = 0; i < kRow; i++)
        if (memory[r * kRow + i] != FileByte(first + r * 2 * kRow + i))
          return false;
    }
    return true;
  }

  uint64_t first;
  std::vector<uint8_t> memory;
  std::vector<std::atomic<int>> times; /* that each row was placed */
  std::chrono::microseconds read_time;
  ds41_load_queue queue;
  std::mutex ssd;
  std::deque<Batch> asked;
  std::vector<Batch> damaged;
  std::vector<uint8_t> sent[DS41_TP_LOAD_AHEAD];
  int served = 0, damage = 0;
};

void Pair(uint64_t rows0, int us0, uint64_t rows1, int us1, int damage,
          int* served0, int* served1, const char* label) {
  Link link;
  Rank rank0(0, rows0, std::chrono::microseconds(us0));
  Rank rank1(1, rows1, std::chrono::microseconds(us1));
  rank1.damage = damage;
  bool ok[2] = {};
  {
    std::jthread other([&] { ok[1] = rank1.Run(&link, 1); });
    ok[0] = rank0.Run(&link, 0);
  }
  Check(ok[0] && ok[1], label);
  Check(rank0.Complete() && rank1.Complete(), label);
  Check(rank0.damaged.size() == (damage != 0) && rank1.damaged.empty(), label);
  *served0 = rank0.served;
  *served1 = rank1.served;
}

void QueueRules() {
  using namespace std::chrono_literals;
  const auto t = ds41_load_queue::Clock::time_point{} + 1h;
  ds41_load_queue queue({{0, 0, 1, 100}, {0, 1, 1, 100}, {0, 2, 1, 100}});
  ds41_load_note peer;
  peer.rate = 1000;
  (void)queue.Note(t);
  Check(!queue.TakeForPeer(peer), "no request before the own rate is known");
  const auto own = queue.TakeOwn();
  Check(own && own->first == 0, "the own SSD reads from the front");
  queue.Read(100);
  const ds41_load_note note = queue.Note(t + 1s);
  Check(note.rate == 100 && note.left == 200, "rate of a busy second");
  peer.left = 10000;
  Check(!queue.TakeForPeer(peer), "no request to a peer that needs longer");
  peer.rate = 0;
  Check(!queue.TakeForPeer(peer), "no request while the peer's rate is open");
  peer.rate = 1000;
  peer.left = 0;
  const auto asked = queue.TakeForPeer(peer);
  Check(asked && asked->first == 2, "the peer reads from the back");
  Check(queue.Note(t + 1s).left == 100, "the peer's batch is not left here");
}

}  // namespace

int main() {
  QueueRules();
  int served0 = 0, served1 = 0;
  Pair(1202, 4000, 400, 500, 0, &served0, &served1, "slow rank 0");
  Check(served1 > 50 && served0 == 0, "rank 1 reads for rank 0");
  Pair(1200, 4000, 0, 500, 3, &served0, &served1, "a damaged batch");
  Check(served1 > 100, "a rank without rows reads for its peer");
  Pair(5, 100, 5, 100, 0, &served0, &served1, "done before a rate is known");
  {
    Link link;
    Rank rank(0, 40, std::chrono::microseconds(100));
    std::jthread cut([&] {
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
      link.Break();
    });
    Check(!rank.Run(&link, 0), "a lost link fails the exchange");
  }
  if (failures == 0)
    std::printf("tp_load: ok\n");
  return failures != 0;
}

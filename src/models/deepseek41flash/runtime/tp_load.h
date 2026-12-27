#ifndef GUFO_MODELS_DEEPSEEK_V41_FLASH_RUNTIME_TP_LOAD_H_
#define GUFO_MODELS_DEEPSEEK_V41_FLASH_RUNTIME_TP_LOAD_H_

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

/* How the ranks of a TP2 pair load their experts together. Both have the whole
 * model file, but unequal shares of it and unequal SSDs. So the rank that would
 * need longer asks its peer for batches of its rows, and gets them over the
 * link. */

/* Rows of `experts` experts in the model file: `bytes` of each, `stride`
 * apart from `offset`. */
struct ds41_load_rows {
  uint64_t offset = 0, experts = 0, stride = 0, bytes = 0;
  uint64_t total() const { return experts * bytes; }
};

/* A rank's first message of every round. */
struct ds41_load_note {
  uint64_t left = 0; /* bytes its SSD still has to read, for either rank */
  uint64_t rate = 0; /* bytes its SSD reads in a second, 0 if not known yet */
  ds41_load_rows request; /* what its peer shall read for it, or nothing */
  uint64_t checksum = 0;  /* of the rows that it sends in this round */
  uint64_t finished = 0;  /* it waits for no rows and will not ask again */
};

/* The rows of a request are sent this many rounds later. Meanwhile they are
 * read, and the rounds before send others. */
inline constexpr size_t DS41_TP_LOAD_AHEAD = 4;

/* A rank's batches of expert rows, taken from the front for its own SSD and
 * from the back for the peer's. Any thread may call it. */
class ds41_load_queue {
public:
  struct Batch {
    uint32_t matrix = 0;
    uint64_t first = 0, experts = 0; /* of the matrix */
    uint64_t bytes = 0;
  };
  using Clock = std::chrono::steady_clock;

  explicit ds41_load_queue(std::deque<Batch> batches)
      : batches_(std::move(batches)) {
    for (const Batch& b : batches_)
      left_ += b.bytes;
  }

  /* The next batch for this rank's SSD; its bytes count until Read. */
  std::optional<Batch> TakeOwn() {
    std::lock_guard lock(mutex_);
    if (batches_.empty())
      return std::nullopt;
    const Batch batch = batches_.front();
    batches_.pop_front();
    return batch;
  }

  /* A batch for the peer's SSD, if this rank would still not finish before
   * the peer, or the peer has nothing to read. */
  std::optional<Batch> TakeForPeer(const ds41_load_note& peer) {
    std::lock_guard lock(mutex_);
    if (batches_.empty() || rate_ == 0 || (peer.rate == 0 && peer.left != 0))
      return std::nullopt;
    const Batch batch = batches_.back();
    const auto bytes = static_cast<double>(batch.bytes);
    if (peer.rate != 0 &&
        (static_cast<double>(left_) - bytes) / static_cast<double>(rate_) <
            (static_cast<double>(peer.left) + bytes) /
                static_cast<double>(peer.rate))
      return std::nullopt;
    batches_.pop_back();
    left_ -= batch.bytes;
    return batch;
  }

  /* Puts back a batch that the peer did not deliver. */
  void Return(const Batch& batch) {
    std::lock_guard lock(mutex_);
    batches_.push_front(batch);
    left_ += batch.bytes;
  }

  /* This rank's SSD shall also read `bytes` for the peer. */
  void Serve(uint64_t bytes) {
    std::lock_guard lock(mutex_);
    left_ += bytes;
  }

  /* This rank's SSD has read `bytes` of what was left. */
  void Read(uint64_t bytes) {
    std::lock_guard lock(mutex_);
    left_ -= std::min(left_, bytes);
    read_ += bytes;
  }

  bool Empty() const {
    std::lock_guard lock(mutex_);
    return batches_.empty();
  }

  /* The rate is that of the last quarter of a second or more in which the
   * SSD had work. */
  ds41_load_note Note(Clock::time_point now) {
    std::lock_guard lock(mutex_);
    if (seen_ && busy_)
      busy_time_ += std::chrono::duration<double>(now - *seen_).count();
    seen_ = now;
    busy_ = left_ != 0;
    if (busy_time_ >= 0.25 && read_ != 0) {
      rate_ = static_cast<uint64_t>(static_cast<double>(read_) / busy_time_);
      busy_time_ = 0;
      read_ = 0;
    }
    ds41_load_note note;
    note.left = left_;
    note.rate = rate_;
    return note;
  }

private:
  mutable std::mutex mutex_;
  std::deque<Batch> batches_;
  uint64_t left_ = 0, read_ = 0, rate_ = 0;
  double busy_time_ = 0;
  bool busy_ = false;
  std::optional<Clock::time_point> seen_;
};

/* Runs the exchange on both ranks until neither waits for rows of the other.
 * `transfer(send, send_bytes, receive, receive_bytes, rows, error)` sends to
 * and receives from the peer, `rows` telling expert rows from notes. `host`
 * reads and places rows:
 *   Note()                     this rank's left and rate
 *   Ask(peer note)             takes a batch for the peer, or no rows
 *   Waiting()                  whether batches remain that no SSD has taken
 *   Start(slot, rows)          starts reading rows for the peer
 *   Finish(slot, rows, &sum)   waits for them: their address, checksum
 *   Landing(rows)              where asked rows shall arrive
 *   Arrived(rows, sum)         they did, with this checksum
 * Asked rows arrive in the order of the requests. False on the first failure,
 * with `error` where the transfer gave one. */
template<typename Transfer, typename Host>
bool ds41_tp_share_load(Transfer&& transfer, Host&& host, std::string* error) {
  std::array<ds41_load_rows, DS41_TP_LOAD_AHEAD> asked, serving;
  ds41_load_note peer;
  for (size_t slot = 0;; slot = (slot + 1) % DS41_TP_LOAD_AHEAD) {
    const ds41_load_rows in = std::exchange(asked[slot], {});
    const ds41_load_rows out = std::exchange(serving[slot], {});
    ds41_load_note own = host.Note();
    own.request = host.Ask(peer);
    own.finished = !host.Waiting() && !own.request.total() && !in.total() &&
                   std::none_of(asked.begin(), asked.end(),
                                [](const auto& r) { return r.total() != 0; });
    const void* rows = nullptr;
    if (out.total() && !(rows = host.Finish(slot, out, &own.checksum)))
      return false;
    if (!transfer(&own, sizeof own, &peer, sizeof peer, false, error))
      return false;
    if (own.finished && peer.finished)
      return true;
    if (in.total() || out.total()) {
      if (!transfer(rows, out.total(), in.total() ? host.Landing(in) : nullptr,
                    in.total(), true, error) ||
          (in.total() && !host.Arrived(in, peer.checksum)))
        return false;
    } else {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    asked[slot] = own.request;
    serving[slot] = peer.request;
    if (peer.request.total() && !host.Start(slot, peer.request))
      return false;
  }
}

#endif  // GUFO_MODELS_DEEPSEEK_V41_FLASH_RUNTIME_TP_LOAD_H_

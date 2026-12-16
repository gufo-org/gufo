// The TP2 DSpark messages over a loopback pair: both ranks run in one
// process, each on its own thread, and every transfer meets the peer's as
// TpCommunicator::TransferBulk requires (this rank's send is the peer's
// receive, of the same size). A greedy block keeps its 24 bytes, a sampled
// block carries the RNG, and a sampled block's outcome (or the drafting
// rank's failure and its message) reaches the rank without the drafter.

#include "runtime/tp_dspark.h"

#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

int failures = 0;

void Check(bool pass, const char* label) {
  if (!pass) {
    std::fprintf(stderr, "tp_dspark check failed: %s\n", label);
    ++failures;
  }
}

/* Each rank's transfers in order: a transfer posts this rank's message and
 * takes the peer's, which must be as long as this rank's receive. */
class Loopback {
public:
  bool Transfer(int rank, const void* send, size_t send_bytes, void* receive,
                size_t receive_bytes, std::string* error) {
    std::unique_lock lock(mutex_);
    const auto* bytes = static_cast<const std::uint8_t*>(send);
    queues_[rank].emplace_back(bytes, bytes + send_bytes);
    ++posted_[rank];
    changed_.notify_all();
    changed_.wait(lock, [&] { return !queues_[1 - rank].empty(); });
    std::vector<std::uint8_t> message = std::move(queues_[1 - rank].front());
    queues_[1 - rank].pop_front();
    if (message.size() != receive_bytes) {
      *error = "message of " + std::to_string(message.size()) +
               " bytes for a receive of " + std::to_string(receive_bytes);
      return false;
    }
    if (receive_bytes != 0)
      std::memcpy(receive, message.data(), receive_bytes);
    return true;
  }
  std::function<bool(const void*, size_t, void*, size_t, std::string*)> Rank(
      int rank) {
    return [this, rank](const void* send, size_t send_bytes, void* receive,
                        size_t receive_bytes, std::string* error) {
      return Transfer(rank, send, send_bytes, receive, receive_bytes, error);
    };
  }
  size_t posted(int rank) const { return posted_[rank]; }

private:
  std::mutex mutex_;
  std::condition_variable changed_;
  std::deque<std::vector<std::uint8_t>> queues_[2];
  size_t posted_[2] = {};
};

/* Runs `drafter` on rank 0 and `peer` on rank 1 over one loopback. */
template<typename Drafter, typename Peer>
void Pair(Loopback& loopback, Drafter drafter, Peer peer) {
  std::thread other([&] { peer(loopback.Rank(1)); });
  drafter(loopback.Rank(0));
  other.join();
}

void Blocks() {
  for (const bool sampled : {false, true}) {
    Loopback loopback;
    ds41_tp_block drafted;
    drafted.tail = 3;
    drafted.drafts[0] = 11;
    drafted.drafts[1] = 129279;
    drafted.drafts[2] = 0;
    drafted.rng = 0x0123456789abcdefULL;
    ds41_tp_block on_drafter, on_peer;
    bool ok0 = false, ok1 = false;
    std::string e0, e1;
    Pair(
        loopback,
        [&](auto transfer) {
          ok0 =
              ds41_tp_share_block(transfer, sampled, drafted, &on_drafter, &e0);
        },
        [&](auto transfer) {
          ds41_tp_block empty;
          ok1 = ds41_tp_share_block(transfer, sampled, empty, &on_peer, &e1);
        });
    Check(ok0 && ok1, "both ranks share the block");
    Check(on_peer.tail == 3 && on_peer.drafts[0] == 11 &&
              on_peer.drafts[1] == 129279 && on_peer.drafts[2] == 0 &&
              on_peer.drafts[3] == 0,
          "the peer receives the drafter's width and drafts");
    Check(on_peer.rng == (sampled ? drafted.rng : 0),
          sampled ? "a sampled block carries the RNG"
                  : "a greedy block carries no RNG");
    Check(on_drafter.tail == 0, "the drafter receives the peer's empty block");
  }
  Check(ds41_tp_block_bytes(false) == 24, "a greedy block keeps 24 bytes");
  Check(ds41_tp_block_bytes(true) == 32, "a sampled block is 32 bytes");
  {
    // Ranks that disagree on the request's sampling fail the transfer.
    Loopback loopback;
    bool ok0 = true, ok1 = true;
    std::string e0, e1;
    ds41_tp_block a, b, c, d;
    Pair(
        loopback,
        [&](auto transfer) {
          ok0 = ds41_tp_share_block(transfer, true, a, &b, &e0);
        },
        [&](auto transfer) {
          ok1 = ds41_tp_share_block(transfer, false, c, &d, &e1);
        });
    Check(!ok0 && !ok1, "mismatched block sizes fail on both ranks");
  }
}

void Outcomes() {
  constexpr uint32_t kRows = 4, kVocab = 129280;
  {
    Loopback loopback;
    ds41_tp_outcome sent;
    sent.accepted = 3;
    sent.next = 4242;
    sent.positional = 2;
    sent.rng = 0xfedcba9876543210ULL;
    ds41_tp_outcome got;
    std::string message = "stale", e0, e1;
    bool ok0 = false, ok1 = false;
    Pair(
        loopback,
        [&](auto transfer) {
          ok0 = ds41_tp_send_outcome(transfer, sent, nullptr, &e0);
        },
        [&](auto transfer) {
          ok1 = ds41_tp_receive_outcome(transfer, kRows, kVocab, &got, &message,
                                        &e1);
        });
    Check(ok0 && ok1, "the outcome travels");
    Check(got.status == ds41_tp_outcome::kOk && got.accepted == 3 &&
              got.next == 4242 && got.positional == 2 && got.rng == sent.rng &&
              got.message_bytes == 0 && message.empty(),
          "the peer receives the accepted rows, next token and RNG");
    Check(loopback.posted(0) == 1 && loopback.posted(1) == 1,
          "an outcome is one transfer");
  }
  {
    // A constraint's failure, with a message longer than the limit.
    Loopback loopback;
    ds41_tp_outcome sent;
    sent.status = ds41_tp_outcome::kConstraint;
    sent.accepted = 99;  // ignored with a failure
    const std::string long_message(300, 'x');
    ds41_tp_outcome got;
    std::string message, e0, e1;
    bool ok0 = false, ok1 = false;
    Pair(
        loopback,
        [&](auto transfer) {
          ok0 = ds41_tp_send_outcome(transfer, sent, long_message.c_str(), &e0);
        },
        [&](auto transfer) {
          ok1 = ds41_tp_receive_outcome(transfer, kRows, kVocab, &got, &message,
                                        &e1);
        });
    Check(ok0 && ok1, "a failure travels");
    Check(got.status == ds41_tp_outcome::kConstraint,
          "the peer learns the failure's kind");
    Check(message == long_message.substr(0, DS41_TP_OUTCOME_MESSAGE_BYTES - 1),
          "the message arrives cut to its limit");
    Check(loopback.posted(0) == 2 && loopback.posted(1) == 2,
          "a failure's message is a second transfer");
  }
  {
    // A failure without a message is one transfer.
    Loopback loopback;
    ds41_tp_outcome sent;
    sent.status = ds41_tp_outcome::kFailed;
    ds41_tp_outcome got;
    std::string message, e0, e1;
    bool ok1 = false;
    Pair(
        loopback,
        [&](auto transfer) {
          (void)ds41_tp_send_outcome(transfer, sent, "", &e0);
        },
        [&](auto transfer) {
          ok1 = ds41_tp_receive_outcome(transfer, kRows, kVocab, &got, &message,
                                        &e1);
        });
    Check(ok1 && got.status == ds41_tp_outcome::kFailed && message.empty() &&
              loopback.posted(0) == 1,
          "a failure without a message");
  }
  // Outcomes that do not fit the block are refused.
  struct Bad {
    int32_t accepted, next, positional;
    const char* label;
  };
  for (const Bad& bad :
       {Bad{0, 5, 0, "no accepted row"},
        Bad{5, 5, 0, "more rows than the block"},
        Bad{2, -1, 0, "no next token"},
        Bad{2, (int32_t)kVocab, 0, "next past the vocabulary"},
        Bad{2, 5, (int32_t)kRows, "positional past the drafts"},
        Bad{2, 5, -1, "negative positional"}}) {
    Loopback loopback;
    ds41_tp_outcome sent;
    sent.accepted = bad.accepted;
    sent.next = bad.next;
    sent.positional = bad.positional;
    ds41_tp_outcome got;
    std::string message, e0, e1;
    bool ok1 = true;
    Pair(
        loopback,
        [&](auto transfer) {
          (void)ds41_tp_send_outcome(transfer, sent, nullptr, &e0);
        },
        [&](auto transfer) {
          ok1 = ds41_tp_receive_outcome(transfer, kRows, kVocab, &got, &message,
                                        &e1);
        });
    Check(!ok1 && !e1.empty(), bad.label);
  }
  {
    ds41_tp_outcome edge;
    edge.accepted = kRows;
    edge.next = kVocab - 1;
    edge.positional = kRows - 1;
    Check(ds41_tp_outcome_valid(edge, kRows, kVocab),
          "a fully accepted block with its bonus token fits");
  }
}

}  // namespace

int main() {
  Blocks();
  Outcomes();
  if (failures == 0) {
    std::printf("tp_dspark_test: ok\n");
  }
  return failures == 0 ? 0 : 1;
}

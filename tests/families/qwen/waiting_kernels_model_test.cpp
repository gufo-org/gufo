// Every order of steps of a few workgroups that wait for each other as in
// hip_common/group_wait.hpp. This compiles the code of the kernels; only the
// memory below is a model. What a kernel does around that code, taking its
// items and counting the completed ones, and how the host goes on after a stop
// are written out here: see eager/decode_stages.hpp and eager/program_run.cpp.
//
// Checked in each order: every item runs exactly once; it sees the writes of
// all items before its stage; every workgroup reaches its end without a step of
// another one; a stage runs entirely or not at all; every launch gets further.
// A load may return any value of the counter not older than what the workgroup
// knows; stores are seen at once.
//
// The last part breaks the protocol on purpose, and each break must be found.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "src/families/qwen/hip_common/group_wait.hpp"

namespace {

namespace group_wait = gufo::qwen::group_wait;
using group_wait::Order;

constexpr int kMaxGroups = 4;
constexpr int kMaxItems = 5;
constexpr int kMaxVersions = 16;
constexpr int kMaxResults = 24;

enum class Break : std::uint8_t {
  kNone,
  kNoAcquire,        // goes on without an acquire
  kStopIgnoresCount  // each workgroup judges a stop by the present count
};

/// The items of each stage. A stage waits for all before it.
struct Shape {
  std::vector<int> items;
  int groups;
  std::uint32_t polls{0};

  [[nodiscard]] int First(int stage) const {
    int first = 0;
    for (int s = 0; s < stage; ++s)
      first += items[s];
    return first;
  }
  [[nodiscard]] int Stage(int item) const {
    int stage = 0;
    while (item >= First(stage + 1))
      ++stage;
    return stage;
  }
  [[nodiscard]] int total() const {
    return First(static_cast<int>(items.size()));
  }
};

enum class Access : std::uint8_t {
  kNone,
  kLoad,
  kReplace,
  kAcquire,
  kTellHost,
};

struct Request {
  Access access{Access::kNone};
  std::uint64_t expected{0};
  std::uint64_t next{0};
};

/// The memory that LookOrStop gets. A call is run again from its start for each
/// of its accesses: those made before return what they returned then, the first
/// new one is kept as the request, and what follows it gets answers that end
/// the call.
struct Replay {
  const std::uint64_t* results;
  int count;
  int at{0};
  Request request{};
};

class Memory {
public:
  explicit Memory(Replay& replay) : replay_(&replay) {}

  template<Order kOrder>
  std::uint64_t Load() const {
    return Ask({.access = Access::kLoad}, ~std::uint64_t{0});
  }
  template<Order kOrder>
  bool Replace(std::uint64_t& seen, std::uint64_t next) const {
    const bool replaced =
        Ask({.access = Access::kReplace, .expected = seen, .next = next}, 1) !=
        0;
    if (replay_->request.access == Access::kNone)
      seen = replay_->results[replay_->at++];
    return replaced;
  }
  void Acquire() const { Ask({.access = Access::kAcquire}, 0); }
  void TellHost() const { Ask({.access = Access::kTellHost}, 0); }
  void Rest() const {}

private:
  std::uint64_t Ask(const Request& next, std::uint64_t otherwise) const {
    if (replay_->at < replay_->count)
      return replay_->results[replay_->at++];
    if (replay_->request.access == Access::kNone)
      replay_->request = next;
    return otherwise;
  }

  Replay* replay_;
};

/// A value the counter has had, and the items whose writes an acquire of it
/// makes visible.
struct Version {
  std::uint64_t value;
  std::uint8_t visible;
};

enum class Phase : std::uint8_t {
  kTake,  // takes the next item
  kWait,  // group_wait::LookOrStop
  kDone,  // counts its item as completed
  kEnd,
};

struct Group {
  Phase phase;
  std::uint8_t item;
  std::uint8_t oldest;   ///< the oldest version it may still load
  std::uint8_t visible;  ///< items whose writes it sees
  std::uint8_t loaded;   ///< items whose writes an acquire fence would show
  std::uint8_t known;    ///< first item of the last stage it has waited for
  std::uint8_t count;
  std::array<std::uint64_t, kMaxResults> results;  ///< of the call under way
};

struct State {
  std::array<Version, kMaxVersions> versions;
  std::array<Group, kMaxGroups> groups;
  std::array<std::uint8_t, kMaxItems> runs;
  std::uint8_t claimed;
  std::uint8_t last;
  std::uint8_t started;
  std::uint8_t told;
};

class Model {
public:
  Model(Shape shape, Break broken)
      : shape_(std::move(shape)), broken_(broken) {}

  /// Throws at the first order that breaks a rule. Returns the states seen.
  std::size_t Check() {
    Visit(State{});
    return visited_.size();
  }

private:
  static void Fail(const char* what) { throw std::runtime_error(what); }

  /// Drops the versions nobody can load any more.
  void Tidy(State& state) const {
    std::uint8_t oldest = state.last;
    for (int g = 0; g < shape_.groups; ++g) {
      Group& group = state.groups[g];
      if (group.phase == Phase::kEnd) {
        group = {};
        group.phase = Phase::kEnd;
      } else {
        oldest = std::min(oldest, group.oldest);
      }
    }
    if (oldest == 0)
      return;
    for (int v = 0; v <= state.last - oldest; ++v)
      state.versions[v] = state.versions[v + oldest];
    state.last -= oldest;
    for (int g = 0; g < shape_.groups; ++g)
      if (state.groups[g].phase != Phase::kEnd)
        state.groups[g].oldest -= oldest;
  }

  [[nodiscard]] std::string Key(const State& state) const {
    std::string key;
    const auto add = [&](std::uint64_t value, int bytes) {
      for (int i = 0; i < bytes; ++i)
        key.push_back(static_cast<char>(value >> (8 * i)));
    };
    for (const std::uint8_t runs : state.runs)
      add(runs, 1);
    for (const std::uint8_t value :
         {state.claimed, state.last, state.started, state.told})
      add(value, 1);
    for (int v = 0; v <= state.last; ++v) {
      add(state.versions[v].value, 8);
      add(state.versions[v].visible, 1);
    }
    for (int g = 0; g < shape_.groups; ++g) {
      const Group& group = state.groups[g];
      for (const std::uint8_t value :
           {static_cast<std::uint8_t>(group.phase), group.item, group.oldest,
            group.visible, group.loaded, group.known, group.count})
        add(value, 1);
      for (int i = 0; i < group.count; ++i)
        add(group.results[i], 8);
    }
    return key;
  }

  void Visit(State state) {
    Tidy(state);
    const auto [at, fresh] = visited_.emplace(Key(state), true);
    if (!fresh) {
      if (at->second)
        Fail("a workgroup can go on without end");
      return;
    }
    bool& under_way = at->second;  // stays valid while others are added
    bool running = false;
    for (int g = 0; g < shape_.groups; ++g) {
      if (state.groups[g].phase == Phase::kEnd)
        continue;
      running = true;
      Step(state, g);
    }
    if (!running)
      Relaunch(state);
    under_way = false;
  }

  /// Runs the group's call as far as its results go. Returns what it returns.
  std::uint32_t Call(const Group& group, Memory memory) const {
    return group_wait::LookOrStop(
        memory, shape_.First(shape_.Stage(group.item)), shape_.polls);
  }

  /// All that the next access of group `g` can do.
  void Step(const State& state, int g) {
    State next = state;
    Group& group = next.groups[g];
    if (group.phase == Phase::kTake) {
      if (next.claimed == shape_.total())
        group.phase = Phase::kEnd;
      else
        Hold(group, next, next.claimed++);
      Visit(next);
      return;
    }
    if (group.phase == Phase::kDone) {
      // eager's Complete.
      Push(next, group, next.versions[next.last].value + 1, true);
      group.known =
          static_cast<std::uint8_t>(shape_.First(shape_.Stage(group.item)));
      group.phase = Phase::kTake;
      Visit(next);
      return;
    }
    Replay replay{.results = group.results.data(), .count = group.count};
    (void)Call(group, Memory(replay));
    const Request request = replay.request;
    if (request.access != Access::kLoad) {
      Return(next, g, Perform(next, group, request));
      return;
    }
    for (std::uint8_t v = group.oldest; v <= state.last; ++v) {
      State loaded = state;
      loaded.groups[g].oldest = v;
      loaded.groups[g].loaded |= state.versions[v].visible;
      Return(loaded, g, {Told(state.versions[v].value)});
    }
  }

  /// The value as an access returns it.
  [[nodiscard]] std::uint64_t Told(std::uint64_t value) const {
    if (broken_ == Break::kStopIgnoresCount && value >> 32U != 0)
      return (value & 0xffffffffU) | ((value & 0xffffffffU) + 1) << 32U;
    return value;
  }

  static void Push(State& state, Group& group, std::uint64_t value,
                   bool release) {
    if (state.last + 1 >= kMaxVersions)
      Fail("too many versions for the model");
    // A read-modify-write goes on with the release of what it replaces.
    Version version = state.versions[state.last];
    version.value = value;
    if (release)
      version.visible |= group.visible;
    state.versions[++state.last] = version;
    group.oldest = state.last;
  }

  /// Every access but the loads. Returns its results.
  std::vector<std::uint64_t> Perform(State& state, Group& group,
                                     const Request& request) const {
    switch (request.access) {
      case Access::kReplace: {
        const std::uint64_t value = state.versions[state.last].value;
        group.loaded |= state.versions[state.last].visible;
        group.oldest = state.last;
        if (value != request.expected)
          return {0, Told(value)};
        Push(state, group, request.next, false);
        return {1, request.expected};
      }
      case Access::kAcquire:
        if (broken_ != Break::kNoAcquire)
          group.visible |= group.loaded;
        return {0};
      case Access::kTellHost:
        state.told = 1;
        return {0};
      default:
        throw std::logic_error("no such access");
    }
  }

  /// Gives the group's call the results of its access. If that was the last
  /// one, goes on to what the group does next.
  void Return(State& state, int g, const std::vector<std::uint64_t>& results) {
    Group& group = state.groups[g];
    if (group.count + results.size() > kMaxResults)
      Fail("too many accesses for the model");
    for (const std::uint64_t result : results)
      group.results[group.count++] = result;
    Replay replay{.results = group.results.data(), .count = group.count};
    const std::uint32_t ready = Call(group, Memory(replay));
    if (replay.request.access == Access::kNone) {
      group.count = 0;
      group.loaded = 0;
      if (ready != 0)
        Run(group, state);
      else
        group.phase = Phase::kEnd;
    }
    Visit(state);
  }

  void Hold(Group& group, State& state, int item) const {
    group.item = static_cast<std::uint8_t>(item);
    if (group.known < shape_.First(shape_.Stage(item)))
      group.phase = Phase::kWait;
    else
      Run(group, state);
  }

  void Run(Group& group, State& state) const {
    const int first = shape_.First(shape_.Stage(group.item));
    if ((~group.visible & ((1U << first) - 1U)) != 0)
      Fail("an item ran without the writes it needs");
    if (++state.runs[group.item] != 1)
      Fail("an item ran twice");
    group.visible |= static_cast<std::uint8_t>(1U << group.item);
    group.phase = Phase::kDone;
  }

  /// ProgramRun::Continue, once every workgroup has ended.
  void Relaunch(const State& state) {
    const std::uint64_t value = state.versions[state.last].value;
    const auto completed = static_cast<int>(value & 0xffffffffU);
    for (int i = 0; i < shape_.total(); ++i)
      if (state.runs[i] != (i < completed ? 1 : 0))
        Fail("the items completed are not the first ones");
    if ((value >> 32U != 0) != (state.told != 0))
      Fail("the host was not told of the stop");
    if (state.told == 0) {
      if (completed != shape_.total())
        Fail("an item was left out");
      return;
    }
    if (completed <= state.started)
      Fail("a launch made no progress");
    if (completed != shape_.total() &&
        completed != shape_.First(shape_.Stage(completed)))
      Fail("a stage ran in part");
    State next{};
    next.runs = state.runs;
    next.started = next.claimed = static_cast<std::uint8_t>(completed);
    next.versions[0] = {
        .value = static_cast<std::uint64_t>(completed),
        .visible = static_cast<std::uint8_t>((1U << completed) - 1U)};
    for (int g = 0; g < shape_.groups; ++g)
      next.groups[g].visible = next.versions[0].visible;
    Visit(next);
  }

  Shape shape_;
  Break broken_;
  /// The states, and whether an order now under way passes through it.
  std::unordered_map<std::string, bool> visited_;
};

}  // namespace

int main() {
  int failures = 0;
  const auto holds = [&](const std::string& name, const Shape& shape) {
    try {
      const std::size_t states = Model(shape, Break::kNone).Check();
      std::cout << "PASS " << name << ": " << states << " states\n";
    } catch (const std::runtime_error& error) {
      std::cout << "FAIL " << name << ": " << error.what() << "\n";
      ++failures;
    }
  };
  holds("1+1, 2 groups", {{1, 1}, 2});
  holds("1+2, 2 groups", {{1, 2}, 2});
  holds("1+1+1, 2 groups", {{1, 1, 1}, 2});
  holds("2+2, 3 groups", {{2, 2}, 3});
  holds("1+1+1, 3 groups", {{1, 1, 1}, 3});
  holds("1+2+1, 3 groups", {{1, 2, 1}, 3});
  holds("1+2+1, 3 groups, 2 looks", {{1, 2, 1}, 3, 1});

  const auto breaks = [&](const std::string& name, const Shape& shape,
                          Break broken) {
    try {
      (void)Model(shape, broken).Check();
      std::cout << "FAIL " << name << " was not found\n";
      ++failures;
    } catch (const std::runtime_error& error) {
      std::cout << "PASS " << name << " is found: " << error.what() << "\n";
    }
  };
  breaks("no acquire", {{2, 1}, 3}, Break::kNoAcquire);
  breaks("a stop judged by the present count", {{1, 2, 1}, 3},
         Break::kStopIgnoresCount);
  return failures == 0 ? 0 : 1;
}

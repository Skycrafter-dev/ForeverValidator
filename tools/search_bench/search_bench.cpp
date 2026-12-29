// forevervalidator-search-bench: how fast the Optimized CPU runs the way a search uses it. Public API only; builds on Linux and Windows.
//
//   forevervalidator-search-bench PACKS [-t THREADS] [-s SECONDS] [-n TICKS] [-w CANDIDATE_TICKS] REPLAY...
//
// For each replay, tab separated:
//   call100    ns per tick, 100 ticks per call (the fastest pass of the recorded drive, first TICKS ticks)
//   call1      ns per tick, one tick per call, the state read after each
//   search1    candidate ticks per second on one thread: go back to a kept state, change the steering in a short
//              window, then CANDIDATE_TICKS single ticks with the state read after each
//   searchN    the same on THREADS threads, a clone of the sandbox for each
//   restore    microseconds per candidate for going back to the kept state
//   inputs     microseconds per candidate for changing the inputs
//   check      a sum over all candidates' last states: it must be the same for every version and thread count
#include <forevervalidator/experimental/physics_sandbox.h>
#include <forevervalidator/native.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <optional>
#include <string>
#include <thread>
#include <vector>

using namespace forevervalidator;
using namespace forevervalidator::experimental;
using Clock = std::chrono::steady_clock;

namespace {
double Seconds(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); }

std::uint64_t Mix(std::uint64_t h, std::uint64_t v) {
    h = (h ^ v) * 0xff51afd7ed558ccdull;
    return h ^ (h >> 32);
}
std::uint64_t Hash(const PhysicsSandboxStateView &s) {
    const auto &c = s.car;
    const float f[] = {c.rotationX, c.rotationY, c.rotationZ, c.rotationW, c.position.x, c.position.y, c.position.z,
                       c.linearSpeed.x, c.linearSpeed.y, c.linearSpeed.z, c.angularSpeed.x, c.angularSpeed.y,
                       c.angularSpeed.z, c.force.x, c.force.y, c.force.z, c.torque.x, c.torque.y, c.torque.z, c.rpm};
    std::uint64_t h = 1469598103934665603ull;
    for (float v : f) { std::uint32_t u; std::memcpy(&u, &v, 4); h = Mix(h, u); }
    h = Mix(h, s.checkpointsCollected);
    return Mix(h, s.finishTime ? s.finishTime->estimatedNs : 0u);
}
// The same numbers with every compiler.
struct Random {
    std::uint64_t s;
    int Between(int low, int high) {
        std::uint64_t z = (s += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        z ^= z >> 31;
        return low + int(z % std::uint64_t(high - low + 1));
    }
};
PhysicsSandboxInputEvent Steer(int timeMs, int value) {
    PhysicsSandboxInputEvent e;
    e.timeMs = timeMs;
    e.action = PhysicsSandboxInputAction::Steer;
    e.value.kind = PhysicsSandboxInputValueKind::Analog;
    e.value.analog = value;
    return e;
}
bool Stop(const char *what) { std::fprintf(stderr, "%s\n", what); return false; }

struct Branch { std::uint32_t tick; PhysicsSandboxState state; };
struct Result { double seconds = 0.0; std::uint64_t ticks = 0u, sum = 0u, candidates = 0u; double restore = 0.0, inputs = 0.0; bool ok = true; };

// Candidates first, first + 1, ... until count of them are done.
Result Search(std::vector<PhysicsSandbox> &boxes, const std::vector<Branch> &branches, std::uint32_t candidateTicks,
              std::uint32_t horizonMs, std::uint64_t count, bool timeSetup) {
    std::atomic<std::uint64_t> next{0u};
    std::vector<Result> parts(boxes.size());
    const auto work = [&](std::size_t id) {
        PhysicsSandbox &box = boxes[id];
        Result r;
        for (std::uint64_t i; (i = next.fetch_add(1u)) < count;) {
            const Branch &from = branches[i % branches.size()];
            const auto t0 = timeSetup ? Clock::now() : Clock::time_point{};
            Random random{i * 1000003u + 17u};
            if (!box.RestoreState(from.state)) { r.ok = false; break; }
            const auto t1 = timeSetup ? Clock::now() : Clock::time_point{};
            const int start = int(from.tick) * 10 + 10 * random.Between(0, 5);
            std::vector<PhysicsSandboxInputEvent> events{Steer(start, random.Between(-65536, 65536)),
                                                         Steer(start + 10 * random.Between(1, 15), random.Between(-65536, 65536))};
            const int end = std::min<int>(int(horizonMs) - 10, int(from.tick + candidateTicks) * 10);
            if (!box.ReplaceInputWindow(start, end, std::move(events))) { r.ok = false; break; }
            if (timeSetup) { r.restore += Seconds(t0, t1); r.inputs += Seconds(t1, Clock::now()); }
            double best = -1e300;
            std::uint64_t hash = 0u;
            for (std::uint32_t k = 0u; k < candidateTicks; ++k) {
                const auto state = box.AdvanceTicks(1u);
                if (!state) { r.ok = false; break; }
                const auto &car = state.Value().car;
                best = std::max(best, double(car.signedSpeed) + double(car.position.y));   // what a judge would read
                if (k + 1u == candidateTicks) hash = Hash(state.Value());
            }
            if (!r.ok) break;
            std::uint64_t b;
            std::memcpy(&b, &best, 8);
            r.sum += Mix(Mix(hash, b), i);
            r.ticks += candidateTicks;
            ++r.candidates;
        }
        parts[id] = r;
    };
    const auto t0 = Clock::now();
    std::vector<std::thread> threads;
    for (std::size_t id = 1u; id < boxes.size(); ++id) threads.emplace_back(work, id);
    work(0u);
    for (auto &t : threads) t.join();
    Result all;
    all.seconds = Seconds(t0, Clock::now());
    for (const Result &r : parts) {
        all.ticks += r.ticks; all.sum += r.sum; all.candidates += r.candidates; all.restore += r.restore; all.inputs += r.inputs; all.ok = all.ok && r.ok;
    }
    return all;
}

bool Measure(const std::string &packs, const std::string &path, unsigned threads, double seconds, std::uint32_t maximum,
             std::uint32_t candidateTicks, char only) {
    std::ifstream in(path, std::ios::binary);
    const std::vector<char> raw((std::istreambuf_iterator<char>(in)), {});
    const auto slash = path.find_last_of("/\\");
    const std::string name = slash == std::string::npos ? path : path.substr(slash + 1u);
    auto source = OpenInstalledPackDirectory(packs);
    if (!source) return Stop("the Packs folder does not open");
    PhysicsSandboxOptions options;
    options.backend = SimulationBackend::OptimizedCpu;
    auto made = CreatePhysicsSandbox(std::move(source).Value(), options);
    if (!made) return Stop("no sandbox");
    PhysicsSandbox box = std::move(made).Value();
    const auto loaded = box.LoadReplay({reinterpret_cast<const std::byte *>(raw.data()), raw.size()}, ReplayIdentity{name});
    if (!loaded) { std::printf("%s\tdoes not load: %s\n", name.c_str(), loaded.Error().diagnostic.c_str()); return false; }
    const std::uint32_t horizonMs = std::uint32_t(loaded.Value().durationMs);
    const std::uint32_t total = std::min(maximum, horizonMs / 10u);
    if (total < candidateTicks + 400u) { std::printf("%s\ttoo short\n", name.c_str()); return false; }
    const auto start = box.CaptureState();
    if (!start) return Stop("no state");

    double pass[2] = {1e300, 1e300};
    for (int mode = 0; mode < 2; ++mode) {
        if (only && only != char('0' + mode)) continue;
        const std::uint32_t call = mode == 0 ? 100u : 1u;
        const auto until = Clock::now() + std::chrono::duration<double>(seconds);
        do {
            if (!box.RestoreState(start.Value())) return Stop("no way back");
            const auto t0 = Clock::now();
            for (std::uint32_t at = 0u; at < total;) {
                const std::uint32_t n = std::min(call, total - at);
                if (!box.AdvanceTicks(n)) return Stop("a tick failed");
                at += n;
            }
            pass[mode] = std::min(pass[mode], Seconds(t0, Clock::now()) * 1e9 / total);
        } while (Clock::now() < until);
    }
    if (only == '0' || only == '1') { std::printf("%s\t%.1f\n", name.c_str(), pass[only - '0']); return true; }

    if (!box.RestoreState(start.Value())) return Stop("no way back");
    std::vector<Branch> branches;
    for (std::uint32_t at = 0u, step = std::max(100u, (total - candidateTicks - 300u) / 24u); at + step + candidateTicks + 20u < total;) {
        if (!box.AdvanceTicks(step)) return Stop("a tick failed");
        at += step;
        auto state = box.CaptureState();
        if (!state) return Stop("no state");
        branches.push_back({at, std::move(state).Value()});
    }
    if (branches.empty()) return Stop("no branches");
    std::vector<PhysicsSandbox> one, many;
    for (unsigned i = 0u; i < std::max(1u, threads); ++i) {
        auto copy = ClonePhysicsSandbox(box);
        if (!copy) return Stop("no clone");
        (i == 0u ? one : many).push_back(std::move(copy).Value());
    }
    if (threads > 0u) {
        auto copy = ClonePhysicsSandbox(box);
        if (!copy) return Stop("no clone");
        many.push_back(std::move(copy).Value());
    }
    const std::uint64_t count = 4u * branches.size();   // every pass does the same work
    double best1 = 0.0, bestN = 0.0;
    std::uint64_t check = 0u;
    bool same = true;
    for (int mode = 0; mode < 2; ++mode) {
        const auto until = Clock::now() + std::chrono::duration<double>(seconds);
        do {
            const std::uint64_t work = count * (mode == 0 ? 1u : many.size());
            const Result r = Search(mode == 0 ? one : many, branches, candidateTicks, horizonMs, work, false);
            if (!r.ok) return Stop("a candidate failed");
            (mode == 0 ? best1 : bestN) = std::max(mode == 0 ? best1 : bestN, double(r.ticks) / r.seconds);
            if (mode == 0) { same = same && (check == 0u || check == r.sum); check = r.sum; }
        } while (Clock::now() < until);
    }
    const Result again = Search(many, branches, candidateTicks, horizonMs, count, false);
    same = same && again.ok && again.sum == check;
    const Result setup = Search(one, branches, candidateTicks, horizonMs, count, true);
    std::printf("%s\t%u\t%.1f\t%.1f\t%.0f\t%.0f\t%.2f\t%.2f\t%016llx%s\n", name.c_str(), total, pass[0], pass[1], best1, bestN,
                setup.restore * 1e6 / double(setup.candidates), setup.inputs * 1e6 / double(setup.candidates), static_cast<unsigned long long>(check), same ? "" : "\tNOT THE SAME");
    std::fflush(stdout);
    return same;
}
}  // namespace

int main(int argc, char **argv) {
    unsigned threads = std::max(1u, std::thread::hardware_concurrency());
    double seconds = 1.0;
    std::uint32_t ticks = 6000u, candidateTicks = 100u;
    char only = 0;   // -m 0: 100 ticks per call alone; 1: one tick per call alone; 2: the search alone (for a profiler)
    std::string packs;
    std::vector<std::string> replays;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a.size() == 2u && a[0] == '-' && i + 1 < argc) {
            const char *v = argv[++i];
            if (a[1] == 't') threads = unsigned(std::max(1, std::atoi(v)));
            else if (a[1] == 's') seconds = std::atof(v);
            else if (a[1] == 'n') ticks = std::uint32_t(std::atoi(v));
            else if (a[1] == 'm') only = v[0];
            else if (a[1] == 'w') candidateTicks = std::uint32_t(std::max(1, std::atoi(v)));
        } else if (packs.empty()) packs = a;
        else replays.push_back(a);
    }
    if (replays.empty()) {
        std::fprintf(stderr, "usage: forevervalidator-search-bench PACKS [-t THREADS] [-s SECONDS] [-n TICKS] [-w CANDIDATE_TICKS] REPLAY...\n");
        return 2;
    }
    const char *set = std::getenv("FOREVERVALIDATOR_CPU");
    std::printf("# threads %u, %u ticks per candidate, FOREVERVALIDATOR_CPU %s\n", threads, candidateTicks, set ? set : "not set");
    std::printf("# replay\tticks\tcall100 ns\tcall1 ns\tsearch1 ticks/s\tsearch%u ticks/s\trestore us\tinputs us\tcheck\n", threads);
    bool ok = true;
    for (const std::string &path : replays) ok = Measure(packs, path, threads, seconds, ticks, candidateTicks, only) && ok;
    return ok ? 0 : 1;
}

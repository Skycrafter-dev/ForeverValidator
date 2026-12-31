// Generated from src/simulation/backends/cuda/core/core_way.h by tools/hipify_backend.py. Do not edit.
#include "hip/hip_runtime.h"
// Which way the cars of a search find their contacts: by the lists or by the map table (hip_core_map.cuh). Neither is the faster one everywhere
// (RTX 5060, attempts a second by the table against the lists: 1.54 at a finish of Stadium, 0.2 for a car with round wheels, 0.15 where the
// table is too small for the way), so it is measured: the search begins by the lists, and when it has run long enough to earn a table it goes both
// ways, one launch after the other, and stays with the table only if that is clearly faster. The results are the same either way.
// The processor's code alone; the results of the launches come from whoever has them (hip_search_executor.cu, LaunchCore).
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

namespace forevervalidator::simulation::hip {

class CoreWay {
public:
    // The table has to be so much faster to be taken; and so much to be kept, or it goes when it is not twice in a row.
    static constexpr double Worth = 1.02, Keeps = 1.0;
    // Milliseconds of launches before a table is made; before it is tried again (twice as long each time, up to Longest).
    static constexpr double First = 4000.0, Again = 60000.0, Longest = 960000.0;
    // A trial goes by rounds of so many launches of each way, turn about, and of an even number of batches, so that both see
    // the same places (or of a part of one batch, if it has more than LongBatch launches: neighbours are alike there). The table is slow at first, while its blocks
    // are still being made: a round in which it gained more than Rises on the best before it says nothing yet. From Rounds on the mean of the last two
    // decides, or where that is as near as Near to what decides, the last four of CloseRounds, and at MostRounds in any case; and a table with less than Hopeless of the lists' speed that hardly gains any more is given up in the second.
    static constexpr std::uint32_t Samples = 8u, Rounds = 4u, CloseRounds = 8u, MostRounds = 12u, MostBatches = 200u, CheckEvery = 16u, LongBatch = 40u;
    static constexpr double Rises = 1.04, Hopeless = 0.6, Near = 0.04;
    // The next trial comes no sooner than so many times what this one lost against the lists.
    static constexpr double Patience = 60.0;

    // A launch by the table that takes so long (its cars waited for a table that is made anew) ends the trial, or the table's time: the screen would stand still.
    static constexpr double TooLong = 100.0;

    explicit CoreWay(double first = First) : next_(first) {}

    // A batch begins.
    void Begin() {
        const std::lock_guard<std::mutex> lock(mutex_);
        ++batch_;
        index_ = 0u;
        if (phase_ != Phase::Trying) return;
        if (++trialBatches_ >= MostBatches) { ToLists(); return; }   // (batches too small to say anything)
        if (++roundBatches_ % 2u == 0u && Enough()) RoundOver();
    }
    // Whether there has to be a table for the launches that come.
    bool WantsTable() const { const std::lock_guard<std::mutex> lock(mutex_); return phase_ != Phase::Lists; }
    // The way of the next launch: by the table?
    bool Next() {
        const std::lock_guard<std::mutex> lock(mutex_);
        if (phase_ == Phase::Lists) return false;
        if (phase_ == Phase::Trying) return ((index_++ + batch_) & 1u) != 0u;
        return ++checked_ % CheckEvery != 0u;   // (cars may wait for the lists' way, too, where the table has nothing and never will)
    }
    // There is none to be had.
    void Without() {
        const std::lock_guard<std::mutex> lock(mutex_);
        if (phase_ != Phase::Lists) { gain_ = 0.0; ToLists(); }
    }
    // A launch is over. whole: it ran to its time limit, so that all of the card was busy.
    void Over(bool byTable, bool whole, double ticks, double milliseconds) {
        const std::lock_guard<std::mutex> lock(mutex_);
        if (!(milliseconds > 0.0)) return;
        spent_ += milliseconds;
        if (phase_ == Phase::Lists) {
            if (spent_ >= next_) { phase_ = Phase::Trying; trialBatches_ = 0u; rounds_.clear(); trial_ = trialTicks_ = listed_ = listedTicks_ = 0.0; Forget(); }
            return;
        }
        if (!whole || !(ticks > 0.0)) return;
        if (phase_ == Phase::Trying) {
            trial_ += milliseconds; trialTicks_ += ticks;
            if (!byTable) { listed_ += milliseconds; listedTicks_ += ticks; }
        }
        if (byTable && milliseconds > TooLong) { gain_ = 0.0; ToLists(); return; }
        const std::uint32_t way = byTable ? 1u : 0u;
        ticks_[way] += ticks; milliseconds_[way] += milliseconds; ++launches_[way];
        if (Enough() && (phase_ == Phase::Table || index_ > LongBatch)) RoundOver();
    }
    // For measurements.
    const char *Name() const { const std::lock_guard<std::mutex> lock(mutex_); return phase_ == Phase::Lists ? "lists" : phase_ == Phase::Trying ? "trying" : "table"; }
    double Gain() const { const std::lock_guard<std::mutex> lock(mutex_); return gain_; }   // (the table's rate against the lists' at the last decision, 0: none yet)
    std::vector<double> Trial() const { const std::lock_guard<std::mutex> lock(mutex_); return rounds_; }   // (the same in each round of the last trial)

    // The way of all searches of one kind: a promoted best's session knows what the ones before it have found out.
    struct Key {
        std::array<std::uint64_t, 6> its{};
        bool operator==(const Key &other) const { return its == other.its; }
    };
    static std::shared_ptr<CoreWay> Of(const Key &key) {
        static std::mutex mutex;
        static std::vector<std::pair<Key, std::shared_ptr<CoreWay>>> all;
        const std::lock_guard<std::mutex> lock(mutex);
        const auto found = std::find_if(all.begin(), all.end(), [&](const auto &one) { return one.first == key; });
        std::pair<Key, std::shared_ptr<CoreWay>> its = found != all.end() ? *found : std::make_pair(key, std::make_shared<CoreWay>(Said()));
        if (found != all.end()) all.erase(found);
        else if (all.size() >= 16u) all.erase(all.begin());   // (the one that was asked for the longest ago)
        all.push_back(its);
        return its.second;
    }

private:
    enum class Phase { Lists, Trying, Table };
    // (for tests: milliseconds of launches before the table is tried)
    static double Said() { const char *const said = std::getenv("FOREVERVALIDATOR_CORE_MAP_AFTER"); return said != nullptr ? std::atof(said) : First; }
    double Rate(std::uint32_t way) const { return milliseconds_[way] > 0.0 ? ticks_[way] / milliseconds_[way] : 0.0; }
    void Forget() { for (std::uint32_t way = 0u; way < 2u; ++way) { ticks_[way] = milliseconds_[way] = 0.0; launches_[way] = 0u; } roundBatches_ = 0u; }
    bool Enough() const { return launches_[0] >= Samples && launches_[1] >= Samples; }
    void RoundOver() {
        const double ratio = Rate(1u) / Rate(0u);
        Forget();   // (what was long ago says little of now)
        if (phase_ == Phase::Table) {
            low_ = ratio < Keeps ? low_ + 1u : 0u;
            if (low_ >= 2u) { gain_ = ratio; ToLists(); }
            return;
        }
        double best = 0.0;
        for (const double one : rounds_) best = std::max(best, one);
        const bool rises = ratio > Rises * best;
        rounds_.push_back(ratio);
        const std::size_t count = rounds_.size();
        if (count >= 2u && ratio < Hopeless && ratio < 1.25 * best) { gain_ = ratio; ToLists(); return; }
        if (count < Rounds || (rises && count < MostRounds)) return;
        const std::size_t last = count >= CloseRounds ? 4u : 2u;
        double sum = 0.0;
        for (std::size_t i = count - last; i < count; ++i) sum += rounds_[i];
        const double mean = sum / static_cast<double>(last);
        if (count < CloseRounds && mean > Worth - Near && mean < Worth + Near) return;
        gain_ = mean;
        if (gain_ >= Worth) { phase_ = Phase::Table; low_ = 0u; }
        else ToLists();
    }
    void ToLists() {
        const double lost = phase_ == Phase::Trying && listedTicks_ > 0.0 ? trial_ - trialTicks_ * listed_ / listedTicks_ : 0.0;
        phase_ = Phase::Lists;
        next_ = spent_ + std::max(wait_, Patience * lost);
        wait_ = std::min(2.0 * wait_, Longest);
        Forget();
    }

    mutable std::mutex mutex_;
    Phase phase_ = Phase::Lists;
    double spent_ = 0.0, next_, wait_ = Again, gain_ = 0.0;
    double ticks_[2] = {}, milliseconds_[2] = {};
    double trial_ = 0.0, trialTicks_ = 0.0, listed_ = 0.0, listedTicks_ = 0.0;   // (milliseconds and ticks of the trial at hand: all, and by the lists)
    std::vector<double> rounds_;
    std::uint32_t low_ = 0u;   // rounds in a row in which the table was not worth it
    std::uint32_t launches_[2] = {}, batch_ = 0u, index_ = 0u, trialBatches_ = 0u, roundBatches_ = 0u, checked_ = 0u;
};

}  // namespace forevervalidator::simulation::hip

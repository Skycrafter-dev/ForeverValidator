// Generated from src/simulation/backends/cuda/core/core_way.h by tools/hipify_backend.py. Do not edit.
#include "hip/hip_runtime.h"
// Which way the cars of a search find their contacts: by the lists or by the map table (hip_core_map.cuh). Neither is the faster one everywhere
// (RTX 5060, attempts a second by the table against the lists: 1.54 at a finish of Stadium, 0.2 for a car with round wheels, 0.15 where the
// table is too small for the way), so it is measured: the search begins by the lists, and when it has run long enough to earn a table it goes both
// ways, one launch after the other, and stays with the table only if that is clearly faster. The results are the same either way.
// Where the table is expected to win (AMD: 1.13 to 1.55 on all maps but the large ones) the search begins by the table, and a short trial within
// two batches says whether it stays: the long one took 22 of 31 batches of a search of 10 s.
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
    static constexpr std::uint32_t Samples = 8u, Rounds = 4u, CloseRounds = 8u, MostRounds = 12u, MostBatches = 200u, CheckEvery = 16u, CrowdedFirst = 8u, CrowdedCheck = 32u, LongBatch = 40u;
    static constexpr double Rises = 1.04, Hopeless = 0.6, Near = 0.04;
    // The next trial comes no sooner than so many times what this one lost against the lists.
    static constexpr double Patience = 60.0;

    // A launch by the table that takes so long (its cars waited for a table that is made anew) ends the trial, or the table's time: the screen would stand still.
    // Five times that on crowded ground: its blocks are made before a launch by up to four others of some 25 ms each, which count with it, and the lists are slower still.
    static constexpr double TooLong = 100.0;

    // Where the table is expected to win: milliseconds of launches before it is made; launches by the table while its blocks are being made, which say
    // nothing; the samples of a round, and with how little of the lists' speed one round is enough to give it up. With batches of one launch or two,
    // which never fill a round, the table stays after so many.
    static constexpr double Soon = 200.0, Lost = 0.4;
    static constexpr std::uint32_t ShortRounds = 4u;   // (on an RX 9070 XT Stadium's first rounds said 0.86 and 0.83, or 0.65 and 1.1, and the later ones 1.15 to 1.2)
    static constexpr std::uint32_t Warm = 8u, FewSamples = 4u, FewBatches = 24u;

    explicit CoreWay(double first = First, bool likely = false) : next_(likely ? std::min(first, Soon) : first), likely_(likely) {}

    // A batch begins.
    void Begin() {
        const std::lock_guard<std::mutex> lock(mutex_);
        ++batch_;
        index_ = 0u;
        if (phase_ != Phase::Trying) return;
        ++trialBatches_;
        if (likely_ && trialBatches_ >= FewBatches && rounds_.empty()) { phase_ = Phase::Table; low_ = 0u; Forget(); return; }
        if (trialBatches_ >= MostBatches) { ToLists(); return; }   // (batches too small to say anything)
        if (++roundBatches_ % 2u == 0u && Enough()) RoundOver();
    }
    // Whether nobody has looked yet at the ground that the search goes over (Crowded); asked once.
    bool IsNew() { const std::lock_guard<std::mutex> lock(mutex_); return !std::exchange(looked_, true); }
    // The run goes over ground of so many small triangles that the lists are many times slower: by the table at once, and only one launch in CrowdedFirst by the lists until a round has shown that the
    // table is faster, in CrowdedCheck from then on: there is ground so crowded that the table refuses it, and every car waits for the lists. (RTX 5060, a map with up to 14,000
    // triangles within reach: a plain search had gone 4 s by the lists before the table was made, and then every other launch for the trial.)
    void Crowded() {
        const std::lock_guard<std::mutex> lock(mutex_);
        if (phase_ != Phase::Lists || gain_ != 0.0) return;
        phase_ = Phase::Table; crowded_ = true; proven_ = stood_ = false; before_ = 0.0; low_ = 0u; Forget();
    }
    // (the last attempts of a batch, which go by the lists elsewhere, then go by the table too; one launch in four is for those that wait for the lists)
    bool LastByTable() { const std::lock_guard<std::mutex> lock(mutex_); return crowded_ && phase_ == Phase::Table && ++last_ % 4u != 0u; }
    // Whether there has to be a table for the launches that come.
    bool WantsTable() const { const std::lock_guard<std::mutex> lock(mutex_); return phase_ != Phase::Lists; }
    // The way of the next launch: by the table?
    bool Next() {
        const std::lock_guard<std::mutex> lock(mutex_);
        if (phase_ == Phase::Lists) return false;
        if (phase_ == Phase::Trying && likely_) {   // (lists, table, table, lists: a batch's launches get slower or faster on the way, both see as much of that; the next batch the other way round)
            if (warm_ < Warm) return true;
            return ((index_++ + 1u + 2u * (batch_ & 1u)) & 2u) != 0u;
        }
        if (phase_ == Phase::Trying) return ((index_++ + batch_) & 1u) != 0u;
        if (std::exchange(stood_, false)) return false;   // (they all wait for the lists)
        return ++checked_ % (!crowded_ ? CheckEvery : proven_ ? CrowdedCheck : CrowdedFirst) != 0u;   // (cars may wait for the lists' way, too, where the table has nothing and never will)
    }
    // There is none to be had.
    void Without() {
        const std::lock_guard<std::mutex> lock(mutex_);
        if (phase_ != Phase::Lists) { gain_ = 0.0; ToLists(); }
    }
    // A launch is over. whole: it ran to its time limit, so that all of the card was busy. making: blocks that cars had asked for were being made, and the cars waited for these.
    void Over(bool byTable, bool whole, double ticks, double milliseconds, bool making = false) {
        const std::lock_guard<std::mutex> lock(mutex_);
        if (!(milliseconds > 0.0)) return;
        spent_ += milliseconds;
        if (phase_ == Phase::Lists) {
            if (spent_ >= next_) { phase_ = Phase::Trying; trialBatches_ = warm_ = 0u; rounds_.clear(); trial_ = trialTicks_ = listed_ = listedTicks_ = 0.0; Forget(); }
            return;
        }
        const bool stood = crowded_ && byTable && !making && !(ticks > 0.0);   // (no car got on)
        if (!stood && (!whole || !(ticks > 0.0))) return;
        stood_ = stood;
        if (phase_ == Phase::Trying) {
            trial_ += milliseconds; trialTicks_ += ticks;
            if (!byTable) { listed_ += milliseconds; listedTicks_ += ticks; }
        }
        if (byTable && milliseconds > (crowded_ ? 5.0 : 1.0) * TooLong) { gain_ = 0.0; ToLists(); return; }
        if (phase_ == Phase::Trying && likely_ && warm_ < Warm) { warm_ += byTable ? 1u : 0u; return; }
        const std::uint32_t way = byTable ? 1u : 0u;
        ticks_[way] += ticks; milliseconds_[way] += milliseconds; ++launches_[way];
        if (Enough() && (phase_ == Phase::Table || likely_ || index_ > LongBatch)) RoundOver();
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
    // likely: the table is expected to win. For a search as another one but for the number of its cars (the last of the key: the batches grow while
    // their size is chosen) what that one has found out is what is expected.
    static std::shared_ptr<CoreWay> Of(const Key &key, bool likely = false) {
        static std::mutex mutex;
        static std::vector<std::pair<Key, std::shared_ptr<CoreWay>>> all;
        const std::lock_guard<std::mutex> lock(mutex);
        const auto found = std::find_if(all.begin(), all.end(), [&](const auto &one) { return one.first == key; });
        bool slower = false;
        for (const auto &one : all) {
            if (!std::equal(key.its.begin(), key.its.end() - 1, one.first.its.begin())) continue;
            const double gain = one.second->Gain();
            if (gain > 0.0) { likely = gain >= Worth; slower = gain < Worth; }
        }
        std::pair<Key, std::shared_ptr<CoreWay>> its = found != all.end() ? *found : std::make_pair(key, std::make_shared<CoreWay>(Said(), likely && std::getenv("FOREVERVALIDATOR_CORE_MAP_AFTER") == nullptr));
        if (found == all.end()) its.second->looked_ = slower;   // (its ground may be crowded: the table is no better for that)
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
    bool Enough() const { const std::uint32_t least = (likely_ && phase_ == Phase::Trying) || (crowded_ && !proven_) ? FewSamples : Samples; return launches_[0] >= least && launches_[1] >= least; }
    void RoundOver() {
        const double ratio = Rate(1u) / Rate(0u);
        Forget();   // (what was long ago says little of now)
        if (phase_ == Phase::Table) {
            const bool comes = crowded_ && !proven_ && ratio > Rises * before_;   // (its blocks are still being made)
            before_ = ratio; proven_ = proven_ || ratio >= Keeps;
            low_ = ratio < Keeps && !comes ? low_ + 1u : 0u;
            if (low_ >= 2u) { gain_ = std::max(ratio, 0.01); ToLists(); }
            return;
        }
        double best = 0.0;
        for (const double one : rounds_) best = std::max(best, one);
        const bool rises = ratio > Rises * best;
        rounds_.push_back(ratio);
        const std::size_t count = rounds_.size();
        if (likely_) {   // (one round, and more where that spoke against the table: its first launches, with blocks that are still being made, look slow)
            const double now = count == 1u || rises ? ratio : 0.5 * (ratio + rounds_[count - 2u]);
            if (now >= (count == 1u ? Worth : Keeps)) { gain_ = now; phase_ = Phase::Table; low_ = 0u; }
            else if (ratio < Lost || (count >= ShortRounds && !(rises && count < 2u * ShortRounds))) { gain_ = now; ToLists(); }
            return;
        }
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
        likely_ = crowded_ = stood_ = false;   // (the next trial is a long one)
        Forget();
    }

    mutable std::mutex mutex_;
    Phase phase_ = Phase::Lists;
    double spent_ = 0.0, next_, wait_ = Again, gain_ = 0.0;
    double ticks_[2] = {}, milliseconds_[2] = {};
    double trial_ = 0.0, trialTicks_ = 0.0, listed_ = 0.0, listedTicks_ = 0.0;   // (milliseconds and ticks of the trial at hand: all, and by the lists)
    std::vector<double> rounds_;
    bool looked_ = false, crowded_ = false, proven_ = false, stood_ = false;   // (Crowded; a round has shown the table to be faster there; no car got on in the last launch)
    double before_ = 0.0;                                      // (the round before)
    std::uint32_t last_ = 0u;                 // (LastByTable)
    bool likely_ = false;      // the short trial
    std::uint32_t warm_ = 0u;  // its first launches by the table that are over
    std::uint32_t low_ = 0u;   // rounds in a row in which the table was not worth it
    std::uint32_t launches_[2] = {}, batch_ = 0u, index_ = 0u, trialBatches_ = 0u, roundBatches_ = 0u, checked_ = 0u;
};

}  // namespace forevervalidator::simulation::hip

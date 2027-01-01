// Generated from src/simulation/backends/cuda/core/cuda_core_map.cuh by tools/hipify_backend.py. Do not edit.
#include "hip/hip_runtime.h"
// The map table of a card, a map and a car (core/near_scene.h, MapTable): its memory, which blocks of the map are in it, and that it stays when a session goes. Part of hip_search_executor.cu, inside its nameless namespace.
// A block is made when a car has asked for it: the cars leave its place in 'wanted', the host reads that after the launch and fills the block before a later one. Meanwhile that car goes the way through the lists, so no result
// depends on what the table holds. All of it is in the stream of the launches: no core kernel runs while a block is made.
inline void MixCore(std::uint64_t (&hash)[2], const void *data, std::size_t bytes) {
    const auto *at = static_cast<const std::byte *>(data);
    while (bytes != 0u) {
        std::uint64_t word = 0u; const std::size_t n = std::min<std::size_t>(bytes, 8u); std::memcpy(&word, at, n); at += n; bytes -= n;
        hash[0] = (hash[0] ^ word) * 0xff51afd7ed558ccdull; hash[0] ^= hash[0] >> 32u; hash[1] = (hash[1] + word + 1u) * 0xd6e8feb86659fd93ull; hash[1] ^= hash[1] >> 29u;
    }
}
// The core's scene of a map (MakeScene), and the map as the card has it: the last one is kept, a promoted best's session needs the same. The header tells them apart: it has a hash of all that the sections hold
// (nothing moves in the core's maps). The whole of it back from the card and hashed anew was most of what a session's making took.
struct CoreScene {
    HipPackedSceneHeader head{}; std::vector<std::uint64_t> scene; std::uint64_t hash[2] = {}; nearlist::Built built; bool skewed = false;
    // copy(words): all of it from the card, false if that failed (none, then).
    template <typename Copy>
    static std::shared_ptr<const CoreScene> Of(const HipPackedSceneHeader &head, Copy &&copy) {
        static std::mutex mutex; static std::shared_ptr<const CoreScene> last;
        {
            const std::lock_guard<std::mutex> lock(mutex);
            if (last != nullptr && std::memcmp(&last->head, &head, sizeof head) == 0) return last;
        }
        const auto made = std::make_shared<CoreScene>();
        made->head = head; made->scene.resize((head.totalSize + 7u) / 8u);
        if (!copy(made->scene)) return nullptr;
        MixCore(made->hash, made->scene.data(), made->scene.size() * sizeof(made->scene[0])); made->built = nearlist::MakeScene(made->scene.data(), &made->skewed);
        const std::lock_guard<std::mutex> lock(mutex);
        last = made;
        return made;
    }
};
class CoreMap {
public:
    static constexpr std::uint32_t Batch = 256u, LeastBatch = 16u, Polls = 3u, FirstRoom = 1024u;
    static constexpr std::size_t CandidateWords = std::size_t{1} << 20;   // of a filling
    static constexpr std::size_t MostBytes = std::size_t{768} << 20, MostPlaces = std::size_t{1} << 24;
    static constexpr double PieceBytes = 400.0;   // (of a piece in all that is made of it at the beginning: 'fixed'; 386 on a map with 829,011 of them, and with more the table did not come up beside 5.4 GB free)

    // The most memory that a table may take on a card with so much free. (Half of it and not an eighth: a table of a whole race, made anew three times in a batch and four times slower than none.)
    static std::size_t Limit(std::size_t available) { return std::min(static_cast<std::size_t>(Said("FOREVERVALIDATOR_CORE_MAP_MB", MostBytes >> 20) * 1048576.0), CardFreeMemory(available) / 8u); }

    // path: where the run at hand goes, or only where the attempts begin; the table is for what is round it.
    bool Make(const void *scene, const nearlist::Built &near, const nearlist::Car &car, const std::vector<GmVec3> &path) {
        std::size_t available = 0u, total = 0u;
        if (hipMemGetInfo(&available, &total) != hipSuccess || path.empty()) return false;
        limit = Limit(available);
        // All of the map, or as wide a part of it round the run as takes no more than a third of the memory. Where even 64 m round it are too much, up to three fifths, or four, and fewer metres: one map has a
        // million triangles within 16 m of its run, and by the lists its cars went 12 times slower than elsewhere.
        const nearlist::MapAround around(scene, near);
        const double most = path.size() > 1u ? Said("FOREVERVALIDATOR_CORE_MAP_ASIDE", 1.0e6) : 600.0; double region[6]; bool found = false;
        struct Part { double aside, share; };
        for (const Part &part : {Part{1.0e6, 3.0}, Part{256.0, 3.0}, Part{128.0, 3.0}, Part{64.0, 3.0}, Part{64.0, 1.7}, Part{32.0, 1.7}, Part{16.0, 1.7}, Part{32.0, 1.25}, Part{16.0, 1.25}}) {
            const std::size_t its = around.Region(path, std::min(part.aside, most), region); double all = 1.0; bool sane = true;
            for (int a = 0; a < 3; ++a) { sane = sane && region[a] >= -1.0e6 && region[3 + a] <= 1.0e6; all *= (region[3 + a] - region[a]) / nearlist::BlockSize; }
            if (sane && all <= double(MostPlaces) && all * 4.0 + double(its) * PieceBytes <= double(limit) / part.share) { found = true; break; }
        }
        if (!found) return false;
        plan.Prepare(scene, near, car, region);
        if (!plan.good || plan.pieces.empty() || plan.pieces.size() >= std::size_t{1} << 23) return false;
        const std::size_t count = plan.pieces.size(), places = Places();
        if (!pieces.Allocate(count) || !flat.Allocate(count + 1u) || !named.Allocate(2u * count + 2u) || !faces.Allocate(2u * count + 2u) || !bricks.Allocate(places) || !used.Allocate(2u) || !wanted.Allocate(1u + nearlist::WantedMost) || !slots.Allocate(std::size_t{1} << 17) ||
            !others.Allocate(std::size_t{Batch} * nearlist::CellsOfBlock) || !wantedNow.Allocate(Batch) || !candidatesNow.Allocate(CandidateWords)) return false;
        fixed = pieces.HeldBytes() + faces.HeldBytes() + flat.HeldBytes() + named.HeldBytes() + bricks.HeldBytes() + slots.HeldBytes() + others.HeldBytes() + candidatesNow.HeldBytes();
        if (!Enlarge(lists, std::size_t{FirstRoom} * 512u, 0u) || !Enlarge(bodyLists, std::size_t{FirstRoom} * 512u, 0u) || !Enlarge(boxes, bodyLists.Count(), 0u) || !Enlarge(wheelCells, std::size_t{FirstRoom} * nearlist::WheelCells, 0u) ||
            !Enlarge(bodyCells, std::size_t{FirstRoom} * nearlist::BodyCells, 0u)) return false;
        for (Poll &poll : polls) if (!poll.done.Valid() || !poll.words.Allocate(3u + nearlist::WantedMost)) return false;
        const std::vector<std::uint32_t> refused(2u * nearlist::WheelCells, nearlist::Refused);   // (the blocks 0 and 1; behind them the empty one and the rim's)
        Do(hipMemcpy(pieces.Get(), plan.pieces.data(), pieces.Bytes(), hipMemcpyHostToDevice)); Do(hipMemcpy(flat.Get(), plan.flat.data(), flat.Bytes(), hipMemcpyHostToDevice));
        Do(hipMemcpy(named.Get(), plan.names.data(), named.Bytes(), hipMemcpyHostToDevice));
        Do(hipMemcpy(wheelCells.Get(), refused.data(), 2u * nearlist::WheelCells * 4u, hipMemcpyHostToDevice)); Do(hipMemset(wheelCells.Get() + nearlist::EmptyBlock * nearlist::WheelCells, 0, nearlist::WheelCells * 4u));
        Do(hipMemcpy(wheelCells.Get() + nearlist::RimBlock * nearlist::WheelCells, refused.data(), nearlist::WheelCells * 4u, hipMemcpyHostToDevice));
        { std::vector<nearlist::BodyCell> none(nearlist::FirstBlock * nearlist::BodyCells, nearlist::BodyCell{{{0, 0, 0, 1}, {0, 0, 0, 1}}, nearlist::TooMany << 24u, 0u, {}}); for (std::size_t i = 0u; i < nearlist::BodyCells; ++i) none[nearlist::EmptyBlock * nearlist::BodyCells + i].all = 0u;
            Do(hipMemcpy(bodyCells.Get(), none.data(), none.size() * sizeof none[0], hipMemcpyHostToDevice)); }
        nobody = static_cast<std::uint32_t>(count);
        Do(hipMemcpy(faces.Get(), plan.faces.data(), faces.Bytes(), hipMemcpyHostToDevice));
        reached = plan.Reached(); plan.Rims(around.surfaces, reached);
        plan.pieces = {}; plan.flat = {}; plan.names = {}; plan.faces = {};
        plan.maker.pieces = {}; plan.maker.bricks = {};
        Clear();
        return error == hipSuccess;
    }

    // Whether it is for this run, too.
    bool Knows(const std::vector<GmVec3> &path) const {
        const nearlist::MapTable &t = plan.maker.table;
        for (const GmVec3 &at : path) for (int a = 0; a < 3; ++a) { const float v = a == 0 ? at.x : a == 1 ? at.y : at.z; if (!(v > t.origin[a] + 20.0f && v < t.origin[a] + nearlist::BlockSize * static_cast<float>(t.size[a]) - 20.0f)) return false; }
        return true;
    }
    // The blocks round such a run: before the first launch those that it goes through itself; the 'Rings' more to its sides, where the attempts have had time to leave it (one ring in two seconds), a part before every launch (Refill).
    // It may be thousands of blocks: the card is waited for after every fourth launch, some 28 ms of them, and 'cancelled' is asked then; true: that is all, the cars ask for the rest.
    template <typename Cancelled>
    bool Fill(const std::vector<GmVec3> &path, const Cancelled &cancelled) {
        run.clear();
        for (std::size_t i = 0u; i < path.size(); ++i) for (std::uint32_t between = 0u; between < 4u; ++between) {
            const GmVec3 &from = path[i], &to = path[std::min(i + 1u, path.size() - 1u)]; const float part = 0.25f * static_cast<float>(between);
            run.push_back({from.x + (to.x - from.x) * part, from.y + (to.y - from.y) * part, from.z + (to.z - from.z) * part});
            if (i + 1u == path.size()) break;
        }
        pause = [&] { Do(hipDeviceSynchronize()); return error != hipSuccess || static_cast<bool>(cancelled()); };
        FillRun();
        pause = nullptr;
        return error == hipSuccess;
    }
    // Another session has it now.
    bool Begin() {
        pending.clear(); pendingAt = 0u;
        for (Poll &poll : polls) poll.waits = false;
        Do(hipMemset(wanted.Get(), 0, sizeof(std::uint32_t)));
        asked = renewals = launches = renewedAt = 0u; exhausted = false;
        behind = false;
        if (full || again) { rest.clear(); restAt = 0u; Clear(); } else Forget();   // (asked for by the last session, and nobody answered)
        return error == hipSuccess;
    }

    // How it is filled (for measurements: other numbers).
    static double Said(const char *name, double usual) { const char *const said = std::getenv(name); return said != nullptr ? std::atof(said) : usual; }
    static double Ahead() { static const double metres = Said("FOREVERVALIDATOR_CORE_MAP_AHEAD", 16.0); return metres; }
    // So many blocks asked for in one launch: the next one goes by the lists, and no car waits in it.
    static std::uint32_t Behind() { static const std::uint32_t blocks = static_cast<std::uint32_t>(Said("FOREVERVALIDATOR_CORE_MAP_BEHIND", 1.0e9)); return blocks; }
    // So few attempts left: the lists. The last ones are those that have gone far off, where every few metres a block is missing, and nothing else goes on while they wait.
    static std::uint32_t Least() { static const std::uint32_t attempts = static_cast<std::uint32_t>(Said("FOREVERVALIDATOR_CORE_MAP_LEAST", 2048.0)); return attempts; }
    // Whether blocks that cars asked for were being made before this launch, or still are.
    bool Making() const { return answered || !pending.empty(); }
    bool ByLists() { return std::exchange(behind, false); }
    std::uint32_t Waits() const { return waits; }
    static double Rings() { static const double rings = Said("FOREVERVALIDATOR_CORE_MAP_RINGS", 1.0); return rings; }

    // Before a launch: the blocks that cars asked for in the ones that are over. False: something failed, the table is not to be used any more.
    bool Fill() {
        answered = false;
        for (std::uint32_t k = 0u; k < Polls; ++k) {
            Poll &poll = polls[(nextPoll + k) % Polls];
            if (!poll.waits || hipEventQuery(poll.done.Get()) != hipSuccess) continue;
            poll.waits = false;
            const std::uint32_t *const words = poll.words.Get(); const std::uint32_t count = words[0];
            ++launches;
            if (poll.cleared == cleared && poll.made > madeKnown) { usedNow[0] = words[1u + nearlist::WantedMost]; usedNow[1] = words[2u + nearlist::WantedMost]; madeKnown = poll.made; again = again || Over(); }
            behind = behind || count >= Behind();
            if (count == 0u && !again && (!full || exhausted)) continue;   // (full: what is asked for already may never come, nobody asks again)
            const std::vector<std::uint32_t> now = AndAhead(words + 1u, std::min(count, nearlist::WantedMost));
            asked += std::min(count, nearlist::WantedMost);
            pending.insert(pending.end(), now.begin(), now.end());
            if (!answered) Answer();
            // No room for more: what is there now may be of places that nobody goes to any more. All goes out, and what the run and the cars at hand want comes in again.
            // Should that be too much as well, it happens again after a few launches: then this search is none for the table.
            if (again && !full) {   // (more than was guessed)
                const std::size_t more[2] = {usedNow[0] + usedNow[0] / 4u, 8u * (std::size_t{usedNow[1]} + usedNow[1] / 4u)};
                full = !Room(lists, more[0], 0u, MostNames) || !Room(bodyLists, more[1], 0u, MostEntries) || !Room(boxes, bodyLists.Count(), 0u, MostEntries);
                if (!full) Renew(now);
            }
            if (full && !exhausted) {
                exhausted = renewals != 0u && launches - renewedAt < 16u; renewedAt = launches; ++renewals;
                if (!exhausted) Renew(now); else { pending.clear(); rest.clear(); pendingAt = restAt = 0u; }
            } else if (count > nearlist::WantedMost) Forget();
        }
        if (!answered && !pending.empty() && !full && !again) Answer();
        if (!rest.empty() && pending.empty() && !full && !again) Refill();
        return error == hipSuccess;
    }
    // After one: what was asked for comes to the host.
    void Ask() {
        Poll &poll = polls[nextPoll];
        if (exhausted || poll.waits) return;
        Do(hipMemcpyAsync(poll.words.Get(), wanted.Get(), (1u + nearlist::WantedMost) * sizeof(std::uint32_t), hipMemcpyDeviceToHost));
        Do(hipMemcpyAsync(poll.words.Get() + 1u + nearlist::WantedMost, used.Get(), sizeof usedNow, hipMemcpyDeviceToHost)); poll.made = made; poll.cleared = cleared;
        Do(hipMemsetAsync(wanted.Get(), 0, sizeof(std::uint32_t)));
        Do(hipEventRecord(poll.done.Get()));
        poll.waits = true; nextPoll = (nextPoll + 1u) % Polls;
    }

    nearlist::MapTable Table() const {
        nearlist::MapTable t = plan.maker.table;
        if (exhausted) { t.bricks = nullptr; return t; }   // (there is none for this launch: the way through the lists)
        t.bricks = bricks.Get(); t.wanted = wanted.Get(); t.wheelCells = wheelCells.Get(); t.bodyCells = bodyCells.Get(); t.named = named.Get(); t.faces = faces.Get(); t.pieces = flat.Get(); t.lists = lists.Get(); t.bodyLists = bodyLists.Get(); t.boxes = boxes.Get();
        return t;
    }
    std::uint32_t Blocks() const { return made - nearlist::FirstBlock; }
    std::uint32_t Empty() const { return empty; }
    std::uint32_t Entries() const { return usedNow[0]; }
    std::uint32_t BodyEntries() const { return 8u * usedNow[1]; }
    std::size_t Bytes() const { return fixed + lists.HeldBytes() + bodyLists.HeldBytes() + boxes.HeldBytes() + wheelCells.HeldBytes() + bodyCells.HeldBytes(); }
    double Milliseconds() const { return milliseconds; }
    double LongestFilling() const { return longestFilling; }   // (of those that were measured)
    bool Full() const { return full; }
    // (it was full again soon after it had been made anew)
    bool Exhausted() const { return exhausted; }
    std::uint32_t Asked() const { return asked; }       // blocks that cars had to ask for
    std::uint32_t Renewals() const { return renewals; }
    std::array<double, 4> Parts() const { return {fixed / 1048576.0, (wheelCells.HeldBytes() + bodyCells.HeldBytes()) / 1048576.0, lists.HeldBytes() / 1048576.0, (bodyLists.HeldBytes() + boxes.HeldBytes()) / 1048576.0}; }

private:
    struct Poll { PinnedWords words; Event done; bool waits = false; std::uint32_t made = 0u, cleared = 0u; };   // (words: as 'wanted', and 'used' behind them; made, cleared: of how many blocks that is, and of which table)

    nearlist::MapFillPlan plan;
    std::size_t limit = 0u, fixed = 0u;
    DeviceAllocation<nearlist::FillPiece> pieces;
    DeviceAllocation<nearlist::FlatPiece> flat;
    DeviceAllocation<nearlist::Named> named;
    DeviceAllocation<nearlist::MapFace> faces;
    DeviceAllocation<std::uint32_t> bricks, wanted, wheelCells, lists, bodyLists, used, candidatesNow;
    DeviceAllocation<nearlist::PieceBox> boxes;
    DeviceAllocation<nearlist::BodyCell> bodyCells;
    DeviceAllocation<nearlist::FillSlot> slots;
    DeviceAllocation<std::uint64_t> others;
    DeviceAllocation<nearlist::FillWanted> wantedNow;
    std::array<Poll, Polls> polls;
    std::uint32_t nextPoll = 0u, made = nearlist::FirstBlock, empty = 0u, crowds = 0u, nobody = 0u, usedNow[2] = {};
    std::vector<bool> there, reached;
    std::vector<GmVec3> run;   // the baseline's places, close to each other
    std::vector<std::uint32_t> rest; std::size_t restAt = 0u;   // blocks round the run that a table made anew in a batch does not have yet (Refill)
    std::vector<std::uint32_t> pending; std::size_t pendingAt = 0u;   // asked for by cars, and not made yet (Answer)
    bool full = false, exhausted = false, answered = false;   // answered: before this launch
    bool behind = false;
    std::function<bool()> pause;   // (Fill of a run)
    std::uint32_t cleared = 0u;
    std::uint32_t asked = 0u, renewals = 0u, launches = 0u, renewedAt = 0u;
    hipError_t error = hipSuccess;
    double milliseconds = 0.0, longestFilling = 0.0;
    Event fillBegan, fillOver;   // (of one filling at a time: the ones that come while it is under way go unmeasured)
    bool fillMeasured = false;
    std::uint32_t atOnce = 64u, fillBlocks = 0u;   // blocks of a filling: so many that it takes the card about FillMilliseconds, whatever its speed and however full the blocks are; those of the one that is measured
    static constexpr double FillMilliseconds = 8.0;

    std::size_t Places() const { const auto &size = plan.maker.table.size; return std::size_t{size[0]} * size[1] * size[2]; }
    void Do(hipError_t now) { if (error == hipSuccess) error = now; }

    void Clear() {
        made = madeKnown = nearlist::FirstBlock; needed.clear(); empty = crowds = 0u; full = again = false; usedNow[0] = 4u; usedNow[1] = 0u; ++cleared; there.assign(Places(), false);
        std::vector<std::uint32_t> none(Places(), 0u);
        for (std::size_t at = 0u; at < none.size(); ++at) if (reached[at]) { if (plan.Rim(static_cast<std::uint32_t>(at))) none[at] = nearlist::RimBlock; } else { none[at] = nearlist::EmptyBlock; there[at] = true; ++empty; }   // (no car is to wait for these)
        Do(hipMemcpy(bricks.Get(), none.data(), bricks.Bytes(), hipMemcpyHostToDevice)); Do(hipMemcpy(used.Get(), usedNow, sizeof usedNow, hipMemcpyHostToDevice));
        const std::uint32_t four[4] = {nobody, nobody, nobody, nobody};   // (what an empty cell names)
        Do(hipMemcpy(lists.Get(), four, sizeof four, hipMemcpyHostToDevice)); Do(hipMemset(wanted.Get(), 0, sizeof(std::uint32_t)));
    }
    void Forget() { Do(LaunchMapForget(bricks.Get(), static_cast<std::uint32_t>(bricks.Count()))); }

    // More room, if the table may have it and the card gives it; what is there moves.
    template <typename T>
    bool Enlarge(DeviceAllocation<T> &memory, std::size_t count, std::size_t keeps) {
        if (Bytes() - memory.HeldBytes() + count * sizeof(T) > limit) return false;
        DeviceAllocation<T> larger;
        if (!larger.Allocate(count)) { static_cast<void>(hipGetLastError()); return false; }
        if (keeps != 0u) Do(hipMemcpy(larger.Get(), memory.Get(), std::min(keeps, memory.Count()) * sizeof(T), hipMemcpyDeviceToDevice));
        Do(hipDeviceSynchronize());   // (launches under way still read the old one)
        memory = std::move(larger);
        return true;
    }
    template <typename T>
    bool Room(DeviceAllocation<T> &memory, std::size_t count, std::size_t keeps, std::size_t most) {
        if (count <= memory.Count()) return true;
        return count <= most && (Enlarge(memory, std::min(most, std::max(count, memory.Count() + std::max(memory.Count() / 4u, std::size_t{FirstRoom} * 1024u / sizeof(T)))), keeps) || Enlarge(memory, count, keeps));
    }

    // The blocks round a place, 'rings' wide, to the end of a list.
    void Round(const GmVec3 &v, float rings, std::vector<std::uint32_t> &places) const {
        const nearlist::MapTable &t = plan.maker.table; const float its[3] = {v.x, v.y, v.z};
        std::uint32_t low[3], high[3];
        for (std::uint32_t a = 0u; a < 3u; ++a) {
            const float at = (its[a] - t.origin[a]) / nearlist::BlockSize, wide = 0.5f + (a == 1u ? std::min(rings, 1.0f) : rings), l = std::floor(at - wide), h = std::floor(at + wide);
            if (!(l > 0.0f) || !(h + 1.0f < static_cast<float>(t.size[a]))) return;
            low[a] = static_cast<std::uint32_t>(l); high[a] = static_cast<std::uint32_t>(h);
        }
        for (std::uint32_t z = low[2]; z <= high[2]; ++z) for (std::uint32_t y = low[1]; y <= high[1]; ++y) for (std::uint32_t x = low[0]; x <= high[0]; ++x) places.push_back(x + t.size[0] * (y + t.size[1] * z));
    }
    // The table anew, between two launches of a batch: what the cars at hand asked for first, and of the run's own blocks a part before every
    // launch ('Refill'), because all of them would hold the card for up to 0.3 s. Who comes to one that is not there yet asks for it.
    void Renew(const std::vector<std::uint32_t> &now) {
        const bool crowded = Crowded();
        Clear();
        pending = now; pendingAt = 0u;
        rest = RunPlaces(0.0f, crowded ? 0.0f : 3.0f); restAt = 0u;
        Answer();
    }
    // What cars asked for: four fillings before a launch, some 28 ms of the card, and the rest before the next ones (thousands of cars that
    // come to new ground together ask for so much that all of it took up to 0.8 s).
    void Answer() {
        answered = true;
        pendingAt += Fill(pending.data() + pendingAt, static_cast<std::uint32_t>(pending.size() - pendingAt), 4u * atOnce);
        if (pendingAt == pending.size()) { pending.clear(); pendingAt = 0u; }
    }
    // Two fillings, some 14 ms of the card.
    void Refill() {
        restAt += Fill(rest.data() + restAt, static_cast<std::uint32_t>(rest.size() - restAt), 2u * atOnce);
        if (restAt == rest.size()) { rest.clear(); restAt = 0u; }
    }
    // Most of the blocks are crowded: one takes the card some 10 ms, and the hundreds beside the run that hardly a car comes to would take it longer than the search takes. Those are made that cars ask for.
    bool Crowded() const { return 2u * crowds > made - nearlist::FirstBlock; }
    void FillRun() {
        rest.clear();
        const std::vector<std::uint32_t> places = RunPlaces(0.0f, 0.0f);
        if (!full) Fill(places.data(), static_cast<std::uint32_t>(places.size()));
        if (!Crowded()) rest = RunPlaces(1.0f, 3.0f);   // (a part before every launch: the first batch need not wait for them)
        restAt = 0u;
    }
    std::vector<std::uint32_t> RunPlaces(float from, float to) const {
        std::vector<std::uint32_t> places;
        for (const float rings : {0.0f, 1.0f, 2.0f, 3.0f}) {   // (what is nearest first)
            if (rings < from) continue;
            if (rings > std::min(to, static_cast<float>(Rings()))) break;
            for (std::size_t i = 0u; i < run.size(); ++i) if (rings == 0.0f || i > 32u * static_cast<std::size_t>(rings)) Round(run[i], rings, places);
        }
        return places;
    }
    // The blocks that cars ask for, and those as far beside the run for the next stretch of it: the attempts go about as the run does, and a car that stood at every block of four metres would get nowhere.
    std::vector<std::uint32_t> AndAhead(const std::uint32_t *places, std::uint32_t count) const {
        std::vector<std::uint32_t> all(places, places + count);
        if (run.size() < 2u || !(Ahead() > 0.0)) return all;
        const nearlist::MapTable &t = plan.maker.table;
        for (std::uint32_t i = 0u; i < count; ++i) {
            const std::uint32_t x = places[i] % t.size[0], y = places[i] / t.size[0] % t.size[1], z = places[i] / t.size[0] / t.size[1];
            const GmVec3 at{t.origin[0] + nearlist::BlockSize * (static_cast<float>(x) + 0.5f), t.origin[1] + nearlist::BlockSize * (static_cast<float>(y) + 0.5f), t.origin[2] + nearlist::BlockSize * (static_cast<float>(z) + 0.5f)};
            const auto far = [&](const GmVec3 &a, const GmVec3 &b) { const float dx = a.x - b.x, dy = a.y - b.y, dz = a.z - b.z; return dx * dx + dy * dy + dz * dz; };
            std::size_t next = 0u; float least = 1.0e30f;
            for (std::size_t k = 0u; k < run.size(); ++k) if (const float d = far(run[k], at); d < least) { least = d; next = k; }
            const GmVec3 aside{at.x - run[next].x, at.y - run[next].y, at.z - run[next].z};
            double gone = 0.0;
            for (std::size_t k = next + 1u; k < run.size() && gone < Ahead(); ++k) {
                gone += std::sqrt(static_cast<double>(far(run[k], run[k - 1u])));
                Round({run[k].x + aside.x, run[k].y + aside.y, run[k].z + aside.z}, -0.5f, all);
            }
        }
        return all;
    }

    // most: of so much load (a crowded block is as much as eight) no more places are begun. How many of them it has come to.
    std::uint32_t Fill(const std::uint32_t *places, std::uint32_t count, std::uint32_t most = ~0u) {
        const auto began = std::chrono::steady_clock::now();
        std::vector<nearlist::FillWanted> now; std::vector<std::uint32_t> candidates, own, crowd;
        std::uint32_t i = 0u, launched = 0u, load = 0u, all = 0u; bool enough = false;   // load: how many blocks that is, a crowded one for eight
        const auto launch = [&] { if (!now.empty()) { Launch(now, candidates, load); if (pause && ++launched % 4u == 0u) enough = pause(); } now.clear(); candidates.clear(); load = 0u; };
        for (; i < count && all < most && !full && !enough; ++i) {
            const std::uint32_t at = places[i];
            if (at >= there.size() || there[at] || plan.Rim(at)) continue;
            own.clear(); plan.Candidates(at, own);
            std::uint32_t its = static_cast<std::uint32_t>(own.size()), number = nearlist::EmptyBlock; const bool any = its != 0u;
            std::array<std::size_t, 2> needs = {Guess[0], Guess[1]};
            const bool crowded = its > nearlist::FewCandidates;
            if (crowded) {
                crowd.clear(); if (its <= nearlist::MostCandidates) plan.Crowd(at, own, crowd);
                if (crowd.empty() || crowd.size() > CandidateWords) { crowd.clear(); its = 0u; needs = {0u, 0u}; }   // (its cells say TooMany)
                else { const std::size_t names = crowd[nearlist::CoarseCells] - (nearlist::CoarseCells + 2u); needs = {4u * nearlist::WheelCells + NamesMore * names, crowd[nearlist::CoarseCells + 1u]}; }
                own.swap(crowd);
            }
            if (candidates.size() + own.size() > CandidateWords) launch();
            if (any) {
                if (!Room(wheelCells, std::size_t{made + 1u} * nearlist::WheelCells, std::size_t{made} * nearlist::WheelCells, SIZE_MAX) ||
                    !Room(bodyCells, wheelCells.Count() / nearlist::WheelCells * nearlist::BodyCells, std::size_t{made} * nearlist::BodyCells, SIZE_MAX)) { full = true; break; }
                number = made++;
                const std::array<std::size_t, 2> before = Needs(made - 1u); needed.push_back({before[0] + needs[0], before[1] + needs[1]});
            } else ++empty;
            there[at] = true;
            now.push_back({at, static_cast<std::uint32_t>(candidates.size()), its, number}); candidates.insert(candidates.end(), own.begin(), own.end());
            load += crowded ? 8u : 1u; all += crowded ? 8u : 1u; crowds += crowded ? 1u : 0u;
            if (load >= atOnce) launch();
        }
        launch();
        milliseconds += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - began).count();
        return i;
    }
    // Launched, and not waited for: the card goes on meanwhile, and what the lists have used is known a little later. So there has to be room for what blocks seldom need ('Guess' for each of which nothing is known yet);
    // where the memory doesn't give that, the exact number is asked for and waited for. If blocks need more all the same, their cells say TooMany, until Fill() reads that and makes the table anew.
    void Launch(const std::vector<nearlist::FillWanted> &now, const std::vector<std::uint32_t> &candidates, std::uint32_t load) {
        Upload &up = NextUpload(now.size() * 4u + candidates.size());
        if (error != hipSuccess) return;
        static_assert(sizeof(nearlist::FillWanted) == 16u);
        std::memcpy(up.words.Get(), now.data(), now.size() * 16u); if (!candidates.empty()) std::memcpy(up.words.Get() + now.size() * 4u, candidates.data(), candidates.size() * 4u);
        Do(hipMemcpyAsync(wantedNow.Get(), up.words.Get(), now.size() * 16u, hipMemcpyHostToDevice));
        if (!candidates.empty()) Do(hipMemcpyAsync(candidatesNow.Get(), up.words.Get() + now.size() * 4u, candidates.size() * sizeof(std::uint32_t), hipMemcpyHostToDevice));
        Do(hipEventRecord(up.done.Get())); up.busy = true;
        nearlist::FillArguments a{};
        a.pieces = pieces.Get(); a.bricks = bricks.Get(); a.used = used.Get(); a.nobody = nobody; for (int k = 0; k < 3; ++k) a.origin[k] = plan.maker.table.origin[k];
        for (int k = 0; k < 3; ++k) a.size[k] = plan.maker.table.size[k];
        a.reach = plan.reach; a.wanted = wantedNow.Get(); a.candidates = candidatesNow.Get(); a.blocks = static_cast<std::uint32_t>(now.size());
        for (const nearlist::FillWanted &one : now) a.crowded += one.count > nearlist::FewCandidates ? 1u : 0u;
        a.slots = slots.Get(); a.others = others.Get();
        std::size_t its = std::size_t{1} << 13; while (its < slots.Count() && its < now.size() << 13) its *= 2u; a.slotMask = static_cast<std::uint32_t>(its - 1u);   // (twice as many as a block has cells, until all are taken: equal lists have one)
        const auto fill = [&] {
            a.wheelCells = wheelCells.Get(); a.bodyCells = bodyCells.Get(); a.lists = lists.Get(); a.bodyLists = bodyLists.Get(); a.boxes = boxes.Get(); a.most[0] = static_cast<std::uint32_t>(lists.Count()); a.most[1] = static_cast<std::uint32_t>(std::min(bodyLists.Count(), boxes.Count()) / 8u);
            Do(hipMemsetAsync(slots.Get(), 0, (std::size_t{a.slotMask} + 1u) * sizeof(nearlist::FillSlot)));
            float its = 0.0f;
            const bool free = !fillMeasured || hipEventQuery(fillOver.Get()) == hipSuccess;
            if (free && fillMeasured && hipEventElapsedTime(&its, fillBegan.Get(), fillOver.Get()) == hipSuccess) {
                longestFilling = std::max(longestFilling, static_cast<double>(its));
                const double fits = fillBlocks * (its > 0.0f ? FillMilliseconds / its : 4.0);
                if (fits < atOnce || fillBlocks >= atOnce) atOnce = static_cast<std::uint32_t>(std::clamp(std::min(fits, 2.0 * atOnce), double{LeastBatch}, double{Batch}));
            }
            if (free) fillMeasured = fillBegan.Valid() && fillOver.Valid() && hipEventRecord(fillBegan.Get()) == hipSuccess;
            if (error == hipSuccess) Do(LaunchMapFill(a));
            fillBlocks = free ? load : fillBlocks;
            if (free && fillMeasured) fillMeasured = hipEventRecord(fillOver.Get()) == hipSuccess;
        };
        if (Spare(false)) { fill(); return; }
        if (error == hipSuccess) Do(hipMemcpy(usedNow, used.Get(), sizeof usedNow, hipMemcpyDeviceToHost));
        madeKnown = made - static_cast<std::uint32_t>(std::count_if(now.begin(), now.end(), [](const nearlist::FillWanted &one) { return one.number != nearlist::EmptyBlock; })); ++waits;   // (an empty block has no number of its own)
        if (Over()) { again = true; return; }
        if (Spare(true)) { fill(); return; }
        const std::uint32_t before[2] = {usedNow[0], usedNow[1]};
        for (bool more = false;; more = true) {
            fill();
            if (error == hipSuccess) Do(hipMemcpy(usedNow, used.Get(), sizeof usedNow, hipMemcpyDeviceToHost));
            madeKnown = made;
            if (error != hipSuccess || !Over()) return;
            // The lists had no room: once more with what they want, or else those that didn't fit say TooMany.
            if (more || !Room(lists, usedNow[0], before[0], MostNames) || !Room(bodyLists, 8u * std::size_t{usedNow[1]}, 8u * std::size_t{before[1]}, MostEntries) || !Room(boxes, bodyLists.Count(), 8u * std::size_t{before[1]}, MostEntries)) { full = true; return; }
            Do(hipMemcpy(used.Get(), before, sizeof before, hipMemcpyHostToDevice));
        }
    }
    bool Over() const { return usedNow[0] > lists.Count() || usedNow[1] > std::min(bodyLists.Count(), boxes.Count()) / 8u; }
    // Whether the lists have room for whatever is not known yet. enlarge: they may grow for it.
    bool Spare(bool enlarge) {
        const std::array<std::size_t, 2> all = Needs(made), known = Needs(madeKnown);
        const std::size_t wheel = usedNow[0] + (all[0] - known[0]), body = 8u * (usedNow[1] + (all[1] - known[1]));
        if (wheel <= lists.Count() && body <= std::min(bodyLists.Count(), boxes.Count())) return true;
        return enlarge && Room(lists, wheel, usedNow[0], MostNames) && Room(bodyLists, body, 8u * std::size_t{usedNow[1]}, MostEntries) && Room(boxes, bodyLists.Count(), 8u * std::size_t{usedNow[1]}, MostEntries);
    }
    // Pinned words that no copy reads any more.
    struct Upload { PinnedWords words; std::size_t room = 0u; Event done; bool busy = false; };
    Upload &NextUpload(std::size_t count) {
        Upload &up = uploads[nextUpload++ % uploads.size()];
        if (up.busy) Do(hipEventSynchronize(up.done.Get()));
        up.busy = false;
        if (count > up.room) { up.room = std::max(count, std::size_t{1} << 14); if (!up.done.Valid() || !up.words.Allocate(up.room)) { up.room = 0u; Do(hipErrorOutOfMemory); } }
        return up;
    }
    // What the lists of all blocks up to this number may need.
    std::array<std::size_t, 2> Needs(std::uint32_t to) const { return to <= nearlist::FirstBlock ? std::array<std::size_t, 2>{} : needed[to - nearlist::FirstBlock - 1u]; }
    std::vector<std::array<std::size_t, 2>> needed;
    static constexpr std::size_t MostEntries = std::size_t{1} << 24, MostNames = std::size_t{1} << 26;   // (of the body's lists; of the wheels': a cell's word counts them in fours)
    static constexpr std::size_t Guess[2] = {1024u, 384u};   // entries of the wheels' lists and eights of the body's for a block: four times what they are on the average where they are many
    static constexpr std::size_t NamesMore = 8u;   // (of a crowded one, and a cell's four: a piece that is given to a coarse cell is in so many lists of its cells and their halves that are written, or fewer)
    std::array<Upload, 8> uploads;
    std::uint32_t nextUpload = 0u, madeKnown = nearlist::FirstBlock, waits = 0u;   // madeKnown: usedNow is of so many blocks; waits: how many fillings waited for the card
    bool again = false;   // lists had no room: all anew
};

// The tables that there are: one of a map and a car on a card, for one session at a time; the last one stays for the next session.
class CoreMapUse {
public:
    struct Key {
        int device = 0; std::uint64_t scene[2] = {}, car = 0u;
        bool operator==(const Key &other) const { return device == other.device && scene[0] == other.scene[0] && scene[1] == other.scene[1] && car == other.car; }
    };
    CoreMapUse() = default;
    ~CoreMapUse() { Give(); }
    CoreMapUse(const CoreMapUse &) = delete;
    CoreMapUse &operator=(const CoreMapUse &) = delete;

    // make(map): fills a new one, false if there can be none.
    template <typename Maker>
    void Take(const Key &key, const std::vector<GmVec3> &path, Maker &&make) {
        const std::lock_guard<std::mutex> lock(Mutex());
        std::vector<One> &all = All();
        for (One &one : all) if (one.key == key) {
            if (one.busy) return;
            if (one.map == nullptr) {   // (none, for want of memory perhaps: once more when there is clearly more of it)
                if (LimitNow() / 5u * 4u <= one.limit) return;
                break;
            }
            if (one.rests != 0u) { --one.rests; return; }   // (the last sessions had too much for it)
            if (!one.map->Knows(path)) break;   // (made anew)
            if (one.map->Begin()) { one.busy = true; mine = one.map.get(); } else one.Lose();
            return;
        }
        all.erase(std::remove_if(all.begin(), all.end(), [](const One &one) { return !one.busy; }), all.end());
        const std::size_t limit = LimitNow();
        std::unique_ptr<CoreMap> map = std::make_unique<CoreMap>();
        const Making making;
        if (!make(*map)) { map.reset(); static_cast<void>(hipGetLastError()); }
        mine = map.get();
        all.push_back({key, mine != nullptr, std::move(map), limit});   // (without one: known, too)
    }
    // broken: not for the next one either.
    void Give(bool broken = false) {
        if (mine == nullptr) return;
        const std::lock_guard<std::mutex> lock(Mutex());
        for (One &one : All()) if (one.map.get() == mine) {
            one.busy = false;
            // (full again and again: every session would make it twice for nothing, so 1, 3, 7 ... 63 go without)
            one.exhausted = one.map->Exhausted() ? std::min(one.exhausted + 1u, 6u) : 0u;
            one.rests = (1u << one.exhausted) - 1u;
            if (broken) one.Lose();
        }
        mine = nullptr;
    }
    // The memory of the tables that no session uses, for an allocation that finds too little: whether there was any.
    static bool GiveUpIdle() {
        if (Making::Now()) return false;   // (this thread has the lock, and they are gone already)
        const std::lock_guard<std::mutex> lock(Mutex());
        std::vector<One> &all = All();
        const std::size_t before = all.size();
        all.erase(std::remove_if(all.begin(), all.end(), [](const One &one) { return !one.busy && one.map != nullptr; }), all.end());
        return all.size() != before;
    }
    CoreMap *Get() const { return mine; }

private:
    // limit: the memory that a table might have had when it was made, or lost. rests: so many sessions more go without it.
    struct One {
        Key key; bool busy = false; std::unique_ptr<CoreMap> map; std::size_t limit = 0u; std::uint32_t exhausted = 0u, rests = 0u;
        void Lose() { map.reset(); limit = std::max(limit, LimitNow()); }
    };
    struct Making {
        Making() { Now() = true; }
        ~Making() { Now() = false; }
        static bool &Now() { static thread_local bool now = false; return now; }
    };
    static std::size_t LimitNow() { std::size_t available = 0u, total = 0u; return hipMemGetInfo(&available, &total) == hipSuccess ? CoreMap::Limit(available) : 0u; }
    static std::mutex &Mutex() { static std::mutex *const mutex = new std::mutex; return *mutex; }
    static std::vector<One> &All() { static std::vector<One> *const all = new std::vector<One>; return *all; }   // (never freed: at the program's end there may be no card any more)
    CoreMap *mine = nullptr;
};

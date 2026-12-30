// The map table of a card, a map and a car (core/near_scene.h, MapTable): its memory, which blocks of the map are in it, and that it stays when a session goes. Part of cuda_search_executor.cu, inside its nameless namespace.
// A block is made when a car has asked for it: the cars leave its place in 'wanted', the host reads that after the launch and fills the block before a later one. Meanwhile that car goes the way through the lists, so no result
// depends on what the table holds. All of it is in the stream of the launches: no core kernel runs while a block is made.
inline void MixCore(std::uint64_t (&hash)[2], const void *data, std::size_t bytes) {
    const auto *at = static_cast<const std::byte *>(data);
    while (bytes != 0u) {
        std::uint64_t word = 0u; const std::size_t n = std::min<std::size_t>(bytes, 8u); std::memcpy(&word, at, n); at += n; bytes -= n;
        hash[0] = (hash[0] ^ word) * 0xff51afd7ed558ccdull; hash[0] ^= hash[0] >> 32u; hash[1] = (hash[1] + word + 1u) * 0xd6e8feb86659fd93ull; hash[1] ^= hash[1] >> 29u;
    }
}
// The core's scene of a map (MakeScene): the last one is kept, a promoted best's session needs the same.
struct CoreScene {
    std::uint64_t hash[2] = {}; std::size_t words = 0u; nearlist::Built built; bool skewed = false;
    static std::shared_ptr<const CoreScene> Of(const std::vector<std::uint64_t> &scene) {
        static std::mutex mutex; static std::shared_ptr<const CoreScene> last;
        std::uint64_t hash[2] = {}; MixCore(hash, scene.data(), scene.size() * sizeof(scene[0]));
        {
            const std::lock_guard<std::mutex> lock(mutex);
            if (last != nullptr && last->hash[0] == hash[0] && last->hash[1] == hash[1] && last->words == scene.size()) return last;
        }
        const auto made = std::make_shared<CoreScene>();
        made->hash[0] = hash[0]; made->hash[1] = hash[1]; made->words = scene.size(); made->built = nearlist::MakeScene(scene.data(), &made->skewed);
        const std::lock_guard<std::mutex> lock(mutex);
        last = made;
        return made;
    }
};
class CoreMap {
public:
    static constexpr std::uint32_t Batch = 256u, Polls = 3u, FirstRoom = 1024u;
    static constexpr std::size_t MostBytes = std::size_t{512} << 20, MostPlaces = std::size_t{1} << 24;

    // path: where the run at hand goes, or only where the attempts begin; the table is for what is round it.
    bool Make(const void *scene, const nearlist::Built &near, const nearlist::Car &car, const std::vector<GmVec3> &path) {
        const double aside = path.size() > 1u ? 64.0 : 600.0;
        double region[6] = {1.0e30, 1.0e30, 1.0e30, -1.0e30, -1.0e30, -1.0e30};
        for (const GmVec3 &at : path) for (int a = 0; a < 3; ++a) { const double v = a == 0 ? at.x : a == 1 ? at.y : at.z, more = a == 1 ? 60.0 : aside; region[a] = std::min(region[a], v - more); region[3 + a] = std::max(region[3 + a], v + more); }
        double all = 1.0;
        for (int a = 0; a < 3; ++a) {
            if (!(region[a] >= -1.0e6) || !(region[3 + a] <= 1.0e6)) return false;
            region[a] = std::floor(region[a] / nearlist::BlockSize) * nearlist::BlockSize; region[3 + a] = std::ceil(region[3 + a] / nearlist::BlockSize) * nearlist::BlockSize; all *= (region[3 + a] - region[a]) / nearlist::BlockSize;
        }
        if (all > double(MostPlaces)) return false;
        plan.Prepare(scene, near, car, region);
        if (!plan.good || plan.pieces.empty() || plan.pieces.size() >= std::size_t{1} << 23) return false;
        std::size_t available = 0u, total = 0u;
        if (cudaMemGetInfo(&available, &total) != cudaSuccess) return false;
        limit = std::min(MostBytes, CardFreeMemory(available) / 8u);
        const std::size_t count = plan.pieces.size(), places = Places();
        if (!pieces.Allocate(count) || !bodies.Allocate(count + 1u) || !faces.Allocate(2u * count + 2u) || !bricks.Allocate(places) || !used.Allocate(2u) || !wanted.Allocate(1u + nearlist::WantedMost) || !slots.Allocate(std::size_t{1} << 17) ||
            !others.Allocate(std::size_t{Batch} * nearlist::CellsOfBlock) || !wantedNow.Allocate(Batch) || !candidatesNow.Allocate(std::size_t{Batch} * nearlist::MostCandidates)) return false;
        fixed = pieces.HeldBytes() + faces.HeldBytes() + bodies.HeldBytes() + bricks.HeldBytes() + slots.HeldBytes() + others.HeldBytes() + candidatesNow.HeldBytes();
        if (!Enlarge(named, 2u * count + 2u + std::size_t{FirstRoom} * 1024u, 0u) || !Enlarge(numbers, named.Count(), 0u) || !Enlarge(bodyList, std::size_t{FirstRoom} * 256u, 0u) || !Enlarge(bodyPlane, std::size_t{FirstRoom} * 256u, 0u) || !Enlarge(wheelCells, std::size_t{FirstRoom} * nearlist::WheelCells, 0u) ||
            !Enlarge(bodyCells, std::size_t{FirstRoom} * nearlist::BodyCells, 0u)) return false;
        for (Poll &poll : polls) if (!poll.done.Valid() || !poll.words.Allocate(1u + nearlist::WantedMost)) return false;
        const std::vector<std::uint32_t> refused(2u * nearlist::WheelCells, nearlist::Refused);   // (the blocks 0 and 1; behind them the empty one)
        Do(cudaMemcpy(pieces.Get(), plan.pieces.data(), pieces.Bytes(), cudaMemcpyHostToDevice)); Do(cudaMemcpy(bodies.Get(), plan.bodies.data(), bodies.Bytes(), cudaMemcpyHostToDevice));
        Do(cudaMemcpy(named.Get(), plan.names.data(), (2u * count + 2u) * sizeof(nearlist::Named), cudaMemcpyHostToDevice));
        Do(cudaMemcpy(wheelCells.Get(), refused.data(), 2u * nearlist::WheelCells * 4u, cudaMemcpyHostToDevice)); Do(cudaMemset(wheelCells.Get() + 2u * nearlist::WheelCells, 0, nearlist::WheelCells * 4u));
        Do(cudaMemcpy(bodyCells.Get(), refused.data(), 2u * nearlist::BodyCells * 4u, cudaMemcpyHostToDevice)); Do(cudaMemset(bodyCells.Get() + 2u * nearlist::BodyCells, 0, nearlist::BodyCells * 4u));
        firstNamed = static_cast<std::uint32_t>(2u * count + 2u);
        Do(cudaMemcpy(faces.Get(), plan.faces.data(), faces.Bytes(), cudaMemcpyHostToDevice));
        plan.pieces = {}; plan.bodies = {}; plan.names = {}; plan.faces = {};
        plan.maker.pieces = {}; plan.maker.bricks = {};
        Clear();
        return error == cudaSuccess;
    }

    // Whether it is for this run, too.
    bool Knows(const std::vector<GmVec3> &path) const {
        const nearlist::MapTable &t = plan.maker.table;
        for (const GmVec3 &at : path) for (int a = 0; a < 3; ++a) { const float v = a == 0 ? at.x : a == 1 ? at.y : at.z; if (!(v > t.origin[a] + 20.0f && v < t.origin[a] + nearlist::BlockSize * static_cast<float>(t.size[a]) - 20.0f)) return false; }
        return true;
    }
    // The blocks that such a run goes through.
    bool Fill(const std::vector<GmVec3> &path) {
        const nearlist::MapTable &t = plan.maker.table;
        std::vector<std::uint32_t> places;
        for (std::size_t i = 0u; i < path.size(); ++i) for (std::uint32_t between = 0u; between < 4u; ++between) {
            const GmVec3 &from = path[i], &to = path[std::min(i + 1u, path.size() - 1u)]; const float part = 0.25f * static_cast<float>(between);
            const float v[3] = {from.x + (to.x - from.x) * part, from.y + (to.y - from.y) * part, from.z + (to.z - from.z) * part};
            for (std::uint32_t side = 0u; side < 8u; ++side) {
                std::uint32_t at[3]; bool in = true;
                for (std::uint32_t a = 0u; a < 3u; ++a) { const float place = std::floor((v[a] - t.origin[a]) / nearlist::BlockSize - 0.5f) + static_cast<float>(side >> a & 1u); in = in && place > 0.0f && place + 1.0f < static_cast<float>(t.size[a]); at[a] = in ? static_cast<std::uint32_t>(place) : 0u; }
                if (in) places.push_back(at[0] + t.size[0] * (at[1] + t.size[1] * at[2]));
            }
        }
        if (!full) Fill(places.data(), static_cast<std::uint32_t>(places.size()));
        return error == cudaSuccess;
    }
    // Another session has it now.
    bool Begin() {
        for (Poll &poll : polls) poll.waits = false;
        Do(cudaMemset(wanted.Get(), 0, sizeof(std::uint32_t)));
        if (full) Clear(); else Forget();   // (asked for by the last session, and nobody answered)
        return error == cudaSuccess;
    }

    // Before a launch: the blocks that cars asked for in the ones that are over. False: something failed, the table is not to be used any more.
    bool Fill() {
        for (std::uint32_t k = 0u; k < Polls; ++k) {
            Poll &poll = polls[(nextPoll + k) % Polls];
            if (!poll.waits || cudaEventQuery(poll.done.Get()) != cudaSuccess) continue;
            poll.waits = false;
            const std::uint32_t *const words = poll.words.Get(); const std::uint32_t count = words[0];
            if (count == 0u || full) continue;
            Fill(words + 1u, std::min(count, nearlist::WantedMost));
            if (count > nearlist::WantedMost) Forget();
        }
        return error == cudaSuccess;
    }
    // After one: what was asked for comes to the host.
    void Ask() {
        Poll &poll = polls[nextPoll];
        if (full || poll.waits) return;
        Do(cudaMemcpyAsync(poll.words.Get(), wanted.Get(), (1u + nearlist::WantedMost) * sizeof(std::uint32_t), cudaMemcpyDeviceToHost));
        Do(cudaMemsetAsync(wanted.Get(), 0, sizeof(std::uint32_t)));
        Do(cudaEventRecord(poll.done.Get()));
        poll.waits = true; nextPoll = (nextPoll + 1u) % Polls;
    }

    nearlist::MapTable Table() const {
        nearlist::MapTable t = plan.maker.table;
        t.bricks = bricks.Get(); t.wanted = wanted.Get(); t.wheelCells = wheelCells.Get(); t.bodyCells = bodyCells.Get(); t.named = named.Get(); t.numbers = numbers.Get(); t.faces = faces.Get(); t.body = bodies.Get(); t.bodyList = bodyList.Get(); t.bodyPlane = reinterpret_cast<const float *>(bodyPlane.Get());
        return t;
    }
    std::uint32_t Blocks() const { return made - nearlist::FirstBlock; }
    std::uint32_t Empty() const { return empty; }
    std::uint32_t Names() const { return usedNow[0] - firstNamed; }
    std::uint32_t BodyEntries() const { return 4u * usedNow[1]; }
    std::size_t Bytes() const { return fixed + named.HeldBytes() + numbers.HeldBytes() + bodyList.HeldBytes() + bodyPlane.HeldBytes() + wheelCells.HeldBytes() + bodyCells.HeldBytes(); }
    double Milliseconds() const { return milliseconds; }
    bool Full() const { return full; }

private:
    struct Poll { PinnedWords words; Event done; bool waits = false; };

    nearlist::MapFillPlan plan;
    std::size_t limit = 0u, fixed = 0u;
    DeviceAllocation<nearlist::FillPiece> pieces;
    DeviceAllocation<nearlist::BodyPiece> bodies;
    DeviceAllocation<nearlist::Named> named;
    DeviceAllocation<nearlist::MapFace> faces;
    DeviceAllocation<std::uint32_t> bricks, wanted, wheelCells, bodyCells, bodyList, numbers, used, candidatesNow;
    DeviceAllocation<float4> bodyPlane;
    DeviceAllocation<nearlist::FillSlot> slots;
    DeviceAllocation<std::uint64_t> others;
    DeviceAllocation<nearlist::FillWanted> wantedNow;
    std::array<Poll, Polls> polls;
    std::uint32_t nextPoll = 0u, made = nearlist::FirstBlock, empty = 0u, firstNamed = 0u, usedNow[2] = {};
    std::vector<bool> there;
    bool full = false;
    cudaError_t error = cudaSuccess;
    double milliseconds = 0.0;

    std::size_t Places() const { const auto &size = plan.maker.table.size; return std::size_t{size[0]} * size[1] * size[2]; }
    void Do(cudaError_t now) { if (error == cudaSuccess) error = now; }

    void Clear() {
        made = nearlist::FirstBlock; empty = 0u; full = false; usedNow[0] = firstNamed; usedNow[1] = 0u; there.assign(Places(), false);
        Do(cudaMemset(bricks.Get(), 0, bricks.Bytes())); Do(cudaMemcpy(used.Get(), usedNow, sizeof usedNow, cudaMemcpyHostToDevice)); Do(cudaMemset(wanted.Get(), 0, sizeof(std::uint32_t)));
    }
    void Forget() { Do(LaunchMapForget(bricks.Get(), static_cast<std::uint32_t>(bricks.Count()))); }

    // More room, if the table may have it and the card gives it; what is there moves.
    template <typename T>
    bool Enlarge(DeviceAllocation<T> &memory, std::size_t count, std::size_t keeps) {
        if (Bytes() - memory.HeldBytes() + count * sizeof(T) > limit) return false;
        DeviceAllocation<T> larger;
        if (!larger.Allocate(count)) { static_cast<void>(cudaGetLastError()); return false; }
        if (keeps != 0u) { Do(cudaMemcpy(larger.Get(), memory.Get(), keeps * sizeof(T), cudaMemcpyDeviceToDevice)); Do(cudaDeviceSynchronize()); }
        memory = std::move(larger);
        return true;
    }
    template <typename T>
    bool Room(DeviceAllocation<T> &memory, std::size_t count, std::size_t keeps, std::size_t most) {
        if (count <= memory.Count()) return true;
        return count <= most && (Enlarge(memory, std::min(most, std::max(count, 2u * memory.Count())), keeps) || Enlarge(memory, count, keeps));
    }

    void Fill(const std::uint32_t *places, std::uint32_t count) {
        const auto began = std::chrono::steady_clock::now();
        std::vector<nearlist::FillWanted> now; std::vector<std::uint32_t> candidates;
        for (std::uint32_t i = 0u; i < count || !now.empty(); ++i) {
            if (i < count) {
                const std::uint32_t at = places[i];
                if (at >= there.size() || there[at] || plan.Rim(at)) continue;
                const std::uint32_t first = static_cast<std::uint32_t>(candidates.size());
                plan.Candidates(at, candidates);
                std::uint32_t its = static_cast<std::uint32_t>(candidates.size()) - first, number = nearlist::EmptyBlock;
                if (its != 0u) {
                    if (made + 1u > wheelCells.Count() / nearlist::WheelCells && (!Room(wheelCells, std::size_t{made + 1u} * nearlist::WheelCells, std::size_t{made} * nearlist::WheelCells, SIZE_MAX) ||
                        !Room(bodyCells, wheelCells.Count() / nearlist::WheelCells * nearlist::BodyCells, std::size_t{made} * nearlist::BodyCells, SIZE_MAX))) { full = true; count = 0u; candidates.resize(first); if (now.empty()) break; }
                    else number = made++;
                } else ++empty;
                if (!full) {
                    if (its > nearlist::MostCandidates) { candidates.resize(first); its = 0u; }
                    there[at] = true;
                    now.push_back({at, first, its, number});
                }
            }
            if (now.size() < Batch && i + 1u < count) continue;
            if (!now.empty()) Launch(now, candidates);
            now.clear(); candidates.clear();
        }
        milliseconds += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - began).count();
    }
    void Launch(const std::vector<nearlist::FillWanted> &now, const std::vector<std::uint32_t> &candidates) {
        Do(cudaMemcpy(wantedNow.Get(), now.data(), now.size() * sizeof(nearlist::FillWanted), cudaMemcpyHostToDevice));
        if (!candidates.empty()) Do(cudaMemcpy(candidatesNow.Get(), candidates.data(), candidates.size() * sizeof(std::uint32_t), cudaMemcpyHostToDevice));
        nearlist::FillArguments a{};
        a.pieces = pieces.Get(); a.bricks = bricks.Get(); a.wheelCells = wheelCells.Get(); a.bodyCells = bodyCells.Get(); a.used = used.Get(); a.nobody = firstNamed - 2u; a.bodies = bodies.Get();
        for (int k = 0; k < 3; ++k) a.size[k] = plan.maker.table.size[k];
        a.reach = plan.reach; a.wanted = wantedNow.Get(); a.candidates = candidatesNow.Get(); a.blocks = static_cast<std::uint32_t>(now.size());
        a.slots = slots.Get(); a.slotMask = static_cast<std::uint32_t>(slots.Count() - 1u); a.others = others.Get();
        const std::uint32_t before[2] = {usedNow[0], usedNow[1]};
        for (bool again = false;; again = true) {
            a.names = named.Get(); a.named = named.Get(); a.numbers = numbers.Get(); a.bodyList = bodyList.Get(); a.bodyPlane = bodyPlane.Get(); a.mostNamed = static_cast<std::uint32_t>(std::min(named.Count(), numbers.Count())); a.mostBodies = static_cast<std::uint32_t>(std::min(bodyList.Count(), bodyPlane.Count()) / 4u);
            Do(cudaMemsetAsync(slots.Get(), 0, slots.Bytes()));
            if (error == cudaSuccess) Do(LaunchMapFill(a));
            if (error == cudaSuccess) Do(cudaMemcpy(usedNow, used.Get(), sizeof usedNow, cudaMemcpyDeviceToHost));
            if (error != cudaSuccess || (usedNow[0] <= a.mostNamed && usedNow[1] <= a.mostBodies)) return;
            // The lists had no room: once more with what they want, or else those that didn't fit say TooMany.
            if (again || !Room(named, usedNow[0], before[0], std::size_t{1} << 24) || !Room(numbers, named.Count(), before[0], std::size_t{1} << 24) || !Room(bodyList, 4u * std::size_t{usedNow[1]}, 4u * std::size_t{before[1]}, std::size_t{1} << 26) || !Room(bodyPlane, bodyList.Count(), 4u * std::size_t{before[1]}, std::size_t{1} << 26)) { full = true; return; }
            Do(cudaMemcpy(used.Get(), before, sizeof before, cudaMemcpyHostToDevice));
        }
    }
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
            if (!one.busy && one.map != nullptr && !one.map->Knows(path)) break;   // (made anew)
            if (!one.busy && one.map != nullptr) { if (one.map->Begin()) { one.busy = true; mine = one.map.get(); } else one.map.reset(); }
            return;
        }
        all.erase(std::remove_if(all.begin(), all.end(), [](const One &one) { return !one.busy; }), all.end());
        std::unique_ptr<CoreMap> map = std::make_unique<CoreMap>();
        if (!make(*map)) { map.reset(); static_cast<void>(cudaGetLastError()); }
        mine = map.get();
        all.push_back({key, mine != nullptr, std::move(map)});   // (without one: known, too)
    }
    // broken: not for the next one either.
    void Give(bool broken = false) {
        if (mine == nullptr) return;
        const std::lock_guard<std::mutex> lock(Mutex());
        for (One &one : All()) if (one.map.get() == mine) { one.busy = false; if (broken) one.map.reset(); }
        mine = nullptr;
    }
    CoreMap *Get() const { return mine; }

private:
    struct One { Key key; bool busy = false; std::unique_ptr<CoreMap> map; };
    static std::mutex &Mutex() { static std::mutex *const mutex = new std::mutex; return *mutex; }
    static std::vector<One> &All() { static std::vector<One> *const all = new std::vector<One>; return *all; }   // (never freed: at the program's end there may be no card any more)
    CoreMap *mine = nullptr;
};

// Where the kernels of a trace stand in the L1 of the cores.
//
// TT-Metal 0.84.0 has a ring there for the kernels and the arguments of its programs. As long as the kernels of a program stand in it they are not sent again (SimpleTraceAllocator). It gives a
// place to one program after the other: where the others have been used longest ago. Of the 339 programs of a step of Mistral 5 Nano 23 are different, and it sends 290 of them again. For the
// largest ones the dispatcher waits until the program before them has ended, and then all cores wait for it. Here the whole trace is known first, so the kernels of each program get one place for
// all of it. There is not enough room for all of them, so some places have bytes in common. A search finds those for which the cores wait least, by a simple model of the dispatcher.
//
// This library is loaded before TT-Metal, and for all to see (nn/cards.py). So TT-Metal finds these functions by the names of its own. What a place costs is still for TT-Metal to say: a program
// waits for the last one that has used any byte of it. If its functions are not those of that version it gets its own answers.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <link.h>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

#define CLASS "_ZN2tt8tt_metal20SimpleTraceAllocator"
#define REGION CLASS "15RegionAllocator15allocate_regionEjjjmb"
#define PROGRAMS CLASS "23allocate_trace_programsERKNS0_3HalERSt6vectorIPNS0_9TraceNodeESaIS7_EE"
#define SUBDEVICE CLASS "36allocate_trace_programs_on_subdeviceERKNS0_3HalERSt6vectorIPNS0_9TraceNodeESaIS7_EEN4ttsl10StrongTypeIhNS0_14SubDeviceIdTagEEE"

namespace places {
// tt_metal/impl/dispatch/simple_trace_allocator.hpp. type: 0 for the arguments, the semaphores and the buffers of a program, 1 for its kernels
struct Extra {
    std::array<std::optional<uint32_t>, 2> next;
    uint32_t finished;
};
struct Usage {
    uint32_t index, type, size;
    uint64_t program;
};
struct Allocator {
    uint32_t size;
    std::array<std::map<uint64_t, uint32_t>, 2> where;
    std::map<uint32_t, Usage> regions;
    std::vector<Extra> &extra;
};
static_assert(sizeof(Extra) == 20 && sizeof(Usage) == 24 && sizeof(Allocator) == 160);
using Found = std::pair<std::optional<uint32_t>, std::optional<uint32_t>>; // the program to wait for, and the place

// ---- the model ------------------------------------------------------------------------------------------------------
constexpr int none = -1, queued = 7; // so many programs a core can know of beside the one that runs
struct Program {
    int kernels; // the same number: the same ones
    uint32_t rest, big;
};
struct Sent { // what comes of the places of a program for the dispatcher
    bool kernels, first;
    int until;
};

// The program that the dispatcher waits for: as allocate_trace_programs_on_subdevice() finds it. rest, big: the last ones that have used the two places. first: before anything is sent, not only
// before the kernels
struct Waits {
    int last = none;
    Sent add(int i, int rest, int big, bool kernels) {
        if (i >= queued)
            big = std::max(big, i - queued);
        const bool a = rest > last, b = big > last;
        const int until = a || b ? std::max(rest, big) : none;
        last = std::max(last, until);
        return {kernels, a || !i, until};
    }
};

// What the dispatcher does, us. Fitted to the 419 longer gaps between the programs of 12 steps, on a card with kernels of the same sizes that do nothing. Nobody knows here to how many
// rectangles of cores the parts of a program go: two are usual
constexpr double tells = 2.4, sends = 1.13, byte = 2.3e-5; // the arguments and the start of a program, its kernels, and each byte of them
constexpr double knows = .47, goes = .16, next = .11;      // it knows that a program has ended, the cores start, and they do so at the soonest behind the program before
// Nor how long a program takes. So this is the mean of cases with other times, 1.5 to 40 us for each kernel: what is good for them is good for a step, and nearly as good as with its own times
constexpr int cases = 8;

// How long the cores wait for the dispatcher in one of these cases
double late(const std::vector<Program> &programs, const std::vector<Sent> &sent, const std::vector<double> &us, std::vector<double> &ends) {
    double all = 0, told = 0, end = 0;
    for (size_t i = 0; i < programs.size(); ++i) {
        const double until = sent[i].until == none ? 0. : ends[sent[i].until] + knows;
        if (sent[i].first)
            told = std::max(told, until);
        told = std::max(told + tells, until);
        if (sent[i].kernels)
            told += sends + byte * programs[i].big;
        const double start = i ? std::max(end + next, told + goes) : told + goes;
        if (i)
            all += start - end - next;
        ends[i] = end = start + us[programs[i].kernels];
    }
    return all;
}

struct Random { // the same numbers every time
    uint32_t state = 1;
    uint32_t operator()(uint32_t n) {
        state = state * 1664525u + 1013904223u;
        return uint32_t(uint64_t(state) * n >> 32);
    }
};

// A trace, and how long the cores wait in it
struct Steps {
    std::vector<Program> programs;
    std::vector<uint32_t> bytes; // of the different kernels
    std::array<std::vector<double>, cases> us;
    mutable std::vector<double> ends;
    Steps(std::vector<Program> some, int different) : programs(std::move(some)), bytes(different), ends(programs.size()) {
        for (const Program &p : programs)
            bytes[p.kernels] = p.big;
        Random random;
        for (auto &times : us)
            for (int k = 0; k < different; ++k)
                times.push_back(1.5 * std::exp(random(1 << 20) / double(1 << 20) * std::log(40 / 1.5)));
    }
    double late(const std::vector<Sent> &sent) const {
        double all = 0;
        for (const auto &times : us)
            all += places::late(programs, sent, times, ends);
        return all / cases;
    }
};

struct Plan {
    std::vector<Sent> sent;
    std::vector<std::array<int64_t, 2>> at; // of the arguments and of the kernels, or none: they are there
    double late = 1e30;
};

struct CachedPlan {
    std::vector<std::array<int64_t, 2>> at;
    double late = 1e30;
};

struct PlanKey {
    uint32_t size = 0;
    std::vector<Program> programs;
    bool operator==(const PlanKey &o) const {
        if (size != o.size || programs.size() != o.programs.size())
            return false;
        for (size_t i = 0; i < programs.size(); ++i)
            if (programs[i].kernels != o.programs[i].kernels || programs[i].rest != o.programs[i].rest || programs[i].big != o.programs[i].big)
                return false;
        return true;
    }
};

std::pair<uint64_t, uint64_t> hash_key(const PlanKey &k) {
    auto mix = [](uint64_t x) {
        x += 0x9e3779b97f4a7c15ull;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
        return x ^ (x >> 31);
    };
    uint64_t h1 = 0xcbf29ce484222325ull ^ mix(k.size) ^ mix(k.programs.size());
    uint64_t h2 = 0x84222325cbf29ce4ull ^ mix(uint64_t(k.size) << 32 | k.programs.size());
    for (const Program &p : k.programs) {
        uint64_t w1 = (uint64_t(uint32_t(p.kernels)) << 32) | p.rest;
        uint64_t w2 = p.big;
        h1 = (h1 ^ mix(w1)) * 0x100000001b3ull;
        h1 = (h1 ^ mix(w2)) * 0x100000001b3ull;
        h2 = mix(h2 ^ w1 ^ (w2 << 13));
    }
    return {h1, h2};
}

struct PlanKeyHash {
    size_t operator()(const PlanKey &k) const {
        auto [h1, h2] = hash_key(k);
        return size_t(h1 ^ (h2 * 0x9e3779b97f4a7c15ull));
    }
};

std::string cache_path(uint64_t h1, uint64_t h2) {
    const char *dir = std::getenv("TT_METAL_CACHE_DIR");
    if (!dir || !*dir)
        return {};
    std::string base = std::string(dir) + "/rapidtt_places";
    mkdir(base.c_str(), 0700);
    char name[64];
    std::snprintf(name, sizeof(name), "/%016llx_%016llx.bin", static_cast<unsigned long long>(h1), static_cast<unsigned long long>(h2));
    return base + name;
}

bool load_cached(const std::string &path, uint64_t h1, uint64_t h2, uint32_t size, size_t n, CachedPlan &out) {
    if (path.empty())
        return false;
    FILE *f = std::fopen(path.c_str(), "rb");
    if (!f)
        return false;
    struct Header {
        uint32_t magic, version, size, count;
        uint64_t h1, h2;
        double late;
    } hdr{};
    bool ok = std::fread(&hdr, sizeof(hdr), 1, f) == 1 && hdr.magic == 0x5254504cu && hdr.version == 1 &&
              hdr.h1 == h1 && hdr.h2 == h2 && hdr.size == size && (hdr.count == 0 || hdr.count == n);
    if (ok) {
        out.late = hdr.late;
        out.at.resize(hdr.count);
        ok = hdr.count == 0 || std::fread(out.at.data(), sizeof(out.at[0]), hdr.count, f) == hdr.count;
    }
    std::fclose(f);
    if (!ok)
        out = {};
    return ok;
}

void save_cached(const std::string &path, uint64_t h1, uint64_t h2, uint32_t size, const CachedPlan &plan) {
    if (path.empty())
        return;
    std::string tmp = path + ".tmp." + std::to_string(getpid());
    FILE *f = std::fopen(tmp.c_str(), "wb");
    if (!f)
        return;
    struct Header {
        uint32_t magic, version, size, count;
        uint64_t h1, h2;
        double late;
    } hdr{0x5254504cu, 1u, size, uint32_t(plan.at.size()), h1, h2, plan.late};
    bool ok = std::fwrite(&hdr, sizeof(hdr), 1, f) == 1 &&
              (plan.at.empty() || std::fwrite(plan.at.data(), sizeof(plan.at[0]), plan.at.size(), f) == plan.at.size());
    ok = std::fclose(f) == 0 && ok;
    if (ok)
        std::rename(tmp.c_str(), path.c_str());
    else
        ::unlink(tmp.c_str());
}

// The kernels of a program have one place for all of the trace. Some places have bytes in common: who comes back to his after another one has been there is sent again. at: these places
Plan place(const Steps &steps, const std::vector<uint32_t> &at) {
    const auto &[programs, bytes, us, ends] = steps;
    const int different = int(bytes.size());
    std::vector<std::vector<int>> others(different); // who has bytes of the same place
    for (int a = 0; a < different; ++a)
        for (int b = 0; b < different; ++b)
            if (a != b && at[a] < at[b] + bytes[b] && at[b] < at[a] + bytes[a])
                others[a].push_back(b);
    std::vector<int> last(different, none); // the last program with these kernels
    std::vector<char> there(different);
    Plan plan;
    plan.sent.reserve(programs.size());
    Waits waits;
    for (int i = 0; i < int(programs.size()); ++i) {
        const int k = programs[i].kernels;
        const bool send = bytes[k] && !there[k];
        int until = none;
        if (send)
            for (int other : others[k])
                until = std::max(until, last[other]), there[other] = false;
        there[k] = true, last[k] = i;
        plan.sent.push_back(waits.add(i, none, until, send));
    }
    plan.late = steps.late(plan.sent);
    return plan;
}

// Good places. The arguments have a ring of their own at the top, for as many programs as a core can know of: so nobody waits for theirs, and no kernels stand on those of the program before.
// An empty plan if there is no room for the largest kernels below it
Plan best(const Steps &steps, uint32_t size) {
    const auto &[programs, bytes, us, ends] = steps;
    const int different = int(bytes.size());
    std::vector<uint32_t> at(different);
    uint32_t most = 0, next = 0;
    for (const Program &p : programs)
        most = std::max(most, p.rest);
    const uint32_t ring = (queued + 1) * most;
    if (ring > size || *std::max_element(bytes.begin(), bytes.end()) > size - ring)
        return {};
    const uint32_t top = size - ring;
    // What the cores wait, and a little for what is sent
    const auto cost = [&](const Plan &p) {
        double all = 0;
        for (size_t i = 0; i < programs.size(); ++i)
            all += p.sent[i].kernels * double(programs[i].big);
        return p.late + 1e-6 * all;
    };
    for (int k = 0; k < different; ++k) { // one behind the other, and again from the bottom
        at[k] = next + bytes[k] > top ? 0 : next;
        next = at[k] + bytes[k];
    }
    Plan found = place(steps, at);
    std::vector<uint32_t> there = at;
    double mine = cost(found), least = mine;
    Random random;
    constexpr int tries = 6000;
    for (int t = 0; t < tries && different > 1; ++t) { // some kernels go behind others, or in front of them. It may get worse by less and less
        const std::vector<uint32_t> before = at;
        const int k = random(different), other = random(different);
        if (random(4) == 0)
            std::swap(at[k], at[other]);
        else if (k == other)
            at[k] = random(2) ? 0 : top - bytes[k];
        else
            at[k] = random(2) ? at[other] + bytes[other] : at[other] - std::min(at[other], bytes[k]);
        if (at[k] + bytes[k] > top || at[other] + bytes[other] > top) {
            at = before;
            continue;
        }
        Plan p = place(steps, at);
        const double c = cost(p), warm = 4. * (1. - double(t) / tries) * (1. - double(t) / tries) + 1e-3;
        if (c > mine && random(1 << 20) >= (1 << 20) * std::exp((mine - c) / warm)) {
            at = before;
            continue;
        }
        mine = c;
        if (c < least)
            least = c, found = std::move(p), there = at;
    }
    for (int i = 0; i < int(programs.size()); ++i)
        found.at.push_back({top + i % (queued + 1) * most, found.sent[i].kernels ? int64_t(there[programs[i].kernels]) : none});
    return found;
}

// ---- in TT-Metal ----------------------------------------------------------------------------------------------------
struct Call {
    uint32_t index, type, size;
    uint64_t program;
    int last;
};
struct Trace {
    Allocator *ring = nullptr; // of the cores that compute: the first one that is asked
    std::vector<Call> calls;   // what TT-Metal wants, and what its own answers were
    bool odd = false;          // something is not as this file believes
    const CachedPlan *plan = nullptr;
};
thread_local Trace *trace;
bool wanted;
int placed;
} // namespace places

using namespace places;
Found allocate_region(Allocator *self, uint32_t size, uint32_t index, uint32_t type, uint64_t program, bool top_down) asm(REGION);
void allocate_trace_programs(void *self, const void *hal, std::vector<void *> &nodes) asm(PROGRAMS);

namespace places {
struct Theirs {
    decltype(&allocate_region) region = nullptr;
    decltype(&allocate_trace_programs) programs = nullptr;
    bool known = false; // they are those of TT-Metal 0.84.0
};
size_t length(void *function) {
    Dl_info info;
    void *symbol = nullptr;
    return function && dladdr1(function, &info, &symbol, RTLD_DL_SYMENT) && symbol ? static_cast<const ElfW(Sym) *>(symbol)->st_size : 0;
}
// TT-Metal is no library for all to see. So its own functions are found by way of who calls
const Theirs &theirs(void *caller) {
    static const Theirs found = [caller] {
        Theirs t;
        Dl_info info;
        void *library = dladdr(caller, &info) ? dlopen(info.dli_fname, RTLD_LAZY | RTLD_NOLOAD) : nullptr;
        if (library) {
            t.region = reinterpret_cast<decltype(t.region)>(dlsym(library, REGION));
            t.programs = reinterpret_cast<decltype(t.programs)>(dlsym(library, PROGRAMS));
        }
        if (!t.region || !t.programs || t.region == allocate_region) {
            std::fprintf(stderr, "librapidtt: TT-Metal's own functions for the kernels of a trace are not to be found. RAPIDTT_KERNEL_PLACES=0 leaves them alone\n");
            std::abort();
        }
        t.known = length(reinterpret_cast<void *>(t.region)) == 1042 && length(reinterpret_cast<void *>(t.programs)) == 996 && length(dlsym(library, SUBDEVICE)) == 3973;
        return t;
    }();
    return found;
}

// The kernels or the arguments of a program get this place, and whoever stood there goes: as at the end of TT-Metal's function
std::optional<Found> put(Allocator &ring, uint32_t at, uint32_t size, uint32_t index, uint32_t type, uint64_t program) {
    auto it = ring.regions.upper_bound(at);
    if (it != ring.regions.begin())
        --it;
    std::vector<uint32_t> gone;
    std::optional<uint32_t> last;
    for (; it != ring.regions.end() && it->first < at + size; ++it) {
        if (it->first + it->second.size <= at)
            continue;
        if (it->second.index == index)
            return {};
        last = std::max(last.value_or(0), it->second.index);
        gone.push_back(it->first);
    }
    if (at + size > ring.size)
        return {};
    for (uint32_t from : gone) {
        const auto old = ring.regions.find(from);
        ring.where[old->second.type].erase(old->second.program);
        ring.regions.erase(old);
    }
    ring.regions[at] = {index, type, size, program};
    return Found{last, at};
}
} // namespace places

Found allocate_region(Allocator *self, uint32_t size, uint32_t index, uint32_t type, uint64_t program, bool top_down) {
    const Theirs &their = theirs(__builtin_return_address(0));
    if (trace && !trace->ring && self->size >= 1 << 16)
        trace->ring = self;
    if (!trace || trace->ring != self || !size)
        return their.region(self, size, index, type, program, top_down);
    if (trace->plan && !trace->odd) {
        const auto at = index < trace->plan->at.size() && type < 2 ? trace->plan->at[index][type] : none;
        if (const auto found = at == none ? std::nullopt : put(*self, at, size, index, type, program))
            return *found;
        trace->odd = true; // from here on as TT-Metal does it: all that has a place is in its books
    }
    const Found found = their.region(self, size, index, type, program, top_down);
    const auto it = found.second ? self->regions.find(*found.second) : self->regions.end();
    if (it == self->regions.end() || it->second.index != index || it->second.type != type || it->second.size != size || it->second.program != program)
        trace->odd = true;
    trace->calls.push_back({index, type, size, program, found.first ? int(*found.first) : none});
    return found;
}

void allocate_trace_programs(void *self, const void *hal, std::vector<void *> &nodes) {
    const Theirs &their = theirs(__builtin_return_address(0));
    Trace heard;
    if (wanted && their.known && !trace)
        trace = &heard;
    their.programs(self, hal, nodes);
    if (trace != &heard)
        return;
    trace = nullptr;
    // Each program asks for one place, and for another one if its kernels are not there
    std::vector<Program> programs;
    std::vector<Sent> sent;
    std::map<uint64_t, int> numbers;
    std::map<int, uint32_t> bytes;
    Waits waits;
    for (size_t i = 0; i < heard.calls.size() && !heard.odd; ++i) {
        const Call &c = heard.calls[i], *k = i + 1 < heard.calls.size() && heard.calls[i + 1].type == 1 ? &heard.calls[i + 1] : nullptr;
        heard.odd = c.type || c.index != programs.size() || (k && (k->index != c.index || k->program != c.program));
        const int number = numbers.emplace(c.program, int(numbers.size())).first->second;
        if (k)
            bytes[number] = k->size, ++i;
        programs.push_back({number, c.size, 0});
        sent.push_back(waits.add(int(sent.size()), c.last, k ? k->last : none, k));
    }
    if (heard.odd || programs.size() != nodes.size() || programs.size() < 2)
        return;
    for (Program &p : programs)
        p.big = bytes[p.kernels];
    const Steps steps(std::move(programs), int(numbers.size()));
    const double now = steps.late(sent);
    if (now < 2.) // us in all of the trace
        return;
    PlanKey key{heard.ring->size, steps.programs};
    CachedPlan plan;
    bool hit = false;
    static std::mutex cache_mu;
    static std::unordered_map<PlanKey, CachedPlan, PlanKeyHash> mem_cache;
    {
        std::lock_guard<std::mutex> lock(cache_mu);
        if (auto it = mem_cache.find(key); it != mem_cache.end()) {
            plan = it->second;
            hit = true;
        }
    }
    if (!hit) {
        auto [h1, h2] = hash_key(key);
        const std::string path = cache_path(h1, h2);
        if (!load_cached(path, h1, h2, key.size, key.programs.size(), plan)) {
            Plan computed = best(steps, heard.ring->size);
            plan.at = std::move(computed.at);
            plan.late = computed.late;
            save_cached(path, h1, h2, key.size, plan);
        }
        std::lock_guard<std::mutex> lock(cache_mu);
        mem_cache.emplace(std::move(key), plan);
    }
    if (plan.late > std::min(.9 * now, now - 2.))
        return;
    Trace again;
    again.plan = &plan;
    trace = &again;
    their.programs(self, hal, nodes);
    trace = nullptr;
    placed += !again.odd;
}

extern "C" {
// nn/cards.py. Returns how many traces have had places from here so far
int rapid_kernel_places(int on) {
    wanted = on;
    return placed;
}
// For the tests: the places of `count` programs in a ring of `size` bytes. kernels: their numbers from 0 on, rest and big: the bytes of the arguments and of the kernels. at: two for each
// program, -1: the kernels are there. Returns how long the cores wait by the model, ns, or -1: a program is too large
int64_t rapid_kernel_places_try(int count, const int *kernels, const uint32_t *rest, const uint32_t *big, uint32_t size, int64_t *at) {
    std::vector<Program> programs;
    int different = 0;
    for (int i = 0; i < count; ++i) {
        programs.push_back({kernels[i], rest[i], big[i]});
        different = std::max(different, kernels[i] + 1);
    }
    const Plan plan = best(Steps(std::move(programs), different), size);
    if (plan.at.empty())
        return none;
    for (int i = 0; i < count; ++i)
        for (int j = 0; j < 2; ++j)
            at[2 * i + j] = plan.at[i][j];
    return int64_t(1e3 * plan.late);
}
}

// Trace-driven cache simulator: LRU, S3-FIFO and Belady (OPT) hit rates.
//
//   cachesim <trace.u32> <num_keys> <capacity>...
//
// The trace is raw little-endian uint32 keys in 0..num_keys-1. One output line per
// (policy, capacity): "policy capacity hits accesses". Each (policy, capacity)
// runs on its own thread over the shared trace.
//
// Belady here evicts the key reused furthest in the future and may evict the key
// it just inserted (bypass), so no admission + eviction policy can beat it.
// S3-FIFO follows Algorithm 1 of Yang et al., SOSP 2023: 10% small FIFO, main
// FIFO with 2-bit reinsertion, ghost FIFO the size of main.
//
// Build: clang++ -std=c++17 -O3 -pthread scripts/cachesim.cpp -o scripts/cachesim

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

using u32 = uint32_t;
using u64 = uint64_t;
static const u32 NONE = 0xFFFFFFFFu;

static u64 lru(const std::vector<u32>& t, u32 K, u64 cap) {
    std::vector<u32> prev(K, NONE), next(K, NONE);
    std::vector<uint8_t> in(K, 0);
    u32 head = NONE, tail = NONE;  // head = most recent
    u64 size = 0, hits = 0;
    auto unlink = [&](u32 k) {
        if (prev[k] != NONE) next[prev[k]] = next[k]; else head = next[k];
        if (next[k] != NONE) prev[next[k]] = prev[k]; else tail = prev[k];
    };
    auto push_front = [&](u32 k) {
        prev[k] = NONE; next[k] = head;
        if (head != NONE) prev[head] = k; else tail = k;
        head = k;
    };
    for (u32 k : t) {
        if (in[k]) { hits++; unlink(k); push_front(k); continue; }
        if (cap == 0) continue;
        if (size == cap) { u32 v = tail; unlink(v); in[v] = 0; size--; }
        push_front(k); in[k] = 1; size++;
    }
    return hits;
}

static u64 s3fifo(const std::vector<u32>& t, u32 K, u64 cap) {
    if (cap == 0) return 0;
    u64 s_cap = cap / 10 ? cap / 10 : 1, m_cap = cap - s_cap ? cap - s_cap : 1;
    std::vector<uint8_t> where(K, 0), freq(K, 0);  // where: 0 none, 1 small, 2 main
    std::vector<u32> ghost_stamp(K, 0);             // 0 = not in ghost
    std::deque<u32> S, M;                           // push_front = head, back = tail
    std::deque<std::pair<u32, u32>> G;              // (key, stamp)
    u32 stamp = 0;
    u64 hits = 0;
    auto ghost_push = [&](u32 k) {
        ghost_stamp[k] = ++stamp;
        G.emplace_front(k, stamp);
        if (G.size() > m_cap) {
            auto [g, s] = G.back(); G.pop_back();
            if (ghost_stamp[g] == s) ghost_stamp[g] = 0;
        }
    };
    auto evictM = [&]() {
        while (!M.empty()) {
            u32 x = M.back(); M.pop_back();
            if (freq[x] > 0) { freq[x]--; M.push_front(x); }
            else { where[x] = 0; return; }
        }
    };
    auto evictS = [&]() {
        while (!S.empty()) {
            u32 x = S.back(); S.pop_back();
            if (freq[x] > 1) {
                where[x] = 2; M.push_front(x);
                if (M.size() > m_cap) evictM();
            } else {
                where[x] = 0; ghost_push(x); return;
            }
        }
    };
    for (u32 k : t) {
        if (where[k]) { hits++; if (freq[k] < 3) freq[k]++; continue; }
        while (S.size() + M.size() >= cap) {
            if (S.size() >= s_cap || M.empty()) evictS(); else evictM();
        }
        freq[k] = 0;
        if (ghost_stamp[k]) { ghost_stamp[k] = 0; where[k] = 2; M.push_front(k); }
        else { where[k] = 1; S.push_front(k); }
    }
    return hits;
}

static u64 belady(const std::vector<u32>& t, const std::vector<u32>& nxt, u32 K, u64 cap) {
    if (cap == 0) return 0;
    std::vector<u32> cur(K, NONE);  // next use of a cached key; NONE = not cached
    std::set<std::pair<u32, u32>> byNext;  // (next use, key); NONE sorts last = furthest
    u64 hits = 0;
    for (size_t i = 0; i < t.size(); i++) {
        u32 k = t[i];
        if (cur[k] != NONE) { hits++; byNext.erase({cur[k], k}); }
        cur[k] = nxt[i] == NONE ? NONE - 1 : nxt[i];  // keep NONE free as the "absent" flag
        byNext.insert({cur[k], k});
        if (byNext.size() > cap) {
            auto last = std::prev(byNext.end());
            cur[last->second] = NONE;
            byNext.erase(last);
        }
    }
    return hits;
}

int main(int argc, char** argv) {
    if (argc < 4) { fprintf(stderr, "usage: cachesim trace.u32 num_keys cap...\n"); return 2; }
    FILE* f = fopen(argv[1], "rb");
    if (!f) { perror(argv[1]); return 1; }
    fseek(f, 0, SEEK_END);
    size_t n = ftell(f) / 4;
    fseek(f, 0, SEEK_SET);
    std::vector<u32> t(n);
    if (fread(t.data(), 4, n, f) != n) { fprintf(stderr, "short read\n"); return 1; }
    fclose(f);
    u32 K = (u32)strtoul(argv[2], nullptr, 10);
    for (u32 k : t) if (k >= K) { fprintf(stderr, "key %u >= num_keys\n", k); return 1; }

    std::vector<u32> nxt(n), last(K, NONE);
    for (size_t i = n; i-- > 0;) { nxt[i] = last[t[i]]; last[t[i]] = (u32)i; }
    std::vector<u32>().swap(last);

    std::mutex out;
    std::vector<std::thread> threads;
    for (int a = 3; a < argc; a++) {
        u64 cap = strtoull(argv[a], nullptr, 10);
        threads.emplace_back([&, cap] { u64 h = lru(t, K, cap);
            std::lock_guard<std::mutex> g(out); printf("lru %llu %llu %zu\n", (unsigned long long)cap, (unsigned long long)h, n); fflush(stdout); });
        threads.emplace_back([&, cap] { u64 h = s3fifo(t, K, cap);
            std::lock_guard<std::mutex> g(out); printf("s3fifo %llu %llu %zu\n", (unsigned long long)cap, (unsigned long long)h, n); fflush(stdout); });
        threads.emplace_back([&, cap] { u64 h = belady(t, nxt, K, cap);
            std::lock_guard<std::mutex> g(out); printf("belady %llu %llu %zu\n", (unsigned long long)cap, (unsigned long long)h, n); fflush(stdout); });
    }
    for (auto& th : threads) th.join();
    return 0;
}

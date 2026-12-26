#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

struct Rng {
    uint64_t s[4];
    explicit Rng(uint64_t seed) {
        for (int i = 0; i < 4; ++i) {
            seed += 0x9e3779b97f4a7c15ULL;
            uint64_t z = seed;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            s[i] = z ^ (z >> 31);
        }
    }
    static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
    inline uint64_t next() {
        const uint64_t res = rotl(s[1] * 5, 7) * 9;
        const uint64_t t = s[1] << 17;
        s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
        s[2] ^= t; s[3] = rotl(s[3], 45);
        return res;
    }
    inline uint32_t randint(uint32_t n) { return static_cast<uint32_t>(next() % n); }
    inline double uniform() { return (next() >> 11) * 0x1.0p-53; }
};

struct Scheme {
    int n[3];
    int nn[3];
    int m;
    std::vector<int16_t> mat[3];

    void init(int n1, int n2, int n3, int rank) {
        n[0] = n1; n[1] = n2; n[2] = n3;
        nn[0] = n1 * n2; nn[1] = n2 * n3; nn[2] = n3 * n1;
        m = rank;
        for (int a = 0; a < 3; ++a) mat[a].assign(static_cast<size_t>(m) * nn[a], 0);
    }

    inline int16_t* row(int ax, int p) { return mat[ax].data() + static_cast<size_t>(p) * nn[ax]; }
    inline const int16_t* row(int ax, int p) const { return mat[ax].data() + static_cast<size_t>(p) * nn[ax]; }

    int max_abs() const {
        int mx = 0;
        for (int a = 0; a < 3; ++a) for (int16_t v : mat[a]) {
            int av = v < 0 ? -v : v;
            if (av > mx) mx = av;
        }
        return mx;
    }

    int nnz() const {
        int c = 0;
        for (int a = 0; a < 3; ++a) for (int16_t v : mat[a]) if (v) ++c;
        return c;
    }

    int prod_split_extra(int p) const {
        long long prod = 1;
        for (int a = 0; a < 3; ++a) {
            int mx = 1;
            const int16_t* r = row(a, p);
            for (int i = 0; i < nn[a]; ++i) {
                int av = r[i] < 0 ? -r[i] : r[i];
                if (av > mx) mx = av;
            }
            prod *= mx;
            if (prod > 100000) return 100000;
        }
        return static_cast<int>(prod - 1);
    }

    int total_split_extra() const {
        int tot = 0;
        for (int p = 0; p < m; ++p) tot += prod_split_extra(p);
        return tot;
    }

    int total_bad_entries() const {
        int c = 0;
        for (int a = 0; a < 3; ++a) for (int16_t v : mat[a]) {
            int av = v < 0 ? -v : v;
            if (av > 1) ++c;
        }
        return c;
    }

    bool validate_exact() const {
        int n1 = n[0], n2 = n[1], n3 = n[2];
        int len_u = nn[0], len_v = nn[1];
        std::vector<int64_t> acc(static_cast<size_t>(len_u) * len_v);
        std::vector<int> active;
        active.reserve(m);
        for (int k1 = 0; k1 < n3; ++k1) {
            for (int k2 = 0; k2 < n1; ++k2) {
                int k = k1 * n1 + k2;
                active.clear();
                for (int p = 0; p < m; ++p) if (row(2, p)[k] != 0) active.push_back(p);
                std::fill(acc.begin(), acc.end(), 0);
                for (int p : active) {
                    int64_t wk = row(2, p)[k];
                    const int16_t* up = row(0, p);
                    const int16_t* vp = row(1, p);
                    for (int i = 0; i < len_u; ++i) {
                        int64_t wu = wk * up[i];
                        if (!wu) continue;
                        int64_t* dst = acc.data() + static_cast<size_t>(i) * len_v;
                        for (int j = 0; j < len_v; ++j) dst[j] += wu * vp[j];
                    }
                }
                for (int i1 = 0; i1 < n1; ++i1) {
                    for (int i2 = 0; i2 < n2; ++i2) {
                        int i = i1 * n2 + i2;
                        const int64_t* dst = acc.data() + static_cast<size_t>(i) * len_v;
                        for (int j1 = 0; j1 < n2; ++j1) {
                            for (int j2 = 0; j2 < n3; ++j2) {
                                int j = j1 * n3 + j2;
                                int64_t tgt = (i2 == j1 && i1 == k2 && j2 == k1) ? 1 : 0;
                                if (dst[j] != tgt) return false;
                            }
                        }
                    }
                }
            }
        }
        return true;
    }

    static bool load_txt(const std::string& path, Scheme& out) {
        std::ifstream fin(path);
        if (!fin) return false;
        int n1, n2, n3, r;
        if (!(fin >> n1 >> n2 >> n3 >> r)) return false;
        out.init(n1, n2, n3, r);
        for (int a = 0; a < 3; ++a) {
            size_t total = static_cast<size_t>(r) * out.nn[a];
            for (size_t idx = 0; idx < total; ++idx) {
                int v;
                if (!(fin >> v)) return false;
                if (v < -30000 || v > 30000) return false;
                out.mat[a][idx] = static_cast<int16_t>(v);
            }
        }
        return true;
    }

    bool save_txt(const std::string& path) const {
        std::ofstream fout(path);
        if (!fout) return false;
        fout << n[0] << " " << n[1] << " " << n[2] << " " << m << "\n";
        for (int a = 0; a < 3; ++a) {
            size_t total = static_cast<size_t>(m) * nn[a];
            for (size_t idx = 0; idx < total; ++idx) {
                if (idx) fout << ' ';
                fout << static_cast<int>(mat[a][idx]);
            }
            fout << "\n";
        }
        return true;
    }
};

static inline int vec_gcd_sign(const int16_t* v, int len, int& sign_out) {
    int g = 0;
    sign_out = 0;
    for (int i = 0; i < len; ++i) {
        int val = v[i];
        if (val != 0) {
            if (sign_out == 0) sign_out = (val > 0 ? 1 : -1);
            int av = val < 0 ? -val : val;
            g = (g == 0) ? av : std::gcd(g, av);
            if (g == 1 && sign_out != 0) return 1;
        }
    }
    return g;
}

static inline uint64_t hash_canon(const int16_t* v, int len, int& g_out, int& s_out) {
    g_out = vec_gcd_sign(v, len, s_out);
    if (g_out == 0) return 0;
    uint64_t h = 14695981039346656037ULL;
    if (g_out == 1) {
        for (int i = 0; i < len; ++i) {
            int val = v[i] * s_out;
            h ^= static_cast<uint64_t>(val + 32768);
            h *= 1099511628211ULL;
        }
    } else {
        for (int i = 0; i < len; ++i) {
            int val = (v[i] / g_out) * s_out;
            h ^= static_cast<uint64_t>(val + 32768);
            h *= 1099511628211ULL;
        }
    }
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    return h == 0 ? 1 : h;
}

static inline bool canon_equal(const int16_t* a, int ga, int sa, const int16_t* b, int gb, int sb, int len) {
    if (ga == 0 || gb == 0) return false;
    if (ga == 1 && gb == 1) {
        if (sa == sb) return std::memcmp(a, b, len * sizeof(int16_t)) == 0;
        for (int i = 0; i < len; ++i) if (a[i] != -b[i]) return false;
        return true;
    }
    for (int i = 0; i < len; ++i) {
        if ((a[i] / ga) * sa != (b[i] / gb) * sb) return false;
    }
    return true;
}

// Smart exact decomposition of an arbitrary Z scheme into a 100% ZT scheme!
// For each product p with max_abs > 1 on an axis, splits it into k ternary vectors
// biased to keep one piece ultra-sparse (e.g. only the |x|>1 residual!) to maximize buds!
static Scheme split_to_zt(const Scheme& src, Rng& rng, int variant) {
    // Build existing hash set of ternary vectors on each axis to bias splits towards collisions!
    std::unordered_map<uint64_t, int> exist[3];
    for (int a = 0; a < 3; ++a) {
        for (int p = 0; p < src.m; ++p) {
            int g, s;
            uint64_t h = hash_canon(src.row(a, p), src.nn[a], g, s);
            if (h) exist[a][h]++;
        }
    }

    std::vector<std::vector<int16_t>> out_rows[3];
    for (int p = 0; p < src.m; ++p) {
        // Decompose each factor a into a list of ternary vectors summing to src.row(a, p)
        std::vector<std::vector<int16_t>> parts[3];
        for (int a = 0; a < 3; ++a) {
            const int16_t* r = src.row(a, p);
            int len = src.nn[a];
            int mx = 1;
            for (int i = 0; i < len; ++i) {
                int av = r[i] < 0 ? -r[i] : r[i];
                if (av > mx) mx = av;
            }
            if (mx <= 1) {
                parts[a].emplace_back(r, r + len);
            } else {
                parts[a].assign(mx, std::vector<int16_t>(len, 0));
                if (variant == 0) {
                    // Sparse residual split: put all |v|>=1 into part 0, excess |v|>=2 into part 1, etc.
                    // Part 1..mx-1 are ULTRA-SPARSE (often weight 1 or 2 -> instant buds!)
                    for (int i = 0; i < len; ++i) {
                        int v = r[i];
                        int sgn = (v > 0) ? 1 : (v < 0 ? -1 : 0);
                        int av = v < 0 ? -v : v;
                        for (int k = 0; k < av; ++k) parts[a][k][i] = static_cast<int16_t>(sgn);
                    }
                } else {
                    // Random balanced / bud-seeking split of +/-1 entries among the mx parts!
                    for (int i = 0; i < len; ++i) {
                        int v = r[i];
                        if (v == 0) continue;
                        int sgn = (v > 0) ? 1 : -1;
                        int av = v < 0 ? -v : v;
                        if (av == mx) {
                            for (int k = 0; k < mx; ++k) parts[a][k][i] = static_cast<int16_t>(sgn);
                        } else {
                            // Choose av distinct slots among 0..mx-1
                            int perm[16];
                            for (int k = 0; k < mx; ++k) perm[k] = k;
                            for (int k = 0; k < av; ++k) {
                                int j = k + rng.randint(mx - k);
                                std::swap(perm[k], perm[j]);
                                parts[a][perm[k]][i] = static_cast<int16_t>(sgn);
                            }
                        }
                    }
                }
            }
        }
        // Cartesian product of parts[0] x parts[1] x parts[2]
        for (const auto& pu : parts[0]) {
            for (const auto& pv : parts[1]) {
                for (const auto& pw : parts[2]) {
                    out_rows[0].push_back(pu);
                    out_rows[1].push_back(pv);
                    out_rows[2].push_back(pw);
                }
            }
        }
    }

    Scheme dst;
    int nm = static_cast<int>(out_rows[0].size());
    dst.init(src.n[0], src.n[1], src.n[2], nm);
    for (int a = 0; a < 3; ++a) {
        for (int p = 0; p < nm; ++p) {
            std::memcpy(dst.row(a, p), out_rows[a][p].data(), dst.nn[a] * sizeof(int16_t));
        }
    }
    return dst;
}

struct OptState {
    Scheme sc;
    int cap;
    std::vector<uint64_t> hval[3];
    std::vector<int> gval[3];
    std::vector<int> sval[3];
    std::vector<int> p_mx[3]; // max_abs of each factor for product p
    std::vector<int> p_bad_ent; // count of |x|>1 in product p
    std::vector<int> bad_prods;
    std::vector<int> bad_pos;
    int tot_split_extra = 0;
    int tot_bad_entries = 0;

    std::unordered_map<uint64_t, std::vector<int>> buckets[3];
    std::vector<uint64_t> active_hashes[3];
    std::unordered_map<uint64_t, int> active_pos[3];

    void init_from(const Scheme& s, int c_cap) {
        sc = s;
        cap = c_cap;
        rebuild_index();
    }

    void add_active(int ax, uint64_t h) {
        if (active_pos[ax].find(h) == active_pos[ax].end()) {
            active_pos[ax][h] = static_cast<int>(active_hashes[ax].size());
            active_hashes[ax].push_back(h);
        }
    }

    void remove_active(int ax, uint64_t h) {
        auto it = active_pos[ax].find(h);
        if (it != active_pos[ax].end()) {
            int pos = it->second;
            uint64_t last = active_hashes[ax].back();
            active_hashes[ax][pos] = last;
            active_pos[ax][last] = pos;
            active_hashes[ax].pop_back();
            active_pos[ax].erase(it);
        }
    }

    inline int calc_extra(int p) const {
        long long pr = 1LL * p_mx[0][p] * p_mx[1][p] * p_mx[2][p];
        return static_cast<int>(std::min(pr - 1, 100000LL));
    }

    void recompute_prod_stats(int p) {
        int old_ex = calc_extra(p);
        int old_be = p_bad_ent[p];
        int nbe = 0;
        for (int a = 0; a < 3; ++a) {
            const int16_t* r = sc.row(a, p);
            int mx = 1;
            for (int i = 0; i < sc.nn[a]; ++i) {
                int av = r[i] < 0 ? -r[i] : r[i];
                if (av > 1) ++nbe;
                if (av > mx) mx = av;
            }
            p_mx[a][p] = mx;
        }
        p_bad_ent[p] = nbe;
        int new_ex = calc_extra(p);
        tot_split_extra += (new_ex - old_ex);
        tot_bad_entries += (nbe - old_be);
        if (old_be == 0 && nbe > 0) {
            bad_pos[p] = static_cast<int>(bad_prods.size());
            bad_prods.push_back(p);
        } else if (old_be > 0 && nbe == 0) {
            int pos = bad_pos[p];
            if (pos >= 0) {
                int last = bad_prods.back();
                bad_prods[pos] = last;
                bad_pos[last] = pos;
                bad_prods.pop_back();
                bad_pos[p] = -1;
            }
        }
    }

    void insert_idx(int ax, int p) {
        uint64_t h = hash_canon(sc.row(ax, p), sc.nn[ax], gval[ax][p], sval[ax][p]);
        hval[ax][p] = h;
        if (h) {
            auto& b = buckets[ax][h];
            b.push_back(p);
            if (b.size() == 2) add_active(ax, h);
        }
    }

    void erase_idx(int ax, int p) {
        uint64_t h = hval[ax][p];
        if (!h) return;
        auto it = buckets[ax].find(h);
        if (it != buckets[ax].end()) {
            auto& b = it->second;
            for (size_t i = 0; i < b.size(); ++i) {
                if (b[i] == p) { b[i] = b.back(); b.pop_back(); break; }
            }
            if (b.size() < 2) remove_active(ax, h);
            if (b.empty()) buckets[ax].erase(it);
        }
        hval[ax][p] = 0;
    }

    void rebuild_index() {
        tot_split_extra = 0;
        tot_bad_entries = 0;
        p_bad_ent.assign(sc.m, 0);
        bad_pos.assign(sc.m, -1);
        bad_prods.clear();
        for (int a = 0; a < 3; ++a) {
            hval[a].assign(sc.m, 0);
            gval[a].assign(sc.m, 0);
            sval[a].assign(sc.m, 0);
            p_mx[a].assign(sc.m, 1);
            buckets[a].clear();
            active_hashes[a].clear();
            active_pos[a].clear();
            buckets[a].reserve(sc.m * 2);
            for (int p = 0; p < sc.m; ++p) insert_idx(a, p);
        }
        for (int p = 0; p < sc.m; ++p) recompute_prod_stats(p);
    }

    void delete_product(int p) {
        int last = sc.m - 1;
        tot_split_extra -= calc_extra(p);
        tot_bad_entries -= p_bad_ent[p];
        if (bad_pos[p] >= 0) {
            int pos = bad_pos[p];
            int lp = bad_prods.back();
            bad_prods[pos] = lp;
            bad_pos[lp] = pos;
            bad_prods.pop_back();
            bad_pos[p] = -1;
        }
        for (int a = 0; a < 3; ++a) erase_idx(a, p);
        if (p != last) {
            if (bad_pos[last] >= 0) {
                int pos = bad_pos[last];
                bad_prods[pos] = p;
                bad_pos[p] = pos;
                bad_pos[last] = -1;
            }
            p_bad_ent[p] = p_bad_ent[last];
            for (int a = 0; a < 3; ++a) {
                p_mx[a][p] = p_mx[a][last];
                erase_idx(a, last);
                std::memcpy(sc.row(a, p), sc.row(a, last), sc.nn[a] * sizeof(int16_t));
            }
            sc.m--;
            p_bad_ent.pop_back(); bad_pos.pop_back();
            for (int a = 0; a < 3; ++a) {
                sc.mat[a].resize(static_cast<size_t>(sc.m) * sc.nn[a]);
                hval[a].pop_back(); gval[a].pop_back(); sval[a].pop_back(); p_mx[a].pop_back();
                insert_idx(a, p);
            }
        } else {
            sc.m--;
            p_bad_ent.pop_back(); bad_pos.pop_back();
            for (int a = 0; a < 3; ++a) {
                sc.mat[a].resize(static_cast<size_t>(sc.m) * sc.nn[a]);
                hval[a].pop_back(); gval[a].pop_back(); sval[a].pop_back(); p_mx[a].pop_back();
            }
        }
    }

    bool try_reduce_around(int p) {
        if (p < 0 || p >= sc.m) return false;
        for (int a = 0; a < 3; ++a) {
            if (gval[a][p] == 0) { delete_product(p); return true; }
        }
        for (int ax_free = 0; ax_free < 3; ++ax_free) {
            int ax1 = (ax_free + 1) % 3, ax2 = (ax_free + 2) % 3;
            uint64_t h1 = hval[ax1][p];
            auto it1 = buckets[ax1].find(h1);
            if (it1 == buckets[ax1].end() || it1->second.size() < 2) continue;
            uint64_t h2 = hval[ax2][p];
            auto it2 = buckets[ax2].find(h2);
            if (it2 == buckets[ax2].end() || it2->second.size() < 2) continue;
            const auto& cand = (it1->second.size() <= it2->second.size()) ? it1->second : it2->second;
            for (int q : cand) {
                if (q == p) continue;
                if (hval[ax1][q] != h1 || hval[ax2][q] != h2) continue;
                if (!canon_equal(sc.row(ax1, p), gval[ax1][p], sval[ax1][p], sc.row(ax1, q), gval[ax1][q], sval[ax1][q], sc.nn[ax1])) continue;
                if (!canon_equal(sc.row(ax2, p), gval[ax2][p], sval[ax2][p], sc.row(ax2, q), gval[ax2][q], sval[ax2][q], sc.nn[ax2])) continue;
                int np = gval[ax1][p] * sval[ax1][p] * gval[ax2][p] * sval[ax2][p];
                int nq = gval[ax1][q] * sval[ax1][q] * gval[ax2][q] * sval[ax2][q];
                int keep = -1, drop = -1, mult = 0;
                if (np % nq == 0) { keep = q; drop = p; mult = np / nq; }
                else if (nq % np == 0) { keep = p; drop = q; mult = nq / np; }
                else continue;
                const int16_t* rk = sc.row(ax_free, keep);
                const int16_t* rd = sc.row(ax_free, drop);
                bool ok = true;
                for (int i = 0; i < sc.nn[ax_free]; ++i) {
                    int nv = rk[i] + mult * rd[i];
                    if (nv < -cap || nv > cap) { ok = false; break; }
                }
                if (!ok) continue;
                erase_idx(ax_free, keep);
                int16_t* rkm = sc.row(ax_free, keep);
                for (int i = 0; i < sc.nn[ax_free]; ++i) rkm[i] = static_cast<int16_t>(rkm[i] + mult * rd[i]);
                insert_idx(ax_free, keep);
                recompute_prod_stats(keep);
                if (gval[ax_free][keep] == 0) {
                    int hi = std::max(keep, drop), lo = std::min(keep, drop);
                    delete_product(hi);
                    delete_product(lo);
                } else {
                    delete_product(drop);
                }
                return true;
            }
        }
        return false;
    }

    int reduce_all() {
        int red = 0;
        bool prog = true;
        while (prog) {
            prog = false;
            for (int p = 0; p < sc.m; ++p) {
                if (try_reduce_around(p)) { ++red; prog = true; break; }
            }
        }
        return red;
    }

    // Objective for Phase 1: minimize split_cost (rank + split_extra) primarily, bad_entries secondarily!
    inline double phase1_delta(int p, int q, int ax_add, int ax_sub, const int16_t* nap, const int16_t* nsq) const {
        int mx_p[3] = {p_mx[0][p], p_mx[1][p], p_mx[2][p]};
        int mx_q[3] = {p_mx[0][q], p_mx[1][q], p_mx[2][q]};
        int nmx_ap = 1, nbe_ap = 0, obe_ap = 0;
        const int16_t* oap = sc.row(ax_add, p);
        for (int i = 0; i < sc.nn[ax_add]; ++i) {
            int av = nap[i] < 0 ? -nap[i] : nap[i];
            if (av > 1) ++nbe_ap;
            if (av > nmx_ap) nmx_ap = av;
            int ov = oap[i] < 0 ? -oap[i] : oap[i];
            if (ov > 1) ++obe_ap;
        }
        int nmx_sq = 1, nbe_sq = 0, obe_sq = 0;
        const int16_t* osq = sc.row(ax_sub, q);
        for (int i = 0; i < sc.nn[ax_sub]; ++i) {
            int av = nsq[i] < 0 ? -nsq[i] : nsq[i];
            if (av > 1) ++nbe_sq;
            if (av > nmx_sq) nmx_sq = av;
            int ov = osq[i] < 0 ? -osq[i] : osq[i];
            if (ov > 1) ++obe_sq;
        }
        int old_ex = calc_extra(p) + calc_extra(q);
        mx_p[ax_add] = nmx_ap;
        mx_q[ax_sub] = nmx_sq;
        int new_ex = (mx_p[0] * mx_p[1] * mx_p[2] - 1) + (mx_q[0] * mx_q[1] * mx_q[2] - 1);
        int d_ex = new_ex - old_ex;
        int d_be = (nbe_ap - obe_ap) + (nbe_sq - obe_sq);
        return 10.0 * d_ex + 1.0 * d_be;
    }

    bool try_flip(int ax_lock, int p, int q, int ax_add, int alpha, double sa_temp, Rng& rng) {
        if (p == q) return false;
        int ax_sub = 3 - ax_lock - ax_add;
        if (!canon_equal(sc.row(ax_lock, p), gval[ax_lock][p], sval[ax_lock][p],
                         sc.row(ax_lock, q), gval[ax_lock][q], sval[ax_lock][q], sc.nn[ax_lock])) return false;
        int gp = gval[ax_lock][p] * sval[ax_lock][p];
        int gq = gval[ax_lock][q] * sval[ax_lock][q];
        if (gp % gq != 0) return false;
        int k = gp / gq;
        int ka = k * alpha;

        const int16_t* ap = sc.row(ax_add, p);
        const int16_t* aq = sc.row(ax_add, q);
        const int16_t* sp = sc.row(ax_sub, p);
        const int16_t* sq = sc.row(ax_sub, q);
        int la = sc.nn[ax_add], ls = sc.nn[ax_sub];
        int16_t nap[256], nsq[256];
        for (int i = 0; i < la; ++i) {
            int nv = ap[i] + alpha * aq[i];
            if (nv < -cap || nv > cap) return false;
            nap[i] = static_cast<int16_t>(nv);
        }
        for (int i = 0; i < ls; ++i) {
            int nv = sq[i] - ka * sp[i];
            if (nv < -cap || nv > cap) return false;
            nsq[i] = static_cast<int16_t>(nv);
        }
        if (sa_temp >= 0.0) {
            double d = phase1_delta(p, q, ax_add, ax_sub, nap, nsq);
            if (d > 1e-9) {
                if (sa_temp < 1e-9) return false;
                if (rng.uniform() >= std::exp(-d / sa_temp)) return false;
            }
        }
        erase_idx(ax_add, p);
        erase_idx(ax_sub, q);
        std::memcpy(sc.row(ax_add, p), nap, la * sizeof(int16_t));
        std::memcpy(sc.row(ax_sub, q), nsq, ls * sizeof(int16_t));
        insert_idx(ax_add, p);
        insert_idx(ax_sub, q);
        recompute_prod_stats(p);
        recompute_prod_stats(q);
        if (try_reduce_around(p)) reduce_all();
        else if (q < sc.m && try_reduce_around(q)) reduce_all();
        return true;
    }

    double sandwich_delta(int ax, int a, int b, int s, bool& ok) const {
        ok = true;
        int m_row = ax, m_col = (ax + 2) % 3;
        int rs = sc.n[(ax + 1) % 3], cr = sc.n[(ax + 2) % 3], cs = sc.n[ax];
        double delta = 0.0;
        for (int p = 0; p < sc.m; ++p) {
            const int16_t* mr = sc.row(m_row, p);
            const int16_t* mc = sc.row(m_col, p);
            bool ch_r = false, ch_c = false;
            int d_be = 0;
            for (int j = 0; j < rs; ++j) {
                int oa = mr[a * rs + j];
                if (!oa) continue;
                int ov = mr[b * rs + j];
                int nv = ov - s * oa;
                if (nv < -cap || nv > cap) { ok = false; return 0.0; }
                ch_r = true;
                int aov = ov < 0 ? -ov : ov, anv = nv < 0 ? -nv : nv;
                if (anv > 1) ++d_be;
                if (aov > 1) --d_be;
            }
            for (int i = 0; i < cr; ++i) {
                int ob = mc[i * cs + b];
                if (!ob) continue;
                int ov = mc[i * cs + a];
                int nv = ov + s * ob;
                if (nv < -cap || nv > cap) { ok = false; return 0.0; }
                ch_c = true;
                int aov = ov < 0 ? -ov : ov, anv = nv < 0 ? -nv : nv;
                if (anv > 1) ++d_be;
                if (aov > 1) --d_be;
            }
            if (!ch_r && !ch_c) continue;
            int nmx[3] = {p_mx[0][p], p_mx[1][p], p_mx[2][p]};
            if (ch_r) {
                int mx = 1;
                for (int r_i = 0; r_i < sc.n[ax]; ++r_i) {
                    for (int j = 0; j < rs; ++j) {
                        int v = (r_i == b) ? (mr[b * rs + j] - s * mr[a * rs + j]) : mr[r_i * rs + j];
                        int av = v < 0 ? -v : v;
                        if (av > mx) mx = av;
                    }
                }
                nmx[m_row] = mx;
            }
            if (ch_c) {
                int mx = 1;
                for (int i = 0; i < cr; ++i) {
                    for (int c_j = 0; c_j < cs; ++c_j) {
                        int v = (c_j == a) ? (mc[i * cs + a] + s * mc[i * cs + b]) : mc[i * cs + c_j];
                        int av = v < 0 ? -v : v;
                        if (av > mx) mx = av;
                    }
                }
                nmx[m_col] = mx;
            }
            int d_ex = (nmx[0] * nmx[1] * nmx[2] - 1) - calc_extra(p);
            delta += 10.0 * d_ex + 1.0 * d_be;
        }
        return delta;
    }

    bool apply_sandwich(int ax, int a, int b, int s) {
        int m_row = ax, m_col = (ax + 2) % 3;
        int rs = sc.n[(ax + 1) % 3], cr = sc.n[(ax + 2) % 3], cs = sc.n[ax];
        for (int p = 0; p < sc.m; ++p) {
            int16_t* mr = sc.row(m_row, p);
            for (int j = 0; j < rs; ++j) mr[b * rs + j] = static_cast<int16_t>(mr[b * rs + j] - s * mr[a * rs + j]);
            int16_t* mc = sc.row(m_col, p);
            for (int i = 0; i < cr; ++i) mc[i * cs + a] = static_cast<int16_t>(mc[i * cs + a] + s * mc[i * cs + b]);
        }
        rebuild_index();
        reduce_all();
        return true;
    }

    int greedy_phase1(Rng& rng) {
        int moved = 0;
        std::vector<int> bp = bad_prods;
        for (int p : bp) {
            if (p >= sc.m || p_bad_ent[p] == 0) continue;
            bool okp = false;
            for (int ax = 0; ax < 3 && !okp; ++ax) {
                auto it = buckets[ax].find(hval[ax][p]);
                if (it == buckets[ax].end() || it->second.size() < 2) continue;
                std::vector<int> peers = it->second;
                for (int q : peers) {
                    if (q == p || q >= sc.m) continue;
                    for (int off = 1; off <= 2 && !okp; ++off) {
                        int aa = (ax + off) % 3;
                        for (int al : {-1, 1}) {
                            if (try_flip(ax, p, q, aa, al, 0.0, rng)) { ++moved; okp = true; break; }
                            if (try_flip(ax, q, p, aa, al, 0.0, rng)) { ++moved; okp = true; break; }
                        }
                    }
                }
            }
        }
        double best_d = -1e-9;
        int bax = -1, ba = -1, bb = -1, bs = 0;
        for (int ax = 0; ax < 3; ++ax) {
            int dim = sc.n[ax];
            for (int a = 0; a < dim; ++a) {
                for (int b = 0; b < dim; ++b) {
                    if (a == b) continue;
                    for (int s : {-1, 1}) {
                        bool ok = false;
                        double d = sandwich_delta(ax, a, b, s, ok);
                        if (ok && d < best_d) { best_d = d; bax = ax; ba = a; bb = b; bs = s; }
                    }
                }
            }
        }
        if (bax >= 0) { apply_sandwich(bax, ba, bb, bs); ++moved; }
        return moved;
    }

    // Pure ZT (cap=1) random flip step for Phase 3 rank reduction!
    bool random_zt_flip(Rng& rng) {
        size_t s0 = active_hashes[0].size(), s1 = active_hashes[1].size(), s2 = active_hashes[2].size();
        size_t tot = s0 + s1 + s2;
        if (tot == 0) return false;
        size_t pk = rng.next() % tot;
        int ax = (pk < s0) ? 0 : ((pk < s0 + s1) ? (pk -= s0, 1) : (pk -= s0 + s1, 2));
        const auto& b = buckets[ax][active_hashes[ax][pk]];
        int bsz = static_cast<int>(b.size());
        if (bsz < 2) return false;
        int i1 = rng.randint(bsz), i2 = rng.randint(bsz - 1);
        if (i2 >= i1) ++i2;
        int p = b[i1], q = b[i2];
        int aa = (ax + 1 + rng.randint(2)) % 3;
        int al = (rng.next() & 1) ? 1 : -1;
        if (try_flip(ax, p, q, aa, al, -1.0, rng)) return true;
        return try_flip(ax, p, q, aa, -al, -1.0, rng);
    }

    bool try_zt_plus(Rng& rng, int max_tries = 128) {
        if (sc.m < 2) return false;
        int bp = -1, bq = -1, ba0 = 0, bs1 = 1, bs2 = 1, bscore = -1000000;
        for (int t = 0; t < max_tries; ++t) {
            int p = rng.randint(sc.m), q = rng.randint(sc.m - 1);
            if (q >= p) ++q;
            int a0 = rng.randint(3), a1 = (a0 + 1) % 3, a2 = (a0 + 2) % 3;
            if (hval[a0][p] == hval[a0][q] || hval[a1][p] == hval[a1][q] || hval[a2][p] == hval[a2][q]) continue;
            int s1 = (rng.next() & 1) ? 1 : -1, s2 = (rng.next() & 1) ? 1 : -1;
            const int16_t *u1 = sc.row(a0, p), *u2 = sc.row(a0, q);
            const int16_t *v1 = sc.row(a1, p), *v2 = sc.row(a1, q);
            const int16_t *w1 = sc.row(a2, p), *w2 = sc.row(a2, q);
            int16_t nu[256], nv[256], nw[256];
            bool ok = true; int nnz_s = 0;
            for (int i = 0; i < sc.nn[a0]; ++i) { int x = u1[i] + s1 * u2[i]; if (x < -1 || x > 1) { ok = false; break; } nu[i] = x; if (x) ++nnz_s; }
            if (!ok) continue;
            for (int i = 0; i < sc.nn[a1]; ++i) { int x = v2[i] - s1 * s2 * v1[i]; if (x < -1 || x > 1) { ok = false; break; } nv[i] = x; if (x) ++nnz_s; }
            if (!ok) continue;
            for (int i = 0; i < sc.nn[a2]; ++i) { int x = s2 * w2[i] - w1[i]; if (x < -1 || x > 1) { ok = false; break; } nw[i] = x; if (x) ++nnz_s; }
            if (!ok) continue;
            int g, s;
            uint64_t hu = hash_canon(nu, sc.nn[a0], g, s);
            uint64_t hv = hash_canon(nv, sc.nn[a1], g, s);
            uint64_t hw = hash_canon(nw, sc.nn[a2], g, s);
            int scv = -nnz_s + (hu && buckets[a0].count(hu) ? 400 : 0) + (hv && buckets[a1].count(hv) ? 400 : 0) + (hw && buckets[a2].count(hw) ? 400 : 0);
            if (scv > bscore) { bscore = scv; bp = p; bq = q; ba0 = a0; bs1 = s1; bs2 = s2; if (scv >= 350) break; }
        }
        if (bp < 0) return false;
        int p = bp, q = bq, a0 = ba0, a1 = (a0 + 1) % 3, a2 = (a0 + 2) % 3, s1 = bs1, s2 = bs2;
        int r3 = sc.m++;
        p_bad_ent.push_back(0); bad_pos.push_back(-1);
        for (int a = 0; a < 3; ++a) {
            sc.mat[a].resize(static_cast<size_t>(sc.m) * sc.nn[a], 0);
            hval[a].push_back(0); gval[a].push_back(0); sval[a].push_back(0); p_mx[a].push_back(1);
        }
        erase_idx(a0, p); erase_idx(a1, q);
        int16_t *u1 = sc.row(a0, p), *v2 = sc.row(a1, q);
        const int16_t *u2 = sc.row(a0, q), *v1 = sc.row(a1, p), *w1 = sc.row(a2, p), *w2 = sc.row(a2, q);
        int16_t *u3 = sc.row(a0, r3), *v3 = sc.row(a1, r3), *w3 = sc.row(a2, r3);
        for (int i = 0; i < sc.nn[a0]; ++i) { u3[i] = static_cast<int16_t>(s1 * u2[i]); u1[i] = static_cast<int16_t>(u1[i] + s1 * u2[i]); }
        for (int i = 0; i < sc.nn[a1]; ++i) { v3[i] = v1[i]; v2[i] = static_cast<int16_t>(v2[i] - s1 * s2 * v1[i]); }
        for (int i = 0; i < sc.nn[a2]; ++i) { w3[i] = static_cast<int16_t>(s2 * w2[i] - w1[i]); }
        insert_idx(a0, p); insert_idx(a1, q); insert_idx(a0, r3); insert_idx(a1, r3); insert_idx(a2, r3);
        reduce_all();
        return true;
    }
};

int main(int argc, char** argv) {
    std::string in_path, out_path;
    int glob_zt = 999999;
    double p1_sec = 4.0;
    double p3_sec = 6.0;
    int cap = 3;
    uint64_t seed = 2026;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--in" && i + 1 < argc) in_path = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--glob-zt" && i + 1 < argc) glob_zt = std::atoi(argv[++i]);
        else if (a == "--p1-sec" && i + 1 < argc) p1_sec = std::atof(argv[++i]);
        else if (a == "--p3-sec" && i + 1 < argc) p3_sec = std::atof(argv[++i]);
        else if (a == "--cap" && i + 1 < argc) cap = std::atoi(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = std::stoull(argv[++i]);
    }

    Scheme init_sc;
    if (!Scheme::load_txt(in_path, init_sc) || !init_sc.validate_exact()) {
        std::cerr << "Failed to load/validate " << in_path << "\n";
        return 1;
    }
    int init_mx = init_sc.max_abs();
    if (init_mx > cap) cap = init_mx;

    auto t0 = std::chrono::steady_clock::now();
    Rng rng(seed);
    OptState st;
    st.init_from(init_sc, cap);

    Scheme best_p1 = st.sc;
    int best_eff_m = st.sc.m + st.tot_split_extra;
    int best_be = st.tot_bad_entries;

    auto check_p1 = [&]() {
        int em = st.sc.m + st.tot_split_extra;
        int be = st.tot_bad_entries;
        if (em < best_eff_m || (em == best_eff_m && be < best_be)) {
            best_eff_m = em;
            best_be = be;
            best_p1 = st.sc;
        }
    };

    // Phase 1: Minimize split_cost (= m + split_extra) using greedy + targeted SA!
    for (int r = 0; r < 50; ++r) {
        if (st.greedy_phase1(rng) == 0) break;
        check_p1();
        if (best_be == 0) break;
    }
    int ep = 0;
    while (best_be > 0) {
        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (el >= p1_sec) break;
        ++ep;
        if (ep % 2 == 1) st.init_from(best_p1, cap);
        double T_hi = (ep % 2 == 0) ? 25.0 : 12.0;
        double T_lo = 0.2;
        int nsteps = 2500;
        for (int s = 0; s < nsteps && best_be > 0; ++s) {
            double T = T_hi * std::pow(T_lo / T_hi, static_cast<double>(s) / nsteps);
            if ((s & 63) == 0) {
                int ax = rng.randint(3);
                int a = rng.randint(st.sc.n[ax]), b = rng.randint(st.sc.n[ax] - 1);
                if (b >= a) ++b;
                int sgn = (rng.next() & 1) ? 1 : -1;
                bool ok = false;
                double d = st.sandwich_delta(ax, a, b, sgn, ok);
                if (ok && (d <= 0.0 || rng.uniform() < std::exp(-d / T))) {
                    st.apply_sandwich(ax, a, b, sgn);
                }
            } else if (!st.bad_prods.empty() && rng.uniform() < 0.8) {
                int p = st.bad_prods[rng.randint(static_cast<uint32_t>(st.bad_prods.size()))];
                int ax = rng.randint(3);
                auto it = st.buckets[ax].find(st.hval[ax][p]);
                if (it != st.buckets[ax].end() && it->second.size() >= 2) {
                    int q = it->second[rng.randint(static_cast<uint32_t>(it->second.size()))];
                    if (q != p) {
                        int aa = (ax + 1 + rng.randint(2)) % 3;
                        int al = (rng.next() & 1) ? 1 : -1;
                        if (rng.next() & 1) st.try_flip(ax, p, q, aa, al, T, rng);
                        else st.try_flip(ax, q, p, aa, al, T, rng);
                    }
                }
            } else {
                size_t s0 = st.active_hashes[0].size(), s1 = st.active_hashes[1].size(), s2 = st.active_hashes[2].size();
                size_t tot = s0 + s1 + s2;
                if (tot > 0) {
                    size_t pk = rng.next() % tot;
                    int ax = (pk < s0) ? 0 : ((pk < s0 + s1) ? (pk -= s0, 1) : (pk -= s0 + s1, 2));
                    const auto& b = st.buckets[ax][st.active_hashes[ax][pk]];
                    if (b.size() >= 2) {
                        int i1 = rng.randint(static_cast<uint32_t>(b.size()));
                        int i2 = rng.randint(static_cast<uint32_t>(b.size()) - 1);
                        if (i2 >= i1) ++i2;
                        st.try_flip(ax, b[i1], b[i2], (ax + 1 + rng.randint(2)) % 3, (rng.next() & 1) ? 1 : -1, T, rng);
                    }
                }
            }
            check_p1();
        }
        for (int r = 0; r < 15 && best_be > 0; ++r) {
            if (st.greedy_phase1(rng) == 0) break;
            check_p1();
        }
    }

    // Phase 2: Exact smart split into 100% ZT!
    Scheme zt_best = split_to_zt(best_p1, rng, 0);
    // Immediate ZT reduction check!
    OptState zst;
    zst.init_from(zt_best, 1);
    zst.reduce_all();
    zt_best = zst.sc;
    int split_start_m = zt_best.m;

    // Phase 3: Pure ZT (cap=1) pool-based flip-graph + plus-transition rank reduction!
    auto t3 = std::chrono::steady_clock::now();
    if (p3_sec > 0.0) {
        std::vector<Scheme> pool;
        pool.push_back(zt_best);
        // Seed initial alternative splits if we had non-ternary entries
        if (best_be > 0) {
            for (int v = 0; v < 4; ++v) {
                Scheme alt = split_to_zt(best_p1, rng, 1);
                zst.init_from(alt, 1);
                zst.reduce_all();
                if (zst.sc.m < zt_best.m) {
                    zt_best = zst.sc;
                    pool.clear();
                    pool.push_back(zt_best);
                } else if (zst.sc.m == zt_best.m && pool.size() < 8) {
                    pool.push_back(zst.sc);
                }
            }
        }
        int rep = 0;
        while (true) {
            double el3 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t3).count();
            if (el3 >= p3_sec) break;
            ++rep;
            // Pick random parent from pool!
            zst.init_from(pool[rng.randint(static_cast<uint32_t>(pool.size()))], 1);
            int no_drop = 0;
            int max_plus_p3 = (rep % 3 == 0) ? 3 : 2;
            int step_budget = 120000;
            for (int step = 0; step < step_budget; ++step) {
                if ((step & 4095) == 0) {
                    double el_now = std::chrono::duration<double>(std::chrono::steady_clock::now() - t3).count();
                    if (el_now >= p3_sec) break;
                }
                int pm = zst.sc.m;
                if (zst.random_zt_flip(rng)) {
                    if (zst.sc.m < pm) {
                        no_drop = 0;
                        if (zst.sc.m < zt_best.m) {
                            zt_best = zst.sc;
                            pool.clear();
                            pool.push_back(zt_best);
                        } else if (zst.sc.m == zt_best.m && pool.size() < 24 && (rng.next() & 7) == 0) {
                            pool.push_back(zst.sc);
                        }
                    } else {
                        ++no_drop;
                    }
                } else {
                    no_drop += 50;
                }
                if (no_drop >= 20000) {
                    if (zst.sc.m < zt_best.m + max_plus_p3) {
                        zst.try_zt_plus(rng, 96);
                        if (zst.sc.m < zt_best.m) {
                            zt_best = zst.sc;
                            pool.clear();
                            pool.push_back(zt_best);
                        }
                        no_drop = 0;
                    } else {
                        break;
                    }
                }
            }
            if (zst.sc.m == zt_best.m && pool.size() < 24) pool.push_back(zst.sc);
        }
    }

    // Final exact verification!
    if (zt_best.max_abs() > 1 || !zt_best.validate_exact()) {
        std::cerr << "[BUG] Final ZT scheme failed validation!\n";
        return 3;
    }
    double tot_el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    bool beat = (zt_best.m < glob_zt);
    if (beat && !out_path.empty()) {
        zt_best.save_txt(out_path);
    }
    std::cout << "[ZTSPLIT] " << init_sc.n[0] << "x" << init_sc.n[1] << "x" << init_sc.n[2]
              << " Z=" << init_sc.m << " globZT=" << glob_zt
              << " | p1_eff=" << best_eff_m << " (be=" << best_be << ")"
              << " | split_m=" << split_start_m << " -> final_ZT=" << zt_best.m
              << " (delta=" << (zt_best.m - glob_zt) << ", beat=" << (beat ? "YES" : "NO") << ")"
              << " t=" << tot_el << "s\n";
    return 0;
}

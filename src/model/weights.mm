#include "model/weights.h"
#include "base/json.h"
#include "base/simd.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <fcntl.h>
#include <filesystem>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>

void WeightStore::open(const std::string& dir) {
    std::vector<std::string> files;
    for (auto& e : std::filesystem::directory_iterator(dir))
        if (e.path().extension() == ".safetensors") files.push_back(e.path().string());
    std::sort(files.begin(), files.end());
    check(!files.empty(), "no safetensors in " + dir);
    for (auto& path : files) {
        Shard sh;
        sh.map = std::make_unique<FileMap>(path);
        sh.fd = ::open(path.c_str(), O_RDONLY);
        check(sh.fd >= 0, "cannot open " + path);
        fcntl(sh.fd, F_NOCACHE, 1);   // one-shot copy: keep the page cache for the n-gram table
        const uint8_t* base = (const uint8_t*)sh.map->base;
        uint64_t hlen = 0;
        memcpy(&hlen, base, 8);
        check(8 + hlen <= sh.map->len, "bad header length in " + path);
        Json j = parseJson(std::string((const char*)base + 8, hlen));
        for (auto& kv : j.obj) {
            if (kv.first == "__metadata__") continue;
            const Json& t = kv.second;
            TensorRef r;
            r.shard = (int)shards.size();
            r.dtype = t["dtype"].asStr();
            for (auto& d : t["shape"].arr) r.shape.push_back(d.asInt());
            auto offs = t["data_offsets"];
            r.start = 8 + hlen + (size_t)offs[0].asNum();
            r.end = 8 + hlen + (size_t)offs[1].asNum();
            index[kv.first] = r;
        }
        shards.push_back(std::move(sh));
    }
}

const TensorRef& WeightStore::ref(const std::string& n) const {
    auto it = index.find(n);
    if (it == index.end()) die("missing tensor " + n);
    return it->second;
}

const uint8_t* WeightStore::ptr(const std::string& n) const {
    const TensorRef& r = ref(n);
    return (const uint8_t*)shards[r.shard].map->base + r.start;
}

std::vector<float> WeightStore::readF32(const std::string& n) const {
    const TensorRef& r = ref(n);
    check(r.dtype == "BF16", "readF32: unsupported dtype " + r.dtype + " for " + n);
    std::vector<float> out((size_t)r.count());
    bf16ToF32(ptr(n), out.data(), out.size());
    return out;
}

std::vector<int64_t> WeightStore::readI64(const std::string& n) const {
    const TensorRef& r = ref(n);
    check(r.dtype == "I64", "readI64 dtype " + r.dtype);
    std::vector<int64_t> out((size_t)r.count());
    memcpy(out.data(), ptr(n), out.size() * 8);
    return out;
}

MBuf WeightStore::alloc(size_t n) {
    n = (n + 255) & ~(size_t)255;
    auto fresh = [&](size_t bytes) {
        buffers.push_back(Metal::get().alloc(bytes));
        return buffers.back();
    };
    if (n >= (8u << 20)) return MBuf(fresh(n));
    const size_t cap = 64u << 20;
    if (!arena || arenaUsed + n > cap) { arena = fresh(cap); arenaUsed = 0; }
    MBuf b(arena, arenaUsed);
    arenaUsed += n;
    return b;
}

void WeightStore::release(bool idle) {
    Metal::get().release(buffers, idle);
    buffers.clear();
    arena = nil;
}

MBuf WeightStore::upload(const std::vector<float>& v) {
    MBuf b = alloc(v.size() * 4);
    memcpy(b.host(), v.data(), v.size() * 4);
    return b;
}

MBuf WeightStore::normScale(const std::string& n) {
    auto v = readF32(n);
    for (auto& x : v) x += 1.0f;
    return upload(v);
}

QMat WeightStore::matrix(int M, int K, int bits, int G) {
    QMat q;
    q.M = M; q.K = K; q.bits = bits; q.G = G;
    q.w = alloc((size_t)M * K * bits / 8);
    q.sb = alloc((size_t)M * (K / G) * 4);
    return q;
}

int WeightStore::addRows(QMat& q, const std::string& name, int first, int step, int srcFirst, int srcRows) {
    std::string base = name.substr(0, name.size() - 7);
    const TensorRef &w = ref(name), &s = ref(base + ".scales"), &b = ref(base + ".biases");
    int M = 1;
    for (size_t i = 0; i + 1 < w.shape.size(); i++) M *= w.shape[i];
    int bits = (int)llround(32.0 * w.shape.back() / q.K), G = q.K / s.shape.back();
    check(bits == q.bits && G == q.G && (long)w.shape.back() * 32 == (long)q.K * bits, "unexpected quantisation of " + name);
    check(s.dtype == "BF16" && b.dtype == "BF16", "scales dtype " + name);
    if (srcRows < 0) srcRows = M - srcFirst;
    check(first + (long)(srcRows - 1) * step < q.M, "row range " + name);
    size_t segs = std::max(1, q.K / 2048), segK = q.K / segs;
    size_t wp = segK * bits / 8, sp = segK / G * 2;
    jobs.push_back({shards[w.shard].fd, w.start + srcFirst * wp * segs, 0, (size_t)srcRows, segs, wp,
                    (uint8_t*)q.w.host() + first * wp, step * wp, q.M * wp});
    check(s.shard == b.shard, "scales/biases in different shards: " + name);
    jobs.push_back({shards[s.shard].fd, s.start + srcFirst * sp * segs, b.start + srcFirst * sp * segs, (size_t)srcRows,
                    segs, sp, (uint8_t*)q.sb.host() + first * sp * 2, step * sp * 2, q.M * sp * 2});
    return first + srcRows * step;
}

QMat WeightStore::load(const std::string& name, int K, int bits, int G) {
    const TensorRef& w = ref(name);
    int M = 1;
    for (size_t i = 0; i + 1 < w.shape.size(); i++) M *= w.shape[i];
    QMat q = matrix(M, K, bits, G);
    addRows(q, name);
    return q;
}

/// Rearranges 8 rows of `groups` groups for dense.metal.
static void packDense(const uint8_t* src, size_t rowBytes, int groups, int bits, uint8_t* w, uint8_t* e) {
    for (int r = 0; r < 8; r++) {
        const uint8_t* s = src + r * rowBytes;
        for (int g = 0; g < groups; g++, s += 8 * bits) {
            // Columns 8k + y and the next one, k = 0..7, belong to this lane.
            auto laneOf = [&](int y) { return (r >> 2) << 4 | (y >> 2) << 3 | (r & 3) << 1 | ((y >> 1) & 1); };
            uint8_t* out = w + (size_t)g * 256;
            if (bits == 4) {
                const uint8x8x4_t v = vld4_u8(s);
                for (int y = 0; y < 8; y += 2) vst1_u8(out + laneOf(y) * 8, veor_u8(v.val[y / 2], vdup_n_u8(0x88)));
                continue;
            }
            uint8_t z[64];
            for (int i = 0; i < 64; i += 8) {
                uint64_t v = 0;
                memcpy(&v, s + i / 8 * bits, bits);
                for (int j = 0; j < 8; j++) z[i + j] = (uint8_t)((v >> (j * bits)) & ((1u << bits) - 1)) ^ (1u << (bits - 1));
            }
            for (int y = 0; y < 8; y += 2) {
                const int lane = laneOf(y), low = bits - 4;
                uint32_t rest = 0;
                for (int k = 0; k < 8; k++) {
                    const int a = z[k * 8 + y], b = z[k * 8 + y + 1], at = k / 4 * 2 * low + k % 4 * (bits == 5 ? 4 : 8);
                    out[lane * 8 + k] = (uint8_t)(a >> low | (b >> low) << 4);
                    rest |= (uint32_t)((a & ((1 << low) - 1)) | (b & ((1 << low) - 1)) << low) << at;
                }
                memcpy(e + (size_t)(g * 32 + lane) * low * 2, &rest, low * 2);
            }
        }
    }
}

static void readAll(int fd, uint8_t* p, size_t n, size_t off);

/// Quantises 64 values to 6 bits, packed as in a checkpoint. sb: scale | bias << 16.
static void quantise(const float* v, uint8_t* out, uint32_t& sb) {
    auto bf16 = [](float x) { uint32_t u; memcpy(&u, &x, 4); return (u + 0x7fff + (u >> 16 & 1)) >> 16; };
    auto value = [](uint32_t b) { float x; b <<= 16; memcpy(&x, &b, 4); return x; };
    const auto [lo, hi] = std::minmax_element(v, v + 64);
    const uint32_t bias = bf16(*lo), scale = bf16((*hi - value(bias)) / 63);
    const float s = value(scale), b = value(bias);
    sb = bias << 16 | scale;
    for (int i = 0; i < 64; i += 4) {
        uint32_t q = 0;
        for (int j = 0; j < 4; j++) q |= (uint32_t)(s > 0 ? std::clamp(lroundf((v[i + j] - b) / s), 0l, 63l) : 0) << (6 * j);
        memcpy(out + i / 4 * 3, &q, 3);
    }
}

Dense WeightStore::quantised(const std::string& name, int K) {
    const TensorRef& w = ref(name);
    const int M = w.shape[0], NG = K / 64;
    check(w.shape.size() == 2 && w.shape[1] == K && K % 64 == 0 && M % 8 == 0, "unexpected shape of " + name);
    Dense d;
    d.M = M; d.K = K; d.bits = 6;
    d.w = alloc((size_t)M * K / 2);
    d.e = alloc((size_t)M * K / 4);
    d.sb = alloc((size_t)M * NG * 4);
    const int fd = shards[w.shard].fd;
    for (int r0 = 0; r0 < M; r0 += 8)
        tasks.push_back([=, start = w.start] {
            const size_t rowBytes = (size_t)K * 6 / 8, first = (size_t)r0 * K;
            std::vector<uint8_t> raw((size_t)8 * K * 2), packed(8 * rowBytes + 8);
            std::vector<float> v((size_t)8 * K);
            readAll(fd, raw.data(), raw.size(), start + first * 2);
            bf16ToF32((const uint16_t*)raw.data(), v.data(), (int)v.size());
            uint32_t* out = (uint32_t*)d.sb.host() + (size_t)r0 * NG;
            for (int i = 0; i < 8; i++) for (int g = 0; g < NG; g++)
                quantise(&v[(size_t)i * K + g * 64], &packed[i * rowBytes + g * 48], out[g * 8 + i]);
            packDense(packed.data(), rowBytes, NG, 6, (uint8_t*)d.w.host() + first / 2, (uint8_t*)d.e.host() + first / 4);
        });
    return d;
}

Dense WeightStore::dense(const std::string& name, int K) {
    if (ref(name).dtype == "BF16") return quantised(name, K);
    const std::string base = name.substr(0, name.size() - 7);
    const TensorRef &w = ref(name), &s = ref(base + ".scales"), &b = ref(base + ".biases");
    const int M = w.shape[0], bits = (int)llround(32.0 * w.shape.back() / K), NG = K / 64;
    check(w.shape.size() == 2 && bits >= 4 && bits <= 6 && (long)w.shape[1] * 32 == (long)K * bits && s.shape[1] == NG && M % 8 == 0,
          "unexpected quantisation of " + name);
    check(s.dtype == "BF16" && b.dtype == "BF16", "scales dtype " + name);
    Dense d;
    d.M = M; d.K = K; d.bits = bits;
    d.w = alloc((size_t)M * K / 2);
    d.e = bits == 4 ? d.w : alloc((size_t)M * K / 8 * (bits - 4));
    d.sb = alloc((size_t)M * NG * 4);
    const size_t rowBytes = (size_t)K * bits / 8;
    const int per = std::max<int>(8, (int)((4u << 20) / rowBytes / 8 * 8));
    const int fw = shards[w.shard].fd, fs = shards[s.shard].fd, fb = shards[b.shard].fd;
    for (int r0 = 0; r0 < M; r0 += per) {
        const int n = std::min(per, M - r0);
        tasks.push_back([=, start = w.start, ss = s.start, bs = b.start] {
            thread_local std::vector<uint8_t> raw, scale, bias;
            raw.resize(n * rowBytes + 8);
            scale.resize((size_t)n * NG * 2);
            bias.resize(scale.size());
            readAll(fw, raw.data(), n * rowBytes, start + r0 * rowBytes);
            readAll(fs, scale.data(), scale.size(), ss + (size_t)r0 * NG * 2);
            readAll(fb, bias.data(), bias.size(), bs + (size_t)r0 * NG * 2);
            const uint16_t *sc = (const uint16_t*)scale.data(), *bi = (const uint16_t*)bias.data();
            uint32_t* out = (uint32_t*)d.sb.host() + (size_t)r0 * NG;
            for (int r = 0; r < n; r += 8) {
                const size_t first = (size_t)(r0 + r) * K;
                packDense(raw.data() + r * rowBytes, rowBytes, NG, bits, (uint8_t*)d.w.host() + first / 2,
                          (uint8_t*)d.e.host() + first / 8 * (bits - 4));
                for (int i = 0; i < 8; i++) for (int g = 0; g < NG; g++) {
                    const size_t at = (size_t)(r + i) * NG + g;
                    out[(size_t)r * NG + g * 8 + i] = (uint32_t)bi[at] << 16 | sc[at];
                }
            }
        });
    }
    return d;
}

QMat WeightStore::packed(const std::string& name, int K) {
    const std::string base = name.substr(0, name.size() - 7);
    const TensorRef &w = ref(name), &s = ref(base + ".scales"), &b = ref(base + ".biases");
    QMat q;
    q.M = w.shape[0];
    q.K = K;
    q.bits = (int)llround(32.0 * w.shape.back() / K);
    q.G = K / s.shape.back();
    check(s.dtype == "BF16" && b.dtype == "BF16" && s.shard == b.shard, "scales of " + name);
    q.w = loadRaw(name, 8);
    const size_t bytes = (size_t)s.shape.back() * 2;
    q.sb = alloc((size_t)q.M * bytes * 2);
    jobs.push_back({shards[s.shard].fd, s.start, b.start, (size_t)q.M, 1, bytes, (uint8_t*)q.sb.host(), bytes * 2, 0});
    return q;
}

MBuf WeightStore::loadRaw(const std::string& name, size_t spare) {
    const TensorRef& r = ref(name);
    MBuf b = alloc(r.end - r.start + spare);
    memset((uint8_t*)b.host() + (r.end - r.start), 0, spare);
    jobs.push_back({shards[r.shard].fd, r.start, 0, 1, 1, r.end - r.start, (uint8_t*)b.host(), 0, 0});
    return b;
}

static void readAll(int fd, uint8_t* p, size_t n, size_t off) {
    while (n) {
        ssize_t k = pread(fd, p, n, (off_t)off);
        check(k > 0, "weight read failed");
        p += k; n -= (size_t)k; off += (size_t)k;
    }
}

void WeightStore::run(int nThreads) {
    for (auto& sh : shards) madvise(sh.map->base, sh.map->len, MADV_RANDOM);
    const size_t CH = 4u << 20;
    std::vector<Job> parts;
    for (auto& j : jobs) {
        size_t rb = j.piece * j.segs;
        bool flat = j.segs == 1 && !j.off2 && (j.rowStride == rb || j.rows == 1);
        if (flat) {
            for (size_t o = 0, n = rb * j.rows; o < n; o += CH)
                parts.push_back({j.fd, j.off + o, 0, 1, 1, std::min(CH, n - o), j.dst + o, 0, 0});
            continue;
        }
        size_t per = std::max<size_t>(1, CH / rb);
        for (size_t r = 0; r < j.rows; r += per) {
            Job k = j;
            k.off += r * rb;
            if (k.off2) k.off2 += r * rb;
            k.rows = std::min(per, j.rows - r);
            k.dst += r * j.rowStride;
            parts.push_back(k);
        }
    }
    jobs.clear();
    std::atomic<size_t> next{0};
    std::atomic<bool> failed{false};
    std::vector<std::thread> ts;
    for (int t = 0; t < nThreads; t++)
        ts.emplace_back([&] {
            std::vector<uint8_t> a, b;
            try {
                for (size_t i; (i = next++) < parts.size() + tasks.size();) {
                    if (i >= parts.size()) { tasks[i - parts.size()](); continue; }
                    const Job& j = parts[i];
                    if (j.rows == 1 && j.segs == 1 && !j.off2) { readAll(j.fd, j.dst, j.piece, j.off); continue; }
                    size_t rb = j.piece * j.segs;
                    a.resize(rb * j.rows);
                    readAll(j.fd, a.data(), a.size(), j.off);
                    if (j.off2) { b.resize(a.size()); readAll(j.fd, b.data(), b.size(), j.off2); }
                    for (size_t r = 0; r < j.rows; r++)
                        for (size_t s = 0; s < j.segs; s++) {
                            uint8_t* d = j.dst + r * j.rowStride + s * j.segStride;
                            size_t o = r * rb + s * j.piece;
                            if (!j.off2) { memcpy(d, a.data() + o, j.piece); continue; }
                            const uint16_t *sc = (const uint16_t*)(a.data() + o), *bi = (const uint16_t*)(b.data() + o);
                            for (size_t g = 0; g < j.piece / 2; g++) ((uint32_t*)d)[g] = (uint32_t)bi[g] << 16 | sc[g];
                        }
                }
            } catch (...) { failed = true; }
        });
    for (auto& t : ts) t.join();
    tasks.clear();
    check(!failed, "weight load failed");
}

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
                for (size_t i; (i = next++) < parts.size();) {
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
    check(!failed, "weight load failed");
}

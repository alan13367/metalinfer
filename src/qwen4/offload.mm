// Prefill shared between the GPU and the Neural Engine.
#include "qwen4/offload.h"
#include "qwen4/internal.h"
#include "qwen4/qwen4.h"
#include <algorithm>
#include <arm_neon.h>
#include <bit>

/// Row r of an 8-bit matrix of the GPU, or the part of it in one 2048-column piece.
static void unpack(const QMat& q, int piece, int r, float* out) {
    const int K = std::min(q.K, 2048), groups = K / q.G;
    const size_t row = (size_t)piece * q.M + r;
    const uint8_t* w = (const uint8_t*)q.w.host() + row * K;
    const uint32_t* sb = (const uint32_t*)q.sb.host() + row * groups;
    for (int g = 0; g < groups; g++) {
        const float32x4_t scale = vreinterpretq_f32_u32(vdupq_n_u32(sb[g] << 16)), bias = vreinterpretq_f32_u32(vdupq_n_u32(sb[g] & 0xffff0000u));
        for (int i = 0; i < q.G; i += 8, w += 8, out += 8) {
            const uint16x8_t v = vmovl_u8(vld1_u8(w));
            vst1q_f32(out, vfmaq_f32(bias, vcvtq_f32_u32(vmovl_u16(vget_low_u16(v))), scale));
            vst1q_f32(out + 4, vfmaq_f32(bias, vcvtq_f32_u32(vmovl_high_u16(v)), scale));
        }
    }
}

/// q times the inputs, one per 2048 columns.
static AneProgram::Value multiply(AneProgram& p, const QMat& q, const std::vector<AneProgram::Value>& x) {
    AneProgram::Value sum;
    for (int i = 0; i < (int)x.size(); i++) {
        const AneProgram::Value part = p.matrix(x[i], q.M, [&](int r, float* out) { unpack(q, i, r, out); });
        sum = i ? p.add(sum, part) : part;
    }
    return sum;
}

typedef AneProgram::Value Value;

/// Hyper-connection: the block's input times 4, and the gates of its output
/// before their sigmoid, which would lose too much here.
static std::pair<Value, Value> hyperConnection(AneProgram& p, const HcW& h, const std::vector<Value>& x) {
    Value down;
    for (int s = 0; s < 4; s++) {
        const Value part = p.matrix(x[s], 260, [&](int r, float* out) {
            unpack(h.down, s, r, out);
            for (int i = 0; i < 2048; i++) out[i] *= 0.25f;
        });
        down = s ? p.add(down, part) : part;
    }
    const std::vector<Value> d = p.split(down, {256, 4});
    const Value low = p.silu(d[0]);
    Value sum;
    for (int s = 0; s < 4; s++) {
        const Value up = p.matrix(low, 2048, [&](int r, float* out) { unpack(h.up, 0, r * 4 + s, out); });
        const Value part = p.mul(x[s], p.sigmoid(up));
        sum = s ? p.add(sum, part) : part;
    }
    return {sum, d[1]};
}

static std::vector<float> normOf(const HcW& h, int stream) {
    const float* n = (const float*)h.norm.host() + stream * 2048;
    return std::vector<float>(n, n + 2048);
}

/// Row r of a matrix, times 1/4 to make up for hyperConnection().
static AneProgram::Rows quarter(const QMat& q, int step = 1, int first = 0) {
    return [&q, step, first](int r, float* out) {
        unpack(q, 0, r * step + first, out);
        for (int i = 0; i < 2048; i++) out[i] *= 0.25f;
    };
}

static void buildProjections(AneProgram& p, const LayerW& L) {
    p.output(multiply(p, L.full ? L.attn.proj : L.gdn.proj, {p.input(2048)}));
}

/// Result of attention, the streams from before it, and the gates relative to
/// those -> output of the block, gates, input of the experts, router scores,
/// shared expert.
static void buildAfter(AneProgram& p, const LayerW& L) {
    std::vector<Value> y, x;
    for (int i = 0; i < 2; i++) y.push_back(p.input(2048));
    for (int s = 0; s < 4; s++) x.push_back(p.input(2048));
    const Value gates = p.input(4);
    const Value out = multiply(p, L.full ? L.attn.o : L.gdn.o, y);
    const std::vector<Value> g = p.split(gates, {1, 1, 1, 1});
    for (int s = 0; s < 4; s++) {
        const Value sum = p.add(x[s], p.mul(out, g[s]));
        // The first token of a prompt has values up to 170 here, and fp16 ends at 256 squared.
        const Value small = p.scale(sum, {0.25f});
        const Value square = p.matrix(p.mul(small, small), 1, [](int, float* w) { std::fill(w, w + 2048, 16 / 2048.0f); });
        x[s] = p.scale(p.div(sum, p.sqrt(square)), normOf(L.mhc, s));
    }
    auto [mixed, gates2] = hyperConnection(p, L.mhc, x);
    const MoeW& m = L.moe;
    const uint16_t* router = (const uint16_t*)m.router.host();   // bf16
    const Value scores = p.matrix(mixed, 256, [&](int r, float* w) {
        for (int i = 0; i < 2048; i++) w[i] = 0.25f * std::bit_cast<float>((uint32_t)router[r * 2048 + i] << 16);
    });
    const Value act = p.mul(p.silu(p.matrix(mixed, 512, quarter(m.sglu, 2, 0))), p.matrix(mixed, 512, quarter(m.sglu, 2, 1)));
    const Value shared = p.matrix(act, 2048, [&](int r, float* w) { unpack(m.sdown, 0, r, w); });
    for (const Value& v : {out, gates2, p.scale(mixed, {0.25f}), scores, shared}) p.output(v);
}

void Offload::start(const std::vector<LayerW>& from, int count, int tokens) {
    stop();
    queue = std::make_unique<AneQueue>();
    loader = std::thread([this, &from, count, tokens] {
        pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
        try {
            load(from, count, tokens);
            loaded = !cancel;
        } catch (const std::exception& e) {
            fprintf(stderr, "[ane] %s; the GPU works alone\n", e.what());
        }
        if (!loaded) clear();
    });
}

void Offload::load(const std::vector<LayerW>& from, int count, int tokens) {
    layers = std::vector<Layer>(count);
    for (int i = 0; i < count && !cancel; i++) {
        @autoreleasepool {
            buildProjections(layers[i].proj, from[i]);
            buildAfter(layers[i].after, from[i]);
            check(layers[i].proj.load() && layers[i].after.load(), "cannot load a program");
        }
    }
    for (int t = 0; t < tokens && !cancel; t += kAneTokens) {
        tiles.emplace_back();
        Tile& b = tiles.back();
        for (AneBuf* x : {&b.input, &b.streams[0], &b.streams[1], &b.streams[2], &b.streams[3], &b.mixed[0], &b.mixed[1], &b.out, &b.hidden, &b.shared})
            *x = AneBuf::make(2048);
        for (AneBuf* x : {&b.gates, &b.gates2}) *x = AneBuf::make(4);
        b.proj[0] = AneBuf::make(12352);
        b.proj[1] = AneBuf::make(9856);
        b.router = AneBuf::make(256);
    }
}

void Offload::stop() {
    cancel = true;
    if (loader.joinable()) loader.join();
    cancel = loaded = false;
    queue.reset();
    clear();
}

void Offload::clear() {
    for (Tile& b : tiles)
        for (AneBuf* x : {&b.input, &b.proj[0], &b.proj[1], &b.streams[0], &b.streams[1], &b.streams[2], &b.streams[3], &b.gates, &b.mixed[0],
                          &b.mixed[1], &b.out, &b.gates2, &b.hidden, &b.router, &b.shared}) Metal::get().release(x->gpu);
    tiles.clear();
    layers.clear();
}

/// Simulates both machines with typical stage times: whatever can start first
/// goes first, and the part that is furthest behind if there are several.
const std::vector<Offload::Step>& Offload::plan(int parts, const std::vector<LayerW>& net, int count) {
    std::vector<Step>& order = plans[parts];
    if (order.size()) return order;
    // Milliseconds for 1024 tokens. Every GPU stage but the last is followed by
    // a program on the Neural Engine, except kExperts, which kBack follows.
    auto gpuTime = [&](const Step& s) {
        return s.stage == kFront ? 2.8 : s.stage == kExperts ? 4.5 : s.stage == kBack ? 5.2 : net[s.layer].full ? 5.5 : 1.2;
    };
    constexpr double kProj = 3.7, kAfter = 5.5;
    struct Part { Step next; double ready; };
    std::vector<Part> at;
    for (int p = 0; p < parts; p++) at.push_back({{kFront, p, 0}, 0});
    std::vector<double> attended(count, 0);   // when the last part got past a layer's attention
    std::vector<int> turn(count, 0);          // the part that goes through it next: its state passes from one to the next
    double gpu = 0, ane = 0;
    for (;;) {
        int best = -1;
        double bestStart = 0;
        auto depth = [&](int p) { return at[p].next.layer * 4 + at[p].next.stage; };
        for (int p = 0; p < parts; p++) {
            const Step& s = at[p].next;
            if (s.layer == count || (s.stage == kAttention && turn[s.layer] != p)) continue;
            double start = std::max(gpu, at[p].ready);
            if (s.stage == kAttention) start = std::max(start, attended[s.layer]);
            if (best < 0 || start < bestStart - 1e-9 || (start < bestStart + 1e-9 && depth(p) < depth(best))) best = p, bestStart = start;
        }
        if (best < 0) return order;
        Step s = at[best].next;
        order.push_back(s);
        gpu = bestStart + gpuTime(s) / parts;
        double ready = gpu;
        auto program = [&](double ms) { ready = ane = std::max(ane, gpu) + ms / parts; };
        switch (s.stage) {
            case kFront: program(kProj); s.stage = kAttention; break;
            case kAttention: attended[s.layer] = gpu; turn[s.layer]++; program(kAfter); s.stage = kExperts; break;
            case kExperts: s.stage = kBack; break;
            case kBack: if (++s.layer < count) program(kProj); s.stage = kAttention; break;
        }
        at[best] = {s, ready};
    }
}

/// The scratch buffers of one part of a chunk, tokens [first, first + size), so
/// that every part can be in another stage.
Qwen4::Scratch Qwen4::partScratch(int index, int first, int size) const {
    Scratch r = s;
    const size_t t = (size_t)first * F;
    layoutArena(r, arena.at(t * kArena), (size + 31) / 32 * 32);
    r.x = s.x.at(t * 8192); r.nrm = s.nrm.at(t * 8192); r.dn = s.dn.at(t * 288); r.mxd = s.mxd.at(t * 2048); r.br = s.br.at(t * 2048);
    r.idx = s.idx.at(t * 8); r.sc = s.sc.at(t * 8); r.sg = s.sg.at(t); r.ord = s.ord.at(t * 8); r.inv = s.inv.at(t * 8);
    r.task = s.task.at(3 * F * (256 * index + first)); r.args = s.args.at(6 * F * index);
    r.plE = s.plE.at(t * 2048); r.iq = s.iq.at(t * 512); r.sel = s.sel.at(t * 513); r.rms = s.rms.at(t * 4);
    return r;
}

/// All layers for a chunk of T tokens, in parts that take turns on the GPU while
/// the others are on the Neural Engine. Nothing is left to add to the residual
/// streams afterwards.
void Qwen4::encodeShared(Cmd& c, int T) {
    // More parts keep the GPU busier, but its kernels like large ones.
    const int tileCount = (T + kAneTokens - 1) / kAneTokens, parts = T <= 1024 ? 2 : T <= 2048 ? 3 : kParts;
    const Scratch whole = s;
    const int all = T;
    struct Part { int first, n; Scratch s; uint64_t job; };   // job: its last one for the Neural Engine
    std::vector<Part> part;
    for (int i = 0; i < parts; i++) {
        const int first = tileCount * i / parts * kAneTokens, end = std::min(T, tileCount * (i + 1) / parts * kAneTokens);
        part.push_back({first, end - first, partScratch(i, first, end - first), 0});
    }
    AneQueue& queue = *offload.queue;

    // Calls f(tile, its first token, its number of tokens) for a part.
    auto tiles = [&](const Part& p, auto f) {
        for (int t = 0; t < p.n; t += kAneTokens) f(offload.tiles[(p.first + t) / kAneTokens], t, std::min(kAneTokens, p.n - t));
    };
    auto put = [&](MBuf x, int stride, const AneBuf& to, int t, int count) {
        c.bind(pAnePut, {x.at((size_t)t * stride * F), to.gpu}, {stride});
        c.threads(pAnePut, 512, (count + 3) / 4, 256);
    };
    auto get = [&](const AneBuf& from, MBuf y, int channels, int t, int count) {
        c.bind(pAneGet, {from.gpu, y.at((size_t)t * channels * F)}, {channels});
        c.threads(pAneGet, channels / 4, (count + 3) / 4, 256);
    };
    typedef std::pair<std::vector<AneBuf>, std::vector<AneBuf>> InOut;
    auto run = [&](Part& p, const AneProgram& program, auto buffers) {
        AneQueue::Job j{&program, {}, {}, c.cb};
        tiles(p, [&](Offload::Tile& b, int, int) {
            InOut io = buffers(b);
            j.in.push_back(std::move(io.first));
            j.out.push_back(std::move(io.second));
        });
        p.job = queue.push(std::move(j));
        c.signalEvent(queue.ready, p.job);
    };

    auto after = [&](uint64_t job) { c.splitHeld([&queue, job](id<MTLCommandBuffer> cb) { queue.commitAfter(job, cb); }); };

    // Adds what the layer before left in s.br, if there is one, then prepares
    // the attention block of layer li, if there is one.
    auto front = [&](Part& p, int li) {
        const int T = p.n;
        bool write = li > 0;
        auto norm = [&](const HcW& h) {
            c.run(pAneNorm, {s.x, s.br, s.dn, h.norm, s.nrm, s.rms}, {write}, (size_t)T * 4, 8);
            c.barrier();
            write = false;
        };
        if (li == cfg.nLayers) return norm(mixer);
        const LayerW& L = layers[li];
        if (L.ple.on) {
            encodePle(c, li, T, pos + p.first, write);
            write = false;
        }
        norm(L.ahc);
        encodeChunkMix(c, L.ahc, T);
        encodeTap(c, li, p.first, T, all);
        tiles(p, [&](Offload::Tile& b, int t, int count) {
            put(s.mxd, 2048, b.input, t, count);
            for (int k = 0; k < 4; k++) {
                c.bind(pAneStream, {s.x.at(((size_t)t * 8192 + k * 2048) * F), s.rms.at(((size_t)t * 4 + k) * F), b.streams[k].gpu}, {});
                c.threads(pAneStream, 512, (count + 3) / 4, 256);
            }
            c.bind(pAnePutGates, {s.dn.at((size_t)t * 288 * F), s.rms.at((size_t)t * 4 * F), b.gates.gpu}, {});
            c.threads(pAnePutGates, 4, count, 256);
        });
        run(p, offload.layers[li].proj, [&](Offload::Tile& b) { return InOut{{b.input}, {b.proj[L.full]}}; });
    };
    auto attention = [&](Part& p, int li) {
        const bool full = layers[li].full;
        after(p.job);
        tiles(p, [&](Offload::Tile& b, int t, int count) { get(b.proj[full], s.p, full ? 9856 : 12352, t, count); });
        c.barrier();
        encodeMixer(c, li, p.n, pos + p.first, holdLast && p.first + p.n == all);
        tiles(p, [&](Offload::Tile& b, int t, int count) {
            for (int i = 0; i < 2; i++) put(s.gy.at(i * 2048 * F), 4096, b.mixed[i], t, count);
        });
        run(p, offload.layers[li].after, [&](Offload::Tile& b) {
            return InOut{{b.mixed[0], b.mixed[1], b.streams[0], b.streams[1], b.streams[2], b.streams[3], b.gates}, {b.out, b.gates2, b.hidden, b.router, b.shared}};
        });
    };
    auto experts = [&](Part& p, int li) {
        after(p.job);
        tiles(p, [&](Offload::Tile& b, int t, int count) {
            get(b.out, s.br, 2048, t, count);
            get(b.hidden, s.mxd, 2048, t, count);
            get(b.router, s.rl, 256, t, count);
            get(b.shared, s.shd, 2048, t, count);
        });
        c.barrier();
        c.bind(pAneAdd, {s.x, s.br, s.dn}, {});
        c.threads(pAneAdd, 2048, p.n, 256);
        c.barrier();
        tiles(p, [&](Offload::Tile& b, int t, int count) {
            c.bind(pAneGetGates, {b.gates2.gpu, s.dn.at((size_t)t * 288 * F)}, {});
            c.threads(pAneGetGates, 4, count, 256);
        });
        encodeRouting(c, li, p.n);
        encodeExperts(c, li);
    };
    for (const Offload::Step& step : offload.plan(parts, layers, cfg.nLayers)) {
        Part& p = part[step.part];
        s = p.s;
        switch (step.stage) {
            case Offload::kFront: front(p, 0); break;
            case Offload::kAttention: attention(p, step.layer); break;
            case Offload::kExperts: experts(p, step.layer); break;
            case Offload::kBack:
                encodeExpertsOut(c, step.layer, p.n);
                front(p, step.layer + 1);
                break;
        }
    }
    s = whole;
    c.split();   // the rest can be waited for, unlike a command buffer that is not committed yet
}

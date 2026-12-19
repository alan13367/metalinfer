#include "glimmer/vision.h"
#include "glimmer/dense_ops.h"
#include <algorithm>
#include <cmath>
#include <cstring>

using namespace glimmer;

static constexpr int kWidth = 1536, kMlp = 8960, kMerged = 4 * kWidth, kAdapter = 4096, kHeadsV = 16, kHeadV = 96;
static constexpr int kPixels = 1176, kPixelsPadded = 1216, kGrid = 32, kWindowSide = 32;   // of a patch; patches
static constexpr int kSlice = 2048;   // patches that go through the MLP at once

/// A buffer for the time of one picture.
struct Loan {
    MBuf b;
    explicit Loan(size_t bytes) : b(Metal::get().allocNow(bytes)) {}
    ~Loan() { Metal::get().release(b); }
    Loan(const Loan&) = delete;
};

void GlimmerVision::open(const std::string& dir, const Json& config) {
    const Json* v = config.find("vision_config");
    if (!v) return;   // a checkpoint without the tower
    auto is = [&](const char* key, double want) { const Json* n = v->find(key); return n && n->type == Json::Num && n->num == want; };
    check(is("hidden_size", kWidth) && is("intermediate_size", kMlp) && is("num_attention_heads", kHeadsV) && is("patch_size", 14) &&
              is("patch_temporal", 2) && is("merge_size", 2) && is("pos_emb_height", kGrid) && is("pos_emb_width", kGrid) &&
              is("layer_norm_eps", 1e-5) && (*v)["rope_parameters"]["rope_theta"].asNum() == 10000,
          "the kernels do not fit the vision tower");
    full.clear();
    for (auto& t : (*v)["layer_types"].arr) full.push_back(t.asStr() == "full_attention");
    check((int)full.size() == (*v)["num_hidden_layers"].asInt(), "config.json: layer_types of the vision tower");
    path = dir;
}

void GlimmerVision::load() {
    if (loaded) return;
    if (!opened) {
        ws.open(path);
        auto p = [](const char* n) { return Metal::get().pipe(n); };
        first = Tiled("gv_patch"); wide = Tiled("1536"); narrow = Tiled("gv_down"); merge = Tiled("gv_merge"); adapt = Tiled("gv_adapt");
        pixels = p("gv_pixels"); start = p("gv_start"); norm = p("gv_norm"); heads = p("gv_heads"); attention = p("gv_attn");
        add = p("gv_add"); gelu = p("gv_gelu"); join = p("gv_join"); out = p("gv_out");
        opened = true;
    }
    auto tensor = [&](const std::string& name, std::vector<int> shape, size_t spare = 0) {
        const TensorRef& r = ws.ref(name);
        check(r.dtype == "BF16" && r.shape == shape, "unexpected vision tower: " + name);
        return ws.loadRaw(name, spare);
    };
    auto dense = [&](const std::string& name, int rows, int cols) {
        return Dense{tensor(name + ".weight", {rows, cols}), tensor(name + ".bias", {rows})};
    };
    auto normOf = [&](const std::string& name) { return Dense{tensor(name + ".weight", {kWidth}), tensor(name + ".bias", {kWidth})}; };
    const std::string tower = "vision_tower.";
    // The kernel reads whole tiles of 64 columns, so past the last row.
    patch = tensor(tower + "patch_embedder.patch_embedding.weight", {kWidth, kPixels}, (kPixelsPadded - kPixels) * kHalf);
    grid = tensor(tower + "patch_embedder.position_embedding_table.weight", {kGrid * kGrid, kWidth});
    before = normOf(tower + "ln_pre");
    after = normOf(tower + "ln_post");
    blocks.clear();
    for (size_t i = 0; i < full.size(); i++) {
        const std::string b = tower + "layers." + std::to_string(i) + ".", a = b + "attn.";
        blocks.push_back({normOf(b + "norm1"), dense(a + "q_proj", kWidth, kWidth), dense(a + "k_proj", kWidth, kWidth), dense(a + "v_proj", kWidth, kWidth),
                          dense(a + "proj", kWidth, kWidth), normOf(b + "norm2"), dense(b + "mlp.fc1", kMlp, kWidth), dense(b + "mlp.fc2", kWidth, kMlp)});
    }
    merge1 = tensor("vision_adapter.fc1.weight", {kAdapter, kMerged});
    merge2 = tensor("vision_adapter.fc2.weight", {kAdapter, kAdapter});
    project = tensor("vision_projection.weight", {kHidden, kAdapter});
    ws.run();
    Metal::get().wire();
    loaded = true;
}

void GlimmerVision::rest() {
    loaded = false;
    patch = grid = merge1 = merge2 = project = {};
    before = after = {};
    blocks.clear();
    ws.release(false);
}

void GlimmerVision::look(const Image& image) {
    const int tokens = image.tokens(), P = tokens * 4, rows = image.rows * 2, cols = image.cols * 2;
    const int padded = (P + 127) / 128 * 128;   // whole tiles of 32 tokens
    check(tokens <= kTokens, "the image is too large");
    const std::vector<uint8_t> rgb = image.pixels();   // throws if it is damaged: before the weights are read
    load();

    // The order of the patches, see kernels/glimmer_vision.metal, and for every 16
    // of them the range they see.
    const int tiles = (P + 15) / 16;
    const Loan input(rgb.size()), at((size_t)P * 2 * sizeof(int)), windows((size_t)tiles * 2 * sizeof(int)), whole((size_t)tiles * 2 * sizeof(int));
    memcpy(input.b.host(), rgb.data(), rgb.size());
    int* place = (int*)at.b.host();
    int n = 0;
    for (int r0 = 0; r0 < rows; r0 += kWindowSide)
        for (int c0 = 0; c0 < cols; c0 += kWindowSide) {
            const int from = n;
            for (int r = r0; r < std::min(r0 + kWindowSide, rows); r += 2)
                for (int c = c0; c < std::min(c0 + kWindowSide, cols); c += 2)
                    for (int i = 0; i < 4; i++, n++) {
                        place[n * 2] = r + i / 2;
                        place[n * 2 + 1] = c + i % 2;
                    }
            for (int t = from / 16; t * 16 < n; t++) {
                ((int*)windows.b.host())[t * 2] = from;
                ((int*)windows.b.host())[t * 2 + 1] = n;
            }
        }
    for (int t = 0; t < tiles; t++) ((int*)whole.b.host())[t * 2 + 1] = P;

    const int longest = std::max(rows, cols), freqs = kHeadV / 4;
    const Loan turns((size_t)longest * freqs * 2 * F);
    for (int i = 0; i < longest; i++)
        for (int k = 0; k < freqs; k++) {
            const double angle = (i + 1) * std::pow(10000.0, -(double)k / freqs);   // they count from 1
            float* t = (float*)turns.b.host() + (i * freqs + k) * 2;
            t[0] = (float)std::cos(angle);
            t[1] = (float)std::sin(angle);
        }

    // x: the patches, y: input and output of a block's halves. z is either the
    // heads or the MLP.
    const size_t line = (size_t)padded * kWidth;
    const Loan xs(line * F), ys(line * F), zs(std::max(line * 3 * (F + kHalf), line * F + (size_t)kSlice * kMlp * F));
    const MBuf x = xs.b, y = ys.b, z = zs.b, q = z.at(line * 3 * F), k = q.at(line * kHalf), v = k.at(line * kHalf), wideRows = z.at(line * F);
    Loan result((size_t)tokens * kHidden * kHalf);
    Cmd c;
    c.begin();
    auto mul = [&](const Tiled& p, MBuf w, MBuf from, MBuf to, int M, int inStride, int outStride, int T) {
        encodeTiled(c, p, w, w, from, to, M, inStride, outStride, T);
    };
    auto each = [&](Pipe p, std::initializer_list<MBuf> bufs, std::initializer_list<Arg> ints, int width, int count) {
        c.bind(p, bufs, ints);
        c.threads(p, width, count, 256);
        c.barrier();
    };
    auto normalise = [&](const Dense& w, MBuf from, MBuf to) {
        c.run(norm, {from, w.w, w.bias, to}, {}, (P + 7) / 8, 8);
        c.barrier();
    };
    each(pixels, {input.b, at.b, z}, {cols}, kPixelsPadded, P);
    mul(first, patch, z, x, kWidth, kPixelsPadded, kWidth, P);
    c.barrier();
    each(start, {x, grid, at.b, y}, {rows, cols}, kWidth, P);
    normalise(before, y, x);
    for (size_t i = 0; i < blocks.size(); i++) {
        const Block& b = blocks[i];
        normalise(b.norm1, x, y);
        mul(wide, b.q.w, y, z, kWidth, kWidth, 3 * kWidth, P);
        mul(wide, b.k.w, y, z.at(kWidth * F), kWidth, kWidth, 3 * kWidth, P);
        mul(wide, b.v.w, y, z.at(2 * kWidth * F), kWidth, kWidth, 3 * kWidth, P);
        c.barrier();
        each(heads, {z, b.q.bias, b.k.bias, b.v.bias, turns.b, at.b, q, k, v}, {padded, P}, kWidth, tiles * 16);
        c.bind(attention, {q, k, v, y, full[i] ? whole.b : windows.b}, {P, padded});
        c.groups2(attention, (P + 127) / 128, kHeadsV, 8);
        c.barrier();
        mul(wide, b.proj.w, y, z, kWidth, kWidth, kWidth, P);
        c.barrier();
        each(add, {x, z, b.proj.bias}, {}, kWidth, P);
        normalise(b.norm2, x, y);
        for (int p = 0; p < P; p += kSlice) {
            const int T = std::min(kSlice, P - p);
            const size_t to = (size_t)p * kWidth * F;
            mul(wide, b.up.w, y.at(to), wideRows, kMlp, kWidth, kMlp, T);
            c.barrier();
            each(gelu, {wideRows, b.up.bias}, {kMlp, 1}, kMlp, T);
            mul(narrow, b.down.w, wideRows, z.at(to), kWidth, kMlp, kWidth, T);
            c.barrier();
        }
        each(add, {x, z, b.down.bias}, {}, kWidth, P);
        c.split();
    }
    normalise(after, x, y);
    each(join, {y, z}, {}, kMerged, tokens);
    mul(merge, merge1, z, x, kAdapter, kMerged, kAdapter, tokens);
    c.barrier();
    each(gelu, {x, after.bias}, {kAdapter, 0}, kAdapter, tokens);
    mul(adapt, merge2, x, y, kAdapter, kAdapter, kAdapter, tokens);
    c.barrier();
    each(gelu, {y, after.bias}, {kAdapter, 0}, kAdapter, tokens);
    mul(adapt, project, y, z, kHidden, kAdapter, kHidden, tokens);
    c.barrier();
    c.run(out, {z, at.b, result.b}, {image.cols}, tokens, 4);
    c.wait();
    done.put(image, std::exchange(result.b, MBuf()), (size_t)tokens * kHidden * kHalf);
}

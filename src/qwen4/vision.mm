#include "qwen4/vision.h"
#include "qwen4/internal.h"
#include <algorithm>
#include <cmath>
#include <cstring>

static constexpr int kWidth = 1152, kMlp = 4304, kMlpPadded = 4352, kMerged = 4 * kWidth, kOut = 2048;
static constexpr int kSlice = 2048;   // patches that go through the MLP at once

void Vision::load() {
    if (loaded) return;
    if (!opened) {
        ws.open(path);
        auto p = [](const char* n) { return Metal::get().pipe(n); };
        wide = Tiled("vis"); first = Tiled("vis_patch"); narrow = Tiled("vis_down"); merge = Tiled("vis_merge");
        pixels = p("vis_pixels"); start = p("vis_start"); layerNorm = p("vis_norm"); heads = p("vis_qkv"); attention = p("vis_attn");
        add = p("vis_add"); gelu = p("vis_gelu"); geluExact = p("vis_gelu_exact"); out = p("vis_out");
        opened = true;
    }
    // `spare`: the kernels read whole tiles of 32 rows and 64 columns.
    auto tensor = [&](const std::string& name, std::vector<int> shape, size_t spare = 0) {
        const TensorRef& r = ws.ref("vision_tower." + name);
        check(r.dtype == "BF16" && r.shape == shape, "unexpected vision tower: " + name);
        return ws.loadRaw("vision_tower." + name, spare);
    };
    auto dense = [&](const std::string& name, int rows, int cols) {
        return Dense{tensor(name + ".weight", {rows, cols}, (size_t)(rows % 32 ? 32 - rows % 32 : 1) * cols * 2), tensor(name + ".bias", {rows})};
    };
    auto normOf = [&](const std::string& name) { return Dense{tensor(name + ".weight", {kWidth}), tensor(name + ".bias", {kWidth})}; };
    check(!ws.has(fmt("vision_tower.blocks.%d.norm1.weight", kBlocks)), "unexpected vision tower: more than 27 blocks");
    patch = {tensor("patch_embed.proj.weight", {kWidth, 2, 16, 16, 3}), tensor("patch_embed.proj.bias", {kWidth})};
    grid = tensor("pos_embed.weight", {48 * 48, kWidth});
    blocks.clear();
    for (int i = 0; i < kBlocks; i++) {
        const std::string b = fmt("blocks.%d.", i);
        blocks.push_back({normOf(b + "norm1"), dense(b + "attn.qkv", 3 * kWidth, kWidth), dense(b + "attn.proj", kWidth, kWidth),
                          normOf(b + "norm2"), dense(b + "mlp.linear_fc1", kMlp, kWidth), dense(b + "mlp.linear_fc2", kWidth, kMlp)});
    }
    norm = normOf("merger.norm");
    merge1 = dense("merger.linear_fc1", kMerged, kMerged);
    merge2 = dense("merger.linear_fc2", kOut, kMerged);
    ws.run();
    Metal::get().wire();
    loaded = true;
}

bool Vision::ready(const ImageId& id) const {
    return std::any_of(seen.begin(), seen.end(), [&](const Seen& s) { return s.id == id; });
}

MBuf Vision::embeddings(const ImageId& id) {
    for (Seen& s : seen) if (s.id == id) { s.used = ++clock; return s.rows; }
    die("the embeddings of an image are missing");
}

void Vision::look(const Image& image, const Scratch& scratch) {
    const int P = image.tokens() * 4, tokens = image.tokens(), padded = (P + 31) / 32 * 32;
    check(P <= kPatches, "the image is too large");
    const std::vector<uint8_t> rgb = image.pixels();
    load();

    Metal& mt = Metal::get();
    MBuf input = mt.allocNow(rgb.size());
    memcpy(input.host(), rgb.data(), rgb.size());
    const int longest = 2 * std::max(image.rows, image.cols), freqs = kWidth / 16 / 4;
    MBuf turns = mt.allocNow((size_t)longest * freqs * 2 * F);
    for (int at = 0; at < longest; at++)
        for (int i = 0; i < freqs; i++) {
            const double angle = at * std::pow(10000.0, -(double)i / freqs);
            float* t = (float*)turns.host() + (at * freqs + i) * 2;
            t[0] = (float)std::cos(angle);
            t[1] = (float)std::sin(angle);
        }
    MBuf rows = mt.allocNow((size_t)tokens * kOut * 2);

    // x: the patches, y: input and output of a block's halves. The rest is
    // either the heads or the MLP.
    const MBuf x = scratch.x, y = scratch.y, z = scratch.rest;
    const MBuf q = z.at((size_t)padded * 3 * kWidth * F), k = q.at((size_t)padded * kWidth * 2), v = k.at((size_t)padded * kWidth * 2);
    const MBuf wideRows = z.at((size_t)padded * kWidth * F);
    Cmd c;
    c.begin();
    auto mul = [&](const Tiled& p, const Dense& w, MBuf from, MBuf to, int M, int inStride, int outStride, int T) {
        encodeTiled(c, p, w.w, w.w, from, to, M, inStride, outStride, T);
        c.barrier();
    };
    auto each = [&](Pipe p, std::initializer_list<MBuf> bufs, std::initializer_list<Arg> ints, int width, int count) {
        c.bind(p, bufs, ints);
        c.threads(p, width, count, 256);
        c.barrier();
    };
    auto normalise = [&](const Dense& w) {
        c.run(layerNorm, {x, w.w, w.bias, y}, {}, (P + 7) / 8, 8);
        c.barrier();
    };
    each(pixels, {input, z}, {image.cols}, 768, P);
    mul(first, patch, z, y, kWidth, 1536, kWidth, P);
    each(start, {y, patch.bias, grid, x}, {image.rows, image.cols}, kWidth, P);
    for (const Block& b : blocks) {
        normalise(b.norm1);
        mul(wide, b.qkv, y, z, 3 * kWidth, kWidth, 3 * kWidth, P);
        each(heads, {z, b.qkv.bias, turns, q, k, v}, {image.cols, padded, P}, kWidth, (P + 15) / 16 * 16);
        c.bind(attention, {q, k, v, y}, {P, padded});
        c.groups2(attention, (P + 127) / 128, 16, 8);
        c.barrier();
        mul(wide, b.proj, y, z, kWidth, kWidth, kWidth, P);
        each(add, {x, z, b.proj.bias}, {}, kWidth, P);
        normalise(b.norm2);
        for (int p = 0; p < P; p += kSlice) {
            const int n = std::min(kSlice, P - p);
            const size_t at = (size_t)p * kWidth * F;
            mul(wide, b.up, y.at(at), wideRows, kMlp, kWidth, kMlpPadded, n);
            each(gelu, {wideRows, b.up.bias}, {}, kMlpPadded, n);
            mul(narrow, b.down, wideRows, z.at(at), kWidth, kMlpPadded, kWidth, n);
        }
        each(add, {x, z, b.down.bias}, {}, kWidth, P);
        c.split();
    }
    normalise(norm);
    mul(merge, merge1, y, z, kMerged, kMerged, kMerged, tokens);
    each(geluExact, {z, merge1.bias}, {}, kMerged, tokens);
    mul(merge, merge2, z, y, kOut, kMerged, kOut, tokens);
    each(out, {y, merge2.bias, rows}, {}, kOut, tokens);
    c.wait();
    mt.release(input);
    mt.release(turns);
    seen.push_back({image, rows, ++clock});
}

void Vision::tidy() {
    if (loaded) {
        loaded = false;
        grid = {};
        patch = norm = merge1 = merge2 = {};
        blocks.clear();
        ws.release(false);
    }
    size_t total = 0;
    for (const Seen& s : seen) total += (size_t)s.id.tokens() * kOut * 2;
    while (total > kKeep) {
        auto oldest = std::min_element(seen.begin(), seen.end(), [](const Seen& a, const Seen& b) { return a.used < b.used; });
        total -= (size_t)oldest->id.tokens() * kOut * 2;
        Metal::get().release(oldest->rows);
        seen.erase(oldest);
    }
}

// The draft model alone, on made-up streams: writes what goes in and the streams it
// ends with, for draft_reference.py to compare with MLX. Then two sequences share a
// pass, which must not change anything. Needs no large model.
//
//   build/tests/draft <draft-model-dir> <out>
#include "base/file.h"
#include "base/json.h"
#include "expect.h"
#include "model/dflash.h"
#include <algorithm>
#include <cstdio>
#include <random>

extern unsigned char kernels_metal[];
extern unsigned int kernels_metal_len;

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: draft <draft-model-dir> <out>\n"); return 2; }
    Metal::get().init((const char*)kernels_metal, kernels_metal_len);
    const Json config = parseJson(readFile(std::string(argv[1]) + "/config.json"));
    const int hidden = config["hidden_size"].asInt(), context = 2600, chunk = 512;   // more than the window
    const DFlash::Shape& shape = hidden == DFlash::kQwen4.hidden ? DFlash::kQwen4 : DFlash::kGlimmer;
    DFlash d;
    d.open(argv[1], config["vocab_size"].asInt(), shape);
    d.allocState(chunk, 4096);
    d.loadPipelines();
    d.loadWeights();
    d.use(1);   // a second lane, with the same context
    d.use(0);
    auto al = [](size_t floats) { return MBuf(Metal::get().alloc(floats * F)); };
    const size_t N = chunk;
    MBuf x = al(N * hidden), in = al(N * hidden), sums = al(N * hidden), p = al(N * 2 * shape.inter), act = al(N * shape.inter), actSums = al(N * 512),
         q = al(N * hidden), y = al(N * hidden), ySums = al(N * 512), br = al(N * hidden), par = al(1), start = al(8 * hidden);
    Metal::get().wire();

    std::mt19937 rng(7);
    std::normal_distribution<float> dist;
    FILE* f = fopen(argv[2], "wb");
    check(f != nullptr, std::string("cannot write ") + argv[2]);
    for (int at = 0; at < context; at += chunk) {
        const int T = std::min(chunk, context - at);
        for (int slot = 0; slot < DFlash::kLayers; slot++) {
            for (int i = 0; i < T * hidden; i++) ((float*)x.host())[i] = dist(rng);
            fwrite(x.host(), F, (size_t)T * hidden, f);   // [chunk][slot][token][hidden]
            Cmd c;
            c.begin();
            d.encodeTap(c, x, slot, 0, T);
            c.wait();
        }
        Cmd c;
        c.begin();
        d.encodeContext(c, T, {{0, 0, T, at, d.line()}, {1, 0, T, at, d.line()}}, br, in, sums, p);
        c.wait();
    }
    for (int i = 0; i < 8 * hidden; i++) ((float*)start.host())[i] = dist(rng) * 0.02f;
    fwrite(start.host(), F, (size_t)8 * hidden, f);
    *(int*)par.host() = context;
    // Drafts for n lanes. Returns the block's streams, normalised, as the large model's head would get them.
    const Dice dice{.params = {.greedy = true}};
    auto rowsOf = [&](int n) { return std::min(8, shape.places / n); };
    auto draft = [&](int n) {
        const int rows = rowsOf(n);
        int out[2][7];
        Drafting one{.lane = 0, .next = 1, .most = 7, .dice = &dice, .out = out[0]}, two{.lane = 1, .next = 1, .most = 7, .dice = &dice, .out = out[1]};
        std::vector<Drafting*> all = {&one};
        if (n == 2) all.push_back(&two);
        d.draft(all, std::vector<MBuf>(n, par),
                {[&, n](Cmd& c, MBuf, MBuf to, int) {
                     c.finish();
                     id<MTLBlitCommandEncoder> e = [c.cb blitCommandEncoder];
                     const size_t part = (size_t)rows * hidden * F;
                     for (int i = 0; i < n; i++) [e copyFromBuffer:start.b sourceOffset:0 toBuffer:to.b destinationOffset:i * part size:part];
                     [e endEncoding];
                     c.enc = [c.cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                 },
                 [](Cmd&, MBuf, MBuf, MBuf, int) {}, x, in, sums, p, act, actSums, q, y, ySums, br});
        std::vector<float> end((size_t)rows * n * hidden);
        for (size_t i = 0; i < end.size(); i++) end[i] = (float)((const __fp16*)in.host())[i] * 16;
        return end;
    };
    const std::vector<float> end = draft(1), both = draft(2);
    fwrite(end.data(), F, end.size(), f);
    fclose(f);
    const auto half = both.begin() + (size_t)rowsOf(2) * hidden;
    EXPECT_EQ(std::equal(both.begin(), half, half), true);
    if (shape.causal) EXPECT_EQ(std::equal(both.begin(), half, end.begin()), true);   // it does not see what is missing
    return finish("draft");
}

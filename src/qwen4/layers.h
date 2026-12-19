#pragma once
#include "model/weights.h"

// Weights of the building blocks, laid out the way the kernels read them.

/// Hyper-connection: mixes the 4 residual streams into one block input.
struct HcW { QMat down, up; MBuf norm; };
/// Full attention; iqn, ikn belong to the sparse attention index.
struct AttnW { QMat proj, o; MBuf qn, kn, iqn, ikn; };
/// Gated DeltaNet, the linear attention.
struct GdnW { QMat proj, o; MBuf convW, normW, aExp, dt; };
/// Mixture of 256 experts plus a shared one.
struct MoeW { MBuf router; QMat glu, down, sglu, sdown, sgate; };
/// Per-layer embedding: looks up the last tokens in a large n-gram table.
struct PleW {
    bool on = false;
    QMat proj;                 // key rows, then value rows
    MBuf nk, nq, nc, convW;
    int64_t mult[3], sizes[16], offs[16];
    long shardSize = 0;
    const uint8_t *w[128], *s[128], *b[128], *base[128];   // n-gram table rows, file-mapped
    int fd[128];
};

/// One row of the n-gram table: its file, mapped at `base`, and its 3 pieces.
struct NgramRow {
    const uint8_t *w, *s, *b;
    int fd;
    const uint8_t* base;
};

struct LayerW {
    bool full = false;
    HcW ahc, mhc;
    AttnW attn;
    GdnW gdn;
    MoeW moe;
    PleW ple;
};

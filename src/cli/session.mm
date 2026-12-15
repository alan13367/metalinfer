#include "cli/session.h"
#include <cstdio>

extern unsigned char kernels_metal[];
extern unsigned int kernels_metal_len;

void loadModel(Model& m, const Options& o, bool speculate) {
    const double t0 = nowSec();
    Metal::get().init((const char*)kernels_metal, kernels_metal_len);
    ModelOptions mo;
    mo.maxContext = o.context;
    mo.speculate = speculate;
    m.load(o.modelDir, mo);
    fprintf(stderr, "[load] %.2fs, %.1f GB resident\n", nowSec() - t0, (double)[Metal::get().dev currentAllocatedSize] / 1e9);
}

std::string modelName(const Options& o) {
    const std::string path = o.modelDir.substr(0, o.modelDir.find_last_not_of('/') + 1);
    return path.substr(path.rfind('/') + 1);
}

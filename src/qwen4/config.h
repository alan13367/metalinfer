#pragma once
#include <string>
#include <vector>

/// The parts of config.json that describe the text model.
struct Qwen4Config {
    int hidden = 2048;
    int nLayers = 40;
    int nHeads = 16;
    int nKVHeads = 2;
    int headDim = 256;
    int vocab = 248320;
    int hcCount = 4;
    int hcLowrank = 256;
    int nExperts = 256;
    int topK = 8;
    int moeInter = 512;
    int sharedInter = 512;
    int linKHeads = 16;
    int linVHeads = 32;
    int linKDim = 128;
    int linVDim = 128;
    int convKernel = 4;
    float eps = 1e-6f;
    float ropeTheta = 1e7f;
    int rotaryDim = 64;
    int ngramSize = 3;
    int headsPerNgram = 8;
    int pleEmbedDim = 2048;
    int splitParts = 128;
    int pleConvKernel = 4;
    int fullAttentionInterval = 4;
    std::vector<int> layerTypes;   // 0 = linear attention, 1 = full attention
    std::vector<int> pleLayers;    // 0-based layer indices carrying a PLE block
    int pleEos = 248044;

    static Qwen4Config load(const std::string& dir);
};

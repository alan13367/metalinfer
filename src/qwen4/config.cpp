#include "qwen4/config.h"
#include "base/file.h"
#include "base/json.h"

Qwen4Config Qwen4Config::load(const std::string& dir) {
    Json root = parseJson(readFile(dir + "/config.json"));
    const Json& t = root.has("text_config") ? root["text_config"] : root;
    Qwen4Config c;
    auto gi = [&](const char* k, int d) { return t.has(k) ? (int)t[k].asNum() : d; };
    c.hidden = gi("hidden_size", 2048);
    c.nLayers = gi("num_hidden_layers", 40);
    c.nHeads = gi("num_attention_heads", 16);
    c.nKVHeads = gi("num_key_value_heads", 2);
    c.headDim = gi("head_dim", 256);
    c.vocab = gi("vocab_size", 248320);
    c.hcCount = gi("hc_count", 4);
    c.hcLowrank = gi("hc_lowrank", 256);
    c.nExperts = gi("num_experts", 256);
    c.topK = gi("num_experts_per_tok", 8);
    c.moeInter = gi("moe_intermediate_size", 512);
    c.sharedInter = gi("shared_expert_intermediate_size", 512);
    c.linKHeads = gi("linear_num_key_heads", 16);
    c.linVHeads = gi("linear_num_value_heads", 32);
    c.linKDim = gi("linear_key_head_dim", 128);
    c.linVDim = gi("linear_value_head_dim", 128);
    c.convKernel = gi("linear_conv_kernel_dim", 4);
    c.ngramSize = gi("ngram_size", 3);
    c.headsPerNgram = gi("heads_per_ngram", 8);
    c.pleEmbedDim = gi("ple_embed_dim", 2048);
    c.splitParts = gi("split_ngram_parts", 128);
    c.pleConvKernel = gi("ple_conv_kernel_size", 4);
    c.fullAttentionInterval = gi("full_attention_interval", 4);
    if (t.has("rms_norm_eps")) c.eps = (float)t["rms_norm_eps"].asNum();
    if (t.has("rope_parameters") && t["rope_parameters"].has("rope_theta"))
        c.ropeTheta = (float)t["rope_parameters"]["rope_theta"].asNum();
    else if (t.has("rope_theta")) c.ropeTheta = (float)t["rope_theta"].asNum();
    if (t.has("rope_parameters") && t["rope_parameters"].has("partial_rotary_factor"))
        c.rotaryDim = (int)(c.headDim * t["rope_parameters"]["partial_rotary_factor"].asNum());
    if (t.has("layer_types"))
        for (auto& v : t["layer_types"].arr) c.layerTypes.push_back(v.asStr() == "full_attention" ? 1 : 0);
    if (c.layerTypes.empty())
        for (int i = 0; i < c.nLayers; i++) c.layerTypes.push_back((i + 1) % c.fullAttentionInterval == 0 ? 1 : 0);
    if (t.has("ple_layer_ids"))
        for (auto& v : t["ple_layer_ids"].arr) c.pleLayers.push_back((int)v.asNum() - 1);
    if (t.has("eos_token_id")) c.pleEos = (int)t["eos_token_id"].asNum();
    return c;
}

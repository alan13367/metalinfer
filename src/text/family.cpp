#include "text/family.h"
#include "base/file.h"
#include <filesystem>

static int intOf(const Json& j, const char* key) { const Json* v = j.find(key); return v ? v->asInt() : 0; }
static std::string typeOf(const Json& j) { const Json* v = j.find("model_type"); return v ? v->asStr() : ""; }

static int bitsOf(const Json& quantization, const char* tensor) {
    const Json* v = quantization.find(tensor);
    return v ? intOf(*v, "bits") : intOf(quantization, "bits");
}

Family familyOf(const Json& config) {
    const Json* q = config.find("quantization");
    if (!q) return Family::None;
    if (typeOf(config) == "qwen4_moe")   // a head of 6 bits sets the oQ4e recipe apart
        return intOf(*q, "bits") == 4 && q->has("language_model.lm_head") && bitsOf(*q, "language_model.lm_head") == 6 ? Family::Qwen4 : Family::None;
    if (typeOf(config) == "muse_glimmer") {
        const Json* t = config.find("text_config");
        if (!t || intOf(*t, "hidden_size") != 6656 || intOf(*t, "intermediate_size") != 19968 || intOf(*t, "num_attention_heads") != 32 ||
            intOf(*t, "num_key_value_heads") != 2 || intOf(*t, "head_dim") != 128) return Family::None;
        // The matrices may mix these widths, always in groups of 64.
        auto fits = [](const Json& j) { const int b = intOf(j, "bits"); return b >= 4 && b <= 6 && intOf(j, "group_size") == 64; };
        if (!fits(*q)) return Family::None;
        for (auto& kv : q->obj) if (kv.second.type == Json::Obj && !fits(kv.second)) return Family::None;
        return Family::Glimmer;
    }
    return Family::None;
}

Family familyOfDir(const std::string& dir) {
    std::error_code e;
    const std::string path = dir + "/config.json";
    if (!std::filesystem::exists(path, e)) return Family::None;
    try {
        return familyOf(parseJson(readFile(path)));
    } catch (const std::exception&) {
        return Family::None;
    }
}

bool isDraftOf(const Json& config, const Json& target) {
    const Json *arch = config.find("architectures"), *d = config.find("dflash_config"), *q = config.find("quantization"), *t = target.find("text_config");
    if (!arch || !arch->size() || (*arch)[0].asStr() != "DFlash2DraftModel" || !d || !t) return false;
    for (const char* key : {"hidden_size", "vocab_size"}) if (intOf(config, key) != intOf(*t, key)) return false;
    const bool large = familyOf(target) == Family::Glimmer;
    if (!large && familyOf(target) != Family::Qwen4) return false;
    auto is = [&](const char* key, int glimmer, int qwen4) { return intOf(config, key) == (large ? glimmer : qwen4); };
    // Without the key, the number of layers has to fit those it wants to see.
    const Json *depth = config.find("num_target_layers"), *causal = config.find("is_causal"), *layers = d->find("target_layer_ids");
    if (depth && depth->type == Json::Num && depth->asInt() != intOf(*t, "num_hidden_layers")) return false;
    if (layers) for (int l : layers->asInts()) if (l + 1 >= intOf(*t, "num_hidden_layers")) return false;
    // Plain bf16, or 4 to 6 bits in groups of 64.
    if (q && (intOf(*q, "bits") < 4 || intOf(*q, "bits") > 6 || intOf(*q, "group_size") != 64)) return false;
    return is("intermediate_size", 19968, 6144) && is("num_attention_heads", 32, 16) && is("num_key_value_heads", 8, 2) &&
           (causal && causal->type == Json::Bool && causal->asBool()) == !large && intOf(config, "head_dim") == 128 &&
           intOf(*d, "conv_kernel_size") == 2 && intOf(*d, "conv_group_size") == 16 && intOf(*d, "selector_rank") == 256 &&
           intOf(*d, "selector_top_k") == 16 && intOf(*d, "block_size") >= 8;
}

#include "cli/session.h"
#include "base/file.h"
#include "cli/models.h"
#include "glimmer/glimmer.h"
#include "qwen4/qwen4.h"
#include <cstdio>
#include <filesystem>

extern unsigned char kernels_metal[];
extern unsigned int kernels_metal_len;

TextSide::TextSide(const Options& o) {
    tokenizer.load(o.model);
    format = ChatFormat::create(familyOfDir(o.model), tokenizer);
}

std::unique_ptr<Model> loadModel(const Options& o, bool speculate, bool ane, bool quiet) {
    const double t0 = nowSec();
    const Family family = familyOfDir(o.model);
    check(family != Family::None, "the engine cannot run " + o.model);
    Metal::get().init((const char*)kernels_metal, kernels_metal_len);
    ModelOptions mo;
    mo.maxContext = o.context;
    mo.speculate = speculate;
    mo.ane = ane;
    mo.weights = !o.lazy;
    if (speculate) mo.draft = o.draftModel.size() ? o.draftModel : findDraft(o.model);
    std::unique_ptr<Model> m;
    if (family == Family::Qwen4) m = std::make_unique<Qwen4>();
    else m = std::make_unique<Glimmer>();
    m->load(o.model, mo);
    if (!quiet) fprintf(stderr, "[load] %.2fs, %.1f GB resident\n", nowSec() - t0, (double)[Metal::get().dev currentAllocatedSize] / 1e9);
    return m;
}

GenParams genParams(const Options& o) {
    GenParams gp = o.gen;
    const std::string path = o.model + "/generation_config.json";
    if (!std::filesystem::exists(path)) return gp;
    const Json j = parseJson(readFile(path));
    if (!o.setTemperature && j.has("temperature")) gp.sampling.temperature = j["temperature"].asFloat();
    if (!o.setTopK && j.has("top_k")) gp.sampling.topK = j["top_k"].asInt();
    if (!o.setTopP && j.has("top_p")) gp.sampling.topP = j["top_p"].asFloat();
    return gp;
}

std::string modelName(const Options& o) {
    const std::string path = o.model.substr(0, o.model.find_last_not_of('/') + 1);
    return path.substr(path.rfind('/') + 1);
}

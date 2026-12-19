#include "text/tokenizer.h"
#include "base/base64.h"
#include "base/file.h"
#include "base/json.h"
#include "text/unicode.h"
#include <algorithm>
#include <climits>
#include <cstring>
#include <filesystem>
#include <queue>

void Tokenizer::load(const std::string& dir) {
    std::error_code e;
    if (std::filesystem::exists(dir + "/tiktoken.model", e)) loadTiktoken(dir);
    else loadHuggingFace(dir);
}

/// tokenizer.json writes every byte as a printable character: the printable ones
/// of Latin-1 stand for themselves, the others are numbered from 256 on.
static std::string decodeBytes(const std::string& s) {
    static const std::vector<int> table = [] {
        std::vector<int> t(512, -1);
        int next = 256;
        for (int b = 0; b < 256; b++) {
            const bool plain = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
            t[plain ? b : next++] = b;
        }
        return t;
    }();
    std::string out;
    for (size_t i = 0; i < s.size();) {
        auto [cp, len] = utf8Decode(s.data(), s.size(), i);
        check(cp < table.size() && table[cp] >= 0, "tokenizer.json: not a byte-level vocabulary");
        out += (char)table[cp];
        i += (size_t)len;
    }
    return out;
}

void Tokenizer::loadHuggingFace(const std::string& dir) {
    const Json root = parseJson(readFile(dir + "/tokenizer.json"));
    const Json &vocab = root["model"]["vocab"], &added = root["added_tokens"];
    // The only pattern known here; another one would split words wrongly without a warning.
    check(root["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"].asStr().find("[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}") != std::string::npos,
          "tokenizer.json: unknown split pattern");
    cased = true;
    int size = 0;
    for (auto& kv : vocab.obj) size = std::max(size, kv.second.asInt() + 1);
    for (auto& t : added.arr) size = std::max(size, t["id"].asInt() + 1);
    idBytes.assign(size, "");
    ranks.reserve(vocab.obj.size());
    for (auto& kv : vocab.obj) {
        const int id = kv.second.asInt();
        idBytes[id] = decodeBytes(kv.first);
        ranks.emplace(idBytes[id], id);
    }
    for (auto& t : added.arr) {
        idBytes[t["id"].asInt()] = t["content"].str;
        specials.emplace(t["content"].str, t["id"].asInt());
    }
}

void Tokenizer::loadTiktoken(const std::string& dir) {
    std::string bj = readFile(dir + "/tokenizer_config.json");
    Json cfg = parseJson(bj);
    std::string model = readFile(dir + "/tiktoken.model");
    struct Ent { std::string bytes; int rank; };
    std::vector<Ent> ents;
    size_t p = 0;
    while (p < model.size()) {
        size_t nl = model.find('\n', p);
        if (nl == std::string::npos) nl = model.size();
        std::string line = model.substr(p, nl - p);
        p = nl + 1;
        size_t sp = line.rfind(' ');
        if (sp == std::string::npos) continue;
        int rank = atoi(line.c_str() + sp + 1);
        ents.push_back({base64Decode(line.substr(0, sp)), rank});
    }
    int base = (int)ents.size();
    const int vocabSize = base + 276;
    idBytes.assign(vocabSize, "");
    for (auto& e : ents) {
        idBytes[e.rank] = e.bytes;
        ranks.emplace(e.bytes, e.rank);
    }
    if (const Json* at = cfg.find("added_tokens_decoder")) {
        for (auto& kv : at->obj) {
            int id = atoi(kv.first.c_str());
            const Json* content = kv.second.find("content");
            if (!content) continue;
            idBytes[id] = content->str;
            specials.emplace(content->str, id);
        }
    }
    for (int id = base; id < vocabSize; id++) {
        if (idBytes[id].empty()) {
            std::string s = "<|reserved_token_" + std::to_string(id) + "|>";
            idBytes[id] = s;
            specials.emplace(s, id);
        }
    }
}

int Tokenizer::specialId(const std::string& name) const {
    auto it = specials.find(name);
    return it == specials.end() ? -1 : it->second;
}

const std::string& Tokenizer::bytes(int id) const {
    static const std::string none;
    return id >= 0 && id < (int)idBytes.size() ? idBytes[id] : none;
}

/// The pretokenizer pattern of the model, scanned by hand. Returns [from, to)
/// ranges of code points. Branches in order:
//  (?i:'s|'t|'re|'ve|'m|'ll|'d)
//  |[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
//  |\p{N}
//  | ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
//  |\s*[\r\n]+
//  |\s+(?!\S)
//  |\s+
static std::vector<std::pair<int, int>> pretokenize(const std::vector<uint32_t>& C) {
    int n = (int)C.size();
    std::vector<std::pair<int, int>> out;
    auto isLM = [](uint32_t c) { return uniIsLetterOrMark(c); };
    auto isN = [](uint32_t c) { return uniIsNumber(c); };
    auto isWS = [](uint32_t c) { return uniIsWS(c); };
    int i = 0;
    while (i < n) {
        bool matched = false;
        // branch 1: contractions, case-insensitive
        if (C[i] == '\'') {
            static const char* suf[] = {"s", "t", "re", "ve", "m", "ll", "d"};
            for (const char* s : suf) {
                int L = (int)strlen(s);
                if (i + L >= n + 1) continue;
                if (i + 1 + L > n) continue;
                bool ok = true;
                for (int k = 0; k < L; k++) {
                    uint32_t c = C[i + 1 + k];
                    if (c >= 'A' && c <= 'Z') c += 32;
                    if (c != (uint32_t)s[k]) { ok = false; break; }
                }
                if (ok) { out.push_back({i, i + 1 + L}); i += 1 + L; matched = true; break; }
            }
            if (matched) continue;
        }
        // branch 2a: optional prefix char + letters/marks
        if (i + 1 < n && C[i] != '\r' && C[i] != '\n' && !isLM(C[i]) && !isN(C[i]) && isLM(C[i + 1])) {
            int j = i + 1;
            while (j < n && isLM(C[j])) j++;
            out.push_back({i, j}); i = j; continue;
        }
        // branch 2b: letters/marks
        if (isLM(C[i])) {
            int j = i;
            while (j < n && isLM(C[j])) j++;
            out.push_back({i, j}); i = j; continue;
        }
        // branch 3: single number
        if (isN(C[i])) { out.push_back({i, i + 1}); i++; continue; }
        // branch 4: optional space + other-run + trailing CRLF
        {
            int j = i;
            if (C[j] == ' ') j++;
            int k = j;
            while (k < n && !isWS(C[k]) && !isLM(C[k]) && !isN(C[k])) k++;
            if (k > j) {
                while (k < n && (C[k] == '\r' || C[k] == '\n')) k++;
                out.push_back({i, k}); i = k; continue;
            }
        }
        // whitespace branches 5-7 share the ws run [i, w)
        if (isWS(C[i])) {
            int w = i;
            while (w < n && isWS(C[w])) w++;
            // branch 5: \s*[\r\n]+  -> prefix ending at last CR/LF in run
            int lastCRLF = -1;
            for (int k = i; k < w; k++) if (C[k] == '\r' || C[k] == '\n') lastCRLF = k;
            if (lastCRLF >= 0) { out.push_back({i, lastCRLF + 1}); i = lastCRLF + 1; continue; }
            // branch 6: \s+(?!\S)
            if (w == n) { out.push_back({i, w}); i = w; continue; }
            if (w - i >= 2) { out.push_back({i, w - 1}); i = w - 1; continue; }
            // branch 7: \s+
            out.push_back({i, w}); i = w; continue;
        }
        // unreachable for any codepoint, but never loop forever
        out.push_back({i, i + 1}); i++;
    }
    return out;
}

/// The pattern of Llama 4 and Muse Glimmer. With A = [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]
/// and B = [\p{Ll}\p{Lm}\p{Lo}\p{M}], its branches in order:
//  [^\r\n\p{L}\p{N}]? A* B+ (?i:'s|'t|'re|'ve|'m|'ll|'d)?
//  |[^\r\n\p{L}\p{N}]? A+ B* (?i:'s|'t|'re|'ve|'m|'ll|'d)?
//  |\p{N}{1,3}
//  | ?[^\s\p{L}\p{N}]+[\r\n/]*
//  |\s*[\r\n]+
//  |\s+(?!\S)
//  |\s+
static std::vector<std::pair<int, int>> pretokenizeCased(const std::vector<uint32_t>& C) {
    enum : uint8_t { kA = 1, kB = 2, kLetter = 4, kNumber = 8, kSpace = 16, kBreak = 32 };
    const int n = (int)C.size();
    std::vector<uint8_t> is(n);
    for (int i = 0; i < n; i++) {
        const uint32_t c = C[i];
        if (uniIsLetterOrMark(c)) {
            const bool mark = uniIsMark(c);
            is[i] = (mark ? 0 : kLetter) | (mark || !uniIsLower(c) ? kA : 0) | (mark || !uniIsUpper(c) ? kB : 0);
        } else if (uniIsNumber(c)) is[i] = kNumber;
        else if (c == '\r' || c == '\n') is[i] = kSpace | kBreak;
        else if (uniIsWS(c)) is[i] = kSpace;
    }
    auto run = [&](int i, uint8_t kind) { while (i < n && (is[i] & kind)) i++; return i; };
    auto contraction = [&](int i) {
        if (i >= n || C[i] != '\'') return i;
        for (const char* s : {"s", "t", "re", "ve", "m", "ll", "d"}) {
            const int L = (int)strlen(s);
            int k = 0;
            while (k < L && i + 1 + k < n && (C[i + 1 + k] | 32) == (uint32_t)s[k]) k++;
            if (k == L) return i + 1 + L;
        }
        return i;
    };
    // The end of the first or second branch without its prefix, or -1.
    auto lowerWord = [&](int i) {
        for (int b = run(i, kA); b >= i; b--)   // A* gives back until a B follows
            if (b < n && (is[b] & kB)) return contraction(run(b, kB));
        return -1;
    };
    auto upperWord = [&](int i) {
        const int a = run(i, kA);
        return a > i ? contraction(run(a, kB)) : -1;
    };
    std::vector<std::pair<int, int>> out;
    for (int i = 0; i < n;) {
        const bool prefix = !(is[i] & (kLetter | kNumber | kBreak));
        int e = prefix ? lowerWord(i + 1) : -1;
        if (e < 0) e = lowerWord(i);
        if (e < 0 && prefix) e = upperWord(i + 1);
        if (e < 0) e = upperWord(i);
        if (e < 0 && (is[i] & kNumber)) e = std::min(run(i, kNumber), i + 3);
        if (e < 0) {
            const int from = C[i] == ' ' ? i + 1 : i;
            int k = from;
            while (k < n && !(is[k] & (kSpace | kLetter | kNumber))) k++;
            if (k > from) {
                while (k < n && ((is[k] & kBreak) || C[k] == '/')) k++;
                e = k;
            }
        }
        if (e < 0) {   // only white space is left
            const int w = run(i, kSpace);
            int last = w;
            while (last > i && !(is[last - 1] & kBreak)) last--;
            e = last > i ? last : w == n || w - i < 2 ? w : w - 1;
        }
        e = std::max(e, i + 1);
        out.push_back({i, e});
        i = e;
    }
    return out;
}

/// Joins neighbouring parts of a word, always the pair with the lowest rank and
/// the leftmost of equals, until no pair is a token. Parts form a linked list
/// over the word and candidate pairs wait in a heap, so long words without
/// spaces stay cheap.
void Tokenizer::bpe(std::string_view word, std::vector<int>& out) const {
    if (auto it = ranks.find(word); it != ranks.end()) { out.push_back(it->second); return; }
    const int n = (int)word.size();
    struct Part { int end, prev; };             // a part is [its index, end)
    struct Pair { int rank, left, mid, end; };  // joins [left, mid) and [mid, end)
    auto later = [](const Pair& a, const Pair& b) { return a.rank != b.rank ? a.rank > b.rank : a.left > b.left; };
    std::vector<Part> parts(n);
    std::priority_queue<Pair, std::vector<Pair>, decltype(later)> queue(later);
    auto offer = [&](int left) {
        const int mid = parts[left].end;
        if (mid >= n) return;
        const int end = parts[mid].end;
        if (auto it = ranks.find(word.substr(left, end - left)); it != ranks.end()) queue.push({it->second, left, mid, end});
    };
    for (int i = 0; i < n; i++) parts[i] = {i + 1, i - 1};
    for (int i = 0; i < n; i++) offer(i);
    while (!queue.empty()) {
        const Pair p = queue.top();
        queue.pop();
        // Skip pairs one of whose halves has been joined to something else.
        if (parts[p.left].end != p.mid || parts[p.mid].end != p.end) continue;
        parts[p.left].end = p.end;
        parts[p.mid].end = -1;
        if (p.end < n) parts[p.end].prev = p.left;
        if (parts[p.left].prev >= 0) offer(parts[p.left].prev);
        offer(p.left);
    }
    for (int i = 0; i < n; i = parts[i].end) {
        auto it = ranks.find(word.substr(i, parts[i].end - i));
        check(it != ranks.end(), "the vocabulary lacks a byte");
        out.push_back(it->second);
    }
}

void Tokenizer::encodePlain(const std::string& text, std::vector<int>& out) const {
    if (text.empty()) return;
    std::vector<uint32_t> cps;
    std::vector<int> boff;
    cps.reserve(text.size());
    boff.reserve(text.size());
    for (size_t i = 0; i < text.size();) {
        auto [cp, len] = utf8Decode(text.data(), text.size(), i);
        cps.push_back(cp);
        boff.push_back((int)i);
        i += len;
    }
    boff.push_back((int)text.size());
    for (auto& pr : cased ? pretokenizeCased(cps) : pretokenize(cps)) {
        bpe(std::string_view(text).substr(boff[pr.first], boff[pr.second] - boff[pr.first]), out);
    }
}

std::vector<int> Tokenizer::encode(const std::string& text, bool allowSpecial) const {
    std::vector<int> out;
    if (!allowSpecial) { encodePlain(text, out); return out; }
    size_t pos = 0;
    while (pos < text.size()) {
        size_t bestPos = std::string::npos;
        int bestId = -1;
        size_t bestLen = 0;
        for (auto& kv : specials) {
            size_t f = text.find(kv.first, pos);
            if (f == std::string::npos) continue;
            if (f < bestPos || (f == bestPos && kv.first.size() > bestLen)) {
                bestPos = f; bestId = kv.second; bestLen = kv.first.size();
            }
        }
        if (bestPos == std::string::npos) { encodePlain(text.substr(pos), out); break; }
        if (bestPos > pos) encodePlain(text.substr(pos, bestPos - pos), out);
        out.push_back(bestId);
        pos = bestPos + bestLen;
    }
    return out;
}

std::string StreamDecoder::push(int id) {
    pending += tokenizer.bytes(id);
    return drain(false);
}

std::string StreamDecoder::drain(bool final) {
    // Whether the bytes from i on are the beginning of a longer character.
    auto unfinished = [&](size_t i) {
        const uint8_t c = (uint8_t)pending[i];
        const size_t need = (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : (c & 0xF8) == 0xF0 ? 4 : 1;
        if (i + need <= pending.size()) return false;
        for (size_t k = i + 1; k < pending.size(); k++)
            if (((uint8_t)pending[k] & 0xC0) != 0x80) return false;
        return true;
    };
    std::string out;
    size_t i = 0;
    while (i < pending.size()) {
        auto [cp, len] = utf8Decode(pending.data(), pending.size(), i);
        if (cp == 0xFFFD && len == 1) {   // not valid here
            if (unfinished(i)) break;
            utf8Encode(out, 0xFFFD);
        } else {
            out.append(pending, i, (size_t)len);
        }
        i += (size_t)len;
    }
    pending.erase(0, i);
    if (final) pending.clear();
    return out;
}

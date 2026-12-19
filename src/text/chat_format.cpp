#include "text/chat_format.h"
#include <algorithm>

std::unique_ptr<ChatFormat> ChatFormat::create(Family family, const Tokenizer& tokenizer) {
    check(family != Family::None, "the engine cannot run this model");
    return family == Family::Qwen4 ? qwen4Format(tokenizer) : glimmerFormat(tokenizer);
}

void ChatFormat::sortResults(std::vector<ChatMsg>& msgs) {
    for (size_t i = 0; i < msgs.size(); i++) {
        if (msgs[i].role != "assistant" || msgs[i].calls.empty()) continue;
        const auto& calls = msgs[i].calls;
        size_t e = i + 1;
        bool known = true;
        auto index = [&](const ChatMsg& t) {
            size_t k = 0;
            while (k < calls.size() && (t.callId.empty() || calls[k].id != t.callId)) k++;
            return k;
        };
        for (; e < msgs.size() && msgs[e].role == "tool"; e++) known &= index(msgs[e]) < calls.size();
        if (known) std::stable_sort(msgs.begin() + i + 1, msgs.begin() + e, [&](const ChatMsg& a, const ChatMsg& b) { return index(a) < index(b); });
    }
}

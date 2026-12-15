#include "base/json.h"
#include "expect.h"

// The expected strings are what Python's json.dumps(json.loads(x), ensure_ascii=False) prints.
static std::string roundtrip(const std::string& s) { return jsonDump(parseJson(s)); }

int main() {
    EXPECT_EQ(roundtrip("{\"b\":1,\"a\":[true,false,null],\"c\":{}}"), "{\"b\": 1, \"a\": [true, false, null], \"c\": {}}");
    EXPECT_EQ(roundtrip("\"\\u00e9\\ud83c\\udf89\\n\\u0007/\""), "\"é🎉\\n\\u0007/\"");
    for (auto [in, out] : {std::pair{"1", "1"}, {"-0", "0"}, {"100000000000000000000", "100000000000000000000"}, {"1.50", "1.5"}, {"3.0", "3.0"},
                           {"1e2", "100.0"}, {"1e16", "1e+16"}, {"1e-5", "1e-05"}, {"0.0001", "0.0001"}, {"-0.0", "-0.0"},
                           {"123456789.125", "123456789.125"}, {"1.25e-7", "1.25e-07"}, {"1e22", "1e+22"}})
        EXPECT_EQ(roundtrip(in), out);
    for (const char* bad : {"", "{", "{\"a\" 1}", "[1,]", "{} x", "\"abc", "tru", "\"\\x\""}) EXPECT_THROWS(parseJson(bad));
    EXPECT_EQ(fmt("%s-%d", std::string(3000, 'x').c_str(), 7).size(), 3002u);
    return finish("json");
}

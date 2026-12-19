#include "text/unicode.h"
#include "expect.h"

int main() {
    std::string s;
    for (uint32_t cp : {0x41u, 0xe9u, 0x65e5u, 0x1f389u}) utf8Encode(s, cp);
    EXPECT_EQ(s, "Aé日🎉");
    EXPECT_EQ(utf8Decode(s.data(), s.size(), 6).first, 0x1f389u);
    EXPECT_EQ(utf8Decode("\xff", 1, 0).first, 0xfffdu);
    EXPECT_EQ(utf8Decode("\xe6\x97", 2, 0).second, 1);      // cut off
    EXPECT_EQ(utf8Decode("\xc0\x80", 2, 0).first, 0xfffdu);   // overlong
    EXPECT_EQ(uniIsLetterOrMark(0x301), true);
    EXPECT_EQ(uniIsLetterOrMark('1'), false);
    EXPECT_EQ(uniIsNumber(0xbd), true);
    EXPECT_EQ(uniIsMark(0x301) && !uniIsMark('a'), true);
    for (uint32_t cp : {0x61, 0xdf, 0x3b1, 0x44f}) EXPECT_EQ(uniIsLower(cp) && !uniIsUpper(cp), true);
    for (uint32_t cp : {0x5a, 0xc9, 0x1c5, 0x416}) EXPECT_EQ(uniIsUpper(cp) && !uniIsLower(cp), true);   // 0x1c5: title case
    for (uint32_t cp : {0x31, 0xaa, 0x65e5, 0x2b0}) EXPECT_EQ(uniIsUpper(cp) || uniIsLower(cp), false);   // letters without case, too
    EXPECT_EQ(trimWS("\u00a0 a b\u3000\n"), "a b");
    EXPECT_EQ(trimWS(" a ", true, false), "a ");
    EXPECT_EQ(trimWS(" \n"), "");
    return finish("unicode");
}

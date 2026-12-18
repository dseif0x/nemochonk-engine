// nc-tokenize: print the token ids of a file, in llama-tokenize --ids format. For tests.
#include "gguf.hpp"
#include "tokenizer.hpp"
#include <cstdio>
#include <fstream>
#include <sstream>

int main(int argc, char ** argv) {
    if (argc < 3) { fprintf(stderr, "usage: nc-tokenize model.gguf file [--no-bos] [--decode]\n"); return 1; }
    bool bos = true, decode = false, special = false;
    for (int i = 3; i < argc; ++i) { if (std::string(argv[i]) == "--no-bos") bos = false; if (std::string(argv[i]) == "--decode") decode = true; if (std::string(argv[i]) == "--special") special = true; }
    nc::Gguf gg(argv[1]);
    nc::Tokenizer tok(gg);
    std::ifstream f(argv[2], std::ios::binary);
    std::stringstream ss; ss << f.rdbuf();
    std::vector<int32_t> ids;
    if (bos) ids.push_back(tok.bos());
    tok.encode(ss.str(), ids, special);
    if (decode) { for (size_t i = bos; i < ids.size(); ++i) fputs(tok.piece(ids[i]).c_str(), stdout); return 0; }
    printf("[");
    for (size_t i = 0; i < ids.size(); ++i) printf(i ? ", %d" : "%d", ids[i]);
    printf("]\n");
    return 0;
}

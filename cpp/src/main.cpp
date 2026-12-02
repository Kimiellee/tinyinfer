

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include "ops.h"
#include "engine.h"
#include "model.h"

static void write_bin(const std::string &path, const std::vector<float> &v) {
    std::ofstream f(path, std::ios::binary);
    f.write((const char *)v.data(), v.size() * sizeof(float));
}

int main(int argc, char **argv) {
    if (argc < 4) {
        std::cerr << "usage: " << argv[0] << " <model.bin> <prompt_ids.txt> <dump_dir> [gen_tokens=20]\n";
        return 1;
    }
    const int gen_tokens = argc > 4 ? std::atoi(argv[4]) : 20;

    Model m;
    if (!m.load(argv[1])) return 1;
    const FileHeader &c = m.cfg;
    printf("dim=%d hidden=%d layers=%d heads=%d kv_heads=%d head_dim=%d vocab=%d tied=%d\n",
           c.dim, c.hidden_dim, c.n_layers, c.n_heads, c.n_kv_heads, c.head_dim, c.vocab_size, c.tied);

    std::vector<int> ids;
    {
        std::ifstream f(argv[2]);
        int t;
        while (f >> t) ids.push_back(t);
    }
    if (ids.empty()) { std::cerr << "no prompt tokens\n"; return 1; }
    const int total = (int)ids.size() + gen_tokens;
    if (total > c.max_seq_len) { std::cerr << "prompt + gen_tokens exceeds max_seq_len\n"; return 1; }
    printf("prompt has %zu tokens, generating %d\n", ids.size(), gen_tokens);

    RunState s(c, total);
    Dumps d;

    // ---- prefill: run the prompt through the model, recording intermediates ----
    const float *logits = nullptr;
    for (size_t p = 0; p < ids.size(); p++) logits = forward(m, s, ids[p], (int)p, &d);

    std::string dir = argv[3];
    std::filesystem::create_directories(dir);
    write_bin(dir + "/embed.bin", d.embed);
    write_bin(dir + "/l0_attn_norm.bin", d.l0_attn_norm);
    write_bin(dir + "/l0_q_proj.bin", d.l0_q_proj);
    write_bin(dir + "/l0_k_proj.bin", d.l0_k_proj);
    write_bin(dir + "/l0_v_proj.bin", d.l0_v_proj);
    write_bin(dir + "/l0_attn_out.bin", d.l0_attn_out);
    write_bin(dir + "/l0_mlp_out.bin", d.l0_mlp_out);
    write_bin(dir + "/l0_out.bin", d.l0_out);
    write_bin(dir + "/last_layer_out.bin", d.last_layer_out);
    write_bin(dir + "/final_norm.bin", d.final_norm);
    write_bin(dir + "/logits.bin", d.logits);

    // ---- greedy generation ----
    std::vector<int> generated;
    auto t0 = std::chrono::steady_clock::now();
    int next = argmax(logits, c.vocab_size);
    for (int g = 0; g < gen_tokens; g++) {
        generated.push_back(next);
        if (g == gen_tokens - 1) break;
        logits = forward(m, s, next, (int)ids.size() + g);
        next = argmax(logits, c.vocab_size);
    }
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    std::ofstream out(dir + "/generated_ids.txt");
    for (int t : generated) out << t << " ";
    out << "\n";
    printf("generated ids:");
    for (int t : generated) printf(" %d", t);
    printf("\n%d tokens in %.2f s (%.2f tok/s)\n", gen_tokens, secs, gen_tokens / secs);
    return 0;
}

// refdump: run the reference llama.cpp on a prompt and dump named intermediate tensors as .npy files.
// (Adapted from InklingEngine's tools/refdump for Qwen4: the engram table stays in system RAM.)
//
//   refdump -m model.gguf -o outdir [-p "text" | -f prompt.txt] [-r regex] [-c n_ctx] [--kv f16|f32|q8_0] [--special] [--every S] [--seq] [--cpu-exps REGEX]
//
// Writes:
//   outdir/tokens.npy           int32 [n_tokens]
//   outdir/logits.npy           f32   [n_tokens, n_vocab]   (every position)
//   --every S (long prompts): no tensor dumps, the prompt is decoded in chunks of 2048 and logits are kept only at
//   positions i % S == 0 and the last 32; logits.npy is then [n_kept, n_vocab] and positions.npy lists them
//   outdir/<tensor-name>.npy    f32   ggml shape reversed (numpy row-major), for every graph tensor matching regex
//   outdir/manifest.tsv         name, ggml type, ne0..ne3
// With --mmproj mmproj.gguf --image img.ppm (binary P6), the prompt (special tokens parsed) holds the media marker
// <__media__> where the image goes; mtmd tokenizes and encodes it and evaluates the whole prompt. Writes
//   outdir/img_embd.npy         f32   [n_image_tokens, n_embd]   (the encoder's output)
//   outdir/img_grid.npy         int32 [2]                        (merged grid nx, ny)
//   outdir/tokens.npy           int32 [n_tokens]   (-1 at the image's cells)
//   outdir/logits_tail.npy      f32   [n, n_vocab]  (every token of the text after the image)
//   outdir/logits_last.npy      f32   [n_vocab]    (after the last prompt token)
//   and the encoder's tensors matching --vregex (default none).
// The whole prompt goes in one ubatch, so every tensor name (e.g. "l_last-17") appears exactly once.

#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <regex>
#include <sstream>
#include <string>
#include <vector>
#include <filesystem>

#if defined(_MSC_VER)
#pragma warning(disable : 4996)
#endif
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif

namespace fs = std::filesystem;

static void write_npy(const fs::path & path, const char * descr, const void * data, size_t elem_size,
                      const std::vector<int64_t> & shape) {
    std::ostringstream hdr;
    hdr << "{'descr': '" << descr << "', 'fortran_order': False, 'shape': (";
    for (size_t i = 0; i < shape.size(); ++i) hdr << shape[i] << (shape.size() == 1 || i + 1 < shape.size() ? "," : "");
    hdr << "), }";
    std::string h = hdr.str();
    size_t total = 10 + h.size() + 1;
    h.append((64 - total % 64) % 64, ' ');
    h.push_back('\n');
    std::ofstream f(path, std::ios::binary);
    const char magic[] = "\x93NUMPY\x01\x00";
    f.write(magic, 8);
    uint16_t hl = (uint16_t) h.size();
    f.write((const char *) &hl, 2);
    f.write(h.data(), h.size());
    size_t n = elem_size;
    for (auto s : shape) n *= (size_t) s;
    f.write((const char *) data, n);
}

struct dump_state {
    fs::path    dir;
    std::regex  re;
    std::ofstream manifest;
    int         n_dumped = 0;
    // --seq: tensors of the current single-token step (a later tensor of the same name replaces an earlier one, as in a
    // batch dump), appended to `acc` after each step and written at the end as [n_tokens, elements]
    bool seq = false;
    std::map<std::string, std::vector<float>> step, acc;
    std::map<std::string, std::string> info;
};

static bool eval_cb(struct ggml_tensor * t, bool ask, void * ud) {
    auto * st = (dump_state *) ud;
    const char * name = ggml_get_name(t);
    if (!name || !name[0]) return ask ? false : true;
    // views/reshapes alias other tensors and may not own valid data at eval time
    if (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE ||
        t->op == GGML_OP_NONE) {
        return ask ? false : true;
    }
    if (!ask && (t->data == nullptr || ggml_nelements(t) == 0)) return true;
    const bool want = std::regex_match(name, st->re);
    if (ask) return want;
    if (!want) return true;

    const int64_t n = ggml_nelements(t);
    std::vector<float> out(n);
    if (!ggml_is_contiguous(t)) {
        fprintf(stderr, "refdump: skipping non-contiguous %s\n", name);
        return true;
    }
    std::vector<uint8_t> raw(ggml_nbytes(t));
    ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
    switch (t->type) {
        case GGML_TYPE_F32: memcpy(out.data(), raw.data(), n * sizeof(float)); break;
        case GGML_TYPE_F16:
            for (int64_t i = 0; i < n; ++i) out[i] = ggml_fp16_to_fp32(((ggml_fp16_t *) raw.data())[i]);
            break;
        case GGML_TYPE_BF16:
            for (int64_t i = 0; i < n; ++i) out[i] = ggml_bf16_to_fp32(((ggml_bf16_t *) raw.data())[i]);
            break;
        case GGML_TYPE_I32:
            for (int64_t i = 0; i < n; ++i) out[i] = (float) ((int32_t *) raw.data())[i];
            break;
        default:
            fprintf(stderr, "refdump: skipping %s of type %s\n", name, ggml_type_name(t->type));
            return true;
    }
    std::vector<int64_t> shape;
    int nd = ggml_n_dims(t);
    for (int i = nd - 1; i >= 0; --i) shape.push_back(t->ne[i]);
    if (st->seq) {
        st->step[name] = std::move(out);
        st->info[name] = std::string(ggml_type_name(t->type)) + '\t' + std::to_string(t->ne[0]) + '\t' + std::to_string(t->ne[1]) + '\t' +
                         std::to_string(t->ne[2]) + '\t' + std::to_string(t->ne[3]) + '\t' + ggml_op_desc(t);
        return true;
    }
    std::string fname = name;
    for (auto & c : fname) if (c == '/' || c == '\\' || c == ':' || c == ' ') c = '_';
    write_npy(st->dir / (fname + ".npy"), "<f4", out.data(), sizeof(float), shape);
    st->manifest << name << '\t' << ggml_type_name(t->type) << '\t' << t->ne[0] << '\t' << t->ne[1] << '\t' << t->ne[2]
                 << '\t' << t->ne[3] << '\t' << ggml_op_desc(t) << '\n';
    st->n_dumped++;
    return true;
}

// binary PPM (P6, maxval 255) -> RGB bytes
static bool read_ppm(const std::string & path, int & w, int & h, std::vector<unsigned char> & rgb) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::string magic;
    f >> magic;
    auto num = [&]() {
        int v = 0;
        while (f.peek() == '#' || std::isspace(f.peek())) {
            if (f.peek() == '#') { std::string line; std::getline(f, line); } else f.get();
        }
        f >> v;
        return v;
    };
    w = num(); h = num();
    const int maxval = num();
    f.get();
    if (magic != "P6" || maxval != 255 || w <= 0 || h <= 0) return false;
    rgb.resize((size_t) w * h * 3);
    f.read((char *) rgb.data(), rgb.size());
    return (bool) f;
}

static int run_mm(llama_model * mdl, const std::string & mmproj, const std::string & image, const std::string & prompt,
                  const std::string & outdir, const std::string & vregex, int n_ctx, int img_min, int img_max) {
    int w = 0, h = 0;
    std::vector<unsigned char> rgb;
    if (!read_ppm(image, w, h, rgb)) { fprintf(stderr, "cannot read %s (binary P6 PPM expected)\n", image.c_str()); return 1; }
    dump_state vst;
    vst.dir = outdir;
    vst.re = std::regex(vregex);
    vst.manifest.open(fs::path(outdir) / "manifest.tsv");
    auto mpp = mtmd_context_params_default();
    mpp.use_gpu = true;
    mpp.warmup = false;
    mpp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    if (img_min > 0) mpp.image_min_tokens = img_min;
    if (img_max > 0) mpp.image_max_tokens = img_max;
    mpp.cb_eval = eval_cb;
    mpp.cb_eval_user_data = &vst;
    mtmd_context * mctx = mtmd_init_from_file(mmproj.c_str(), mdl, mpp);
    if (!mctx) { fprintf(stderr, "failed to load %s\n", mmproj.c_str()); return 1; }
    mtmd_bitmap * bmp = mtmd_bitmap_init((uint32_t) w, (uint32_t) h, rgb.data());
    mtmd_input_chunks * chunks = mtmd_input_chunks_init();
    mtmd_input_text txt{prompt.c_str(), prompt.size(), false, true};
    const mtmd_bitmap * bmps[1] = {bmp};
    if (mtmd_tokenize(mctx, chunks, &txt, bmps, 1) != 0) { fprintf(stderr, "mtmd_tokenize failed\n"); return 1; }
    std::vector<int32_t> ti;
    for (size_t i = 0; i < mtmd_input_chunks_size(chunks); ++i) {
        const mtmd_input_chunk * ch = mtmd_input_chunks_get(chunks, i);
        if (mtmd_input_chunk_get_type(ch) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            size_t n = 0;
            const llama_token * t = mtmd_input_chunk_get_tokens_text(ch, &n);
            ti.insert(ti.end(), t, t + n);
            continue;
        }
        const size_t n = mtmd_input_chunk_get_n_tokens(ch);
        if (mtmd_encode_chunk(mctx, ch) != 0) { fprintf(stderr, "encode failed\n"); return 1; }
        const int n_embd = llama_model_n_embd_inp(mdl);
        write_npy(fs::path(outdir) / "img_embd.npy", "<f4", mtmd_get_output_embd(mctx), sizeof(float), {(int64_t) n, n_embd});
        const mtmd_image_tokens * it = mtmd_input_chunk_get_tokens_image(ch);
        // the grid from the decoder positions: x of the last token + 1, y of the last token + 1
        mtmd_decoder_pos last = mtmd_image_tokens_get_decoder_pos(it, 0, n - 1);
        int32_t grid[2] = {(int32_t) last.x + 1, (int32_t) last.y + 1};
        write_npy(fs::path(outdir) / "img_grid.npy", "<i4", grid, sizeof(int32_t), {2});
        fprintf(stderr, "refdump: image %dx%d -> %zu tokens (grid %d x %d)\n", w, h, n, grid[0], grid[1]);
        ti.insert(ti.end(), n, -1);
    }
    write_npy(fs::path(outdir) / "tokens.npy", "<i4", ti.data(), sizeof(int32_t), {(int64_t) ti.size()});
    auto cp = llama_context_default_params();
    cp.n_ctx = std::max(n_ctx, (int) ti.size() + 16);
    cp.n_batch = cp.n_ubatch = 2048;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k = cp.type_v = GGML_TYPE_F16;
    llama_context * ctx = llama_init_from_model(mdl, cp);
    if (!ctx) { fprintf(stderr, "failed to create context\n"); return 1; }
    // every chunk but the last through the helper; the last (text, after the image) decoded with all its logits
    llama_pos n_past = 0;
    const size_t nc = mtmd_input_chunks_size(chunks);
    for (size_t i = 0; i + 1 < nc; ++i) {
        if (mtmd_helper_eval_chunk_single(mctx, ctx, mtmd_input_chunks_get(chunks, i), n_past, 0, 2048, false, &n_past) != 0) {
            fprintf(stderr, "eval failed\n");
            return 1;
        }
    }
    const mtmd_input_chunk * last = mtmd_input_chunks_get(chunks, nc - 1);
    if (mtmd_input_chunk_get_type(last) != MTMD_INPUT_CHUNK_TYPE_TEXT) { fprintf(stderr, "the prompt must end with text\n"); return 1; }
    size_t nl = 0;
    const llama_token * lt = mtmd_input_chunk_get_tokens_text(last, &nl);
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mdl));
    llama_batch b = llama_batch_init((int) nl, 0, 1);
    for (size_t j = 0; j < nl; ++j) {
        b.token[j] = lt[j];
        b.pos[j] = n_past + (llama_pos) j;
        b.n_seq_id[j] = 1;
        b.seq_id[j][0] = 0;
        b.logits[j] = 1;
    }
    b.n_tokens = (int) nl;
    if (llama_decode(ctx, b) != 0) { fprintf(stderr, "decode failed\n"); return 1; }
    std::vector<float> tail(nl * (size_t) n_vocab);
    for (size_t j = 0; j < nl; ++j) memcpy(&tail[j * n_vocab], llama_get_logits_ith(ctx, (int) j), n_vocab * sizeof(float));
    write_npy(fs::path(outdir) / "logits_tail.npy", "<f4", tail.data(), sizeof(float), {(int64_t) nl, n_vocab});
    write_npy(fs::path(outdir) / "logits_last.npy", "<f4", &tail[(nl - 1) * n_vocab], sizeof(float), {n_vocab});
    n_past += (llama_pos) nl;
    llama_batch_free(b);
    fprintf(stderr, "refdump: %zu tokens (n_past %d), %d encoder tensors, logits to %s\n", ti.size(), (int) n_past, vst.n_dumped, outdir.c_str());
    mtmd_input_chunks_free(chunks);
    mtmd_bitmap_free(bmp);
    llama_free(ctx);
    mtmd_free(mctx);
    llama_model_free(mdl);
    return 0;
}

int main(int argc, char ** argv) {
    std::string model, outdir = "refdump_out", prompt = "The quick brown fox jumps over the lazy dog.",
                // the Qwen4 graph's names (src/models/qwen4exp.cpp): the block input after each hyper-connection mix,
                // each token mixer's and MoE's output, the residual after every layer, and the PLE stages
                regex = "(hc_mixed|hc_inject|hc_combine|linear_attn_out|attn_output|ffn_moe_out|ffn_shexp_gated|ffn_out|l_last"
                        "|ple_gate|ple_gated_value|ple_conv_out|indexer_score|q_conv_predelta|k_conv_predelta|v_conv_predelta"
                        "|final_output|Qcur|Kcur|Vcur|kqv_out|attn_gated)-[0-9]+"
                        "|ple_embd|hc_init|model.input_embed|result_norm|result_output";
    int n_ctx = 4096;
    std::string kv = "f16";
    bool special = false;
    int every = 0;
    bool seq = false;  // decode the prompt one token per llama_decode (the single-token path: mmvq, recurrent delta net)
    std::string lora, toks_file, mmproj, image, vregex = "^$";
    int img_min = 0, img_max = 0;
    std::string cpu_exps;  // --cpu-exps REGEX: expert tensors matching it stay in system RAM (quants past the VRAM)
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return std::string(argv[++i]); };
        if (a == "-m") model = next();
        else if (a == "-o") outdir = next();
        else if (a == "-p") prompt = next();
        else if (a == "-f") {
            std::string path = next();
            std::ifstream f(path, std::ios::binary);
            if (!f) { fprintf(stderr, "cannot open %s\n", path.c_str()); return 1; }
            prompt.assign(std::istreambuf_iterator<char>(f), {});
        }
        else if (a == "-r") regex = next();
        else if (a == "-c") n_ctx = std::stoi(next());
        else if (a == "--kv") kv = next();
        else if (a == "--special") special = true;
        else if (a == "--every") every = std::stoi(next());
        else if (a == "--seq") seq = true;
        else if (a == "--lora") lora = next();
        else if (a == "--tokens") toks_file = next();
        else if (a == "--mmproj") mmproj = next();
        else if (a == "--image") image = next();
        else if (a == "--vregex") vregex = next();
        else if (a == "--image-min-tokens") img_min = std::stoi(next());
        else if (a == "--image-max-tokens") img_max = std::stoi(next());
        else if (a == "--cpu-exps") cpu_exps = next();
        else { fprintf(stderr, "unknown arg %s\n", a.c_str()); return 1; }
    }
    if (model.empty()) {
        fprintf(stderr, "usage: refdump -m model.gguf -o outdir [-p text|-f file|--tokens ids.txt] [-r regex] [--lora adapter.gguf]\n");
        return 1;
    }
    fs::create_directories(outdir);

    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    // the 11.5 GB engram (per_layer_token_embd) stays in system RAM, as Unsloth runs it: a few rows per token
    // (--cpu-exps: also the routed experts of the layers it matches, e.g. "blk\.(1[0-9]|2[0-9])\.ffn_.*_exps")
    static std::vector<llama_model_tensor_buft_override> overrides;
    overrides.push_back({"per_layer_token_embd", ggml_backend_cpu_buffer_type()});
    if (!cpu_exps.empty()) overrides.push_back({cpu_exps.c_str(), ggml_backend_cpu_buffer_type()});
    overrides.push_back({nullptr, nullptr});
    mp.tensor_buft_overrides = overrides.data();
    llama_model * mdl = llama_model_load_from_file(model.c_str(), mp);
    if (!mdl) { fprintf(stderr, "failed to load model\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(mdl);

    std::vector<llama_token> toks;
    int nt = 0;
    if (!mmproj.empty()) {
        return run_mm(mdl, mmproj, image, prompt, outdir, vregex, n_ctx, img_min, img_max);
    }
    if (!toks_file.empty()) {
        // token ids as whitespace-separated integers (the exact sequence of an earlier dump)
        std::ifstream f(toks_file);
        for (long long id; f >> id;) toks.push_back((llama_token) id);
        nt = (int) toks.size();
        if (nt <= 0) { fprintf(stderr, "no token ids in %s\n", toks_file.c_str()); return 1; }
    } else {
        toks.resize(prompt.size() + 16);
        nt = llama_tokenize(vocab, prompt.data(), (int) prompt.size(), toks.data(), (int) toks.size(), true, special);
        if (nt <= 0) { fprintf(stderr, "tokenize failed or empty prompt\n"); return 1; }
        toks.resize(nt);
    }
    fprintf(stderr, "refdump: %d tokens\n", nt);

    dump_state st;
    st.dir = outdir;
    st.re = std::regex(regex);
    st.manifest.open(fs::path(outdir) / "manifest.tsv");

    auto cp = llama_context_default_params();
    cp.n_ctx = n_ctx;
    cp.n_batch = cp.n_ubatch = every > 0 ? 2048 : std::max(nt, 32);
    if (every > 0) cp.n_ubatch = 256;
    if (every > 0) st.re = std::regex("^$");
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k = cp.type_v = kv == "q8_0" ? GGML_TYPE_Q8_0 : kv == "f32" ? GGML_TYPE_F32 : GGML_TYPE_F16;
    cp.cb_eval = eval_cb;
    cp.cb_eval_user_data = &st;
    llama_context * ctx = llama_init_from_model(mdl, cp);
    if (!ctx) { fprintf(stderr, "failed to create context\n"); return 1; }
    if (!lora.empty()) {
        llama_adapter_lora * ad = llama_adapter_lora_init(mdl, lora.c_str());
        if (!ad) { fprintf(stderr, "failed to load LoRA %s\n", lora.c_str()); return 1; }
        float scale = 1.0f;
        if (llama_set_adapters_lora(ctx, &ad, 1, &scale) != 0) { fprintf(stderr, "failed to apply LoRA\n"); return 1; }
        fprintf(stderr, "refdump: LoRA %s applied\n", lora.c_str());
    }

    if (every > 0) {
        const int n_vocab = llama_vocab_n_tokens(vocab);
        std::vector<int32_t> pos;
        std::vector<float> logits;
        llama_batch b = llama_batch_init(2048, 0, 1);
        for (int c0 = 0; c0 < nt; c0 += 2048) {
            const int n = std::min(2048, nt - c0);
            for (int j = 0; j < n; ++j) {
                const int i = c0 + j;
                b.token[j] = toks[i];
                b.pos[j] = i;
                b.n_seq_id[j] = 1;
                b.seq_id[j][0] = 0;
                b.logits[j] = (i % every == 0 || i >= nt - 32) ? 1 : 0;
            }
            b.n_tokens = n;
            if (llama_decode(ctx, b) != 0) { fprintf(stderr, "decode failed\n"); return 1; }
            for (int j = 0; j < n; ++j) {
                if (!b.logits[j]) continue;
                pos.push_back(c0 + j);
                const float * l = llama_get_logits_ith(ctx, j);
                logits.insert(logits.end(), l, l + n_vocab);
            }
        }
        write_npy(fs::path(outdir) / "logits.npy", "<f4", logits.data(), sizeof(float), {(int) pos.size(), n_vocab});
        write_npy(fs::path(outdir) / "positions.npy", "<i4", pos.data(), sizeof(int32_t), {(int) pos.size()});
        std::vector<int32_t> ti(toks.begin(), toks.end());
        write_npy(fs::path(outdir) / "tokens.npy", "<i4", ti.data(), sizeof(int32_t), {nt});
        fprintf(stderr, "refdump: %d tokens, logits at %zu positions to %s\n", nt, pos.size(), outdir.c_str());
        llama_batch_free(b);
        llama_free(ctx);
        llama_model_free(mdl);
        return 0;
    }

    if (seq) {
        st.seq = true;
        const int n_vocab = llama_vocab_n_tokens(vocab);
        std::vector<float> logits((size_t) nt * n_vocab);
        llama_batch b1 = llama_batch_init(1, 0, 1);
        for (int i = 0; i < nt; ++i) {
            b1.token[0] = toks[i];
            b1.pos[0] = i;
            b1.n_seq_id[0] = 1;
            b1.seq_id[0][0] = 0;
            b1.logits[0] = 1;
            b1.n_tokens = 1;
            st.step.clear();
            if (llama_decode(ctx, b1) != 0) { fprintf(stderr, "decode failed at %d\n", i); return 1; }
            memcpy(&logits[(size_t) i * n_vocab], llama_get_logits_ith(ctx, 0), n_vocab * sizeof(float));
            for (auto & [k, v] : st.step) {
                auto & a = st.acc[k];
                if (a.size() != (size_t) i * v.size()) a.resize((size_t) i * v.size(), NAN);  // missing at earlier steps
                a.insert(a.end(), v.begin(), v.end());
            }
        }
        for (auto & [k, a] : st.acc) {
            if (a.size() % nt) continue;
            std::string fname = k;
            for (auto & c : fname) if (c == '/' || c == '\\' || c == ':' || c == ' ') c = '_';
            write_npy(st.dir / (fname + ".npy"), "<f4", a.data(), sizeof(float), {(int64_t) nt, (int64_t) (a.size() / nt)});
            st.manifest << k << '\t' << st.info[k] << '\n';
            st.n_dumped++;
        }
        write_npy(fs::path(outdir) / "logits.npy", "<f4", logits.data(), sizeof(float), {nt, n_vocab});
        std::vector<int32_t> ti(toks.begin(), toks.end());
        write_npy(fs::path(outdir) / "tokens.npy", "<i4", ti.data(), sizeof(int32_t), {nt});
        fprintf(stderr, "refdump: decoded %d tokens one at a time, wrote %d tensors + logits to %s\n", nt, st.n_dumped, outdir.c_str());
        llama_batch_free(b1);
        llama_free(ctx);
        llama_model_free(mdl);
        return 0;
    }

    llama_batch b = llama_batch_init(nt, 0, 1);
    for (int i = 0; i < nt; ++i) {
        b.token[i] = toks[i];
        b.pos[i] = i;
        b.n_seq_id[i] = 1;
        b.seq_id[i][0] = 0;
        b.logits[i] = 1;
    }
    b.n_tokens = nt;
    if (llama_decode(ctx, b) != 0) { fprintf(stderr, "decode failed\n"); return 1; }

    const int n_vocab = llama_vocab_n_tokens(vocab);
    std::vector<float> logits((size_t) nt * n_vocab);
    for (int i = 0; i < nt; ++i) memcpy(&logits[(size_t) i * n_vocab], llama_get_logits_ith(ctx, i), n_vocab * sizeof(float));
    write_npy(fs::path(outdir) / "logits.npy", "<f4", logits.data(), sizeof(float), {nt, n_vocab});
    std::vector<int32_t> ti(toks.begin(), toks.end());
    write_npy(fs::path(outdir) / "tokens.npy", "<i4", ti.data(), sizeof(int32_t), {nt});
    fprintf(stderr, "refdump: wrote %d tensors + logits to %s\n", st.n_dumped, outdir.c_str());

    llama_batch_free(b);
    llama_free(ctx);
    llama_model_free(mdl);
    return 0;
}

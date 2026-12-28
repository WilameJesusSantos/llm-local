// LLM Local - motor JNI sobre llama.cpp
// Ideia central (pedido do Wilame): nao reler a conversa inteira a cada resposta.
// - KV cache incremental: cada turno decodifica apenas o trecho novo do prompt
//   (delta do chat template) + os tokens gerados; o prefixo ja processado fica
//   reaproveitado na memoria (KV cache) do contexto.
// - Resumo automatico e feito na camada Java chamando nativeSummarize(), que
//   usa um contexto temporario separado para nao poluir a conversa.
#include <jni.h>
#include <android/log.h>
#include <atomic>
#include <cstring>
#include <string>
#include <vector>
#include "llama.h"

#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, "LLMLocal", __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "LLMLocal", __VA_ARGS__)

namespace {

llama_model * g_model = nullptr;
llama_context * g_ctx = nullptr;
const llama_vocab * g_vocab = nullptr;
llama_batch_ext * g_batch = nullptr;
int g_n_ctx = 0;
bool g_backend_init = false;

struct Msg { std::string role; std::string content; };
std::vector<Msg> g_messages;
int g_prev_len = 0; // caracteres do prompt formatado ja decodificados no KV cache

std::atomic<bool> g_stop{false};
std::atomic<int> g_used{0};
std::string g_last_error;

void set_error(const std::string & e) { g_last_error = e; LOGE("%s", e.c_str()); }

int ctx_used() {
    if (!g_ctx) return 0;
    return (int) llama_memory_seq_pos_max(llama_get_memory(g_ctx), 0) + 1;
}
void refresh_used() { g_used.store(ctx_used()); }

// Aplica o chat template do modelo; se o modelo nao tiver template, usa ChatML.
std::string apply_template(bool add_ass) {
    std::vector<llama_chat_message> msgs;
    msgs.reserve(g_messages.size());
    for (auto & m : g_messages) msgs.push_back({m.role.c_str(), m.content.c_str()});
    const char * tmpl = llama_model_chat_template(g_model, nullptr);
    if (!tmpl) tmpl = "chatml";
    int need = llama_chat_apply_template(tmpl, msgs.data(), msgs.size(), add_ass, nullptr, 0);
    if (need < 0) {
        // template desconhecido p/ o parser simples: tenta ChatML
        tmpl = "chatml";
        need = llama_chat_apply_template(tmpl, msgs.data(), msgs.size(), add_ass, nullptr, 0);
        if (need < 0) return "";
    }
    std::vector<char> buf(need + 1);
    int n = llama_chat_apply_template(tmpl, msgs.data(), msgs.size(), add_ass, buf.data(), (int) buf.size());
    if (n < 0) return "";
    return std::string(buf.data(), n);
}

std::vector<llama_token> tokenize(const std::string & text, bool add_special) {
    int n = -llama_tokenize(g_vocab, text.c_str(), (int) text.size(), nullptr, 0, add_special, true);
    if (n <= 0) return {};
    std::vector<llama_token> toks(n);
    int r = llama_tokenize(g_vocab, text.c_str(), (int) text.size(), toks.data(), n, add_special, true);
    if (r < 0) return {};
    toks.resize(r);
    return toks;
}

// Decodifica tokens no contexto principal, em lotes, a partir da posicao atual.
// Retorna false se nao couber / erro. So o ultimo token pede logits.
bool decode_tokens(llama_context * ctx, llama_batch_ext * batch,
                   const llama_token * toks, int n_toks) {
    const int n_batch = (int) llama_n_batch(ctx);
    int done = 0;
    while (done < n_toks) {
        int chunk = n_toks - done;
        if (chunk > n_batch) chunk = n_batch;
        int pos0 = (int) llama_memory_seq_pos_max(llama_get_memory(ctx), 0) + 1;
        if (pos0 + chunk > (int) llama_n_ctx(ctx)) return false;
        llama_batch_ext_clear(batch);
        for (int i = 0; i < chunk; i++) {
            int idx = llama_batch_ext_add_token(batch, 0, toks[done + i]);
            llama_pos pos = pos0 + i;
            llama_batch_ext_set_pos(batch, idx, &pos);
            llama_batch_ext_set_output_logits(batch, idx, done + i == n_toks - 1);
        }
        int ret = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
        if (ret != 0) { set_error("llama_process retornou " + std::to_string(ret)); return false; }
        done += chunk;
    }
    return true;
}

// Comprimento do prefixo UTF-8 completo (para nao quebrar acentos no streaming)
size_t utf8_complete_len(const std::string & s) {
    size_t i = 0, last = 0;
    while (i < s.size()) {
        unsigned char c = (unsigned char) s[i];
        size_t len = (c < 0x80) ? 1 : (c >> 5) == 0x6 ? 2 : (c >> 4) == 0xE ? 3 : (c >> 3) == 0x1E ? 4 : 1;
        if (i + len > s.size()) break;
        i += len;
        last = i;
    }
    return last;
}

struct Callback {
    JNIEnv * env = nullptr;
    jobject obj = nullptr;
    jmethodID mid = nullptr;
    std::string pending;
    void emit(const std::string & piece, bool flush) {
        if (!obj) return;
        pending += piece;
        size_t n = flush ? pending.size() : utf8_complete_len(pending);
        if (n == 0) return;
        std::string out = pending.substr(0, n);
        pending.erase(0, n);
        jstring js = env->NewStringUTF(out.c_str());
        if (js) {
            env->CallVoidMethod(obj, mid, js);
            env->DeleteLocalRef(js);
        }
        if (env->ExceptionCheck()) env->ExceptionClear();
    }
};

// Gera a partir do estado atual do KV cache (prompt ja decodificado).
std::string generate_loop(llama_context * ctx, llama_batch_ext * batch,
                          int max_tokens, float temp, Callback * cb) {
    llama_sampler * smpl = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(smpl, llama_sampler_init_penalties(llama_vocab_n_tokens(g_vocab), 64, 1.1f, 0.0f, 0.0f));
    if (temp <= 0.01f) {
        llama_sampler_chain_add(smpl, llama_sampler_init_greedy());
    } else {
        llama_sampler_chain_add(smpl, llama_sampler_init_top_k(40));
        llama_sampler_chain_add(smpl, llama_sampler_init_top_p(0.9f, 1));
        llama_sampler_chain_add(smpl, llama_sampler_init_temp(temp));
        llama_sampler_chain_add(smpl, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
    }
    std::string response;
    for (int i = 0; i < max_tokens; i++) {
        if (g_stop.load()) break;
        llama_token id = llama_sampler_sample(smpl, ctx, -1);
        if (llama_vocab_is_eog(g_vocab, id)) break;
        char buf[256];
        int n = llama_token_to_piece(g_vocab, id, buf, sizeof(buf), 0, true);
        if (n > 0) {
            std::string piece(buf, n);
            response += piece;
            if (cb) cb->emit(piece, false);
        }
        if (!decode_tokens(ctx, batch, &id, 1)) break; // contexto encheu
        if (ctx == g_ctx) refresh_used();
    }
    if (cb) cb->emit("", true);
    llama_sampler_free(smpl);
    return response;
}

void free_ctx() {
    if (g_batch) { llama_batch_ext_free(g_batch); g_batch = nullptr; }
    if (g_ctx) { llama_free(g_ctx); g_ctx = nullptr; }
    g_messages.clear();
    g_prev_len = 0;
    g_used.store(0);
}

} // namespace

extern "C" {

JNIEXPORT jstring JNICALL
Java_com_wilame_llmlocal_LlamaEngine_nativeLoad(JNIEnv * env, jobject, jstring jpath, jint n_ctx) {
    const char * path = env->GetStringUTFChars(jpath, nullptr);
    std::string model_path = path ? path : "";
    if (path) env->ReleaseStringUTFChars(jpath, path);

    if (!g_backend_init) {
        llama_log_set([](enum ggml_log_level level, const char * text, void *) {
            if (level >= GGML_LOG_LEVEL_ERROR) LOGE("%s", text);
        }, nullptr);
        llama_backend_init();
        g_backend_init = true;
    }
    free_ctx();
    if (g_model) { llama_model_free(g_model); g_model = nullptr; g_vocab = nullptr; }

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0; // CPU apenas (Note 9)
    mp.load_mode = LLAMA_LOAD_MODE_MMAP; // nao copiar 1 GB p/ RAM; sem mlock
    mp.lazy_mode = LLAMA_LAZY_MODE_OFF;
    mp.use_extra_bufts = false; // sem repacking de pesos no carregamento
    mp.check_tensors = false;
    LOGI("etapa: carregando modelo %s", model_path.c_str());
    g_model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!g_model) return env->NewStringUTF("Nao consegui carregar o modelo. Confira se o arquivo e um .gguf valido e se ha memoria livre.");
    g_vocab = llama_model_get_vocab(g_model);
    LOGI("etapa: modelo carregado, criando contexto n_ctx=%d", n_ctx);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) n_ctx;
    cp.n_batch = 256;
    cp.n_ubatch = 256;
    cp.n_threads = 4;       // nucleos grandes do Snapdragon 845
    cp.n_threads_batch = 4;
    g_ctx = llama_init_from_model(g_model, cp);
    if (!g_ctx) {
        llama_model_free(g_model); g_model = nullptr; g_vocab = nullptr;
        return env->NewStringUTF("Modelo carregou, mas falhou ao criar o contexto. Tente um contexto menor (1024) ou modelo menor.");
    }
    g_batch = llama_batch_ext_init(g_ctx);
    g_n_ctx = (int) llama_n_ctx(g_ctx);
    g_messages.clear();
    g_prev_len = 0;
    refresh_used();
    LOGI("modelo carregado, n_ctx=%d", g_n_ctx);
    return nullptr; // sucesso
}

JNIEXPORT void JNICALL
Java_com_wilame_llmlocal_LlamaEngine_nativeReset(JNIEnv *, jobject) {
    if (!g_ctx) return;
    llama_memory_clear(llama_get_memory(g_ctx), true);
    g_messages.clear();
    g_prev_len = 0;
    refresh_used();
}

// Adiciona uma mensagem ao historico e decodifica so o delta no KV cache (sem gerar).
JNIEXPORT jboolean JNICALL
Java_com_wilame_llmlocal_LlamaEngine_nativePrime(JNIEnv * env, jobject, jstring jrole, jstring jcontent) {
    if (!g_ctx) return JNI_FALSE;
    const char * r = env->GetStringUTFChars(jrole, nullptr);
    const char * c = env->GetStringUTFChars(jcontent, nullptr);
    g_messages.push_back({r ? r : "user", c ? c : ""});
    if (r) env->ReleaseStringUTFChars(jrole, r);
    if (c) env->ReleaseStringUTFChars(jcontent, c);

    std::string formatted = apply_template(false);
    if ((int) formatted.size() <= g_prev_len) { refresh_used(); return JNI_TRUE; }
    std::string delta = formatted.substr(g_prev_len);
    bool is_first = ctx_used() == 0;
    auto toks = tokenize(delta, is_first);
    if (!toks.empty() && !decode_tokens(g_ctx, g_batch, toks.data(), (int) toks.size())) {
        refresh_used();
        return JNI_FALSE;
    }
    g_prev_len = (int) formatted.size();
    refresh_used();
    return JNI_TRUE;
}

// Envia mensagem do usuario: decodifica apenas o trecho novo (cache incremental)
// e gera a resposta com streaming via callback.onToken(String).
JNIEXPORT jstring JNICALL
Java_com_wilame_llmlocal_LlamaEngine_nativeGenerate(JNIEnv * env, jobject, jstring juser,
                                                    jint max_tokens, jfloat temp, jobject callback) {
    if (!g_ctx) return env->NewStringUTF("");
    const char * u = env->GetStringUTFChars(juser, nullptr);
    g_messages.push_back({"user", u ? u : ""});
    if (u) env->ReleaseStringUTFChars(juser, u);

    std::string formatted = apply_template(true);
    if (formatted.empty() || (int) formatted.size() < g_prev_len) {
        set_error("falha ao aplicar chat template");
        return env->NewStringUTF("");
    }
    std::string delta = formatted.substr(g_prev_len);
    bool is_first = ctx_used() == 0;
    auto toks = tokenize(delta, is_first);
    if (toks.empty() || !decode_tokens(g_ctx, g_batch, toks.data(), (int) toks.size())) {
        set_error("prompt nao coube no contexto");
        refresh_used();
        return env->NewStringUTF("");
    }
    refresh_used();

    Callback cb;
    if (callback) {
        cb.env = env;
        cb.obj = callback;
        jclass cls = env->GetObjectClass(callback);
        cb.mid = env->GetMethodID(cls, "onToken", "(Ljava/lang/String;)V");
        env->DeleteLocalRef(cls);
        if (!cb.mid) { env->ExceptionClear(); cb.obj = nullptr; }
    }
    g_stop.store(false);
    int room = g_n_ctx - ctx_used() - 8;
    int limit = max_tokens;
    if (limit > room) limit = room;
    if (limit < 1) limit = 1;
    std::string response = generate_loop(g_ctx, g_batch, limit, temp, callback ? &cb : nullptr);

    g_messages.push_back({"assistant", response});
    std::string full = apply_template(false);
    g_prev_len = (int) full.size();
    refresh_used();
    return env->NewStringUTF(response.c_str());
}

// Resume um texto usando um contexto temporario separado (nao polui a conversa).
JNIEXPORT jstring JNICALL
Java_com_wilame_llmlocal_LlamaEngine_nativeSummarize(JNIEnv * env, jobject, jstring jtext) {
    if (!g_model) return env->NewStringUTF("");
    const char * t = env->GetStringUTFChars(jtext, nullptr);
    std::string text = t ? t : "";
    if (t) env->ReleaseStringUTFChars(jtext, t);

    std::string prompt_user =
        "Resuma a conversa abaixo em portugues, em no maximo 8 frases curtas, "
        "guardando nomes, fatos, decisoes e pedidos importantes. "
        "Responda apenas com o resumo, sem comentarios.\n\n" + text;

    llama_chat_message msgs[1] = {{"user", prompt_user.c_str()}};
    const char * tmpl = llama_model_chat_template(g_model, nullptr);
    if (!tmpl) tmpl = "chatml";
    int need = llama_chat_apply_template(tmpl, msgs, 1, true, nullptr, 0);
    if (need < 0) { tmpl = "chatml"; need = llama_chat_apply_template(tmpl, msgs, 1, true, nullptr, 0); }
    if (need < 0) return env->NewStringUTF("");
    std::vector<char> buf(need + 1);
    int n = llama_chat_apply_template(tmpl, msgs, 1, true, buf.data(), (int) buf.size());
    if (n < 0) return env->NewStringUTF("");
    std::string formatted(buf.data(), n);

    auto toks = tokenize(formatted, true);
    if (toks.empty()) return env->NewStringUTF("");

    int n_ctx_tmp = (int) toks.size() + 320;
    if (n_ctx_tmp < 1024) n_ctx_tmp = 1024;
    if (n_ctx_tmp > 4096) n_ctx_tmp = 4096;
    if ((int) toks.size() > n_ctx_tmp - 64) return env->NewStringUTF("");

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) n_ctx_tmp;
    cp.n_batch = 256;
    cp.n_ubatch = 256;
    cp.n_threads = 4;
    cp.n_threads_batch = 4;
    llama_context * tmp = llama_init_from_model(g_model, cp);
    if (!tmp) return env->NewStringUTF("");
    llama_batch_ext * batch = llama_batch_ext_init(tmp);
    std::string out;
    g_stop.store(false);
    if (decode_tokens(tmp, batch, toks.data(), (int) toks.size())) {
        out = generate_loop(tmp, batch, 280, 0.3f, nullptr);
    }
    llama_batch_ext_free(batch);
    llama_free(tmp);
    return env->NewStringUTF(out.c_str());
}

JNIEXPORT void JNICALL
Java_com_wilame_llmlocal_LlamaEngine_nativeStop(JNIEnv *, jobject) { g_stop.store(true); }

JNIEXPORT jint JNICALL
Java_com_wilame_llmlocal_LlamaEngine_nativeContextUsed(JNIEnv *, jobject) { return g_used.load(); }

JNIEXPORT jint JNICALL
Java_com_wilame_llmlocal_LlamaEngine_nativeContextSize(JNIEnv *, jobject) { return g_n_ctx; }

JNIEXPORT jboolean JNICALL
Java_com_wilame_llmlocal_LlamaEngine_nativeIsLoaded(JNIEnv *, jobject) { return g_ctx ? JNI_TRUE : JNI_FALSE; }

JNIEXPORT void JNICALL
Java_com_wilame_llmlocal_LlamaEngine_nativeFree(JNIEnv *, jobject) {
    free_ctx();
    if (g_model) { llama_model_free(g_model); g_model = nullptr; g_vocab = nullptr; }
    g_n_ctx = 0;
}

} // extern "C"

package com.wilame.llmlocal;

/** Ponte JNI para o motor llama.cpp (libllmlocal.so). */
public class LlamaEngine {

    public interface TokenCallback {
        void onToken(String piece);
    }

    static {
        System.loadLibrary("llmlocal");
    }

    /** Carrega o modelo .gguf. Retorna null em sucesso, ou mensagem de erro. */
    public native String nativeLoad(String path, int nCtx);

    /** Limpa KV cache e historico (nova conversa). */
    public native void nativeReset();

    /** Adiciona mensagem ao historico decodificando so o trecho novo no KV cache. */
    public native boolean nativePrime(String role, String content);

    /** Envia mensagem, gera resposta com streaming. Retorna a resposta completa. */
    public native String nativeGenerate(String userText, int maxTokens, float temperature,
                                        TokenCallback callback);

    /** Resume um texto num contexto temporario separado. */
    public native String nativeSummarize(String text);

    public native void nativeStop();
    public native int nativeContextUsed();
    public native int nativeContextSize();
    public native boolean nativeIsLoaded();
    public native void nativeFree();
}

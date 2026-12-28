# LLM Local 🤖

Aplicativo Android de chat com inteligência artificial rodando **100% no aparelho** — sem internet, sem conta, sem nenhuma permissão.

Você escolhe um modelo no formato **GGUF** já baixado no celular e conversa com ele offline. Nada sai do aparelho.

## Como funciona

- Carrega qualquer modelo GGUF que você selecionar nos arquivos do celular
- Motor de inferência: [llama.cpp](https://github.com/ggml-org/llama.cpp) (projeto de terceiros, não incluído neste repositório)
- **Cache KV incremental**: a conversa não é relida do zero a cada mensagem
- **Resumo automático** quando o contexto passa de 70%, para a conversa poder continuar
- Seletor de contexto (1024 / 2048 / 4096), temperatura ajustável e personalidades editáveis
- Salva as últimas 100 mensagens no aparelho e restaura a conversa ao reabrir
- Resposta em streaming, com botão de parar e de nova conversa

> O modelo não vem junto: baixe um GGUF compatível com o seu aparelho (um modelo pequeno, como um 1.5B quantizado em Q4, roda bem em celulares intermediários) e selecione ele no app.

## Baixar

O APK pronto fica na aba **Releases** deste repositório.

> Como o app é instalado fora da Play Store, o Android pode mostrar um aviso do Play Protect na primeira instalação. Toque em "Mais detalhes" → "Instalar assim mesmo".

## Código

App Android nativo em Java + camada JNI em C++ (`jni/llama_jni.cpp`) sobre o llama.cpp.

Para compilar:

1. Clone o [llama.cpp](https://github.com/ggml-org/llama.cpp) numa pasta chamada `llama.cpp` ao lado de `jni/` (ele é ignorado pelo Git aqui — código de terceiros não entra neste repositório)
2. Instale JDK 17, Android SDK e NDK; defina `JAVA_HOME`, `ANDROID_HOME` e `ANDROID_NDK_HOME`
3. Coloque sua chave de assinatura como `sua-chave.keystore` nesta pasta
4. Rode `./build.sh`

A build nativa é genérica `armv8-a`, sem dotprod, para funcionar também em chips mais antigos (como o Exynos 9810). O ícone (`res/mipmap-xxxhdpi/ic_launcher.png`) não vai no repositório — adicione o seu antes de compilar.

---

Feito por Wilame Jesus Santos 🙏🏾

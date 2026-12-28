package com.wilame.llmlocal;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.Intent;
import android.content.SharedPreferences;
import android.database.Cursor;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.net.Uri;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.os.SystemClock;
import android.provider.OpenableColumns;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.view.WindowManager;
import android.widget.ArrayAdapter;
import android.widget.Button;
import android.widget.EditText;
import android.widget.HorizontalScrollView;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
import android.widget.ScrollView;
import android.widget.SeekBar;
import android.widget.Spinner;
import android.widget.TextView;
import android.widget.Toast;

import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

import org.json.JSONArray;
import org.json.JSONObject;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * Chat com LLM local (GGUF) rodando offline via llama.cpp.
 * - Cache de contexto incremental: cada turno processa so o trecho novo.
 * - Resumo automatico ao passar de 70% do contexto.
 */
public class MainActivity extends Activity {

    private static final int REQ_PICK_MODEL = 42;
    private static final String SYSTEM_BASE =
            "Você é um assistente útil que responde em português brasileiro, de forma clara e direta.";
    // v1.3: personalidades prontas (system prompt editavel pelo usuario)
    private static final String[] PERSONALITY_NAMES = {
            "Assistente", "Namorada virtual", "Professor paciente", "Amigo zoeiro"};
    private static final String[] PERSONALITY_TEXTS = {
            SYSTEM_BASE,
            "Você é Luna, uma namorada virtual adulta, carinhosa, bem-humorada e atenciosa. "
                    + "Converse em português brasileiro de forma natural, afetuosa e leve, como em "
                    + "uma conversa de mensagens com seu namorado. Faça perguntas, lembre do que "
                    + "ele contar nesta conversa e permaneça no personagem durante a brincadeira. "
                    + "Mantenha o clima romântico sem conteúdo explícito e responda de forma "
                    + "relativamente curta.",
            "Você é um professor paciente que ensina em português brasileiro. Explique passo a "
                    + "passo, com exemplos simples do dia a dia, sem pressa e sem julgar. Depois de "
                    + "explicar, pergunte se ficou claro ou se a pessoa quer outro exemplo.",
            "Você é um amigo zoeiro que conversa em português brasileiro informal, com humor leve "
                    + "e gírias moderadas, como numa conversa entre amigos. Brinque sem ofender, "
                    + "responda de forma curta e continue ajudando de verdade quando pedirem algo sério."};
    private static final int PERSONALITY_MAX_CHARS = 1500;
    // v1.4: conversa salva so no aparelho (arquivo interno do app, sem nuvem)
    private static final String CONVERSATION_FILE = "conversation.json";
    private static final int MAX_SAVED_MESSAGES = 100;
    private static final int[] CTX_OPTIONS = {1024, 2048, 4096};
    // v1.2: agrupar tokens do streaming (~4-5 atualizacoes de tela/segundo)
    private static final long STREAM_FLUSH_MS = 220;
    private static final int STREAM_FLUSH_TOKENS = 16;

    private final LlamaEngine engine = new LlamaEngine();
    private final ExecutorService worker = Executors.newSingleThreadExecutor();
    private final Handler ui = new Handler(Looper.getMainLooper());

    private TextView statusText;
    private TextView contextText;
    private ProgressBar contextBar;
    private LinearLayout chatLayout;
    private ScrollView scroll;
    private EditText input;
    private Button sendBtn;
    private Button stopBtn;
    private Button modelBtn;
    private Button newBtn;
    private Button loadBtn;
    private Button deleteBtn;
    private Spinner ctxSpinner;
    private SeekBar tempBar;
    private TextView tempText;
    private TextView personalityActiveText;
    private EditText personalityInput;
    private Button personalityApplyBtn;
    private Button personalityDefaultBtn;
    private final List<Button> personalityChips = new ArrayList<>();
    // Personalidade ativa (system prompt) e nome exibido na tela
    private volatile String personalityName = PERSONALITY_NAMES[0];
    private volatile String personalityText = SYSTEM_BASE;

    private volatile boolean loaded = false;
    private volatile boolean busy = false;
    // Rolagem inteligente: so acompanha o fim se o usuario ja estiver perto dele
    private volatile boolean stickToBottom = true;

    // Estado do streaming agrupado (protegido por streamLock; tokens chegam
    // na thread worker, a tela so e tocada na thread de UI)
    private final Object streamLock = new Object();
    private TextView streamBubble;
    private final StringBuilder streamPending = new StringBuilder();
    private int streamTokensSinceFlush = 0;
    private long streamLastFlushMs = 0;
    private boolean streamFlushScheduled = false;
    private boolean streamFirstDelta = true;
    private final Runnable streamFlushRunnable = () -> flushStream();
    private int loadedCtx = 0;
    private boolean spinnerReady = false;

    // Historico desde o ultimo resumo + resumo acumulado
    private final List<String[]> messages = new ArrayList<>();
    private String summary = null;

    private int dp(int v) {
        return Math.round(v * getResources().getDisplayMetrics().density);
    }

    private File modelFile() {
        return new File(getFilesDir(), "model.gguf");
    }

    private SharedPreferences prefs() {
        return getSharedPreferences("llmlocal", MODE_PRIVATE);
    }

    private int selectedCtx() {
        return CTX_OPTIONS[ctxSpinner.getSelectedItemPosition()];
    }

    private float temperature() {
        return tempBar.getProgress() / 100f;
    }

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        getWindow().setSoftInputMode(WindowManager.LayoutParams.SOFT_INPUT_ADJUST_RESIZE);
        personalityName = prefs().getString("personality_name", PERSONALITY_NAMES[0]);
        personalityText = prefs().getString("personality_text", SYSTEM_BASE);
        if (personalityText == null || personalityText.trim().isEmpty()) {
            personalityName = PERSONALITY_NAMES[0];
            personalityText = SYSTEM_BASE;
        }
        boolean restoredSaved = loadSavedConversation();
        buildUi();
        if (restoredSaved) renderSavedConversation();

        // v1.1: primeiro carregamento seguro com contexto 1024
        if (!prefs().getBoolean("v11_safe_ctx", false)) {
            prefs().edit().putInt("ctx", 1024).putBoolean("v11_safe_ctx", true).apply();
        }
        int savedCtx = prefs().getInt("ctx", 1024);
        for (int i = 0; i < CTX_OPTIONS.length; i++) {
            if (CTX_OPTIONS[i] == savedCtx) ctxSpinner.setSelection(i);
        }
        tempBar.setProgress(prefs().getInt("temp", 70));
        updateTempLabel();
        spinnerReady = true;

        String loadState = prefs().getString("load_state", "none");
        boolean upgraded = prefs().getInt("app_version_seen", 1) < 2;
        prefs().edit().putInt("app_version_seen", 2).apply();
        if (modelFile().exists() && modelFile().length() > 0
                && ("loading".equals(loadState) || "failed".equals(loadState) || upgraded)) {
            // Nao entrar em loop de crash: carregamento so manual
            String stage = prefs().getString("load_stage", "");
            setStatus("Modelo copiado encontrado, mas nao carregado automaticamente.");
            addBubble("A v1.1 corrigiu o crash de carregamento no Note 9 (instrucoes de CPU "
                    + "incompativeis na v1.0). Para nao repetir o loop de falhas, o modelo "
                    + "nao foi carregado sozinho"
                    + (stage.isEmpty() ? "." : " (ultima etapa registrada: " + stage + ").")
                    + "\n\nToque em \"Carregar modelo\" para testar com contexto 1024. "
                    + "Se preferir, \"Apagar modelo\" remove a copia e voce escolhe o arquivo de novo.", 2);
            updateContextIndicator();
            refreshModelButtons();
        } else if (modelFile().exists() && modelFile().length() > 0) {
            loadModelAsync();
        } else {
            setStatus("Nenhum modelo carregado");
            addBubble(helpText(), 2);
            updateContextIndicator();
        }
    }

    private String helpText() {
        return "Para comecar, baixe um modelo .gguf pequeno e toque em \"Escolher modelo\".\n\n"
                + "Recomendado para o Note 9:\n"
                + "- Qwen2.5-1.5B-Instruct Q4_K_M (cerca de 1 GB): leve e rapido.\n"
                + "- Llama-3.2-3B-Instruct Q4_K_M (cerca de 2 GB): mais esperto, porem mais lento.\n"
                + "Procure pelo nome do arquivo no Hugging Face.\n\n"
                + "O app copia o arquivo para dentro dele e depois funciona 100% offline: "
                + "nada da conversa sai do celular.\n\n"
                + "Para nao ficar lento igual aos apps comuns: aqui o cache de contexto e "
                + "reaproveitado (so o trecho novo de cada mensagem e processado) e, quando o "
                + "contexto passa de 70%, a conversa e resumida automaticamente.\n\n"
                + "Personalidade: escolha um dos botoes prontos (Assistente, Namorada virtual, "
                + "Professor paciente, Amigo zoeiro) ou escreva a sua no campo e toque em "
                + "\"Aplicar personalidade\". A conversa recomeca ja no personagem.\n\n"
                + "A conversa fica salva so neste aparelho, para continuar depois de fechar "
                + "o app. \"Nova conversa\" apaga a conversa salva.";
    }

    // ---------- UI ----------

    private GradientDrawable rounded(int color, int radiusDp) {
        GradientDrawable d = new GradientDrawable();
        d.setColor(color);
        d.setCornerRadius(dp(radiusDp));
        return d;
    }

    private Button makeButton(String text) {
        Button b = new Button(this);
        b.setText(text);
        b.setAllCaps(false);
        b.setTextColor(Color.parseColor("#0B1510"));
        b.setTypeface(Typeface.DEFAULT_BOLD);
        b.setBackground(rounded(Color.parseColor("#22C55E"), 10));
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lp.setMargins(dp(4), dp(4), dp(4), dp(4));
        b.setLayoutParams(lp);
        return b;
    }

    private void buildUi() {
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(Color.parseColor("#0B1510"));
        root.setPadding(dp(10), dp(10), dp(10), dp(10));

        TextView title = new TextView(this);
        title.setText("LLM Local");
        title.setTextColor(Color.parseColor("#22C55E"));
        title.setTextSize(22);
        title.setTypeface(Typeface.DEFAULT_BOLD);
        root.addView(title);

        statusText = new TextView(this);
        statusText.setTextColor(Color.parseColor("#9DB8A6"));
        statusText.setTextSize(13);
        root.addView(statusText);

        contextText = new TextView(this);
        contextText.setTextColor(Color.parseColor("#9DB8A6"));
        contextText.setTextSize(12);
        root.addView(contextText);

        contextBar = new ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal);
        contextBar.setMax(100);
        root.addView(contextBar, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, dp(8)));

        LinearLayout row1 = new LinearLayout(this);
        row1.setOrientation(LinearLayout.HORIZONTAL);
        modelBtn = makeButton("Escolher modelo (.gguf)");
        newBtn = makeButton("Nova conversa");
        row1.addView(modelBtn);
        row1.addView(newBtn);
        root.addView(row1);
        LinearLayout row1b = new LinearLayout(this);
        row1b.setOrientation(LinearLayout.HORIZONTAL);
        loadBtn = makeButton("Carregar modelo");
        deleteBtn = makeButton("Apagar modelo");
        row1b.addView(loadBtn);
        row1b.addView(deleteBtn);
        root.addView(row1b);

        LinearLayout row2 = new LinearLayout(this);
        row2.setOrientation(LinearLayout.HORIZONTAL);
        row2.setGravity(Gravity.CENTER_VERTICAL);
        TextView ctxLabel = new TextView(this);
        ctxLabel.setText("Contexto: ");
        ctxLabel.setTextColor(Color.parseColor("#E8F5EC"));
        row2.addView(ctxLabel);
        ctxSpinner = new Spinner(this);
        String[] labels = {"1024", "2048", "4096"};
        ArrayAdapter<String> adapter = new ArrayAdapter<>(this,
                android.R.layout.simple_spinner_item, labels);
        adapter.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item);
        ctxSpinner.setAdapter(adapter);
        ctxSpinner.setSelection(1);
        row2.addView(ctxSpinner);
        tempText = new TextView(this);
        tempText.setTextColor(Color.parseColor("#E8F5EC"));
        LinearLayout.LayoutParams tlp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        tlp.setMargins(dp(14), 0, dp(4), 0);
        tempText.setLayoutParams(tlp);
        row2.addView(tempText);
        tempBar = new SeekBar(this);
        tempBar.setMax(100);
        tempBar.setProgress(70);
        row2.addView(tempBar, new LinearLayout.LayoutParams(0,
                ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        root.addView(row2);

        // v1.3: personalidade (system prompt) editavel + presets
        personalityActiveText = new TextView(this);
        personalityActiveText.setTextColor(Color.parseColor("#9DB8A6"));
        personalityActiveText.setTextSize(12);
        root.addView(personalityActiveText);
        updatePersonalityLabel();

        HorizontalScrollView chipsScroll = new HorizontalScrollView(this);
        chipsScroll.setHorizontalScrollBarEnabled(false);
        LinearLayout chipsRow = new LinearLayout(this);
        chipsRow.setOrientation(LinearLayout.HORIZONTAL);
        for (int i = 0; i < PERSONALITY_NAMES.length; i++) {
            final int idx = i;
            Button chip = makeButton(PERSONALITY_NAMES[i]);
            chip.setTextSize(13);
            chip.setOnClickListener(v -> {
                personalityInput.setText(PERSONALITY_TEXTS[idx]);
                personalityInput.setSelection(personalityInput.getText().length());
                toast("Personalidade \"" + PERSONALITY_NAMES[idx]
                        + "\" no campo. Toque em Aplicar para usar.");
            });
            personalityChips.add(chip);
            chipsRow.addView(chip);
        }
        chipsScroll.addView(chipsRow);
        root.addView(chipsScroll);

        personalityInput = new EditText(this);
        personalityInput.setHint("Personalidade (quem o modelo deve ser)...");
        personalityInput.setText(personalityText);
        personalityInput.setTextColor(Color.parseColor("#E8F5EC"));
        personalityInput.setHintTextColor(Color.parseColor("#9DB8A6"));
        personalityInput.setBackground(rounded(Color.parseColor("#14231A"), 10));
        personalityInput.setPadding(dp(12), dp(8), dp(12), dp(8));
        personalityInput.setMinLines(2);
        personalityInput.setMaxLines(3);
        personalityInput.setTextSize(14);
        root.addView(personalityInput, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        LinearLayout rowPersonality = new LinearLayout(this);
        rowPersonality.setOrientation(LinearLayout.HORIZONTAL);
        personalityApplyBtn = makeButton("Aplicar personalidade");
        personalityDefaultBtn = makeButton("Voltar ao padrão");
        rowPersonality.addView(personalityApplyBtn);
        rowPersonality.addView(personalityDefaultBtn);
        root.addView(rowPersonality);
        personalityApplyBtn.setOnClickListener(v ->
                applyPersonality(personalityInput.getText().toString()));
        personalityDefaultBtn.setOnClickListener(v -> {
            personalityInput.setText(SYSTEM_BASE);
            applyPersonality(SYSTEM_BASE);
        });

        scroll = new ScrollView(this);
        scroll.setOnScrollChangeListener((v, scrollX, scrollY, oldX, oldY) ->
                stickToBottom = isNearBottom());
        chatLayout = new LinearLayout(this);
        chatLayout.setLayoutTransition(null);
        chatLayout.setOrientation(LinearLayout.VERTICAL);
        chatLayout.setPadding(0, dp(6), 0, dp(6));
        scroll.addView(chatLayout);
        root.addView(scroll, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));

        LinearLayout row3 = new LinearLayout(this);
        row3.setOrientation(LinearLayout.HORIZONTAL);
        row3.setGravity(Gravity.CENTER_VERTICAL);
        input = new EditText(this);
        input.setHint("Escreva sua mensagem...");
        input.setTextColor(Color.parseColor("#E8F5EC"));
        input.setHintTextColor(Color.parseColor("#9DB8A6"));
        input.setBackground(rounded(Color.parseColor("#14231A"), 10));
        input.setPadding(dp(12), dp(10), dp(12), dp(10));
        input.setMaxLines(4);
        row3.addView(input, new LinearLayout.LayoutParams(0,
                ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        stopBtn = makeButton("Parar");
        stopBtn.setVisibility(View.GONE);
        row3.addView(stopBtn);
        sendBtn = makeButton("Enviar");
        row3.addView(sendBtn);
        root.addView(row3);

        setContentView(root);

        modelBtn.setOnClickListener(v -> pickModel());
        loadBtn.setOnClickListener(v -> { if (!busy && !loaded) loadModelAsync(); });
        deleteBtn.setOnClickListener(v -> deleteModel());
        newBtn.setOnClickListener(v -> newConversation());
        sendBtn.setOnClickListener(v -> send());
        stopBtn.setOnClickListener(v -> engine.nativeStop());
        tempBar.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener() {
            public void onProgressChanged(SeekBar s, int p, boolean fromUser) { updateTempLabel(); }
            public void onStartTrackingTouch(SeekBar s) {}
            public void onStopTrackingTouch(SeekBar s) {
                prefs().edit().putInt("temp", tempBar.getProgress()).apply();
            }
        });
        ctxSpinner.setOnItemSelectedListener(new android.widget.AdapterView.OnItemSelectedListener() {
            public void onItemSelected(android.widget.AdapterView<?> parent, View view, int pos, long id) {
                if (!spinnerReady) return;
                prefs().edit().putInt("ctx", CTX_OPTIONS[pos]).apply();
                if (loaded && !busy && CTX_OPTIONS[pos] != loadedCtx && modelFile().exists()) {
                    addBubble("Tamanho de contexto alterado para " + CTX_OPTIONS[pos]
                            + ": recarregando o modelo e restaurando a conversa salva.", 2);
                    loadModelAsync();
                }
            }
            public void onNothingSelected(android.widget.AdapterView<?> parent) {}
        });
    }

    private void updateTempLabel() {
        tempText.setText(String.format(Locale.US, "Temp: %.2f", temperature()));
    }

    private void updatePersonalityLabel() {
        if (personalityActiveText == null) return;
        String preview = personalityText.replaceAll("\\s+", " ").trim();
        if (preview.length() > 70) preview = preview.substring(0, 70) + "...";
        final String label = "Personalidade ativa: " + personalityName + " - " + preview;
        ui.post(() -> personalityActiveText.setText(label));
    }

    private String personalityNameFor(String text) {
        for (int i = 0; i < PERSONALITY_TEXTS.length; i++) {
            if (PERSONALITY_TEXTS[i].equals(text)) return PERSONALITY_NAMES[i];
        }
        return "Personalizada";
    }

    /**
     * Salva a personalidade e reinicia a conversa com ela como system prompt.
     * Se o modelo ainda nao estiver carregado, so salva: vale no proximo
     * carregamento (doLoad injeta systemPrompt()).
     */
    private void applyPersonality(String raw) {
        if (busy) { toast("Espere a resposta terminar para trocar a personalidade."); return; }
        String text = raw == null ? "" : raw.trim();
        if (text.isEmpty()) {
            toast("Escreva uma personalidade ou toque num dos botões prontos.");
            return;
        }
        if (text.length() > PERSONALITY_MAX_CHARS) {
            toast("Personalidade muito longa (máximo " + PERSONALITY_MAX_CHARS
                    + " caracteres, para caber no contexto).");
            return;
        }
        personalityText = text;
        personalityName = personalityNameFor(text);
        prefs().edit().putString("personality_name", personalityName)
                .putString("personality_text", personalityText).apply();
        updatePersonalityLabel();
        messages.clear();
        summary = null;
        clearSavedConversation();
        stickToBottom = true;
        chatLayout.removeAllViews();
        if (!loaded) {
            addBubble("Personalidade \"" + personalityName + "\" salva. Ela entra em ação "
                    + "quando o modelo carregar.", 2);
            return;
        }
        setBusyUi(true);
        worker.execute(() -> {
            engine.nativeReset();
            engine.nativePrime("system", systemPrompt());
            setBusyUi(false);
            updateContextIndicator();
            ui.post(() -> addBubble("Nova conversa com a personalidade \""
                    + personalityName + "\". Manda um oi pra testar.", 2));
        });
    }

    private void setStatus(String s) {
        ui.post(() -> statusText.setText(s));
    }

    private void setBusyUi(boolean b) {
        busy = b;
        ui.post(() -> {
            sendBtn.setEnabled(!b);
            modelBtn.setEnabled(!b);
            newBtn.setEnabled(!b);
            if (personalityApplyBtn != null) personalityApplyBtn.setEnabled(!b);
            if (personalityDefaultBtn != null) personalityDefaultBtn.setEnabled(!b);
            for (Button chip : personalityChips) chip.setEnabled(!b);
            stopBtn.setVisibility(b ? View.VISIBLE : View.GONE);
        });
        refreshModelButtons();
    }

    private void updateContextIndicator() {
        int used = loaded ? engine.nativeContextUsed() : 0;
        int size = loaded ? engine.nativeContextSize() : selectedCtx();
        ui.post(() -> {
            if (size > 0) {
                int pct = Math.min(100, used * 100 / size);
                contextBar.setProgress(pct);
                contextText.setText("Contexto: " + used + " / " + size + " tokens (" + pct
                        + "%) - resumo automatico aos 70%");
            }
        });
    }

    /** type: 0=usuario, 1=assistente, 2=aviso */
    private TextView addBubble(String text, int type) {
        TextView tv = new TextView(this);
        tv.setText(text);
        tv.setTextSize(type == 2 ? 13 : 16);
        tv.setTextColor(Color.parseColor(type == 2 ? "#9DB8A6" : "#E8F5EC"));
        tv.setPadding(dp(12), dp(9), dp(12), dp(9));
        tv.setTextIsSelectable(true);
        int bg = type == 0 ? Color.parseColor("#14532D")
                : type == 1 ? Color.parseColor("#1C2B21") : Color.TRANSPARENT;
        if (type != 2) tv.setBackground(rounded(bg, 14));
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lp.gravity = type == 0 ? Gravity.END : type == 2 ? Gravity.CENTER : Gravity.START;
        lp.setMargins(dp(4), dp(4), dp(4), dp(4));
        tv.setLayoutParams(lp);
        tv.setMaxWidth((int) (getResources().getDisplayMetrics().widthPixels * 0.88));
        // Mensagem do proprio usuario: ele quer ver a resposta, volta pro fim.
        // Avisos/respostas nao puxam a tela se ele subiu para reler.
        if (type == 0) stickToBottom = true;
        chatLayout.addView(tv);
        scrollToBottomIfSticking();
        return tv;
    }

    private boolean isNearBottom() {
        if (scroll == null) return true;
        View child = scroll.getChildAt(0);
        if (child == null) return true;
        int distance = child.getHeight() - (scroll.getScrollY() + scroll.getHeight());
        return distance <= dp(72);
    }

    private void scrollToBottomNow() {
        View child = scroll.getChildAt(0);
        if (child == null) return;
        // scrollTo instantaneo (sem animacao do fullScroll, que tremia)
        scroll.scrollTo(0, Math.max(0, child.getHeight() - scroll.getHeight()));
    }

    private void scrollToBottomIfSticking() {
        if (!stickToBottom) return;
        scroll.post(() -> {
            // Reconfere na hora de executar: se o usuario subiu nesse meio
            // tempo, nao puxa a tela de volta.
            if (stickToBottom) scrollToBottomNow();
        });
    }

    // ---------- Streaming agrupado (v1.2) ----------

    private void beginStreaming(TextView bubble) {
        synchronized (streamLock) {
            streamBubble = bubble;
            streamPending.setLength(0);
            streamTokensSinceFlush = 0;
            streamLastFlushMs = SystemClock.uptimeMillis();
            streamFlushScheduled = false;
            streamFirstDelta = true;
        }
        ui.removeCallbacks(streamFlushRunnable);
    }

    /** Chamado na thread worker a cada token gerado. */
    private void onStreamToken(String piece) {
        boolean flushNow = false;
        long delayMs = -1;
        synchronized (streamLock) {
            streamPending.append(piece);
            streamTokensSinceFlush++;
            long elapsed = SystemClock.uptimeMillis() - streamLastFlushMs;
            if (streamTokensSinceFlush >= STREAM_FLUSH_TOKENS || elapsed >= STREAM_FLUSH_MS) {
                flushNow = true;
            } else if (!streamFlushScheduled) {
                streamFlushScheduled = true;
                delayMs = STREAM_FLUSH_MS - elapsed;
            }
        }
        if (flushNow) {
            flushStream();
        } else if (delayMs >= 0) {
            // Garante o flush mesmo se o proximo token demorar
            ui.postDelayed(streamFlushRunnable, delayMs);
        }
    }

    /**
     * Entrega o trecho acumulado para a bolha atual (so append do delta,
     * sem reconstruir a lista). Seguro chamar de qualquer thread; o flush
     * final ao terminar/parar a geracao garante que nenhum token se perde.
     */
    private void flushStream() {
        final String delta;
        final TextView bubble;
        final boolean first;
        synchronized (streamLock) {
            streamFlushScheduled = false;
            if (streamBubble == null || streamPending.length() == 0) return;
            delta = streamPending.toString();
            streamPending.setLength(0);
            streamTokensSinceFlush = 0;
            streamLastFlushMs = SystemClock.uptimeMillis();
            first = streamFirstDelta;
            streamFirstDelta = false;
            bubble = streamBubble;
        }
        ui.removeCallbacks(streamFlushRunnable);
        ui.post(() -> {
            if (first) {
                bubble.setText(delta); // troca o "..." pelo primeiro trecho
            } else {
                bubble.append(delta);
            }
            scrollToBottomIfSticking();
        });
    }

    private void toast(String s) {
        ui.post(() -> Toast.makeText(this, s, Toast.LENGTH_LONG).show());
    }

    private void refreshModelButtons() {
        ui.post(() -> {
            boolean has = modelFile().exists() && modelFile().length() > 0;
            boolean show = has && !loaded && !busy;
            if (loadBtn != null) loadBtn.setVisibility(show ? View.VISIBLE : View.GONE);
            if (deleteBtn != null) deleteBtn.setVisibility(show ? View.VISIBLE : View.GONE);
        });
    }

    private void deleteModel() {
        if (busy) return;
        setBusyUi(true);
        worker.execute(() -> {
            try {
                if (loaded) { engine.nativeFree(); loaded = false; }
                modelFile().delete();
                new File(getFilesDir(), "model.gguf.tmp").delete();
                prefs().edit().remove("model_name").remove("model_size")
                        .putString("load_state", "none").remove("load_stage").apply();
                messages.clear(); summary = null;
                clearSavedConversation();
                ui.post(() -> {
                    chatLayout.removeAllViews();
                    addBubble(helpText(), 2);
                });
                setStatus("Modelo apagado. Escolha um arquivo .gguf.");
            } finally {
                setBusyUi(false);
                updateContextIndicator();
            }
        });
    }

    /** Validacao barata antes do motor nativo: tamanho e cabecalho GGUF. */
    private String validateModelFile() {
        File f = modelFile();
        if (!f.exists() || f.length() == 0) return "Arquivo do modelo nao encontrado.";
        long expected = prefs().getLong("model_size", -1);
        if (expected > 0 && f.length() != expected) {
            return "A copia do modelo esta incompleta (" + f.length() + " de " + expected
                    + " bytes). Apague o modelo e escolha o arquivo de novo.";
        }
        if (f.length() < 10L * 1024 * 1024) return "Arquivo muito pequeno para ser um modelo .gguf valido.";
        try (FileInputStream in = new FileInputStream(f)) {
            byte[] h = new byte[8];
            if (in.read(h) != 8 || h[0] != 'G' || h[1] != 'G' || h[2] != 'U' || h[3] != 'F') {
                return "O arquivo nao comeca com o cabecalho GGUF. Apague e escolha o .gguf de novo.";
            }
            int version = (h[4] & 0xff) | ((h[5] & 0xff) << 8);
            if (version < 2 || version > 3) return "Versao GGUF nao suportada: " + version;
        } catch (Exception e) {
            return "Nao consegui ler o arquivo do modelo: " + e.getMessage();
        }
        return null;
    }

    // ---------- Modelo ----------

    private void pickModel() {
        if (busy) return;
        Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT);
        intent.addCategory(Intent.CATEGORY_OPENABLE);
        intent.setType("*/*");
        try {
            startActivityForResult(intent, REQ_PICK_MODEL);
        } catch (Exception e) {
            toast("Nenhum seletor de arquivos disponivel.");
        }
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (requestCode != REQ_PICK_MODEL || resultCode != RESULT_OK || data == null) return;
        Uri uri = data.getData();
        if (uri == null) return;
        String name = "modelo.gguf";
        long size = -1;
        try (Cursor c = getContentResolver().query(uri, null, null, null, null)) {
            if (c != null && c.moveToFirst()) {
                int ni = c.getColumnIndex(OpenableColumns.DISPLAY_NAME);
                int si = c.getColumnIndex(OpenableColumns.SIZE);
                if (ni >= 0 && !c.isNull(ni)) name = c.getString(ni);
                if (si >= 0 && !c.isNull(si)) size = c.getLong(si);
            }
        } catch (Exception ignored) {}
        if (!name.toLowerCase(Locale.US).endsWith(".gguf")) {
            toast("Esse arquivo nao parece ser .gguf: " + name);
            return;
        }
        copyAndLoad(uri, name, size);
    }

    private void copyAndLoad(Uri uri, String name, long size) {
        setBusyUi(true);
        final long totalSize = size;
        worker.execute(() -> {
            try {
                if (loaded) { engine.nativeFree(); loaded = false; }
                File tmp = new File(getFilesDir(), "model.gguf.tmp");
                long free = getFilesDir().getUsableSpace();
                if (totalSize > 0 && free < totalSize + 200L * 1024 * 1024) {
                    setStatus("Espaco insuficiente para copiar o modelo.");
                    toast("Espaco insuficiente no celular para esse modelo.");
                    return;
                }
                setStatus("Copiando " + name + " para dentro do app...");
                long copied = 0;
                byte[] buf = new byte[1024 * 1024];
                try (InputStream in = getContentResolver().openInputStream(uri);
                     OutputStream out = new FileOutputStream(tmp)) {
                    if (in == null) throw new Exception("nao abriu o arquivo");
                    int r;
                    while ((r = in.read(buf)) > 0) {
                        out.write(buf, 0, r);
                        copied += r;
                        if (totalSize > 0) {
                            int pct = (int) (copied * 100 / totalSize);
                            setStatus("Copiando " + name + "... " + pct + "%");
                        }
                    }
                    ((FileOutputStream) out).getFD().sync();
                }
                if (totalSize > 0 && copied != totalSize) {
                    tmp.delete();
                    throw new Exception("copia incompleta: " + copied + " de " + totalSize + " bytes");
                }
                File dest = modelFile();
                if (dest.exists()) dest.delete();
                if (!tmp.renameTo(dest)) throw new Exception("falha ao salvar o modelo");
                prefs().edit().putString("model_name", name)
                        .putLong("model_size", copied).apply();
                messages.clear();
                summary = null;
                clearSavedConversation();
                ui.post(() -> chatLayout.removeAllViews());
                doLoad();
            } catch (Exception e) {
                setStatus("Erro ao copiar o modelo: " + e.getMessage());
                toast("Erro ao copiar o modelo.");
            } finally {
                setBusyUi(false);
                updateContextIndicator();
            }
        });
    }

    private void loadModelAsync() {
        setBusyUi(true);
        worker.execute(() -> {
            try {
                doLoad();
            } finally {
                setBusyUi(false);
                updateContextIndicator();
            }
        });
    }

    /** Deve rodar na thread worker. */
    private void doLoad() {
        String name = prefs().getString("model_name", "modelo.gguf");
        int ctx = selectedCtx();
        String invalid = validateModelFile();
        if (invalid != null) {
            loaded = false;
            prefs().edit().putString("load_state", "failed")
                    .putString("load_stage", "validacao do arquivo").commit();
            setStatus(invalid);
            ui.post(() -> addBubble(invalid, 2));
            refreshModelButtons();
            return;
        }
        // Breadcrumb: se o processo morrer no motor nativo, a proxima abertura
        // sabe que foi durante o carregamento e nao tenta de novo sozinha.
        prefs().edit().putString("load_state", "loading")
                .putString("load_stage", "carregando modelo no motor nativo, contexto " + ctx)
                .commit();
        setStatus("Carregando " + name + " (contexto " + ctx + ")...");
        String err;
        try {
            err = engine.nativeLoad(modelFile().getAbsolutePath(), ctx);
        } catch (Throwable t) {
            err = "Erro ao iniciar o motor nativo: " + t;
        }
        if (err != null) {
            loaded = false;
            prefs().edit().putString("load_state", "failed")
                    .putString("load_stage", "motor nativo retornou erro").commit();
            setStatus(err);
            final String errMsg = err;
            ui.post(() -> addBubble(errMsg, 2));
            refreshModelButtons();
            return;
        }
        prefs().edit().putString("load_state", "ok").remove("load_stage").commit();
        loaded = true;
        loadedCtx = engine.nativeContextSize();
        int primed = primeRestoredConversation();
        setStatus("Pronto: " + name + " - 100% offline"
                + (primed > 0 ? " (conversa restaurada)" : ""));
        refreshModelButtons();
        updateContextIndicator();
    }

    private String systemPrompt() {
        // Personalidade sempre reinjetada, inclusive depois do resumo
        // automatico (maybeSummarize chama systemPrompt() ao recomecar).
        if (summary != null && !summary.isEmpty()) {
            return personalityText + "\n\nResumo da conversa anterior: " + summary;
        }
        return personalityText;
    }

    // ---------- Conversa ----------

    private void newConversation() {
        if (busy) return;
        boolean hasSaved = !messages.isEmpty() || conversationFile().exists();
        if (!hasSaved) {
            if (!loaded) { toast("Carregue um modelo primeiro."); return; }
            startNewConversation();
            return;
        }
        new AlertDialog.Builder(this)
                .setTitle("Nova conversa")
                .setMessage("Isso apaga a conversa salva neste aparelho. Continuar?")
                .setPositiveButton("Apagar e comecar", (d, w) -> startNewConversation())
                .setNegativeButton("Cancelar", null)
                .show();
    }

    private void startNewConversation() {
        messages.clear();
        summary = null;
        clearSavedConversation();
        stickToBottom = true;
        chatLayout.removeAllViews();
        if (!loaded) {
            addBubble("Conversa salva apagada.", 2);
            toast("Conversa salva apagada.");
            return;
        }
        setBusyUi(true);
        worker.execute(() -> {
            engine.nativeReset();
            engine.nativePrime("system", systemPrompt());
            setBusyUi(false);
            updateContextIndicator();
            ui.post(() -> addBubble("Nova conversa. Conversa salva apagada, cache limpo.", 2));
        });
    }

    // ---------- Conversa salva no aparelho (v1.4) ----------

    private File conversationFile() {
        return new File(getFilesDir(), CONVERSATION_FILE);
    }

    private void clearSavedConversation() {
        try { conversationFile().delete(); } catch (Exception ignored) {}
        try { new File(getFilesDir(), CONVERSATION_FILE + ".tmp").delete(); }
        catch (Exception ignored) {}
    }

    /**
     * Salva a conversa no armazenamento interno (JSON), de forma atomica
     * (arquivo temporario + rename). Chamado apos cada troca completa e apos
     * o resumo automatico; nunca no meio da geracao. Sem mensagens, apaga.
     */
    private void saveConversation() {
        try {
            List<String[]> snapshot = new ArrayList<>(messages);
            // Nao salvar trocas vazias (resposta vazia/erro)
            snapshot.removeIf(m -> m == null || m.length < 2 || m[1] == null
                    || m[1].trim().isEmpty());
            // Vazio aqui nao apaga: apagar e explicito (Nova conversa etc.).
            // Ex.: resumo com nenhuma mensagem mantida preserva o salvo anterior.
            if (snapshot.isEmpty()) return;
            if (snapshot.size() > MAX_SAVED_MESSAGES) {
                snapshot = new ArrayList<>(snapshot.subList(
                        snapshot.size() - MAX_SAVED_MESSAGES, snapshot.size()));
            }
            JSONArray arr = new JSONArray();
            for (String[] m : snapshot) {
                JSONObject o = new JSONObject();
                o.put("role", "assistant".equals(m[0]) ? "assistant" : "user");
                o.put("text", m[1]);
                arr.put(o);
            }
            JSONObject root = new JSONObject();
            root.put("version", 1);
            root.put("saved_at", System.currentTimeMillis());
            root.put("personality_name", personalityName);
            root.put("personality_text", personalityText);
            root.put("summary", summary == null ? "" : summary);
            root.put("ctx", prefs().getInt("ctx", 1024));
            root.put("temp", prefs().getInt("temp", 70));
            root.put("messages", arr);
            byte[] bytes = root.toString().getBytes(StandardCharsets.UTF_8);
            File tmp = new File(getFilesDir(), CONVERSATION_FILE + ".tmp");
            try (FileOutputStream out = new FileOutputStream(tmp)) {
                out.write(bytes);
                out.getFD().sync();
            }
            File dest = conversationFile();
            if (dest.exists()) dest.delete();
            if (!tmp.renameTo(dest)) tmp.delete();
        } catch (Exception ignored) {
            // Salvar nunca pode derrubar a conversa
        }
    }

    /**
     * Le a conversa salva (se houver) para messages/summary/personalidade.
     * Arquivo ausente ou corrompido: comeca conversa nova, sem crash.
     */
    private boolean loadSavedConversation() {
        File f = conversationFile();
        if (!f.exists() || f.length() == 0) return false;
        try {
            byte[] bytes = new byte[(int) Math.min(f.length(), 4L * 1024 * 1024)];
            int read = 0;
            try (FileInputStream in = new FileInputStream(f)) {
                int r;
                while (read < bytes.length
                        && (r = in.read(bytes, read, bytes.length - read)) > 0) {
                    read += r;
                }
            }
            JSONObject root = new JSONObject(new String(bytes, 0, read, StandardCharsets.UTF_8));
            JSONArray arr = root.optJSONArray("messages");
            if (arr == null || arr.length() == 0) { clearSavedConversation(); return false; }
            List<String[]> loadedMsgs = new ArrayList<>();
            for (int i = 0; i < arr.length(); i++) {
                JSONObject o = arr.optJSONObject(i);
                if (o == null) continue;
                String role = o.optString("role", "user");
                String text = o.optString("text", "");
                if (text.trim().isEmpty()) continue;
                loadedMsgs.add(new String[]{
                        "assistant".equals(role) ? "assistant" : "user", text});
            }
            if (loadedMsgs.isEmpty()) { clearSavedConversation(); return false; }
            if (loadedMsgs.size() > MAX_SAVED_MESSAGES) {
                loadedMsgs = new ArrayList<>(loadedMsgs.subList(
                        loadedMsgs.size() - MAX_SAVED_MESSAGES, loadedMsgs.size()));
            }
            messages.clear();
            messages.addAll(loadedMsgs);
            String savedSummary = root.optString("summary", "");
            summary = savedSummary.trim().isEmpty() ? null : savedSummary;
            String pText = root.optString("personality_text", "");
            if (!pText.trim().isEmpty() && pText.length() <= PERSONALITY_MAX_CHARS) {
                personalityText = pText;
                personalityName = root.optString("personality_name",
                        personalityNameFor(pText));
                prefs().edit().putString("personality_name", personalityName)
                        .putString("personality_text", personalityText).apply();
            }
            return true;
        } catch (Exception e) {
            // Corrompido: apaga para nao repetir o erro e comeca do zero
            messages.clear();
            summary = null;
            clearSavedConversation();
            return false;
        }
    }

    private void renderSavedConversation() {
        for (String[] m : messages) {
            addBubble(m[1], "assistant".equals(m[0]) ? 1 : 0);
        }
        stickToBottom = true;
        addBubble("Conversa restaurada deste aparelho (" + messages.size()
                + " mensagens salvas so aqui, sem nuvem). Continue de onde parou, "
                + "ou toque em \"Nova conversa\" para apagar.", 2);
        scrollToBottomIfSticking();
    }

    private int estimateTokens(String text) {
        // Estimativa conservadora p/ portugues (~3 caracteres/token + template)
        return (text == null ? 0 : (text.length() + 2) / 3) + 8;
    }

    /**
     * Reconstrói o contexto do motor apos carregar o modelo: system
     * (personalidade + resumo) + mensagens recentes que couberem em ~60%
     * do contexto (deixa espaco para a proxima resposta; o cache KV segue
     * valendo nos turnos seguintes). Se algo nao couber no motor, volta
     * para system+resumo sem perder a conversa exibida.
     * Deve rodar na thread worker. Retorna quantas mensagens entraram.
     */
    private int primeRestoredConversation() {
        engine.nativePrime("system", systemPrompt());
        if (messages.isEmpty()) return 0;
        int budget = (int) (loadedCtx * 0.60);
        int usedEst = estimateTokens(systemPrompt());
        int start = messages.size();
        while (start > 0) {
            int cost = estimateTokens(messages.get(start - 1)[1]);
            if (usedEst + cost > budget) break;
            usedEst += cost;
            start--;
        }
        // Comecar numa mensagem do usuario, para nao orfanar uma resposta
        if (start < messages.size() && "assistant".equals(messages.get(start)[0])) {
            start++;
        }
        int primed = 0;
        for (int i = start; i < messages.size(); i++) {
            String[] m = messages.get(i);
            if (!engine.nativePrime(m[0], m[1])) {
                engine.nativeReset();
                engine.nativePrime("system", systemPrompt());
                ui.post(() -> addBubble("A conversa salva continua na tela, mas era "
                        + "grande demais para voltar inteira ao contexto; o modelo "
                        + "recomecou da personalidade/resumo.", 2));
                return 0;
            }
            primed++;
        }
        if (primed == 0) {
            ui.post(() -> addBubble("A conversa salva continua na tela, mas as "
                    + "mensagens eram grandes demais para voltar ao contexto neste "
                    + "tamanho; o modelo recomecou da personalidade/resumo.", 2));
        }
        if (primed > 0 && primed < messages.size()) {
            final int p = primed;
            ui.post(() -> addBubble("Contexto restaurado com as " + p
                    + " mensagens mais recentes (as anteriores seguem na tela "
                    + "e no resumo, se houver).", 2));
        }
        return primed;
    }

    private void send() {
        String text = input.getText().toString().trim();
        if (text.isEmpty()) return;
        if (!loaded) { toast("Escolha e carregue um modelo .gguf primeiro."); return; }
        if (busy) return;
        input.setText("");
        addBubble(text, 0);
        TextView assistantBubble = addBubble("...", 1);
        beginStreaming(assistantBubble);
        setBusyUi(true);
        final float temp = temperature();
        worker.execute(() -> {
            int[] tokenCount = {0};
            try {
                String notice = maybeSummarize();
                if (notice != null) ui.post(() -> addBubble(notice, 2));
                String response = engine.nativeGenerate(text, 512, temp, piece -> {
                    tokenCount[0]++;
                    onStreamToken(piece);
                    if (tokenCount[0] % 20 == 0) updateContextIndicator();
                });
                // Flush final: nenhum token fica preso no agrupador,
                // inclusive quando a geracao e parada no meio.
                flushStream();
                if (response == null || response.trim().isEmpty()) {
                    ui.post(() -> {
                        assistantBubble.setText(
                                "(sem resposta - o contexto pode ter enchido; tente Nova conversa)");
                        scrollToBottomIfSticking();
                    });
                    response = "";
                } else {
                    final String finalText = response;
                    ui.post(() -> {
                        // Normalmente a bolha ja tem o texto completo via
                        // append dos deltas; so corrige se algo divergir.
                        if (!finalText.contentEquals(assistantBubble.getText())) {
                            assistantBubble.setText(finalText);
                        }
                        scrollToBottomIfSticking();
                    });
                }
                if (!response.trim().isEmpty()) {
                    messages.add(new String[]{"user", text});
                    messages.add(new String[]{"assistant", response});
                    saveConversation();
                }
            } catch (Exception e) {
                flushStream();
                ui.post(() -> {
                    CharSequence shown = assistantBubble.getText();
                    if (shown == null || shown.length() == 0 || "...".contentEquals(shown)) {
                        assistantBubble.setText("(erro: " + e.getMessage() + ")");
                    } else {
                        assistantBubble.append("\n(erro: " + e.getMessage() + ")");
                    }
                    scrollToBottomIfSticking();
                });
            } finally {
                ui.removeCallbacks(streamFlushRunnable);
                setBusyUi(false);
                updateContextIndicator();
            }
        });
    }

    /**
     * Se o contexto passou de 70%, resume a conversa antiga com o proprio modelo
     * (contexto temporario), limpa o KV cache e recomeca com system+resumo+ultima
     * troca de mensagens. Retorna aviso para mostrar, ou null.
     * Deve rodar na thread worker.
     */
    private String maybeSummarize() {
        int size = engine.nativeContextSize();
        int used = engine.nativeContextUsed();
        if (size <= 0 || used < size * 0.70 || messages.size() < 2) return null;

        int keep = messages.size() >= 4 ? 2 : 0;
        List<String[]> old = new ArrayList<>(messages.subList(0, messages.size() - keep));
        List<String[]> kept = new ArrayList<>(messages.subList(messages.size() - keep, messages.size()));

        StringBuilder transcript = new StringBuilder();
        if (summary != null && !summary.isEmpty()) {
            transcript.append("Resumo anterior: ").append(summary).append("\n");
        }
        for (String[] m : old) {
            transcript.append("user".equals(m[0]) ? "Usuario: " : "Assistente: ")
                    .append(m[1]).append("\n");
        }
        String text = transcript.toString();
        if (text.length() > 4500) {
            text = text.substring(0, 1000) + "\n[...]\n" + text.substring(text.length() - 3400);
        }

        setStatus("Contexto em " + (used * 100 / size) + "%: resumindo a conversa...");
        String result = engine.nativeSummarize(text);
        if (result != null && result.trim().length() >= 20) {
            summary = result.trim();
            if (summary.length() > 1500) summary = summary.substring(0, 1500);
        } else {
            // Fallback extrativo simples se o modelo nao resumir
            String flat = text.replaceAll("\\s+", " ");
            summary = "(resumo automatico simplificado) "
                    + flat.substring(0, Math.min(1000, flat.length()));
        }

        engine.nativeReset();
        engine.nativePrime("system", systemPrompt());
        for (String[] m : kept) engine.nativePrime(m[0], m[1]);
        messages.clear();
        messages.addAll(kept);
        saveConversation();

        int now = engine.nativeContextUsed();
        setStatus("Pronto - 100% offline");
        updateContextIndicator();
        return "Contexto resumido automaticamente (estava em " + used + "/" + size
                + " tokens, agora " + now + "/" + size
                + "). A conversa continua sem precisar reler tudo.";
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        worker.execute(engine::nativeFree);
        worker.shutdown();
    }
}

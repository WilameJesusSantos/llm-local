#!/usr/bin/env bash
# Build do LLM Local v1.4 (sem Gradle): llama.cpp arm64 + JNI + Java -> APK assinado v1+v2
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$PWD"
# Defina JAVA_HOME (JDK 17), ANDROID_HOME e ANDROID_NDK_HOME antes de rodar.
export PATH="$JAVA_HOME/bin:$PATH"
NDK="$ANDROID_NDK_HOME"
SDK="$ANDROID_HOME"
BT="$SDK/build-tools/34.0.0"
ANDROID_JAR="$SDK/platforms/android-34/android.jar"
OUT="$ROOT/LLM-Local.apk"
BUILD="$ROOT/build"
mkdir -p "$BUILD"

echo "== 1/5 Compilando llama.cpp + JNI (arm64-v8a, API 26) =="
# nao reaproveitar cache nativo com arch antiga (v1.0: armv8.2+fp16+dotprod)
if [ -f "$BUILD/native/CMakeCache.txt" ] && ! grep -q "GGML_CPU_ARM_ARCH:STRING=armv8-a$" "$BUILD/native/CMakeCache.txt"; then
  rm -rf "$BUILD/native"
fi
cmake -S jni -B "$BUILD/native" \
  -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a \
  -DANDROID_PLATFORM=android-26 \
  -DCMAKE_BUILD_TYPE=Release \
  -G "Unix Makefiles" > "$BUILD/cmake-config.log" 2>&1 || { tail -40 "$BUILD/cmake-config.log"; exit 1; }
cmake --build "$BUILD/native" -j"$(nproc)" > "$BUILD/cmake-build.log" 2>&1 || { tail -60 "$BUILD/cmake-build.log"; exit 1; }
SO=$(find "$BUILD/native" -name "libllmlocal.so" | head -1)
echo "   $SO ($(stat -c%s "$SO") bytes)"
"$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/llvm-strip" --strip-unneeded "$SO"
echo "   stripped: $(stat -c%s "$SO") bytes"

echo "== 2/5 Recursos + manifest =="
"$BT/aapt2" compile --dir res -o "$BUILD/res.zip"
"$BT/aapt2" link -o "$BUILD/unsigned.apk" -I "$ANDROID_JAR" \
  --manifest AndroidManifest.xml "$BUILD/res.zip"

echo "== 3/5 Java -> dex =="
mkdir -p "$BUILD/classes"
javac -encoding UTF-8 --release 11 -cp "$ANDROID_JAR" -d "$BUILD/classes" \
  src/com/wilame/llmlocal/*.java
"$BT/d8" --min-api 26 --output "$BUILD" $(find "$BUILD/classes" -name "*.class")

echo "== 4/5 Empacotando dex + lib nativa =="
cd "$BUILD"
zip -q unsigned.apk classes.dex
mkdir -p lib/arm64-v8a
cp "$SO" lib/arm64-v8a/libllmlocal.so
zip -q -0 unsigned.apk lib/arm64-v8a/libllmlocal.so
cd "$ROOT"

echo "== 5/5 Alinhando e assinando (v1+v2) =="
"$BT/zipalign" -f -p 4 "$BUILD/unsigned.apk" "$BUILD/aligned.apk"
"$BT/apksigner" sign --ks "$ROOT/sua-chave.keystore" \
  --v1-signing-enabled true --v2-signing-enabled true --v3-signing-enabled false \
  --out "$OUT" "$BUILD/aligned.apk"
"$BT/apksigner" verify --verbose "$OUT" | head -8
echo "OK: $OUT ($(stat -c%s "$OUT") bytes)"

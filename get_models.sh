#!/usr/bin/env bash
# Download the models at the versions tested (about 8 GB).
# Usage: ./get_models.sh, or name one: ./get_models.sh TelegramMessenger/TinyASR
set -euo pipefail
cd "$(dirname "$0")"

get() { # url, file; skips files already downloaded
  [[ -s "$2" ]] && return
  mkdir -p "$(dirname "$2")"
  curl -fL --retry 3 "$1" -o "$2.part"
  mv "$2.part" "$2"
}
hf() { # Hugging Face model, version, files
  local base="https://huggingface.co/$1/resolve/$2" dir="models/$1" f
  shift 2
  for f in "$@"; do get "$base/$f" "$dir/$f"; done
}
ctc=(config.json preprocessor_config.json vocab.json added_tokens.json model.safetensors)

[[ $# -gt 0 ]] || set -- TelegramMessenger/TinyASR snapwre/hohe-asr-amharic SaarAI/Amharic-ASR-v3 addisai/addis-scribe-streaming
for name in "$@"; do
  case $name in
    TelegramMessenger/TinyASR)
      for f in am.tzf.gz silero_vad.onnx.gz; do
        get "https://huggingface.co/$name/resolve/0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239/models/$f" "models/$name/$f"
      done
      # the program that runs the model is not on Hugging Face
      get https://raw.githubusercontent.com/dkaraush/tinyasr/c2e03f26442ab2e4b9e14c3919a85eede2f86d84/web/tinyasr-relaxed.wasm "models/$name/tinyasr-relaxed.wasm" ;;
    snapwre/hohe-asr-amharic) hf "$name" 217712df448adc0956b2d1b3f13bc30466c8733b "${ctc[@]}" lm/decoder.json lm/am-5gram.bin ;;
    SaarAI/Amharic-ASR-v3) hf "$name" 38d52c07a96e101b049c592b92c46876739c338c "${ctc[@]}" language_model/amh_4gram.bin language_model/unigrams.txt ;;
    addisai/addis-scribe-streaming) hf "$name" 1acb8b93c58155709c5831523432a1cb2a0e0ac6 addis-scribe-streaming.nemo stream_infer.py serving.json ;;
    *) echo "unknown model: $name" >&2; exit 1 ;;
  esac
done

#!/bin/bash
# =============================================================================
# VoiceBank+DEMAND 数据集一键解压、重采样、评测入口
# 用法: bash scripts/setup_data.sh [--eval-only] [--sr 16000]
# =============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$SCRIPT_DIR/.."
DATA_DIR="$ROOT/data/voicebank"
SR=16000          # 评测用采样率（PESQ/STOI要求16kHz）
SR_TRAIN=48000    # 训练用采样率（DeepFilterNet3原生48kHz）

EVAL_ONLY=0
for arg in "$@"; do
  case $arg in
    --eval-only) EVAL_ONLY=1 ;;
    --sr) SR="$2"; shift ;;
  esac
done

echo "======================================================"
echo " VoiceBank+DEMAND 数据准备"
echo " DATA_DIR : $DATA_DIR"
echo " SR(eval) : ${SR}Hz  |  SR(train) : ${SR_TRAIN}Hz"
echo "======================================================"

# ---------- 解压 ----------
for zip in clean_testset_wav noisy_testset_wav clean_trainset_28spk_wav noisy_trainset_28spk_wav; do
  ZIP_FILE="$DATA_DIR/${zip}.zip"
  OUT_DIR="$DATA_DIR/${zip}"
  if [ -f "$ZIP_FILE" ] && [ ! -d "$OUT_DIR" ]; then
    echo "[1/3] 解压 $zip ..."
    unzip -q "$ZIP_FILE" -d "$DATA_DIR"
    # 某些版本解压后在子目录，移动一层
    if [ -d "$DATA_DIR/$zip/$zip" ]; then
      mv "$DATA_DIR/$zip/$zip/"* "$DATA_DIR/$zip/"
      rmdir "$DATA_DIR/$zip/$zip" 2>/dev/null || true
    fi
    echo "      -> $OUT_DIR  ($(find $OUT_DIR -name '*.wav' | wc -l) wav files)"
  elif [ -d "$OUT_DIR" ]; then
    echo "[1/3] $zip 已解压 ($(find $OUT_DIR -name '*.wav' | wc -l) wav files)"
  else
    echo "[WARN] 未找到 $ZIP_FILE，跳过"
  fi
done

# ---------- 建立评测目录结构 ----------
# 评测需要 data/test/{clean,noisy} 目录（16kHz）
TEST_EVAL="$ROOT/data/test"
mkdir -p "$TEST_EVAL/clean" "$TEST_EVAL/noisy"

if [ -d "$DATA_DIR/clean_testset_wav" ] && [ $(find "$TEST_EVAL/clean" -name '*.wav' | wc -l) -lt 10 ]; then
  echo "[2/3] 重采样测试集到 ${SR}Hz -> $TEST_EVAL"
  python "$SCRIPT_DIR/prepare_data.py" resample \
    "$DATA_DIR/clean_testset_wav" "$TEST_EVAL/clean" --sr $SR
  python "$SCRIPT_DIR/prepare_data.py" resample \
    "$DATA_DIR/noisy_testset_wav" "$TEST_EVAL/noisy" --sr $SR
  echo "      测试集就绪: $(find $TEST_EVAL/clean -name '*.wav' | wc -l) 对"
else
  echo "[2/3] 测试集已就绪: $(find $TEST_EVAL/clean -name '*.wav' 2>/dev/null | wc -l) 对"
fi

# ---------- 评测 ----------
echo "[3/3] 开始评测..."
echo ""
cd "$ROOT"
python scripts/demo.py evaluate \
  --test-dir "$TEST_EVAL" \
  --results-dir results \
  --sr $SR \
  -m deepfilter -m rnnoise

echo ""
echo "======================================================"
echo " 评测完成！结果保存在 results/ 目录"
echo "======================================================"

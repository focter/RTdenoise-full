#!/bin/bash
# 监控下载完成后自动解压 + 评测
# 用法: bash scripts/watch_and_eval.sh &
set -e

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA="$ROOT/data/voicebank"
LOG="$ROOT/logs/watch_and_eval.log"
mkdir -p "$ROOT/logs"

log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG"; }

log "开始监控下载完成..."

expected_sizes=(
  "clean_testset_wav.zip:154332064"
  "noisy_testset_wav.zip:170578854"
)

wait_for_file() {
  local file="$1"
  local expected="$2"
  while true; do
    if [ -f "$file" ]; then
      actual=$(stat -c%s "$file" 2>/dev/null || echo 0)
      if [ "$actual" -ge "$expected" ]; then
        log "$file 下载完成 (${actual} bytes)"
        return 0
      fi
    fi
    sleep 15
  done
}

# 等测试集下载完
wait_for_file "$DATA/clean_testset_wav.zip"  154332064
wait_for_file "$DATA/noisy_testset_wav.zip"  170578854

log "测试集下载完成，开始解压..."
cd "$DATA"

unzip -q -o clean_testset_wav.zip  && log "clean_testset_wav 解压完成"
unzip -q -o noisy_testset_wav.zip  && log "noisy_testset_wav 解压完成"

log "重采样到 16kHz (评测用)..."
cd "$ROOT"
python scripts/prepare_data.py resample \
  data/voicebank/clean_testset_wav data/test/clean --sr 16000
python scripts/prepare_data.py resample \
  data/voicebank/noisy_testset_wav data/test/noisy --sr 16000

n=$(find data/test/clean -name '*.wav' | wc -l)
log "测试集就绪: $n 对语音文件"

log "启动评测: DeepFilterNet3 vs RNNoise..."
python scripts/demo.py evaluate \
  --test-dir data/test \
  --results-dir results \
  --sr 16000 \
  -m deepfilter -m rnnoise \
  2>&1 | tee -a "$LOG"

log "评测完成！结果见 results/ 目录"

# 等训练集下载完（后台继续监控）
log "等待训练集下载..."
wait_for_file "$DATA/clean_trainset_28spk_wav.zip"  2486057279
wait_for_file "$DATA/noisy_trainset_28spk_wav.zip"  2830205201

log "训练集下载完成，解压..."
cd "$DATA"
unzip -q -o clean_trainset_28spk_wav.zip  && log "clean_trainset 解压完成"
unzip -q -o noisy_trainset_28spk_wav.zip  && log "noisy_trainset 解压完成"

log "所有数据准备完成！可运行训练："
log "  python scripts/train.py --config configs/training.yaml"

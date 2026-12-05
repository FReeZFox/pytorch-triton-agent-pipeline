#!/bin/bash

set -uo pipefail

mkdir -p logs contracts

LOG="logs/pipeline_session.log"

run_agent() {
    local agent="$1"
    local prompt="$2"

    echo
    echo "========== AGENT: $agent =========="

    opencode run --agent "$agent" "$prompt" 2>&1 | tee -a "$LOG"
    local result=${PIPESTATUS[0]}

    if [ "$result" -ne 0 ]; then
        echo "ERROR: агент $agent завершился с кодом $result"
        exit "$result"
    fi
}

echo "Запуск многоагентного конвейера" | tee "$LOG"

run_agent "test-designer" \
"Проанализируй src/ops/matmul.py и src/ops/matmul_triton.py. Создай pytest-тесты для умножения матриц PyTorch и Triton. Не изменяй исходную реализацию."

run_agent "env-engineer" \
"Проанализируй проект и tests/manifest.json. Подготовь requirements.txt и requirements-gpu.txt. Обнови README.md. Не изменяй исходный код и тесты."

run_agent "test-runner" \
"Выполни локальные CPU-тесты согласно своему промпту. Сохрани журнал и contracts/runner_result_cpu.json. Не устанавливай зависимости и не исправляй код."

if [ ! -f "coverage_gpu.xml" ] || \
   [ ! -f "contracts/runner_result_gpu.json" ] || \
   [ ! -f "logs/last_run_gpu.log" ]; then

    echo
    echo "GPU-отчёт из Google Colab не найден."
    echo "Помести coverage_gpu.xml, runner_result_gpu.json"
    echo "и last_run_gpu.log в проект, затем повтори запуск."
    exit 2
fi

run_agent "coverage-auditor" \
"Проанализируй coverage_gpu.xml, contracts/runner_result_gpu.json и logs/last_run_gpu.log. Порог покрытия 80 процентов. Создай pipeline_result.json. Не придумывай результаты."

echo
echo "========== PIPELINE RESULT =========="

cat pipeline_result.json
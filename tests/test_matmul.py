"""Тесты для эталонного (PyTorch) и Triton-умножения матриц.

CPU-тесты проверяют pytorch_matmul и работают без Triton/CUDA.
GPU-тесты сравнивают triton_matmul с torch.matmul и пропускаются,
если Triton или CUDA недоступны. Пропуск GPU-теста не означает,
что реализация Triton проверена.
"""

import importlib.util
import sys
from pathlib import Path

import pytest
import torch

# Делаем пакет src импортируемым при запуске pytest из корня проекта.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ops.matmul import pytorch_matmul  # noqa: E402

# Triton не обязателен для CPU-тестов, поэтому импорт выполняется условно.
try:
    _TRITON_SPEC = importlib.util.find_spec("triton")
except (ImportError, ModuleNotFoundError):
    _TRITON_SPEC = None

_TRITON_IMPORT_ERROR = None
if _TRITON_SPEC is not None:
    try:
        from src.ops.matmul_triton import triton_matmul  # noqa: E402
    except Exception as exc:  # pragma: no cover - зависит от окружения
        triton_matmul = None
        _TRITON_IMPORT_ERROR = exc
else:
    triton_matmul = None

TRITON_AVAILABLE = triton_matmul is not None
CUDA_AVAILABLE = torch.cuda.is_available()
GPU_AVAILABLE = TRITON_AVAILABLE and CUDA_AVAILABLE

_GPU_SKIP_REASON = (
    "GPU-тест пропущен: требуется установленный Triton и доступная CUDA "
    f"(triton={TRITON_AVAILABLE}, cuda={CUDA_AVAILABLE}, "
    f"import_error={_TRITON_IMPORT_ERROR})"
)

gpu_required = pytest.mark.skipif(not GPU_AVAILABLE, reason=_GPU_SKIP_REASON)
triton_required = pytest.mark.skipif(
    not TRITON_AVAILABLE, reason="Требуется установленный Triton"
)

RTOL = 1e-2
ATOL = 1e-3


# ---------------------------------------------------------------------------
# CPU: эталонная реализация pytorch_matmul
# ---------------------------------------------------------------------------


def test_pytorch_matmul_result_shape():
    a = torch.randn(2, 3, dtype=torch.float32)
    b = torch.randn(3, 4, dtype=torch.float32)

    result = pytorch_matmul(a, b)

    assert result.shape == (2, 4)
    assert result.dtype == torch.float32


def test_pytorch_matmul_matches_torch_matmul():
    torch.manual_seed(0)
    a = torch.randn(7, 11, dtype=torch.float32)
    b = torch.randn(11, 5, dtype=torch.float32)

    result = pytorch_matmul(a, b)
    expected = torch.matmul(a, b)

    torch.testing.assert_close(result, expected, rtol=RTOL, atol=ATOL)


def test_pytorch_matmul_single_row():
    torch.manual_seed(1)
    a = torch.randn(1, 9, dtype=torch.float32)
    b = torch.randn(9, 6, dtype=torch.float32)

    result = pytorch_matmul(a, b)

    assert result.shape == (1, 6)
    torch.testing.assert_close(result, torch.matmul(a, b), rtol=RTOL, atol=ATOL)


def test_pytorch_matmul_zero_values():
    a = torch.zeros(4, 6, dtype=torch.float32)
    b = torch.zeros(6, 3, dtype=torch.float32)

    result = pytorch_matmul(a, b)

    assert result.shape == (4, 3)
    assert torch.count_nonzero(result) == 0
    torch.testing.assert_close(result, torch.matmul(a, b), rtol=RTOL, atol=ATOL)


def test_pytorch_matmul_non_block_aligned_sizes():
    torch.manual_seed(2)
    a = torch.randn(17, 33, dtype=torch.float32)
    b = torch.randn(33, 19, dtype=torch.float32)

    result = pytorch_matmul(a, b)

    assert result.shape == (17, 19)
    torch.testing.assert_close(result, torch.matmul(a, b), rtol=RTOL, atol=ATOL)


def test_pytorch_matmul_raises_on_incompatible_inner_dimensions():
    a = torch.randn(2, 3, dtype=torch.float32)
    b = torch.randn(2, 4, dtype=torch.float32)

    with pytest.raises(ValueError):
        pytorch_matmul(a, b)


def test_pytorch_matmul_raises_on_non_2d_inputs():
    a_1d = torch.randn(3, dtype=torch.float32)
    b = torch.randn(3, 2, dtype=torch.float32)

    with pytest.raises(ValueError):
        pytorch_matmul(a_1d, b)

    a_3d = torch.randn(2, 3, 4, dtype=torch.float32)
    b_3d = torch.randn(2, 4, 5, dtype=torch.float32)

    with pytest.raises(ValueError):
        pytorch_matmul(a_3d, b_3d)


def test_pytorch_matmul_handles_non_contiguous_inputs():
    # Эталонная реализация не требует непрерывности памяти: torch.matmul
    # корректно работает с транспонированным (несмежным) тензором.
    base = torch.randn(6, 3, dtype=torch.float32)
    a = base.t()  # (3, 6), несмежный тензор
    b = torch.randn(6, 4, dtype=torch.float32)

    assert not a.is_contiguous()

    result = pytorch_matmul(a, b)

    assert result.shape == (3, 4)
    torch.testing.assert_close(result, torch.matmul(a, b), rtol=RTOL, atol=ATOL)


# ---------------------------------------------------------------------------
# Triton: проверка ошибок размерностей (не требует CUDA)
# ---------------------------------------------------------------------------


@triton_required
def test_triton_matmul_raises_on_incompatible_dimensions():
    # Проверка размерностей выполняется до проверки устройства, поэтому
    # тест можно выполнить на CPU-тензорах без CUDA.
    a = torch.randn(2, 3, dtype=torch.float32)
    b = torch.randn(2, 4, dtype=torch.float32)

    with pytest.raises(ValueError):
        triton_matmul(a, b)


@triton_required
def test_triton_matmul_raises_on_non_2d_inputs():
    a_1d = torch.randn(3, dtype=torch.float32)
    b = torch.randn(3, 2, dtype=torch.float32)

    with pytest.raises(ValueError):
        triton_matmul(a_1d, b)


@triton_required
def test_triton_matmul_raises_on_non_2d_second_input():
    # Проверяется вторая половина условия A.ndim != 2 or B.ndim != 2.
    a = torch.randn(3, 2, dtype=torch.float32)
    b_1d = torch.randn(4, dtype=torch.float32)

    with pytest.raises(ValueError):
        triton_matmul(a, b_1d)


# ---------------------------------------------------------------------------
# Triton: валидация устройства, dtype и непрерывности памяти
# ---------------------------------------------------------------------------


@triton_required
def test_triton_matmul_raises_on_cpu_tensors():
    # Проверка устройства выполняется после проверки размерностей и не
    # требует доступной CUDA: CPU-тензоры должны быть отвергнуты.
    a = torch.randn(4, 5, dtype=torch.float32)
    b = torch.randn(5, 6, dtype=torch.float32)

    with pytest.raises(ValueError):
        triton_matmul(a, b)


@gpu_required
def test_triton_matmul_raises_when_second_input_on_cpu():
    # Отдельно проверяем вторую половину условия устройства: A на CUDA,
    # B на CPU также должно приводить к ValueError до запуска ядра.
    a = torch.randn((4, 5), device="cuda", dtype=torch.float32)
    b = torch.randn((5, 6), device="cpu", dtype=torch.float32)

    with pytest.raises(ValueError):
        triton_matmul(a, b)


@gpu_required
def test_triton_matmul_raises_on_non_float32_inputs():
    # Ветка dtype проверяется после ветки устройства, поэтому входные
    # тензоры должны быть на CUDA. float64 не используется намеренно.
    a = torch.randn((8, 8), device="cuda", dtype=torch.float16)
    b = torch.randn((8, 8), device="cuda", dtype=torch.float16)

    with pytest.raises(ValueError):
        triton_matmul(a, b)


@gpu_required
def test_triton_matmul_raises_on_mixed_dtypes():
    a = torch.randn((8, 8), device="cuda", dtype=torch.float32)
    b = torch.randn((8, 8), device="cuda", dtype=torch.float16)

    with pytest.raises(ValueError):
        triton_matmul(a, b)


@gpu_required
def test_triton_matmul_raises_on_non_contiguous_inputs():
    # Ветка непрерывности памяти проверяется после устройства и dtype,
    # поэтому используется CUDA и float32.
    base = torch.randn((6, 4), device="cuda", dtype=torch.float32)
    a = base.t()  # (4, 6), несмежный тензор
    b = torch.randn((6, 5), device="cuda", dtype=torch.float32)

    assert not a.is_contiguous()

    with pytest.raises(ValueError):
        triton_matmul(a, b)


@gpu_required
def test_triton_matmul_raises_on_non_contiguous_second_input():
    a = torch.randn((4, 6), device="cuda", dtype=torch.float32)
    base = torch.randn((5, 6), device="cuda", dtype=torch.float32)
    b = base.t()  # (6, 5), несмежный тензор

    assert not b.is_contiguous()

    with pytest.raises(ValueError):
        triton_matmul(a, b)


# ---------------------------------------------------------------------------
# GPU: сравнение triton_matmul с torch.matmul
# ---------------------------------------------------------------------------


@gpu_required
@pytest.mark.parametrize(
    "m, k, n",
    [
        (32, 32, 32),      # размеры кратны блокам Triton
        (64, 512, 32),     # несколько блоков по K
        (17, 33, 19),      # размеры не кратны блокам
        (33, 257, 35),     # K больше BLOCK_K и не кратен ему
        (1, 130, 7),       # одна строка и некратные размеры
        (31, 255, 33),     # чуть меньше/больше границ блоков
    ],
)
def test_triton_matmul_matches_torch(m, k, n):
    torch.manual_seed(42)
    a = torch.randn((m, k), device="cuda", dtype=torch.float32)
    b = torch.randn((k, n), device="cuda", dtype=torch.float32)

    result = triton_matmul(a, b)
    expected = torch.matmul(a, b)

    assert result.shape == (m, n)
    assert result.device.type == "cuda"
    assert result.dtype == torch.float32
    torch.testing.assert_close(result, expected, rtol=RTOL, atol=ATOL)


@gpu_required
def test_triton_matmul_single_row():
    torch.manual_seed(7)
    a = torch.randn((1, 300), device="cuda", dtype=torch.float32)
    b = torch.randn((300, 21), device="cuda", dtype=torch.float32)

    result = triton_matmul(a, b)

    assert result.shape == (1, 21)
    torch.testing.assert_close(
        result, torch.matmul(a, b), rtol=RTOL, atol=ATOL
    )


@gpu_required
def test_triton_matmul_zero_values():
    a = torch.zeros((40, 300), device="cuda", dtype=torch.float32)
    b = torch.zeros((300, 24), device="cuda", dtype=torch.float32)

    result = triton_matmul(a, b)

    assert result.shape == (40, 24)
    assert torch.count_nonzero(result) == 0
    torch.testing.assert_close(
        result, torch.matmul(a, b), rtol=RTOL, atol=ATOL
    )


@gpu_required
def test_triton_matmul_non_block_aligned_sizes():
    torch.manual_seed(11)
    a = torch.randn((35, 513), device="cuda", dtype=torch.float32)
    b = torch.randn((513, 37), device="cuda", dtype=torch.float32)

    result = triton_matmul(a, b)
    expected = torch.matmul(a, b)

    assert result.shape == (35, 37)
    torch.testing.assert_close(result, expected, rtol=RTOL, atol=ATOL)

import torch
import triton
import triton.language as tl

BLOCK_M = 32
BLOCK_N = 32
BLOCK_K = 256

@triton.jit
def matmul_kernel(A, B, C,                  #Указатели на начало матриц
                  M, N, K,                  #Размерности матриц
                  BLOCK_M: tl.constexpr,    #Размерность блока M (строки первой матрицы)
                  BLOCK_N: tl.constexpr,    #Размерность блока N (столбцы второй матрицы)
                  BLOCK_K: tl.constexpr):   #Размерность блока K по общей размерности

    id_m = tl.program_id(0)   #Индекс блока по M (вдоль строк)
    id_n = tl.program_id(1)   #Индекс блока по N (вдоль столбцов)

    rows = id_m * BLOCK_M + tl.arange(0, BLOCK_M) #Номера строк (id_m * BLOCK_M, id_m * BLOCK_M + 1, ..., id_m * BLOCK_M + BLOCK_M - 1)
    cols = id_n * BLOCK_N + tl.arange(0, BLOCK_N) #Номера столбцов (id_n * BLOCK_N, id_n * BLOCK_N + 1, ..., id_n * BLOCK_N + BLOCK_N - 1)

    #Переменная для промежуточного результата, изначально заполнена нулями
    result = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    #Идем блоками по K. То есть по длине K (4096) идем по BLOCK_K (256),
    #то есть получится 16 итераций (вычисляется K / BLOCK_K)
    for k0 in range(0, K, BLOCK_K):
        #k0 начальная позиция каждой итерации
        #rk конкретные номера (k0, ..., k0 + BLOCK_K - 1)
        rk = k0 + tl.arange(0, BLOCK_K)

        #Достаем кусок матрицы размерами BLOCK_M на BLOCK_K
        #где строки - rows, столбцы - rk, адрес элемента (i, j) = A + i * K + j
        a = tl.load(
            A + rows[:, None] * K + rk[None, :],
            mask=(rows[:, None] < M) & (rk[None, :] < K),
            other=0.0
        )

        #Достаем кусок матрицы размерами BLOCK_K на BLOCK_N
        #где строки - rk, столбцы - cols, адрес элемента (i, j) = B + i * N + j
        b = tl.load(
            B + rk[:, None] * N + cols[None, :],
            mask=(rk[:, None] < K) & (cols[None, :] < N),
            other=0.0
        )

        #Перемножаем кусочки как обычные матрицы
        result += tl.dot(a, b, input_precision="ieee")

    #После завершения цикла в result лежит кусок матрицы C размерами BLOCK_M на BLOCK_N
    #где строки - rows, столбцы - cols, адрес элемента (i, j) = C + i * N + j
    tl.store(
        C + rows[:, None] * N + cols[None, :], 
        result, 
        mask=(rows[:, None] < M) & (cols[None, :] < N)
    )

def triton_matmul(A, B):
    if A.ndim != 2 or B.ndim != 2:
        raise ValueError("Обе матрицы должны быть двумерными")

    M, K = A.shape    #Размерности матрицы A (M на K)
    K2, N = B.shape   #Размерности матрицы B (K на N)

    if K != K2:
        raise ValueError("Размерности матриц для умножения не совпадают")

    if A.device.type != "cuda" or B.device.type != "cuda":
        raise ValueError("Для Triton требуется CUDA-устройство")

    if A.dtype != torch.float32 or B.dtype != torch.float32:
        raise ValueError("Поддерживаются только матрицы float32")

    if not A.is_contiguous() or not B.is_contiguous():
        raise ValueError("Матрицы должны быть непрерывными в памяти")

    C = torch.empty((M, N), device=A.device, dtype=torch.float32)   #Результирующая матрица C (M на N)

    grid_m = triton.cdiv(M, BLOCK_M)   #Число блоков вдоль M (вычисляется M / BLOCK_M)
    grid_n = triton.cdiv(N, BLOCK_N)   #Число блоков вдоль N (вычисляется N / BLOCK_N)

    #Ядро запускаеися на сетке (grid_m, grid_n)
    #где каждый блок будет считать свой кусок C
    matmul_kernel[(grid_m, grid_n)](
        A, B, C,                        #Указатели на начало матриц
        M, N, K,                        #Размерности матриц
        BLOCK_M, BLOCK_N, BLOCK_K,      #Размерности блоков
    )

    return C
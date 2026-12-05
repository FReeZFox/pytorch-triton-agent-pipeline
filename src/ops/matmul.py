import torch

def pytorch_matmul(A, B):
    if A.ndim != 2 or B.ndim != 2:
        raise ValueError("Обе матрицы должны быть двумерными")

    if A.shape[1] != B.shape[0]:
        raise ValueError("Размерности матриц для умножения не совпадают")

    return torch.matmul(A, B)
from std.collections import List
from std.python import Python

comptime N = 512

def matmul_mojo_naive(
    mut C: List[Float64],
    A: List[Float64], 
    B: List[Float64],
):
    for m in range(N):
        for n in range(N):
            for k in range(N):
                C[m * N + n] += A[m * N + k] * B[k * N + n]

def main() raises:
    var py_time = Python.import_module("time")

    var A = List[Float64](length=N * N, fill=1.0)
    var B = List[Float64](length=N * N, fill=2.0)
    var C = List[Float64](length=N * N, fill=0.0)

    var start = py_time.perf_counter()
    matmul_mojo_naive(C, A, B)
    var end = py_time.perf_counter()

    var duration_ms = (Float64(py=end) - Float64(py=start)) * 1000.0
    print("Mojo naïf :", duration_ms, "ms | Résultat C[0] =", C[0])

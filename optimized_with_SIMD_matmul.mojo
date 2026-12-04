from std.time import perf_counter_ns
from std.collections import List
from std.sys.info import simd_width_of
from python import Python

comptime N = 512
# Largeur optimale des registres vectoriels du processeur (ex: 4 ou 8 Float64 en parallèle)
comptime SIMD_WIDTH = simd_width_of[DType.float64]()

def matmul_mojo_opti(
    mut C: List[Float64],
    A: List[Float64],
    B: List[Float64],
):
    var ptr_A = A.unsafe_ptr()
    var ptr_B = B.unsafe_ptr()
    var ptr_C = C.unsafe_ptr()

    # Inversion des boucles (m, k, n) : lecture contiguë en cache L1 (zéro saut mémoire)
    for m in range(N):
        for k in range(N):
            var a_mk = ptr_A[m * N + k]
            # Vectorisation SIMD : traite SIMD_WIDTH colonnes en 1 seule instruction CPU
            for n in range(0, N, SIMD_WIDTH):
                var vec_b = ptr_B.load[width=SIMD_WIDTH](k * N + n)
                var vec_c = ptr_C.load[width=SIMD_WIDTH](m * N + n)
                ptr_C.store(m * N + n, vec_c + a_mk * vec_b)

def main() raises:
    var A = List[Float64](length=N * N, fill=1.0)
    var B = List[Float64](length=N * N, fill=2.0)
    var C = List[Float64](length=N * N, fill=0.0)

    var start = perf_counter_ns()
    matmul_mojo_opti(C, A, B)
    var end = perf_counter_ns()

    var duration_ms = Float64(end - start) / 1_000_000.0
    print("3. Mojo optimisé (Cache + SIMD) :", duration_ms, "ms | Résultat C[0] =", C[0])

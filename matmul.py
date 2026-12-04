import time

N = 512

def matmul_python(C, A, B):
    for m in range(N):
        for n in range(N):
            for k in range(N):
                C[m][n] += A[m][k] * B[k][n]

if __name__ == "__main__":
    A = [[1.0 for _ in range(N)] for _ in range(N)]
    B = [[2.0 for _ in range(N)] for _ in range(N)]
    C = [[0.0 for _ in range(N)] for _ in range(N)]

    start = time.perf_counter()
    matmul_python(C, A, B)
    end = time.perf_counter()

    print(f"Python : {(end - start) * 1000:.2f} ms ({end - start:.2f} s) | Résultat C[0][0] = {C[0][0]}")
    
## python3 matmul.py

 time
import numpy as np


def my_dot_loop(a: np.ndarray, b: np.ndarray) -> float:
    x = 0.0
    for i in range(a.shape[0]):
        x += a[i] * b[i]
    return x


if __name__ == "__main__":
    # 1. Basic Vector Operations
    a = np.array([1, 2, 3, 4])
    b = np.array([-1, -2, 3, 4])
    print("Element-wise sum:", a + b)
    print("Scalar multiply :", 5 * a)
    print("Dot product     :", np.dot(a, b))

    # 2. Speed Benchmark: Vectorized np.dot vs Python Loop
    np.random.seed(1)
    big_a = np.random.rand(1_000_000)
    big_b = np.random.rand(1_000_000)

    t0 = time.perf_counter()
    c_vec = np.dot(big_a, big_b)
    t1 = time.perf_counter()

    t2 = time.perf_counter()
    c_loop = my_dot_loop(big_a, big_b)
    t3 = time.perf_counter()

    print(f"\nnp.dot(a, b) = {c_vec:.4f} | Time: {(t1 - t0) * 1000:.3f} ms")
    print(f"for-loop dot = {c_loop:.4f} | Time: {(t3 - t2) * 1000:.3f} ms")
    print(f"Speedup: {(t3 - t2) / (t1 - t0):.1f}x faster with NumPy vectorization")

#include <iostream>
#include <vector>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <immintrin.h>

constexpr size_t BLOCK_SIZE = 64; 

// SSE4 Unaligned
void matmul_sse4_unaligned(const uint32_t* A, const uint32_t* B, uint32_t* C, size_t N) {
    memset(C, 0, N * N * sizeof(uint32_t));
    for (size_t i0 = 0; i0 < N; i0 += BLOCK_SIZE) {
        for (size_t k0 = 0; k0 < N; k0 += BLOCK_SIZE) {
            for (size_t j0 = 0; j0 < N; j0 += BLOCK_SIZE) {
                // i-k-j order for perfect sequential memory access
                for (size_t i = i0; i < i0 + BLOCK_SIZE && i < N; ++i) {
                    for (size_t k = k0; k < k0 + BLOCK_SIZE && k < N; ++k) {
                        __m128i a_val = _mm_set1_epi32(A[i * N + k]);
                        for (size_t j = j0; j < j0 + BLOCK_SIZE && j < N; j += 4) {
                            __m128i b_vec = _mm_loadu_si128((__m128i*)&B[k * N + j]);
                            __m128i c_vec = _mm_loadu_si128((__m128i*)&C[i * N + j]);
                            __m128i prod  = _mm_mullo_epi32(a_val, b_vec);
                            c_vec = _mm_add_epi32(c_vec, prod);
                            _mm_storeu_si128((__m128i*)&C[i * N + j], c_vec);
                        }
                    }
                }
            }
        }
    }
}

// SSE4 Aligned
void matmul_sse4_aligned(const uint32_t* A, const uint32_t* B, uint32_t* C, size_t N) {
    memset(C, 0, N * N * sizeof(uint32_t));
    for (size_t i0 = 0; i0 < N; i0 += BLOCK_SIZE) {
        for (size_t k0 = 0; k0 < N; k0 += BLOCK_SIZE) {
            for (size_t j0 = 0; j0 < N; j0 += BLOCK_SIZE) {
                for (size_t i = i0; i < i0 + BLOCK_SIZE && i < N; ++i) {
                    for (size_t k = k0; k < k0 + BLOCK_SIZE && k < N; ++k) {
                        __m128i a_val = _mm_set1_epi32(A[i * N + k]);
                        for (size_t j = j0; j < j0 + BLOCK_SIZE && j < N; j += 4) {
                            __m128i b_vec = _mm_load_si128((__m128i*)&B[k * N + j]);
                            __m128i c_vec = _mm_load_si128((__m128i*)&C[i * N + j]);
                            __m128i prod  = _mm_mullo_epi32(a_val, b_vec);
                            c_vec = _mm_add_epi32(c_vec, prod);
                            _mm_store_si128((__m128i*)&C[i * N + j], c_vec);
                        }
                    }
                }
            }
        }
    }
}

// AVX2 Unaligned
void matmul_avx2_unaligned(const uint32_t* A, const uint32_t* B, uint32_t* C, size_t N) {
    memset(C, 0, N * N * sizeof(uint32_t));
    for (size_t i0 = 0; i0 < N; i0 += BLOCK_SIZE) {
        for (size_t k0 = 0; k0 < N; k0 += BLOCK_SIZE) {
            for (size_t j0 = 0; j0 < N; j0 += BLOCK_SIZE) {
                for (size_t i = i0; i < i0 + BLOCK_SIZE && i < N; ++i) {
                    for (size_t k = k0; k < k0 + BLOCK_SIZE && k < N; ++k) {
                        __m256i a_val = _mm256_set1_epi32(A[i * N + k]);
                        for (size_t j = j0; j < j0 + BLOCK_SIZE && j < N; j += 8) {
                            __m256i b_vec = _mm256_loadu_si256((__m256i*)&B[k * N + j]);
                            __m256i c_vec = _mm256_loadu_si256((__m256i*)&C[i * N + j]);
                            __m256i prod  = _mm256_mullo_epi32(a_val, b_vec);
                            c_vec = _mm256_add_epi32(c_vec, prod);
                            _mm256_storeu_si256((__m256i*)&C[i * N + j], c_vec);
                        }
                    }
                }
            }
        }
    }
}

// AVX2 Aligned
void matmul_avx2_aligned(const uint32_t* A, const uint32_t* B, uint32_t* C, size_t N) {
    memset(C, 0, N * N * sizeof(uint32_t));
    for (size_t i0 = 0; i0 < N; i0 += BLOCK_SIZE) {
        for (size_t k0 = 0; k0 < N; k0 += BLOCK_SIZE) {
            for (size_t j0 = 0; j0 < N; j0 += BLOCK_SIZE) {
                for (size_t i = i0; i < i0 + BLOCK_SIZE && i < N; ++i) {
                    for (size_t k = k0; k < k0 + BLOCK_SIZE && k < N; ++k) {
                        __m256i a_val = _mm256_set1_epi32(A[i * N + k]);
                        for (size_t j = j0; j < j0 + BLOCK_SIZE && j < N; j += 8) {
                            __m256i b_vec = _mm256_load_si256((__m256i*)&B[k * N + j]);
                            __m256i c_vec = _mm256_load_si256((__m256i*)&C[i * N + j]);
                            __m256i prod  = _mm256_mullo_epi32(a_val, b_vec);
                            c_vec = _mm256_add_epi32(c_vec, prod);
                            _mm256_store_si256((__m256i*)&C[i * N + j], c_vec);
                        }
                    }
                }
            }
        }
    }
}

// Baseline
void matmul_baseline(const uint32_t* A, const uint32_t* B, uint32_t* C, size_t N) {
    memset(C, 0, N * N * sizeof(uint32_t));
    for (size_t i0 = 0; i0 < N; i0 += BLOCK_SIZE) {
        for (size_t k0 = 0; k0 < N; k0 += BLOCK_SIZE) {
            for (size_t j0 = 0; j0 < N; j0 += BLOCK_SIZE) {
                for (size_t i = i0; i < i0 + BLOCK_SIZE && i < N; ++i) {
                    for (size_t k = k0; k < k0 + BLOCK_SIZE && k < N; ++k) {
                        uint32_t a_val = A[i * N + k];
                        for (size_t j = j0; j < j0 + BLOCK_SIZE && j < N; ++j) {
                            C[i * N + j] += a_val * B[k * N + j];
                        }
                    }
                }
            }
        }
    }
}

bool verify_correctness(const uint32_t* ref, const uint32_t* test, size_t N) {
    for (size_t i = 0; i < N * N; ++i) {
        if (ref[i] != test[i]) return false;
    }
    return true;
}

double measure_time(void (*func)(const uint32_t*, const uint32_t*, uint32_t*, size_t), 
                    const uint32_t* A, const uint32_t* B, uint32_t* C, size_t N) {
    auto start = std::chrono::high_resolution_clock::now();
    func(A, B, C, N);
    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> diff = end - start;
    return diff.count();
}

int main() {
    size_t N = 1024;
    std::cout << "Matrix dimension: " << N << " x " << N << std::endl;

    uint32_t *A = (uint32_t*)_mm_malloc(N * N * sizeof(uint32_t), 32);
    uint32_t *B = (uint32_t*)_mm_malloc(N * N * sizeof(uint32_t), 32);
    uint32_t *C_ref = (uint32_t*)_mm_malloc(N * N * sizeof(uint32_t), 32);
    uint32_t *C_test = (uint32_t*)_mm_malloc(N * N * sizeof(uint32_t), 32);

    for (size_t i = 0; i < N * N; ++i) {
        A[i] = i % 100;
        B[i] = (i * 2) % 100;
    }

    std::cout << "Running baseline (Scalar Tiled i-k-j)..." << std::flush;
    double t_base = measure_time(matmul_baseline, A, B, C_ref, N);
    std::cout << " " << t_base << " seconds\n";

    struct TestRun {
        const char* name;
        void (*func)(const uint32_t*, const uint32_t*, uint32_t*, size_t);
    };

    TestRun tests[] = {
        {"SSE4 Unaligned", matmul_sse4_unaligned},
        {"SSE4 Aligned",   matmul_sse4_aligned},
        {"AVX2 Unaligned", matmul_avx2_unaligned},
        {"AVX2 Aligned",   matmul_avx2_aligned}
    };

    for (const auto& test : tests) {
        std::cout << "Running " << test.name << "..." << std::flush;
        double t = measure_time(test.func, A, B, C_test, N);
        
        if (verify_correctness(C_ref, C_test, N)) {
            std::cout << " [PASS] Time: " << t << " s (Speedup: " << (t_base/t) << "x)\n";
        } else {
            std::cout << " [FAIL] Incorrect result!\n";
        }
    }

    _mm_free(A);
    _mm_free(B);
    _mm_free(C_ref);
    _mm_free(C_test);

    return 0;
}

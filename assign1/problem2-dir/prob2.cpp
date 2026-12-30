#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <vector>

using namespace std;
using namespace chrono;

const int N = 2048;
const int RUNS = 3;

#pragma GCC push_options
#pragma GCC optimize ("no-loop-interchange")
void matmul_ijk(const uint32_t *A, const uint32_t *B, uint32_t *C) {
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            uint32_t sum = 0;
            for (int k = 0; k < N; ++k) {
                sum += A[i * N + k] * B[k * N + j];
            }
            C[i * N + j] = sum;
        }
    }
}
#pragma GCC pop_options

void matmul_blocked(const uint32_t *A, const uint32_t *B, uint32_t *C, int bi, int bj, int bk) {
    for (int i = 0; i < N; i += bi) {
        for (int j = 0; j < N; j += bj) {
            for (int k = 0; k < N; k += bk) {
                for (int ii = i; ii < i + bi; ++ii) {
                    for (int jj = j; jj < j + bj; ++jj) {
                        uint32_t sum = 0;
                        for (int kk = k; kk < k + bk; ++kk) {
                            sum += A[ii * N + kk] * B[kk * N + jj];
                        }
                        C[ii * N + jj] += sum;
                    }
                }
            }
        }
    }
}

void initialize(uint32_t *matrix) {
    for (int i = 0; i < N * N; ++i) {
        matrix[i] = 1;
    }
}

bool verify(const uint32_t *A, const uint32_t *B) {
    for (int i = 0; i < N * N; ++i) {
        if (A[i] != B[i]) return false;
    }
    return true;
}

struct BlockConfig { int bi, bj, bk; };

int main() {
    vector<BlockConfig> configs = {
        {2, 2, 2},
        {4, 4, 4},
        {8, 8, 8},
        {16, 16, 16},
        {32, 32, 32},
    };

    vector<uint32_t> A(N * N);
    vector<uint32_t> B(N * N);
    vector<uint32_t> C_seq(N * N);
    vector<uint32_t> C_block(N * N);

    initialize(A.data());
    initialize(B.data());

    cout << "Running sequential baseline (this may take a while)...\n";
    double sequential_average = 0.0;
    for (int run = 0; run < RUNS; ++run) {
        fill(C_seq.begin(), C_seq.end(), 0);
        auto start = high_resolution_clock::now();
        matmul_ijk(A.data(), B.data(), C_seq.data());
        auto end = high_resolution_clock::now();
        sequential_average += duration<double, milli>(end - start).count();
    }
    sequential_average /= RUNS;
    
    cout << fixed << setprecision(4);
    cout << "Sequential average time: " << sequential_average << " ms\n\n";

    ofstream output("results.csv");
    output << "Block_i,Block_j,Block_k,Sequential_ms,Blocked_ms,Speedup\n";
    cout << "Block Sizes\t\tBlocked(ms)\tSpeedup\n";

    for (const auto& conf : configs) {
        double blocked_average = 0.0;
        for (int run = 0; run < RUNS; ++run) {
            fill(C_block.begin(), C_block.end(), 0);
            
            auto start = high_resolution_clock::now();
            matmul_blocked(A.data(), B.data(), C_block.data(), conf.bi, conf.bj, conf.bk);
            auto end = high_resolution_clock::now();
            blocked_average += duration<double, milli>(end - start).count();

            if (!verify(C_seq.data(), C_block.data())) {
                cerr << "Verification failed for config " << conf.bi << "x" << conf.bj << "x" << conf.bk << '\n';
                return 1;
            }
        }
        blocked_average /= RUNS;
        double speedup = sequential_average / blocked_average;

        cout << conf.bi << "x" << conf.bj << "x" << conf.bk << "\t\t" 
             << blocked_average << "\t" << speedup << "x\n";

        output << conf.bi << ',' << conf.bj << ',' << conf.bk << ','
               << sequential_average << ',' << blocked_average << ',' << speedup << '\n';
    }

    output.close();
    return 0;
}
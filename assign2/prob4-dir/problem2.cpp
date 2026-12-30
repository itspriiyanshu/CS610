#include <algorithm>
#include <cassert>
#include <chrono>
#include <climits>
#include <cstdlib>
#include <iostream>
#include <x86intrin.h>

using std::cout;
using std::endl;
using std::chrono::duration_cast;
using HR = std::chrono::high_resolution_clock;
using HRTimer = HR::time_point;
using std::chrono::microseconds;

#define N (1 << 16)
#define SSE_WIDTH_BITS (128)
#define ALIGN (32)

/** Helper methods for debugging */

void print_array(const int* array) {
  for (int i = 0; i < N; i++) {
    cout << array[i] << "\t";
  }
  cout << "\n";
}

void print128i_u32(__m128i var, int start) {
  alignas(ALIGN) uint32_t val[4];
  _mm_store_si128(reinterpret_cast<__m128i*>(val), var);
  cout << "Values [" << start << ":" << start + 3 << "]: " << val[0] << " "
       << val[1] << " " << val[2] << " " << val[3] << "\n";
}

void print128i_u64(__m128i var) {
  alignas(ALIGN) uint64_t val[2];
  _mm_store_si128(reinterpret_cast<__m128i*>(val), var);
  cout << "Values [0:1]: " << val[0] << " " << val[1] << "\n";
}

__attribute__((optimize("no-tree-vectorize"))) int
ref_version(int* __restrict__ source, int* __restrict__ dest) {
  source = static_cast<int*>(__builtin_assume_aligned(source, ALIGN));
  dest = static_cast<int*>(__builtin_assume_aligned(dest, ALIGN));

  int tmp = 0;
  for (int i = 0; i < N; i++) {
    tmp += source[i];
    dest[i] = tmp;
  }
  return tmp;
}

int sse4_version(const int* __restrict__ source, int* __restrict__ dest) { return 0;
}

int avx2_version(const int* source, int* dest) { return 0; }

__attribute__((optimize("no-tree-vectorize"))) int main() {
  int* array = static_cast<int*>(aligned_alloc(ALIGN, N * sizeof(int)));
  std::fill(array, array + N, 1);

  int* ref_res = static_cast<int*>(aligned_alloc(ALIGN, N * sizeof(int)));
  std::fill(ref_res, ref_res + N, 0);
  HRTimer start = HR::now();
  int val_ser = ref_version(array, ref_res);
  HRTimer end = HR::now();
  auto duration = duration_cast<microseconds>(end - start).count();
  cout << "Serial version: " << val_ser << " time: " << duration << endl;

  // int* sse_res = static_cast<int*>(aligned_alloc(ALIGN, N * sizeof(int)));
  // std::fill(sse_res, sse_res + N, 0);
  // start = HR::now();
  // int val_sse = sse4_version(array, sse_res);
  // end = HR::now();
  // duration = duration_cast<microseconds>(end - start).count();
  // assert(val_ser == val_sse || printf("SSE result is wrong!\n"));
  // cout << "SSE version: " << val_sse << " time: " << duration << endl;
  // free(sse_res);

  // start = HR::now();
  // int val_avx2 = avx2_version(array, avx2_res);
  // end = HR::now();
  // duration = duration_cast<microseconds>(end - start).count();
  // assert(val_ser == val_avx2 || printf("AVX2 result is wrong!\n"));
  // cout << "AVX2 version: " << val_avx2 << " time: " << duration << endl;

  return EXIT_SUCCESS;
}

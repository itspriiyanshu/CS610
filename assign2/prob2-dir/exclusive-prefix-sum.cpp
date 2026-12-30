#include <algorithm>
#include <cassert>
#include <chrono>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <x86intrin.h>

using std::cout;
using std::endl;

using std::chrono::duration_cast;
using HR = std::chrono::high_resolution_clock;
using HRTimer = HR::time_point;
using std::chrono::microseconds;

#define N (1 << 20)
#define SSE_WIDTH_BITS (128)
#define ALIGN (32)
#define AVX2_WIDTH_BITS (256)

void print_array(const int *array) {
  for (int i = 0; i < N; i++) {
    cout << array[i] << "\t";
  }
  cout << "\n";
}

void print128i_u32(__m128i var, int start) {
  alignas(ALIGN) uint32_t val[4];
  _mm_store_si128(reinterpret_cast<__m128i *>(val), var);
  cout << "Values [" << start << ":" << start + 3 << "]: " << val[0] << " "
       << val[1] << " " << val[2] << " " << val[3] << "\n";
}

void print128i_u64(__m128i var) {
  alignas(ALIGN) uint64_t val[2];
  _mm_store_si128(reinterpret_cast<__m128i *>(val), var);
  cout << "Values [0:1]: " << val[0] << " " << val[1] << "\n";
}

__attribute__((optimize("no-tree-vectorize"))) int
ref_version(int *__restrict__ source, int *__restrict__ dest) {
  source = static_cast<int *>(__builtin_assume_aligned(source, ALIGN));
  dest = static_cast<int *>(__builtin_assume_aligned(dest, ALIGN));

  int tmp = 0;
  for (int i = 1; i < N; i++) {
    tmp += source[i-1];
    assert(tmp <= std::numeric_limits<int>::max());
    dest[i] = tmp;
  }
  return tmp;
}

int omp_version(const int *__restrict__ source, int *__restrict__ dest) {
  source = static_cast<int *>(__builtin_assume_aligned(source, ALIGN));
  dest = static_cast<int *>(__builtin_assume_aligned(dest, ALIGN));

  int tmp = 0;
#pragma omp simd reduction(inscan, + : tmp)
  for (int i = 1; i < N; i++) {
    tmp += source[i-1];
#pragma omp scan inclusive(tmp) // Make the current partial sum of tmp visible
    dest[i] = tmp;
  }
  return tmp;
}

int sse4_version(int *__restrict__ source, int *__restrict__ dest) {
  source = static_cast<int *>(__builtin_assume_aligned(source, ALIGN));
  dest = static_cast<int *>(__builtin_assume_aligned(dest, ALIGN));

  __m128i offset = _mm_setzero_si128();

  const int stride = SSE_WIDTH_BITS / (sizeof(int) * CHAR_BIT);
  for (int i = 0; i < N; i += stride) {
    __m128i x = _mm_load_si128(reinterpret_cast<__m128i *>(&source[i]));

    __m128i tmp0 = _mm_slli_si128(x, 4);
    __m128i tmp1 = _mm_add_epi32(x, tmp0);
    __m128i tmp2 = _mm_slli_si128(tmp1, 8);
    __m128i incl = _mm_add_epi32(tmp2, tmp1);
    __m128i excl = _mm_slli_si128(incl, 4);
    __m128i out = _mm_add_epi32(excl, offset);
    _mm_store_si128(reinterpret_cast<__m128i *>(&dest[i]), out);
    __m128i csum = _mm_shuffle_epi32(incl, _MM_SHUFFLE(3, 3, 3, 3));
    offset = _mm_add_epi32(csum, offset);
  }

  return dest[N - 1];
}

int avx2_version(int *__restrict__ source, int *__restrict__ dest) {
  source = static_cast<int *>(__builtin_assume_aligned(source, ALIGN));
  dest = static_cast<int *>(__builtin_assume_aligned(dest, ALIGN));
  __m256i offset = _mm256_setzero_si256();

  const int stride = AVX2_WIDTH_BITS / (sizeof(int) * CHAR_BIT);
  for (int i = 0; i < N; i += stride) {
   __m256i x = _mm256_loadu_si256(reinterpret_cast<__m256i *>(&source[i]));

    __m256i tmp0 = _mm256_slli_si256(x, 4);
    __m256i tmp1 = _mm256_add_epi32(x, tmp0);
    __m256i tmp2 = _mm256_slli_si256(tmp1, 8);
    __m256i tmp3 = _mm256_add_epi32(tmp2, tmp1);
    __m256i lane_carry = _mm256_permutevar8x32_epi32(tmp3, _mm256_set1_epi32(3));
    lane_carry = _mm256_blend_epi32(_mm256_setzero_si256(), lane_carry, 0b11110000);
    __m256i temp4 = _mm256_add_epi32(tmp3, lane_carry);

    __m256i excl = _mm256_permutevar8x32_epi32(temp4, _mm256_set_epi32(6, 5, 4, 3, 2, 1, 0, 0));
    excl = _mm256_blend_epi32(excl, _mm256_setzero_si256(), 0x01);
    __m256i out = _mm256_add_epi32(excl, offset);
    _mm256_store_si256(reinterpret_cast<__m256i *>(&dest[i]), out);
    __m256i total_sum = _mm256_permutevar8x32_epi32(temp4, _mm256_set1_epi32(7));
    offset = _mm256_add_epi32(offset, total_sum);
  }

  return dest[N - 1];
}

__attribute__((optimize("no-tree-vectorize"))) int main() {
  auto *array = static_cast<int *>(aligned_alloc(ALIGN, N * sizeof(int)));
  std::fill(array, array + N, 1);

  auto *ref_res = static_cast<int *>(aligned_alloc(ALIGN, N * sizeof(int)));
  std::fill(ref_res, ref_res + N, 0);
  auto start = HR::now();
  auto val_ser = ref_version(array, ref_res);
  auto end = HR::now();
  auto duration = duration_cast<microseconds>(end - start).count();
  cout << "Serial version: " << val_ser << " time (us): " << duration << "\n";

  auto *omp_res = static_cast<int *>(aligned_alloc(ALIGN, N * sizeof(int)));
  std::fill(omp_res, omp_res + N, 0);
  start = HR::now();
  auto val_omp = omp_version(array, omp_res);
  end = HR::now();
  duration = duration_cast<microseconds>(end - start).count();
  assert(val_ser == val_omp || printf("OMP result is wrong!\n"));
  cout << "OMP version: " << val_omp << " time (us): " << duration << "\n";
  free(omp_res);

  auto *sse_res = static_cast<int *>(aligned_alloc(ALIGN, N * sizeof(int)));
  std::fill(sse_res, sse_res + N, 0);
  start = HR::now();
  auto val_sse = sse4_version(array, sse_res);
  end = HR::now();
  duration = duration_cast<microseconds>(end - start).count();
  assert(val_ser == val_sse || printf("SSE result is wrong!\n"));
  cout << "SSE version: " << val_sse << " time: " << duration << "\n";
  free(sse_res);

  auto *avx_res = static_cast<int *>(aligned_alloc(ALIGN, N * sizeof(int)));
  std::fill(avx_res, avx_res + N, 0);
  start = HR::now();
  auto val_avx = avx2_version(array, avx_res);
  end = HR::now();
  duration = duration_cast<microseconds>(end - start).count();
  assert(val_ser == val_avx || printf("AVX result is wrong!\n"));
  cout << "AVX version: " << val_avx << " time: " << duration << "\n";
  free(avx_res);

  return EXIT_SUCCESS;
}


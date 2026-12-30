#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define NSEC_SEC_MUL (1.0e9)

void gridloopsearch(const double* b, const double* a, double kk);

struct timespec begin_grid, end_main;

double a[120];
double b[30];

int main() {
  int i, j;

  i = 0;
  FILE* fp = fopen("./disp.txt", "r");
  if (fp == NULL) {
    printf("Error: could not open file\n");
    return 1;
  }

  while (!feof(fp)) {
    if (!fscanf(fp, "%lf", &a[i])) {
      printf("Error: fscanf failed while reading disp.txt\n");
      exit(EXIT_FAILURE);
    }
    i++;
  }
  fclose(fp);

  // read grid file
  j = 0;
  FILE* fpq = fopen("./grid.txt", "r");
  if (fpq == NULL) {
    printf("Error: could not open file\n");
    return 1;
  }

  while (!feof(fpq)) {
    if (!fscanf(fpq, "%lf", &b[j])) {
      printf("Error: fscanf failed while reading grid.txt\n");
      exit(EXIT_FAILURE);
    }
    j++;
  }
  fclose(fpq);

  // grid value initialize
  double kk = 0.3;

  clock_gettime(CLOCK_MONOTONIC_RAW, &begin_grid);
  
  gridloopsearch(b, a, kk);
  
  clock_gettime(CLOCK_MONOTONIC_RAW, &end_main);
  printf("Total time = %f seconds\n", (end_main.tv_nsec - begin_grid.tv_nsec) / NSEC_SEC_MUL +
                                          (end_main.tv_sec - begin_grid.tv_sec));

  return EXIT_SUCCESS;
}

void gridloopsearch(const double* b, const double* a, double kk) {
  double x1, x2, x3, x4, x5, x6, x7, x8, x9, x10;
  double q1, q2, q3, q4, q5, q6, q7, q8, q9, q10;
  long pnts = 0;

  double e1, e2, e3, e4, e5, e6, e7, e8, e9, e10;

  FILE* fptr = fopen("./results-v0.txt", "w");
  if (fptr == NULL) {
    printf("Error in creating file !");
    exit(1);
  }

  e1 = kk * a[0 * 12 + 11];
  e2 = kk * a[1 * 12 + 11];
  e3 = kk * a[2 * 12 + 11];
  e4 = kk * a[3 * 12 + 11];
  e5 = kk * a[4 * 12 + 11];
  e6 = kk * a[5 * 12 + 11];
  e7 = kk * a[6 * 12 + 11];
  e8 = kk * a[7 * 12 + 11];
  e9 = kk * a[8 * 12 + 11];
  e10 = kk * a[9 * 12 + 11];

  x1 = b[0];
  x2 = b[3];
  x3 = b[6];
  x4 = b[9];
  x5 = b[12];
  x6 = b[15];
  x7 = b[18];
  x8 = b[21];
  x9 = b[24];
  x10 = b[27];

  // for loop upper values
  int s1, s2, s3, s4, s5, s6, s7, s8, s9, s10;
  s1 = floor((b[1] - b[0]) / b[2]);
  s2 = floor((b[4] - b[3]) / b[5]);
  s3 = floor((b[7] - b[6]) / b[8]);
  s4 = floor((b[10] - b[9]) / b[11]);
  s5 = floor((b[13] - b[12]) / b[14]);
  s6 = floor((b[16] - b[15]) / b[17]);
  s7 = floor((b[19] - b[18]) / b[20]);
  s8 = floor((b[22] - b[21]) / b[23]);
  s9 = floor((b[25] - b[24]) / b[26]);
  s10 = floor((b[28] - b[27]) / b[29]);

  // p[level][constraint_index]
  double p[10][10]; 
double step_inc[10];
  for (int i = 0; i < 10; ++i) {
    p[0][i] = -a[i * 12 + 10]; 
step_inc[i] = a[i * 12 + 9] * b[29];
  }

  // grid search starts
  for (int r1 = 0; r1 < s1; ++r1) {
    x1 = b[0] + r1 * b[2];
    for (int i = 0; i < 10; ++i) p[1][i] = p[0][i] + a[i * 12 + 0] * x1;

    for (int r2 = 0; r2 < s2; ++r2) {
      x2 = b[3] + r2 * b[5];
      for (int i = 0; i < 10; ++i) p[2][i] = p[1][i] + a[i * 12 + 1] * x2;

      for (int r3 = 0; r3 < s3; ++r3) {
        x3 = b[6] + r3 * b[8];
        for (int i = 0; i < 10; ++i) p[3][i] = p[2][i] + a[i * 12 + 2] * x3;

        for (int r4 = 0; r4 < s4; ++r4) {
          x4 = b[9] + r4 * b[11];
          for (int i = 0; i < 10; ++i) p[4][i] = p[3][i] + a[i * 12 + 3] * x4;

          for (int r5 = 0; r5 < s5; ++r5) {
            x5 = b[12] + r5 * b[14];
            for (int i = 0; i < 10; ++i) p[5][i] = p[4][i] + a[i * 12 + 4] * x5;

            for (int r6 = 0; r6 < s6; ++r6) {
              x6 = b[15] + r6 * b[17];
              for (int i = 0; i < 10; ++i) p[6][i] = p[5][i] + a[i * 12 + 5] * x6;

              for (int r7 = 0; r7 < s7; ++r7) {
                x7 = b[18] + r7 * b[20];
                for (int i = 0; i < 10; ++i) p[7][i] = p[6][i] + a[i * 12 + 6] * x7;

                for (int r8 = 0; r8 < s8; ++r8) {
                  x8 = b[21] + r8 * b[23];
                  for (int i = 0; i < 10; ++i) p[8][i] = p[7][i] + a[i * 12 + 7] * x8;

                  for (int r9 = 0; r9 < s9; ++r9) {
                    x9 = b[24] + r9 * b[26];
                    for (int i = 0; i < 10; ++i) p[9][i] = p[8][i] + a[i * 12 + 8] * x9;

                    double initial_sum[10];
                    for (int i = 0; i < 10; ++i) {
                        initial_sum[i] = p[9][i] + a[i * 12 + 9] * b[27];
                    }

                    int r10 = 0;
                    for (; r10 <= s10 - 4; r10 += 4) {
                        if (fabs(initial_sum[0] + r10 * step_inc[0]) <= e1 &&
                            fabs(initial_sum[1] + r10 * step_inc[1]) <= e2 &&
                            fabs(initial_sum[2] + r10 * step_inc[2]) <= e3 &&
                            fabs(initial_sum[3] + r10 * step_inc[3]) <= e4 &&
                            fabs(initial_sum[4] + r10 * step_inc[4]) <= e5 &&
                            fabs(initial_sum[5] + r10 * step_inc[5]) <= e6 &&
                            fabs(initial_sum[6] + r10 * step_inc[6]) <= e7 &&
                            fabs(initial_sum[7] + r10 * step_inc[7]) <= e8 &&
                            fabs(initial_sum[8] + r10 * step_inc[8]) <= e9 &&
                            fabs(initial_sum[9] + r10 * step_inc[9]) <= e10) {
                            
                            pnts++;
                            fprintf(fptr, "%lf\t%lf\t%lf\t%lf\t%lf\t%lf\t%lf\t%lf\t%lf\t%lf\n",
                                    x1, x2, x3, x4, x5, x6, x7, x8, x9, b[27] + r10 * b[29]);
                        }

                        int r10_1 = r10 + 1;
                        if (fabs(initial_sum[0] + r10_1 * step_inc[0]) <= e1 &&
                            fabs(initial_sum[1] + r10_1 * step_inc[1]) <= e2 &&
                            fabs(initial_sum[2] + r10_1 * step_inc[2]) <= e3 &&
                            fabs(initial_sum[3] + r10_1 * step_inc[3]) <= e4 &&
                            fabs(initial_sum[4] + r10_1 * step_inc[4]) <= e5 &&
                            fabs(initial_sum[5] + r10_1 * step_inc[5]) <= e6 &&
                            fabs(initial_sum[6] + r10_1 * step_inc[6]) <= e7 &&
                            fabs(initial_sum[7] + r10_1 * step_inc[7]) <= e8 &&
                            fabs(initial_sum[8] + r10_1 * step_inc[8]) <= e9 &&
                            fabs(initial_sum[9] + r10_1 * step_inc[9]) <= e10) {
                            
                            pnts++;
                            fprintf(fptr, "%lf\t%lf\t%lf\t%lf\t%lf\t%lf\t%lf\t%lf\t%lf\t%lf\n",
                                    x1, x2, x3, x4, x5, x6, x7, x8, x9, b[27] + r10_1 * b[29]);
                        }

                        int r10_2 = r10 + 2;
                        if (fabs(initial_sum[0] + r10_2 * step_inc[0]) <= e1 &&
                            fabs(initial_sum[1] + r10_2 * step_inc[1]) <= e2 &&
                            fabs(initial_sum[2] + r10_2 * step_inc[2]) <= e3 &&
                            fabs(initial_sum[3] + r10_2 * step_inc[3]) <= e4 &&
                            fabs(initial_sum[4] + r10_2 * step_inc[4]) <= e5 &&
                            fabs(initial_sum[5] + r10_2 * step_inc[5]) <= e6 &&
                            fabs(initial_sum[6] + r10_2 * step_inc[6]) <= e7 &&
                            fabs(initial_sum[7] + r10_2 * step_inc[7]) <= e8 &&
                            fabs(initial_sum[8] + r10_2 * step_inc[8]) <= e9 &&
                            fabs(initial_sum[9] + r10_2 * step_inc[9]) <= e10) {
                            
                            pnts++;
                            fprintf(fptr, "%lf\t%lf\t%lf\t%lf\t%lf\t%lf\t%lf\t%lf\t%lf\t%lf\n",
                                    x1, x2, x3, x4, x5, x6, x7, x8, x9, b[27] + r10_2 * b[29]);
                        }

                        int r10_3 = r10 + 3;
                        if (fabs(initial_sum[0] + r10_3 * step_inc[0]) <= e1 &&
                            fabs(initial_sum[1] + r10_3 * step_inc[1]) <= e2 &&
                            fabs(initial_sum[2] + r10_3 * step_inc[2]) <= e3 &&
                            fabs(initial_sum[3] + r10_3 * step_inc[3]) <= e4 &&
                            fabs(initial_sum[4] + r10_3 * step_inc[4]) <= e5 &&
                            fabs(initial_sum[5] + r10_3 * step_inc[5]) <= e6 &&
                            fabs(initial_sum[6] + r10_3 * step_inc[6]) <= e7 &&
                            fabs(initial_sum[7] + r10_3 * step_inc[7]) <= e8 &&
                            fabs(initial_sum[8] + r10_3 * step_inc[8]) <= e9 &&
                            fabs(initial_sum[9] + r10_3 * step_inc[9]) <= e10) {
                            
                            pnts++;
                            fprintf(fptr, "%lf\t%lf\t%lf\t%lf\t%lf\t%lf\t%lf\t%lf\t%lf\t%lf\n",
                                    x1, x2, x3, x4, x5, x6, x7, x8, x9, b[27] + r10_3 * b[29]);
                        }
                    }

                    for (; r10 < s10; ++r10) {
                        if (fabs(initial_sum[0] + r10 * step_inc[0]) <= e1 &&
                            fabs(initial_sum[1] + r10 * step_inc[1]) <= e2 &&
                            fabs(initial_sum[2] + r10 * step_inc[2]) <= e3 &&
                            fabs(initial_sum[3] + r10 * step_inc[3]) <= e4 &&
                            fabs(initial_sum[4] + r10 * step_inc[4]) <= e5 &&
                            fabs(initial_sum[5] + r10 * step_inc[5]) <= e6 &&
                            fabs(initial_sum[6] + r10 * step_inc[6]) <= e7 &&
                            fabs(initial_sum[7] + r10 * step_inc[7]) <= e8 &&
                            fabs(initial_sum[8] + r10 * step_inc[8]) <= e9 &&
                            fabs(initial_sum[9] + r10 * step_inc[9]) <= e10) {
                            
                            pnts++;
                            fprintf(fptr, "%lf\t%lf\t%lf\t%lf\t%lf\t%lf\t%lf\t%lf\t%lf\t%lf\n",
                                    x1, x2, x3, x4, x5, x6, x7, x8, x9, b[27] + r10 * b[29]);
                        }
                    }
                 }
                }
              }
            }
          }
        }
      }
    }
  }

  fclose(fptr);
  printf("result pnts: %ld\n", pnts);
}

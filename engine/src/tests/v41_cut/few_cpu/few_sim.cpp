// csrc/v41few/few.cu on the CPU, every buffer at its exact size: few_sim FORM ROWS K N GROUPS LDX LDW LDO SEED
// Reference: one FP32 chain over k in its order, four products a step, written from the words above and not from the kernel. Nothing beside the rows and columns
// of the result may change.
#include "../place_cpu/cuda_fp16.h"
#include "../place_cpu/cuda_runtime.h"
#include "../../../csrc/v41few/few.cu"
using namespace v41few;
template <class T> T* exact(size_t n) { void* p = nullptr; if (posix_memalign(&p, 256, n * sizeof(T))) abort(); return static_cast<T*>(p); }

template <int A, int B, int High, int Wide, int Stage> void run(const Few& s) {
  const dim3 grid{(s.rows + 16 * A * High - 1) / (16 * A * High), (s.n + 16 * B * Wide - 1) / (16 * B * Wide), s.groups};
  sim_launch(grid, 32 * High * Wide, [&] { multiply<A, B, High, Wide, Stage>(s); });
}

int main(int argc, char** argv) {
  int a[9];
  for (int i = 0; i < 9; i++) a[i] = atoi(argv[i + 1]);
  const auto [form, rows, k, n, groups, ldx, ldw, ldo, seed] = a;
  std::mt19937 g(seed);
  sim::draw.seed(seed);
  std::normal_distribution<float> n01;
  // the last row ends with its last number: what a view into a wider matrix may have behind it is not ours
  const size_t xs = size_t(rows - 1) * ldx + k * groups, ws = size_t(k - 1) * ldw + n * groups, os = size_t(rows - 1) * ldo + n * groups;
  half *x = exact<half>(xs), *w = exact<half>(ws), *out = exact<half>(os);
  for (size_t i = 0; i < xs; i++) x[i] = __float2half_rn(n01(g));
  for (size_t i = 0; i < ws; i++) w[i] = __float2half_rn(n01(g) * 0.02f);
  constexpr unsigned short Mark = 0x7E11;
  for (size_t i = 0; i < os; i++) out[i].bits = Mark;
  const Few s{x, w, out, ldx, ldw, ldo, rows, k, n, groups};
#define RUN(a, b, high, wide, stage) run<a, b, high, wide, stage>(s); break
  FEW_FORMS(RUN)
  long wrong = 0;
  for (int r = 0; r < rows; r++)
    for (int c = 0; c < ldo && size_t(r) * ldo + c < os; c++) {
      unsigned short want = Mark;
      if (c < n * groups) {
        const int group = c / n;
        float sum = 0;
        for (int i = 0; i < k; i += 4) {
          double step = sum;
          for (int j = i; j < i + 4; j++) step += double(f16(x[size_t(r) * ldx + group * k + j])) * double(f16(w[size_t(j) * ldw + c]));
          sum = static_cast<float>(step);
        }
        want = __float2half_rn(sum).bits;
      }
      if (out[size_t(r) * ldo + c].bits != want && !wrong++) printf("row %d column %d: %04x for %04x\n", r, c, out[size_t(r) * ldo + c].bits, want);
    }
  printf("form %d rows %d: %ld wrong\n", form, rows, wrong);
  return wrong != 0;
}

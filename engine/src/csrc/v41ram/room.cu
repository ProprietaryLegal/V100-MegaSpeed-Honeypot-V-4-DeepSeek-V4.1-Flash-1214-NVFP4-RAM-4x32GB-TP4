// SPDX-License-Identifier: Apache-2.0
// A prompt's tensors lie in the last places of the pool (experts/v41ram/stock.py). While a prompt step runs, a torch.cuda.MemPool asks these
// functions for memory where it would ask the driver. The addresses have memory behind them already: nothing is mapped, nothing is
// allocated, and what lies there when the prompt is through is overwritten by experts.
//
// One card a process, one stretch at a time:
//   none lent --v41ram_lend--> lent --torch has given every piece back, v41ram_lent_end--> none lent
// Two kinds of pieces come from the driver instead:
//   small: torch keeps tensors of up to 1 MiB in pages of 2 MiB. Some of those are made once and kept for ever, at whatever step they are
//          first needed, so none of these pages is ever an expert's place. They stay here for the next prompt when torch gives them back.
//   over:  what no longer fits the stretch. It goes back to the driver.
// Neither takes the card over its line (v41ram_lent_line). What would do so lies in the host's memory instead, which the card's launches and copies reach
// over PCIe: slower, the same words. A step of four cards cannot be refused in its middle, so a prompt that needs more than anybody foresaw takes
// longer and ends nothing.
// Two orders of the card's work are kept here, for only here is it known which streams have a part of the stretch:
//   whoever had the places before is through with them on the stream that lends; any other stream that takes a piece waits for that point;
//   v41ram_lent_end waits on the host for every stream that took one.
//
// The second half (v41ram_page_*) is for what is loaded at the start and stays, first of all the weights (holes.py). Another torch.cuda.MemPool gets
// its segments here, each made of pages of 2 MiB that are mapped one by one, so that at the end of the start the pages on which no tensor lies can go
// back to the card while the segment, its addresses and its tensors stay.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cuda.h>
#include <cuda_runtime.h>
#include <map>
#include <mutex>
#include <vector>

namespace {

constexpr size_t kPage = size_t{2} << 20;  // torch asks for whole pages, and for a single one only for small tensors
constexpr size_t kIdle = 8;  // pages of loans that are over: so many may lie idle in torch

struct Stretch {
  char* base;
  size_t size;
  cudaStream_t lender;
  cudaEvent_t lent;                 // behind the last launch and copy that used the places as places
  std::map<size_t, size_t> taken;   // offset -> bytes, of what torch holds
  std::vector<cudaStream_t> users;  // streams that took a piece
};

std::mutex lock;
Stretch* now = nullptr;
std::vector<void*> small;       // pages that nobody has
struct Given {
  size_t bytes;
  uint64_t loan;
  bool host;
};
std::map<void*, Given> given;  // the driver's, that torch has
size_t line = 0;               // bytes that the card may hold, whoever has them; 0: all it has
size_t host_now = 0, host_most = 0;
size_t small_all = 0, over_most = 0, over_now = 0;
uint64_t loan = 0;                       // the number of the last one
size_t pages_now = 0, pages_most = 0;  // single pages: that torch has for this loan, and the most that it had for one

bool inside(const void* at) { return now && at >= now->base && at < now->base + now->size; }

// Memory beside the stretch, nullptr: neither the card nor the host has so much.
void* beside(size_t bytes) {
  void* at = nullptr;
  size_t free = 0, total = 0;
  if (cudaMemGetInfo(&free, &total)) return nullptr;
  if (!line || total - free + bytes <= line) {
    if (cudaMalloc(&at, bytes) == cudaSuccess) {
      given[at] = {bytes, loan, false};
      return at;
    }
    cudaGetLastError();  // it is answered here; the next launch would take it for its own
  }
  if (cudaHostAlloc(&at, bytes, cudaHostAllocDefault)) return nullptr;
  given[at] = {bytes, loan, true};
  host_most = std::max(host_most, host_now += bytes);
  return at;
}

std::map<CUdeviceptr, std::vector<bool>> segments;  // by address: which of its pages have memory

// The memory of a page goes back to the card with its mapping, for nobody keeps its handle.
CUresult map_page(CUdeviceptr at) {
  CUdevice device;
  if (CUresult e = cuCtxGetDevice(&device)) return e;
  CUmemAllocationProp kind = {};
  kind.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  kind.location = {CU_MEM_LOCATION_TYPE_DEVICE, device};
  CUmemGenericAllocationHandle page;
  if (CUresult e = cuMemCreate(&page, kPage, &kind, 0)) return e;
  const CUresult mapped = cuMemMap(at, kPage, 0, page, 0);
  const CUresult released = cuMemRelease(page);
  return mapped ? mapped : released;
}

// Pages [from, to) of a segment; the card is through with them.
CUresult unmap(CUdeviceptr at, std::vector<bool>& pages, size_t from, size_t to) {
  for (size_t i = from; i < to; ++i) {
    if (!pages[i]) continue;
    if (CUresult e = cuMemUnmap(at + i * kPage, kPage)) return e;
    pages[i] = false;
  }
  return CUDA_SUCCESS;
}

}  // namespace

extern "C" {

// 0; -1: something is lent already; -2: not whole pages; else CUDA's error.
int v41ram_lend(void* at, size_t bytes, cudaStream_t stream) {
  std::lock_guard<std::mutex> held(lock);
  if (now) return -1;
  if (!at || !bytes || bytes % kPage || reinterpret_cast<uintptr_t>(at) % kPage) return -2;
  cudaEvent_t lent;
  if (cudaError_t e = cudaEventCreateWithFlags(&lent, cudaEventDisableTiming)) return e;
  if (cudaError_t e = cudaEventRecord(lent, stream)) return e;
  now = new Stretch{static_cast<char*>(at), bytes, stream, lent, {}, {}};
  ++loan, pages_now = 0;
  return 0;
}

// torch's two calls. nullptr: neither the stretch nor the card nor the host has so much; torch reports it as torch.OutOfMemoryError.
void* v41ram_lent_take(size_t bytes, int, cudaStream_t stream) {
  std::lock_guard<std::mutex> held(lock);
  if (!now || !bytes) return nullptr;
  bytes = (bytes + kPage - 1) / kPage * kPage;
  if (std::find(now->users.begin(), now->users.end(), stream) == now->users.end()) {
    if (stream != now->lender && cudaStreamWaitEvent(stream, now->lent, 0)) return nullptr;
    now->users.push_back(stream);
  }
  if (bytes == kPage) {
    void* at;
    if (small.empty()) {
      if (!(at = beside(bytes))) return nullptr;
      if (!given[at].host) small_all += bytes;
    } else {
      at = small.back();
      small.pop_back();
      given[at] = {bytes, loan, false};
    }
    pages_most = std::max(pages_most, ++pages_now);
    return at;
  }
  size_t from = 0;  // the first gap that is large enough
  for (const auto& [offset, length] : now->taken) {
    if (offset - from >= bytes) break;
    from = offset + length;
  }
  if (now->size - from >= bytes) {
    now->taken[from] = bytes;
    return now->base + from;
  }
  void* at = beside(bytes);
  if (at) over_most = std::max(over_most, over_now += bytes);
  return at;
}
void v41ram_lent_back(void* at, size_t, cudaStream_t) {
  std::lock_guard<std::mutex> held(lock);
  if (inside(at)) {
    now->taken.erase(static_cast<size_t>(static_cast<char*>(at) - now->base));
  } else if (auto it = given.find(at); it != given.end()) {
    const Given g = it->second;
    if (g.bytes == kPage) {
      if (g.loan == loan) --pages_now;
    } else {
      over_now -= g.bytes;
    }
    if (g.host) {
      cudaDeviceSynchronize();  // cudaFreeHost does not say that it waits for the card's work with it
      cudaFreeHost(at);
      host_now -= g.bytes;
    } else if (g.bytes == kPage) {
      small.push_back(at);
    } else {
      cudaFree(at);  // waits for it
    }
    given.erase(it);
  }
}

// 0: every stream is through with the stretch. More: torch still holds so many of its pieces, and it stays lent. Less: -1 nothing is lent, else
// CUDA's error - 1000.
int v41ram_lent_end() {
  std::lock_guard<std::mutex> held(lock);
  if (!now) return -1;
  if (!now->taken.empty()) return static_cast<int>(now->taken.size());
  cudaError_t failed = cudaSuccess;
  for (cudaStream_t s : now->users)
    if (cudaError_t e = cudaStreamSynchronize(s)) failed = e;
  if (cudaError_t e = cudaEventDestroy(now->lent)) failed = e;
  delete now;
  now = nullptr;
  return failed ? static_cast<int>(failed) - 1000 : 0;
}

// Bytes since the start: the card's pages for small tensors; the most there was at one time beyond a stretch; in the host's memory now, and at the most.
size_t v41ram_lent_small() { return small_all; }
size_t v41ram_lent_over() { return over_most; }
size_t v41ram_lent_host() { return host_now; }
size_t v41ram_lent_host_most() { return host_most; }

// What the card may hold, in bytes. 0: as much as it has.
void v41ram_lent_line(size_t bytes) {
  std::lock_guard<std::mutex> held(lock);
  line = bytes;
}

// Between two loans. A small tensor may outlive its loan; when it goes, torch keeps its page in the pool of that loan, which nobody uses again, until
// it is told to empty them all. 1: it is time for that, for fewer pages lie ready here than a loan has needed, and torch has kIdle and more.
int v41ram_lent_idle() {
  std::lock_guard<std::mutex> held(lock);
  size_t kept = 0;
  for (const auto& [at, g] : given) kept += g.bytes == kPage;
  return !now && kept >= kIdle && small.size() < pages_most;
}

// torch's two calls for the second half. nullptr: the card does not have so much.
void* v41ram_page_take(size_t bytes, int, cudaStream_t) {
  std::lock_guard<std::mutex> held(lock);
  if (!bytes) return nullptr;
  std::vector<bool> pages((bytes + kPage - 1) / kPage);
  bytes = pages.size() * kPage;
  CUdeviceptr at;
  if (cuMemAddressReserve(&at, bytes, 0, 0, 0)) return nullptr;
  CUresult failed = CUDA_SUCCESS;
  for (size_t i = 0; i < pages.size() && !failed; ++i) pages[i] = !(failed = map_page(at + i * kPage));
  CUmemAccessDesc access = {};
  access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  if (!failed && !(failed = cuCtxGetDevice(&access.location.id))) failed = cuMemSetAccess(at, bytes, &access, 1);
  if (failed) {
    if (!unmap(at, pages, 0, pages.size())) cuMemAddressFree(at, bytes);
    return nullptr;
  }
  segments.emplace(at, std::move(pages));
  return reinterpret_cast<void*>(at);
}
void v41ram_page_back(void* at, size_t, cudaStream_t) {
  std::lock_guard<std::mutex> held(lock);
  auto it = segments.find(reinterpret_cast<CUdeviceptr>(at));
  // Unmapping, unlike cudaFree, does not wait for the card's work.
  if (it == segments.end() || cuCtxSynchronize() || unmap(it->first, it->second, 0, it->second.size())) return;
  cuMemAddressFree(it->first, it->second.size() * kPage);
  segments.erase(it);
}

// Takes the memory from under every page that lies whole in [at, at + bytes), when the card is through with it: the bytes that went back. From then
// on a launch that touches one of them ends the program. -1: that is not inside one segment; else CUDA's error - 1000.
long long v41ram_page_out(void* from, size_t bytes) {
  std::lock_guard<std::mutex> held(lock);
  const CUdeviceptr at = reinterpret_cast<CUdeviceptr>(from);
  auto it = segments.upper_bound(at);
  if (it == segments.begin()) return -1;
  auto& [base, pages] = *--it;
  if (at + bytes > base + pages.size() * kPage) return -1;
  const size_t first = (at - base + kPage - 1) / kPage, last = (at + bytes - base) / kPage;
  if (first >= last) return 0;
  const auto mapped = std::count(pages.begin() + first, pages.begin() + last, true);
  if (CUresult e = cuCtxSynchronize()) return static_cast<long long>(e) - 1000;
  if (CUresult e = unmap(base, pages, first, last)) return static_cast<long long>(e) - 1000;
  return static_cast<long long>(mapped) * static_cast<long long>(kPage);
}

}  // extern "C"

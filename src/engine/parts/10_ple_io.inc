#ifndef QWENOX_INDEX_PLE_KERNELS_ONLY
// ---------------- PLE 批量聚集（io_uring / Windows IOCP） ---------------------
// Linux: Raw-syscall io_uring batch pread of the 47.7 GiB PLE table, replacing
// the madvise(WILLNEED) + page-fault + memcpy two-phase gather in
// prefill_chunk. Reads land directly in the pinned staging buffer (no page
// faults, no memcpy); staging bytes are identical to the madvise path. Any
// setup failure (fd open/fadvise, table not in the base mapping, ring setup)
// falls back to the old path at runtime.
// Windows: IOCP（I/O completion port）批量 overlapped ReadFile，语义与
// io_uring 路径逐字节一致：同样的 (addrs, staging, table_va) 接口。提交或读取
// 失败的行从同一映射表同步补齐；非法完成指针仍按内存安全错误 fatal。
// 缓冲句柄（不加 NO_BUFFERING——160B 行不对齐扇区），热行走缓存、冷行高队列深度下 NVMe 随机读（QD=512）。
static uint64_t g_ple_foff = 0;  // file offset of the PLE table in that file
static bool g_ple_off_ok = false;
// bytes per PLE row (160 codes): 160 = hgn fp8 (dtype 10), 90 = GGUF IQ4_NL
// (dtype 11, 5 x 18 B blocks), 320 = hgn bf16 (dtype 0). Staging holds 16 raw
// rows per token back to back.
static unsigned g_ple_rb = 160;

#ifndef _WIN32
static int g_ple_fd = -1;        // extra O_RDONLY handle on the base .hgn

static void ple_uring_open(const char* path) {
  if (g_ple_fd >= 0) close(g_ple_fd);  // re-pointed at the GGUF shard (dtype 11 table)
  g_ple_fd = -1;
  int fd = open(path, O_RDONLY | O_CLOEXEC);
  if (fd < 0) return;
  if (posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM) != 0) {  // kill readahead
    close(fd);
    return;
  }
  g_ple_fd = fd;
}

struct PleUring {
  std::mutex run_mu;  // serialize run() / issue()+wait_all() on this ring
  std::unique_lock<std::mutex> batch_lk;
  size_t b_n = 0;
  const uint64_t* b_addrs = nullptr;
  uint8_t* b_staging = nullptr;
  int fd = -1;
  int err = 0;  // errno from the failed setup step, for the fallback message
  unsigned entries = 0;
  unsigned *sq_head = nullptr, *sq_tail = nullptr, *sq_mask = nullptr,
           *sq_array = nullptr;
  io_uring_sqe* sqes = nullptr;
  unsigned *cq_head = nullptr, *cq_tail = nullptr, *cq_mask = nullptr;
  io_uring_cqe* cqes = nullptr;
  void* sq_ring = nullptr;
  size_t sq_ring_sz = 0;
  void* cq_ring = nullptr;
  size_t cq_ring_sz = 0;
  void* sqes_map = nullptr;
  size_t sqes_sz = 0;

  bool setup(unsigned n) {
    io_uring_params p{};
    fd = (int)syscall(__NR_io_uring_setup, n, &p);
    if (fd < 0) {
      err = errno;
      return false;
    }
    sq_ring_sz = p.sq_off.array + p.sq_entries * sizeof(unsigned);
    cq_ring_sz = p.cq_off.cqes + p.cq_entries * sizeof(io_uring_cqe);
    sqes_sz = p.sq_entries * sizeof(io_uring_sqe);
    if (p.features & IORING_FEAT_SINGLE_MMAP) {
      if (cq_ring_sz < sq_ring_sz) cq_ring_sz = sq_ring_sz;
      sq_ring_sz = cq_ring_sz;
    }
    sq_ring = mmap(nullptr, sq_ring_sz, PROT_READ | PROT_WRITE,
                   MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQ_RING);
    if (sq_ring == MAP_FAILED) {
      err = errno;
      goto fail;
    }
    if (p.features & IORING_FEAT_SINGLE_MMAP)
      cq_ring = sq_ring;
    else {
      cq_ring = mmap(nullptr, cq_ring_sz, PROT_READ | PROT_WRITE,
                     MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_CQ_RING);
      if (cq_ring == MAP_FAILED) {
        err = errno;
        goto fail;
      }
    }
    sqes_map = mmap(nullptr, sqes_sz, PROT_READ | PROT_WRITE,
                    MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQES);
    if (sqes_map == MAP_FAILED) {
      err = errno;
      goto fail;
    }
    sq_head = (unsigned*)((char*)sq_ring + p.sq_off.head);
    sq_tail = (unsigned*)((char*)sq_ring + p.sq_off.tail);
    sq_mask = (unsigned*)((char*)sq_ring + p.sq_off.ring_mask);
    sq_array = (unsigned*)((char*)sq_ring + p.sq_off.array);
    cq_head = (unsigned*)((char*)cq_ring + p.cq_off.head);
    cq_tail = (unsigned*)((char*)cq_ring + p.cq_off.tail);
    cq_mask = (unsigned*)((char*)cq_ring + p.cq_off.ring_mask);
    cqes = (io_uring_cqe*)((char*)cq_ring + p.cq_off.cqes);
    sqes = (io_uring_sqe*)sqes_map;
    entries = p.sq_entries;
    return true;
  fail:
    if (sq_ring && sq_ring != MAP_FAILED) munmap(sq_ring, sq_ring_sz);
    if (cq_ring && cq_ring != MAP_FAILED && cq_ring != sq_ring)
      munmap(cq_ring, cq_ring_sz);
    close(fd);
    fd = -1;
    sq_ring = cq_ring = nullptr;
    return false;
  }

  // Pump n preads of g_ple_rb B each: row i -> staging + i*rb, file offset
  // g_ple_foff + (addrs[i] - table_va). Keeps the ring full; CQE order is
  // irrelevant (distinct destinations). A failed or short row read is copied
  // from the same mapping after its CQE arrives; ring submission errors are
  // fatal because the accepted submission count is then unknown.
  // In flight (submitted, not reaped) is capped at the SQ depth: each enter
  // waits for only one completion while the kernel frees SQ slots at once,
  // so on cold rows the in-flight count grew past the CQ (2x SQ). Overflowed
  // CQEs need a kernel allocation charged to the engine's memory cgroup;
  // when that failed the CQEs were dropped and io_uring_enter returned EBADR
  // (abort on a 60K cold prompt, MarkPC 11-09).
  void run(const uint64_t* addrs, uint8_t* staging, uint64_t table_va,
           size_t n) {
    std::lock_guard<std::mutex> lk(run_mu);
    size_t sub = 0, done = 0;
    unsigned ltail = __atomic_load_n(sq_tail, __ATOMIC_RELAXED);
    while (done < n) {
      unsigned shead = __atomic_load_n(sq_head, __ATOMIC_ACQUIRE);
      unsigned fill = 0, space = entries - (ltail - shead);
      const size_t inflight = sub - done;
      space = inflight >= entries ? 0 : std::min<size_t>(space, entries - inflight);
      while (sub < n && fill < space) {
        unsigned idx = ltail & *sq_mask;
        io_uring_sqe* s = &sqes[idx];
        memset(s, 0, sizeof(*s));
        s->opcode = IORING_OP_READ;
        s->fd = g_ple_fd;
        s->addr = (uint64_t)(uintptr_t)(staging + sub * g_ple_rb);
        s->len = g_ple_rb;
        s->off = g_ple_foff + (addrs[sub] - table_va);
        s->user_data = sub;
        sq_array[idx] = idx;
        ltail++;
        sub++;
        fill++;
      }
      if (fill) __atomic_store_n(sq_tail, ltail, __ATOMIC_RELEASE);
      // Submit everything still in the SQ, including entries a previous
      // short submit left behind.
      const unsigned pending = ltail - __atomic_load_n(sq_head, __ATOMIC_ACQUIRE);
      if ((int)syscall(__NR_io_uring_enter, fd, pending, 1,
                       IORING_ENTER_GETEVENTS, nullptr, 0) < 0 &&
          errno != EINTR) {
        fprintf(stderr, "ple_uring: io_uring_enter failed: %s\n",
                strerror(errno));
        abort();
      }
      unsigned ch = __atomic_load_n(cq_head, __ATOMIC_ACQUIRE);
      unsigned ct = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
      for (; ch != ct; ch++) {
        const io_uring_cqe* c = &cqes[ch & *cq_mask];
        if (c->res != (int)g_ple_rb) {
          const uint64_t row = c->user_data;
          if (row >= n) {
            fprintf(stderr, "ple_uring: completion outside active batch (row=%llu)\n",
                    (unsigned long long)row);
            abort();
          }
          fprintf(stderr, "ple_uring: read for row %llu failed: res=%d (%s); "
                          "using mapped read\n",
                  (unsigned long long)row, c->res,
                  c->res < 0 ? strerror(-c->res) : "short read");
          memcpy(staging + row * g_ple_rb, (const void*)(uintptr_t)addrs[row], g_ple_rb);
        }
        done++;
      }
      __atomic_store_n(cq_head, ch, __ATOMIC_RELEASE);
    }
  }

  // Split form of run() for one small batch (n <= entries): issue() submits all
  // SQEs asynchronously with min_complete=0 so the caller thread can enqueue
  // GPU work without spawning helper threads; wait_all() reaps CQEs before the
  // device PLE kernel runs. Same bytes and fallback semantics as run().
  void issue(const uint64_t* addrs, uint8_t* staging, uint64_t table_va,
             size_t n) {
    std::unique_lock<std::mutex> lk(run_mu);
    if (n > entries) {
      fprintf(stderr, "ple_uring: split batch %zu exceeds ring entries %u\n", n,
              entries);
      abort();
    }
    b_n = n;
    b_addrs = addrs;
    b_staging = staging;
    unsigned ltail = __atomic_load_n(sq_tail, __ATOMIC_RELAXED);
    for (size_t sub = 0; sub < n; sub++) {
      unsigned idx = ltail & *sq_mask;
      io_uring_sqe* s = &sqes[idx];
      memset(s, 0, sizeof(*s));
      s->opcode = IORING_OP_READ;
      s->fd = g_ple_fd;
      s->addr = (uint64_t)(uintptr_t)(staging + sub * g_ple_rb);
      s->len = g_ple_rb;
      s->off = g_ple_foff + (addrs[sub] - table_va);
      s->user_data = sub;
      sq_array[idx] = idx;
      ltail++;
    }
    if (n) __atomic_store_n(sq_tail, ltail, __ATOMIC_RELEASE);
    while (unsigned pending = ltail - __atomic_load_n(sq_head, __ATOMIC_ACQUIRE)) {
      int r = (int)syscall(__NR_io_uring_enter, fd, pending, 0, 0, nullptr, 0);
      if (r < 0) {
        if (errno == EINTR) continue;
        fprintf(stderr, "ple_uring: io_uring_enter(issue) failed: %s\n",
                strerror(errno));
        abort();
      }
      if (r == 0) break;
    }
    batch_lk = std::move(lk);
  }

  void wait_all() {
    size_t done = 0;
    unsigned ltail = __atomic_load_n(sq_tail, __ATOMIC_RELAXED);
    while (done < b_n) {
      unsigned ch = __atomic_load_n(cq_head, __ATOMIC_ACQUIRE);
      unsigned ct = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
      if (ch == ct) {
        const unsigned pending = ltail - __atomic_load_n(sq_head, __ATOMIC_ACQUIRE);
        if ((int)syscall(__NR_io_uring_enter, fd, pending, 1,
                         IORING_ENTER_GETEVENTS, nullptr, 0) < 0 &&
            errno != EINTR) {
          fprintf(stderr, "ple_uring: io_uring_enter(wait) failed: %s\n",
                  strerror(errno));
          abort();
        }
        ch = __atomic_load_n(cq_head, __ATOMIC_ACQUIRE);
        ct = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
      }
      for (; ch != ct; ch++) {
        const io_uring_cqe* c = &cqes[ch & *cq_mask];
        if (c->res != (int)g_ple_rb) {
          const uint64_t row = c->user_data;
          if (row >= b_n) {
            fprintf(stderr, "ple_uring: completion outside active batch (row=%llu)\n",
                    (unsigned long long)row);
            abort();
          }
          fprintf(stderr, "ple_uring: read for row %llu failed: res=%d (%s); "
                          "using mapped read\n",
                  (unsigned long long)row, c->res,
                  c->res < 0 ? strerror(-c->res) : "short read");
          memcpy(b_staging + row * g_ple_rb, (const void*)(uintptr_t)b_addrs[row], g_ple_rb);
        }
        done++;
      }
      __atomic_store_n(cq_head, ch, __ATOMIC_RELEASE);
    }
    b_n = 0;
    b_addrs = nullptr;
    b_staging = nullptr;
    if (batch_lk.owns_lock()) batch_lk.unlock();
  }
};

// aggr 10-05: several rings pumped by parallel workers. One pump thread did
// all 16*P preads (16K prompt: 262K reads ≈ 276 ms on a warm page cache — the
// per-op syscall/copy cost, not the disk), while L0 on the GPU takes ~210 ms,
// so the GPU idled at the PLE join. QWENOX_PLE_RINGS (default 8, 1 = old).
static constexpr int kPleRingsMax = 16;
static PleUring g_ple_rings[kPleRingsMax];
static int g_ple_nrings = 0;
static bool g_ple_ring_tried = false;

static bool ple_uring_ready() {
  if (!getenv("QWENOX_PLE_URING")) return false;
  if (g_ple_fd < 0 || !g_ple_off_ok) return false;
  if (!g_ple_ring_tried) {
    g_ple_ring_tried = true;
    int want = 8;
    if (const char* e = getenv("QWENOX_PLE_RINGS")) want = atoi(e);
    want = std::max(1, std::min(kPleRingsMax, want));
    for (int i = 0; i < want; i++) {
      // 1024 entries covers up to 64 rows (64*16=1024) via zero-thread inline
      // issue/wait_all, eliminating per-round thread storms for concurrent
      // verify batches (P=17..48). Fall back to 256 if memlock is tight.
      if (!g_ple_rings[i].setup(1024) && !g_ple_rings[i].setup(256)) {
        if (i == 0)
          fprintf(stderr,
                  "ple_uring: io_uring_setup failed (%s); using madvise path\n",
                  strerror(g_ple_rings[0].err ? g_ple_rings[0].err : EINVAL));
        break;
      }
      g_ple_nrings = i + 1;
    }
  }
  return g_ple_nrings > 0;
}
static int ple_pump_count() { return g_ple_nrings; }
#define PLE_PUMP g_ple_rings[0]
#define PLE_PUMP_I(i) g_ple_rings[i]

#else  // _WIN32 ------------------------------------------------------------

// IOCP 批量读：与 PleUring::run 相同语义——n 行从文件偏移
// g_ple_foff + (addrs[i] - table_va) 读入 staging + i*g_ple_rb；提交失败、
// 读取失败或短读的行从 addrs[i] 指向的同一映射表同步补齐。完成等待默认
// 5 秒（QWENOX_PLE_IO_TIMEOUT_MS，0=无限）；超时先取消并排空活跃 I/O，再回退。
// 一个实例 = 一个文件句柄 + 一个 IOCP，完成包按 OVERLAPPED 地址回推槽位，
// 因此同一实例同一时刻只能有一个读批次：run() 加锁串行；issue() 也取得同一把锁，
// 并持有到 wait_all() 取完全部完成包，覆盖 OVERLAPPED 的整个生命周期。
struct PleWin {
  HANDLE fh = INVALID_HANDLE_VALUE;
  HANDLE iocp = nullptr;
  std::mutex run_mu;
  std::unique_lock<std::mutex> batch_lk;
  static constexpr size_t DEPTH = 512;
  std::string path;

  PleWin() = default;
  PleWin(const PleWin&) = delete;
  PleWin& operator=(const PleWin&) = delete;
  ~PleWin() { close(); }

  void close() {
    if (fh != INVALID_HANDLE_VALUE) CloseHandle(fh);
    if (iocp) CloseHandle(iocp);
    fh = INVALID_HANDLE_VALUE;
    iocp = nullptr;
  }

  bool ok() const { return iocp != nullptr && g_ple_off_ok; }

  // Do not subtract or dereference an untrusted completion pointer. Check its
  // address and alignment against the active OVERLAPPED array first.
  static size_t completion_slot(const OVERLAPPED* pov, const OVERLAPPED* first,
                                size_t count, DWORD got, DWORD error) {
    const uintptr_t address = reinterpret_cast<uintptr_t>(pov);
    const uintptr_t base = reinterpret_cast<uintptr_t>(first);
    if (pov && address >= base) {
      const uintptr_t offset = address - base;
      if (offset % sizeof(OVERLAPPED) == 0 && offset / sizeof(OVERLAPPED) < count)
        return static_cast<size_t>(offset / sizeof(OVERLAPPED));
    }
    fprintf(stderr,
            "ple_win: completion outside active batch (ov=%p, count=%zu, got=%lu, err=%lu)\n",
            static_cast<const void*>(pov), count, (unsigned long)got,
            (unsigned long)error);
    abort();
  }

  bool setup(const char* filename) {
    close();
    fh = CreateFileA(filename, GENERIC_READ,
                     FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                     nullptr, OPEN_EXISTING,
                     FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, nullptr);
    if (fh == INVALID_HANDLE_VALUE) return false;
    iocp = CreateIoCompletionPort(fh, nullptr, 0, 0);
    if (!iocp) {
      CloseHandle(fh);
      fh = INVALID_HANDLE_VALUE;
      return false;
    }
    path = filename;
    return true;
  }

  static void mapped_row(const uint64_t* addrs, uint8_t* staging, size_t row) {
    memcpy(staging + row * g_ple_rb, (const void*)(uintptr_t)addrs[row], g_ple_rb);
  }
  static DWORD io_timeout_ms() {
    static const DWORD ms = [] {
      const char* e = getenv("QWENOX_PLE_IO_TIMEOUT_MS");
      if (e && !strcmp(e, "0")) return (DWORD)INFINITE;
      return (DWORD)std::min(600000, std::max(100, e ? atoi(e) : 5000));
    }();
    return ms;
  }
  void cancel_one(OVERLAPPED* ov) {
    if (!CancelIoEx(fh, ov) && GetLastError() != ERROR_NOT_FOUND)
      fprintf(stderr, "ple_win: CancelIoEx failed: %lu\n", (unsigned long)GetLastError());
  }

  void run(const uint64_t* addrs, uint8_t* staging, uint64_t table_va,
           size_t n) {
    std::lock_guard<std::mutex> lk(run_mu);
    // 热行直连映射 memcpy，比 160B ReadFile+IOCP 快两个数量级（98304 行热态
    // 实测：IOCP 254-354K rows/s 且 4 线程即饱和——每条小读 ~4us 的内核 I/O
    // 路径是硬顶，加线程无用；mapped 软缺页 506K/s、工作集热后 57-84M/s，
    // 见 dev-docs/RESULT-WIN-PREFILL-FIX-20261125.md）。prefill 的 8 个泵线程
    // 各自映射读自己的分片，天然并行。按 512 行一批计时：批均值 >100us/行
    // 说明在硬缺页（冷集，Phison 需要 QD=512 的深队列才跑得出 IOPS，同步
    // 缺页页内串行），连续两批冷即把剩余行交回 IOCP。QWENOX_PLE_MAP=0 关。
    static const bool map_mode = [] {
      const char* e = getenv("QWENOX_PLE_MAP");
      return !(e && !strcmp(e, "0"));
    }();
    size_t mdone = 0;
    if (map_mode) {
      constexpr size_t MB = 512;
      int cold = 0;
      while (mdone < n) {
        const size_t m = std::min(MB, n - mdone);
        const auto t0 = std::chrono::steady_clock::now();
        for (size_t i = 0; i < m; i++) mapped_row(addrs, staging, mdone + i);
        const double us = std::chrono::duration<double, std::micro>(
                              std::chrono::steady_clock::now() - t0).count() / m;
        mdone += m;
        if (us > 100.0) {
          if (++cold >= 2) break;
        } else cold = 0;
      }
    }
    if (mdone < n)
      run_iocp(addrs + mdone, staging + mdone * g_ple_rb, table_va, n - mdone);
  }

private:
  void run_iocp(const uint64_t* addrs, uint8_t* staging, uint64_t table_va,
                size_t n) {
    // decode 每 token 只读 16 行：槽位数按需收缩，避免每 token 分配 512 槽
    const size_t depth = std::min(DEPTH, n);
    std::vector<OVERLAPPED> ovs(depth);
    std::vector<size_t> rows(depth);  // slot -> row（报错定位与映射回退）
    std::vector<char> active(depth, 0);
    // 自由槽位队列：槽位只有在自己的 completion 到达后才能复用
    // （完成顺序任意，不能用 sub%DEPTH 环形推断）。
    std::vector<size_t> free_(depth);
    for (size_t i = 0; i < depth; i++) free_[i] = depth - 1 - i;
    size_t nfree = depth;
    size_t sub = 0, done = 0;
    while (done < n) {
      while (sub < n && nfree > 0) {
        size_t slot = free_[--nfree];
        rows[slot] = sub;
        OVERLAPPED* ov = &ovs[slot];
        memset(ov, 0, sizeof(*ov));
        uint64_t off = g_ple_foff + (addrs[sub] - table_va);
        ov->Offset = (DWORD)(off & 0xffffffffu);
        ov->OffsetHigh = (DWORD)(off >> 32);
        active[slot] = 1;
        BOOL r = ReadFile(fh, staging + sub * g_ple_rb, g_ple_rb, nullptr, ov);
        const DWORD error = r ? ERROR_SUCCESS : GetLastError();
        if (!r && error != ERROR_IO_PENDING) {
          fprintf(stderr, "ple_win: ReadFile row %zu failed: %lu; using mapped read\n", sub,
                  (unsigned long)error);
          mapped_row(addrs, staging, sub);
          active[slot] = 0;
          free_[nfree++] = slot;
          sub++;
          done++;
          continue;
        }
        sub++;
      }
      if (done == n) break;
      DWORD got = 0;
      ULONG_PTR key = 0;
      OVERLAPPED* pov = nullptr;
      BOOL okr = GetQueuedCompletionStatus(iocp, &got, &key, &pov, io_timeout_ms());
      const DWORD error = okr ? ERROR_SUCCESS : GetLastError();
      if (!okr && !pov && error == WAIT_TIMEOUT) {
        fprintf(stderr, "ple_win: IO timeout after %lu ms; cancelling %zu/%zu rows\n",
                (unsigned long)io_timeout_ms(), sub - done, n);
        size_t pending = 0;
        for (size_t i = 0; i < depth; i++)
          if (active[i]) {
            pending++;
            cancel_one(&ovs[i]);
          }
        if (pending != sub - done) {
          fprintf(stderr, "ple_win: inconsistent active batch (%zu != %zu)\n", pending,
                  sub - done);
          abort();
        }
        // Rows never submitted have no kernel writer and are safe to copy now.
        for (size_t row = sub; row < n; row++) mapped_row(addrs, staging, row);
        // A cancelled ReadFile still owns its OVERLAPPED/staging until its
        // completion arrives. Drain all of them before returning to the caller.
        while (pending) {
          got = 0;
          key = 0;
          pov = nullptr;
          okr = GetQueuedCompletionStatus(iocp, &got, &key, &pov, io_timeout_ms());
          const DWORD cancel_error = okr ? ERROR_SUCCESS : GetLastError();
          if (!okr && !pov && cancel_error == WAIT_TIMEOUT) {
            fprintf(stderr, "ple_win: cancelled IO still pending; retrying cancel\n");
            for (size_t i = 0; i < depth; i++)
              if (active[i]) cancel_one(&ovs[i]);
            continue;
          }
          const size_t slot = completion_slot(pov, ovs.data(), depth, got, cancel_error);
          if (!active[slot]) {
            fprintf(stderr, "ple_win: duplicate completion for slot %zu\n", slot);
            abort();
          }
          active[slot] = 0;
          if (!okr || got != g_ple_rb) mapped_row(addrs, staging, rows[slot]);
          pending--;
        }
        done = n;
        break;
      }
      const size_t slot = completion_slot(pov, ovs.data(), depth, got, error);
      if (!active[slot]) {
        fprintf(stderr, "ple_win: duplicate completion for slot %zu\n", slot);
        abort();
      }
      active[slot] = 0;
      if (!okr || got != g_ple_rb) {
        fprintf(stderr,
                "ple_win: read completion failed (row=%zu, got=%lu, err=%lu); "
                "using mapped read\n",
                rows[slot], (unsigned long)got, (unsigned long)error);
        mapped_row(addrs, staging, rows[slot]);
      }
      free_[nfree++] = slot;
      done++;
    }
  }

public:
  // Split form of run() for one small batch (n <= DEPTH): issue() posts reads
  // now, wait_all() collects every submitted completion later. Rows that could
  // not be submitted are copied from the mapped table immediately. Same bytes
  // as run(). Lets the caller post the reads, enqueue GPU work, then wait, with
  // no helper thread (10-12: spawning threads per verify cost ~2 ms under
  // serving load). One batch in flight at a time.
  std::vector<OVERLAPPED> b_ovs;
  std::vector<char> b_active;
  size_t b_sub = 0;
  const uint64_t* b_addrs = nullptr;
  uint8_t* b_staging = nullptr;
  void issue(const uint64_t* addrs, uint8_t* staging, uint64_t table_va, size_t n) {
    std::unique_lock<std::mutex> lk(run_mu);
    b_ovs.assign(n, OVERLAPPED{});  // never reallocated while reads are pending
    b_active.assign(n, 0);
    b_sub = 0;
    b_addrs = addrs;
    b_staging = staging;
    for (size_t i = 0; i < n; i++) {
      OVERLAPPED* ov = &b_ovs[i];
      const uint64_t off = g_ple_foff + (addrs[i] - table_va);
      ov->Offset = (DWORD)(off & 0xffffffffu);
      ov->OffsetHigh = (DWORD)(off >> 32);
      BOOL r = ReadFile(fh, staging + i * g_ple_rb, g_ple_rb, nullptr, ov);
      const DWORD error = r ? ERROR_SUCCESS : GetLastError();
      if (!r && error != ERROR_IO_PENDING) {
        fprintf(stderr, "ple_win: ReadFile row %zu failed: %lu; using mapped read\n", i,
                (unsigned long)error);
        for (size_t j = i; j < n; j++) mapped_row(addrs, staging, j);
        break;
      }
      b_active[i] = 1;
      b_sub++;
    }
    batch_lk = std::move(lk);
  }
  void wait_all() {
    size_t done = 0;
    while (done < b_sub) {
      DWORD got = 0;
      ULONG_PTR key = 0;
      OVERLAPPED* pov = nullptr;
      BOOL okr = GetQueuedCompletionStatus(iocp, &got, &key, &pov, io_timeout_ms());
      const DWORD error = okr ? ERROR_SUCCESS : GetLastError();
      if (!okr && !pov && error == WAIT_TIMEOUT) {
        fprintf(stderr, "ple_win: split IO timeout after %lu ms; cancelling %zu rows\n",
                (unsigned long)io_timeout_ms(), b_sub - done);
        for (size_t i = 0; i < b_sub; i++)
          if (b_active[i]) cancel_one(&b_ovs[i]);
        continue;
      }
      const size_t slot = completion_slot(pov, b_ovs.data(), b_sub, got, error);
      if (!b_active[slot]) {
        fprintf(stderr, "ple_win: duplicate split completion for slot %zu\n", slot);
        abort();
      }
      b_active[slot] = 0;
      if (!okr || got != g_ple_rb) {
        fprintf(stderr, "ple_win: read completion failed (row=%zu, got=%lu, err=%lu); "
                        "using mapped read\n",
                slot, (unsigned long)got, (unsigned long)error);
        mapped_row(b_addrs, b_staging, slot);
      }
      done++;
    }
    b_active.clear();
    b_sub = 0;
    b_addrs = nullptr;
    b_staging = nullptr;
    if (batch_lk.owns_lock()) batch_lk.unlock();
  }
};

// 读取器，各自独立的句柄与 IOCP：
//   g_ple_win    同步小批量（decode 每 token 16 行、NOSORT 调试路径），绑定槽的线程调用；
//   g_ple_win_fls PLE flight（prefill gather：pump 线程 run / 小批 issue+wait_all）。
// flight 会在 chunk 结束时发起、在后台线程跑到下一个 chunk 的 L0，期间 GPU 可能已
// 交给另一个槽做 decode。两者共用一个 IOCP 时会互相取走对方的完成包（槽位按
// OVERLAPPED 地址回推，取错即越界写堆 / 栈上 OVERLAPPED 被提前释放），并发服务下
// 进程 0xC0000005。flight 同一时刻只有一个（新 flight 前必先 join 旧的），故
// flight 实例集合天然独占；集合内每个实例只被一个 pump 线程使用（run() 还有
// run_mu 兜底）。
// A2：flight 实例数 = QWENOX_PLE_RINGS（默认 8，对齐 Linux io_uring 多环）。
// 单实例单泵实测只有 ~23K IOPS（90B 随机读 47.7 GiB 表，page cache 装不下），
// 多实例多线程把完成循环的 syscall 开销也并行掉。
static constexpr int kPleWinFlMax = 16;
static PleWin g_ple_win;
static PleWin g_ple_win_fls[kPleWinFlMax];
static int g_ple_win_nfl = 0;

static void ple_uring_open(const char* path) {
  // 名字沿用 Linux 版本；Windows 下建立 IOCP 句柄
  g_ple_win_nfl = 0;
  if (!g_ple_win.setup(path)) return;
  int want = 8;
  if (const char* e = getenv("QWENOX_PLE_RINGS"))
    want = std::max(1, std::min(kPleWinFlMax, atoi(e)));
  for (int i = 0; i < want; i++) {
    if (!g_ple_win_fls[i].setup(path)) break;
    g_ple_win_nfl = i + 1;
  }
}

static bool ple_uring_ready() { return g_ple_win.ok() && g_ple_win_nfl > 0; }
static int ple_pump_count() { return g_ple_win_nfl; }
#define PLE_PUMP g_ple_win_fls[0]
#define PLE_PUMP_I(i) g_ple_win_fls[i]

struct PleWinPrefetch {
  struct Buffer {
    uint8_t* host = nullptr;
    uint8_t* device = nullptr;
    hipEvent_t consumed = nullptr;
    bool used = false;
  };
  PleWin reader;
  std::array<Buffer, 2> buffers;
  std::unique_ptr<ple_prefetch::Queue> queue;
  size_t slot = 0;
  int offset = 0, count = 0, next_count = 0;

  ~PleWinPrefetch() {
    queue.reset();
    for (auto& buffer : buffers) {
      if (buffer.used) CK(hipEventSynchronize(buffer.consumed));
      if (buffer.consumed) CK(hipEventDestroy(buffer.consumed));
      if (buffer.host) CK(hipHostFree(buffer.host));
    }
  }

  bool setup(int capacity, const std::vector<int64_t>& history,
             const std::vector<int>& tokens, ple_prefetch::Hash hash) {
    if (!reader.setup(g_ple_win.path.c_str())) return false;
    for (auto& buffer : buffers) {
      CK(hipHostMalloc((void**)&buffer.host,
                       (size_t)capacity * 16 * hash.row_bytes,
                       hipHostMallocDefault));
      CK(hipHostGetDevicePointer((void**)&buffer.device, buffer.host, 0));
      CK(hipEventCreateWithFlags(&buffer.consumed, hipEventDisableTiming));
    }
    queue = std::make_unique<ple_prefetch::Queue>(
        history, tokens, hash,
        std::array<uint8_t*, 2>{buffers[0].host, buffers[1].host},
        [this, hash](const uint64_t* addrs, uint8_t* staging, size_t rows) {
          reader.run(addrs, staging, hash.table, rows);
        },
        [this](size_t buffer_index) {
          Buffer& buffer = buffers[buffer_index];
          if (buffer.used) CK(hipEventSynchronize(buffer.consumed));
        });
    fprintf(stderr, "ple_prefetch: enabled (2 x %.1f MiB pinned staging)\n",
            (double)capacity * 16 * hash.row_bytes / (1024 * 1024));
    return true;
  }

  void select(int chunk_offset, int chunk_count, int following_count) {
    if (chunk_offset != 0) slot = 1 - slot;
    offset = chunk_offset;
    count = chunk_count;
    next_count = following_count;
  }

  void start_current() {
    if (!queue->pending(slot)) queue->start(slot, offset, count);
  }

  ple_prefetch::Queue::Timing wait() { return queue->wait(slot, offset, count); }

  void mark_consumed(hipStream_t stream) {
    CK(hipEventRecord(buffers[slot].consumed, stream));
    buffers[slot].used = true;
  }

  void start_next() {
    if (next_count > 0) queue->start(1 - slot, offset + count, next_count);
  }
};

#endif  // _WIN32

struct PleWinPrefetch;

constexpr int INDEX_BATCH = 1024;

#ifndef QWENOX_ENGINE_KERNELS_H
__device__ __forceinline__ int qsa_index_tokens() { return g_index_budget_d * 4; }
__device__ __forceinline__ int qsa_index_first() { return qsa_index_tokens() + 3; }
#endif  // QWENOX_ENGINE_KERNELS_H

#ifndef QWENOX_ENGINE_KERNELS_H
__device__ __forceinline__ int qsa_source_pos(int slot, int visible,
                                              const int* blocks) {
  const int tokens = qsa_index_tokens();
  if (!blocks || visible < tokens + 4) return slot;
  return slot < tokens ? 4 * blocks[slot / 4] + slot % 4
                       : (visible / 4) * 4 + slot - tokens;
}
#endif  // QWENOX_ENGINE_KERNELS_H

// ---- Paged QSA KV (memory model Phase A) ----
// The trunk's QSA K/V rows and pooled indexer keys live in per-layer page
// pools; a page holds KV_PAGE consecutive logical tokens (= KV_PAGE/4 indexer
// blocks) and every layer uses the same physical page id for a given logical
// page. ptab[logical page] = physical page. ptab == nullptr is the legacy
// contiguous layout (identity), so every kernel below keeps its old addressing
// bit-for-bit when paging is off. Only addresses change, never values or
// accumulation order, so paged runs are bitwise identical to contiguous ones.
#ifndef QWENOX_ENGINE_KERNELS_H
constexpr int KV_PAGE_SHIFT = 8;
constexpr int KV_PAGE = 1 << KV_PAGE_SHIFT;          // 256 tokens
constexpr int KV_PAGE_BLOCKS = KV_PAGE / 4;          // 64 indexer blocks
constexpr int KV_PAGE_BLOCK_SHIFT = KV_PAGE_SHIFT - 2;
__device__ __forceinline__ int kv_row(const int* __restrict__ ptab, int t) {
  return ptab ? (ptab[t >> KV_PAGE_SHIFT] << KV_PAGE_SHIFT) | (t & (KV_PAGE - 1))
              : t;
}
__device__ __forceinline__ int ik_blk(const int* __restrict__ ptab, int b) {
  return ptab ? (ptab[b >> KV_PAGE_BLOCK_SHIFT] << KV_PAGE_BLOCK_SHIFT) |
                    (b & (KV_PAGE_BLOCKS - 1))
              : b;
}
#endif  // QWENOX_ENGINE_KERNELS_H

// ---- A2: host-side page allocator + per-sequence page table ----
// KvPagePool hands out physical pages [0, npages). Physical page `npages` is
// the GUARD page: every unmapped logical page points at it, it is never
// allocated and it stays zero, so a stray read sees finite data and a stray
// write is detectable (GpuModel::kv_guard_dirty). Refcounts are 0/1 while
// there is one live sequence (A2); A3 shares pages between the live sequence
// and RAM checkpoints (ref > 1).
//   order 1: lowest free page first -> a fresh sequence maps identity-like,
//            long physically contiguous runs (production order).
//   order 2: self-test -> scrambled initial order and FIFO reuse, so logical
//            pages land on non-monotonic physical pages and consecutive
//            sequences reuse pages that still hold the previous sequence's
//            data. Output must stay bitwise identical to order 1 / unpaged.
struct KvPagePool {
  int npages = 0, order = 1;
  std::deque<int> free_;
  std::vector<uint16_t> ref;
  void init(int n, int ord) {
    npages = n;
    order = ord;
    free_.clear();
    ref.assign((size_t)n, 0);
    if (ord == 2) {
      // p_i = (i * s + n / 3) mod n with gcd(s, n) == 1 -> a permutation
      int s = n / 2 + n / 8 + 1;
      auto gcd = [](int a, int b) { while (b) { int t = a % b; a = b; b = t; } return a; };
      while (n > 1 && gcd(s, n) != 1) s++;
      for (int i = 0; i < n; i++)
        free_.push_back((int)(((long long)i * s + n / 3) % n));
    } else {
      for (int i = 0; i < n; i++) free_.push_back(i);
    }
  }
  int guard() const { return npages; }
  int nfree() const { return (int)free_.size(); }
  int alloc() {  // -1 when exhausted
    if (free_.empty()) return -1;
    const int p = free_.front();
    free_.pop_front();
    ref[(size_t)p] = 1;
    return p;
  }
  void addref(int p) {
    if (p < 0 || p >= npages || ref[(size_t)p] == 0 || ref[(size_t)p] == 0xffff) {
      fprintf(stderr, "[kvpage] FATAL: addref(%d) on a free/invalid page\n", p);
      abort();
    }
    ref[(size_t)p]++;
  }
  // Drop one reference; true when the page went back to the free list.
  bool unref(int p) {
    if (p < 0 || p >= npages || ref[(size_t)p] == 0) {
      fprintf(stderr, "[kvpage] FATAL: unref(%d) on a free/invalid page\n", p);
      abort();
    }
    if (--ref[(size_t)p]) return false;
    if (order == 2)
      free_.push_back(p);
    else
      free_.insert(std::lower_bound(free_.begin(), free_.end(), p), p);
    return true;
  }
};

// One sequence's logical -> physical page table. Mapped logical pages are
// always a prefix [0, mapped); tab[lp] == guard for lp >= mapped. Writes only
// ever happen at rows >= the live pos, so growing / shrinking the tail is all
// a single sequence needs.
struct KvSeqTable {
  std::vector<int> tab;
  int mapped = 0;
  // True while tab[i] == i for every mapped page: the physical layout is the
  // legacy contiguous one, so kernels may use their ptab==nullptr fast path.
  // Cleared by any non-identity allocation / COW, recomputed on adopt.
  bool identity = true;
  void init(int lpages, int guard) {
    tab.assign((size_t)lpages, guard);
    mapped = 0;
    identity = true;
  }
  int rows() const { return mapped * KV_PAGE; }
  // Additional physical pages needed to write [start, end): unmapped tail
  // pages plus a private replacement for every shared page in the range.
  int prepare_need(const KvPagePool& pool, int start, int end) const {
    const int last = (end + KV_PAGE - 1) / KV_PAGE;
    int need = std::max(0, last - mapped);
    for (int lp = std::max(0, start) / KV_PAGE; lp < std::min(last, mapped); lp++)
      if (pool.ref[(size_t)tab[(size_t)lp]] > 1) need++;
    return need;
  }
  // Back rows [0, end). false: end beyond the table or pool exhausted (pages
  // mapped so far stay mapped; a later trim releases them).
  bool reserve(KvPagePool& pool, int end) {
    const int need = (end + KV_PAGE - 1) / KV_PAGE;
    if (need > (int)tab.size()) return false;
    while (mapped < need) {
      const int p = pool.alloc();
      if (p < 0) return false;
      if (p != mapped) identity = false;
      tab[(size_t)mapped++] = p;
    }
    return true;
  }
  // Keep only the pages holding rows < pos; returns the number unmapped.
  int trim(KvPagePool& pool, int pos) {
    const int keep = std::max(0, (pos + KV_PAGE - 1) / KV_PAGE);
    int n = 0;
    while (mapped > keep) {
      pool.unref(tab[(size_t)--mapped]);
      tab[(size_t)mapped] = pool.guard();
      n++;
    }
    if (mapped == 0) identity = true;  // empty: the next alloc re-validates
    return n;
  }
  // A3: take a reference on the pages holding rows [0, pos) (a checkpoint).
  std::vector<int> pin(KvPagePool& pool, int pos) const {
    const int n = std::min(mapped, std::max(0, (pos + KV_PAGE - 1) / KV_PAGE));
    std::vector<int> v(tab.begin(), tab.begin() + n);
    for (int p : v) pool.addref(p);
    return v;
  }
  static void unpin(KvPagePool& pool, const std::vector<int>& pages) {
    for (size_t i = pages.size(); i-- > 0;) pool.unref(pages[i]);
  }
  // A3: map exactly `pages` (a pinned checkpoint prefix). The new references
  // are taken before the old mapping drops, so shared pages never hit the
  // free list in between.
  void adopt(KvPagePool& pool, const std::vector<int>& pages) {
    for (int p : pages) pool.addref(p);
    trim(pool, 0);
    for (size_t i = 0; i < pages.size(); i++) tab[i] = pages[i];
    mapped = (int)pages.size();
    identity = true;
    for (size_t i = 0; i < pages.size(); i++)
      if (pages[i] != (int)i) {
        identity = false;
        break;
      }
  }
  // A3 copy-on-write: logical page lp now maps fresh page p (already holding a
  // copy); the shared original loses the live reference.
  void replace(KvPagePool& pool, int lp, int p) {
    const int old = tab[(size_t)lp];
    tab[(size_t)lp] = p;
    identity = false;  // a fresh page is never the identity target
    pool.unref(old);
  }
};

// A3: physical pool size in pages. Default: one full-length sequence — pinned
// RAM checkpoints share it and are LRU-evicted when the live sequence needs
// pages. QWENOX_KV_POOL_TOKENS=<n> enlarges it (never below one sequence).
static inline int kv_pool_pages_for(int maxctx) {
  const long long lp = (maxctx + KV_PAGE - 1) / KV_PAGE;
  const char* v = getenv("QWENOX_KV_POOL_TOKENS");
  const long long t = v ? atoll(v) : 0;
  return (int)std::max(lp, (t + KV_PAGE - 1) / KV_PAGE);
}

// KV cache element access: FP32 caches load directly; BF16 caches expand to
// fp32 in registers (LDS staging and arithmetic stay fp32 either way).
#ifndef QWENOX_ENGINE_KERNELS_H
__device__ __forceinline__ float kv_ld1(const float* __restrict__ p) { return *p; }
__device__ __forceinline__ float kv_ld1(const __half* __restrict__ p) {
  return __half2float(*p);
}
__device__ __forceinline__ float kv_ld1(const uint16_t* __restrict__ p) {
  uint32_t u = (uint32_t)*p << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}
__device__ __forceinline__ float4 kv_ld4(const float* __restrict__ p) {
  return *(const float4*)p;
}
__device__ __forceinline__ float4 kv_ld4(const __half* __restrict__ p) {
  const uint2 bits = *(const uint2*)p;
  return make_float4(__half2float(__ushort_as_half((uint16_t)bits.x)),
                     __half2float(__ushort_as_half((uint16_t)(bits.x >> 16))),
                     __half2float(__ushort_as_half((uint16_t)bits.y)),
                     __half2float(__ushort_as_half((uint16_t)(bits.y >> 16))));
}
__device__ __forceinline__ float4 kv_ld4(const uint16_t* __restrict__ p) {
  uint2 pk = *(const uint2*)p;  // 4 bf16, little-endian pairs
  uint32_t x0 = pk.x << 16, x1 = pk.x & 0xffff0000u;
  uint32_t x2 = pk.y << 16, x3 = pk.y & 0xffff0000u;
  float4 v;
  memcpy(&v.x, &x0, 4);
  memcpy(&v.y, &x1, 4);
  memcpy(&v.z, &x2, 4);
  memcpy(&v.w, &x3, 4);
  return v;
}

// Logical element view of packed Q8 blocks. Pointer arithmetic in the
// attention kernels stays in elements; scale bytes are never treated as KV.
struct KvQ8View {
  const KvQ8Block* blocks;
  size_t offset;
  __device__ __forceinline__ KvQ8View operator+(size_t n) const {
    return {blocks, offset + n};
  }
};
__device__ __host__ __forceinline__ uint8_t f32_to_e2m1_rn(float x, float scale) {
  if (scale == 0.f) return 0u;
  uint32_t ux;
  memcpy(&ux, &x, 4);
  const float u = fabsf(x) / scale;
  const int c = (u > 0.25f) + (u >= 0.75f) + (u > 1.25f) + (u >= 1.75f) +
                (u > 2.50f) + (u >= 3.50f) + (u > 5.00f);
  return (uint8_t)(c | ((c != 0 && (ux >> 31)) ? 8 : 0));
}
__device__ __host__ __forceinline__ float e2m1_decode(uint8_t nib, float s_half) {
  const uint32_t mag = (0xC8643210u >> ((nib & 7u) << 2)) & 0xFu;
  float v = (float)mag;
  uint32_t u;
  memcpy(&u, &v, 4);
  u |= (uint32_t)(nib & 8u) << 28;
  memcpy(&v, &u, 4);
  return v * s_half;
}
struct KvNvfp4View {
  const KvNvfp4Block* blocks;
  size_t offset;
  __device__ __forceinline__ KvNvfp4View operator+(size_t n) const {
    return {blocks, offset + n};
  }
};
template <class T>
__device__ __forceinline__ const T* kv_view(const T* p) { return p; }
__device__ __forceinline__ KvQ8View kv_view(const KvQ8Block* p) { return {p, 0}; }
__device__ __forceinline__ KvNvfp4View kv_view(const KvNvfp4Block* p) { return {p, 0}; }
__device__ __forceinline__ float kv_ld1(KvQ8View p) {
  const KvQ8Block& b = p.blocks[p.offset / 32];
  return (float)b.q[p.offset % 32] * __half2float(b.scale);
}
__device__ __forceinline__ float4 kv_ld4(KvQ8View p) {
  // All callers use 4-aligned offsets, so the vector stays in one group.
  const KvQ8Block& b = p.blocks[p.offset / 32];
  const int i = p.offset % 32;
  const float s = __half2float(b.scale);
  return make_float4((float)b.q[i] * s, (float)b.q[i+1] * s,
                     (float)b.q[i+2] * s, (float)b.q[i+3] * s);
}
__device__ __forceinline__ float kv_ld1(KvNvfp4View p) {
  const KvNvfp4Block& b = p.blocks[p.offset >> 4];
  const int i = (int)(p.offset & 15u);
  const uint8_t byte = b.q[i >> 1];
  const uint8_t nib = (i & 1) ? (byte >> 4) : (byte & 0xFu);
  return e2m1_decode(nib, 0.5f * __half2float(b.scale));
}
__device__ __forceinline__ float4 kv_ld4(KvNvfp4View p) {
  const KvNvfp4Block& b = p.blocks[p.offset >> 4];
  const int i = (int)(p.offset & 15u);
  const uint16_t pk = *reinterpret_cast<const uint16_t*>(&b.q[i >> 1]);
  const float sh = 0.5f * __half2float(b.scale);
  return make_float4(e2m1_decode((uint8_t)(pk & 0xFu), sh),
                     e2m1_decode((uint8_t)((pk >> 4) & 0xFu), sh),
                     e2m1_decode((uint8_t)((pk >> 8) & 0xFu), sh),
                     e2m1_decode((uint8_t)((pk >> 12) & 0xFu), sh));
}
#endif  // QWENOX_ENGINE_KERNELS_H
#endif  // QWENOX_INDEX_PLE_KERNELS_ONLY

#if !defined(QWENOX_SPLIT_TU) || defined(QWENOX_INDEX_PLE_KERNELS_ONLY)
// Indexer Q and pooled K use the same 64 rotary dimensions as main attention.
// cs_tab (the k_rope_cs per-token cos/sin table, indexed by position-tab_base)
// replaces the inline fp64 cos/sin when the position is covered; values are
// bit-identical (same libm, same argument expression via g_rope_tab). The
// inline path remains for decode/MTP and for a pool block straddling the
// table's left edge (position < tab_base).
__device__ void index_norm_rope(float value, const float* weight, float* out,
                                int position, float eps, double theta,
                                const float2* cs_tab = nullptr, int tab_base = 0,
                                uint16_t* out16 = nullptr,
                                int8_t* out8 = nullptr, float* out_scale = nullptr) {
  __shared__ float values[128], sums[128];
  int d = threadIdx.x;
  sums[d] = value * value;
  __syncthreads();
  for (int s = 64; s; s >>= 1) {
    if (d < s) sums[d] += sums[d + s];
    __syncthreads();
  }
  values[d] = value * rsqrtf(sums[0] / 128.f + eps) * (1.f + weight[d]);
  __syncthreads();
  float v = values[d];
  if (d < 64) {
    int i = d % 32;
    int ti = position - tab_base;
    float cs, sn;
    if (cs_tab && ti >= 0) {
      float2 c = cs_tab[ti * 32 + i];
      cs = c.x, sn = c.y;
    } else {
      double angle = position * g_rope_tab[i];
      cs = (float)cos(angle), sn = (float)sin(angle);
    }
    v = d < 32 ? values[d] * cs - values[d + 32] * sn
                : values[d] * cs + values[d - 32] * sn;
  }
  if (out) out[d] = v;
  if (out16) out16[d] = __half_as_ushort(__float2half_rn(v));  // C1 f16 twin (RNE)
  if (out8) {
    // Symmetric per-128-dim INT8 (q8_128): warp max -> 4-warp max in dead sums[0..3].
    float a = fabsf(v);
#pragma unroll
    for (int s = 16; s > 0; s >>= 1)
      a = fmaxf(a, __shfl_xor_sync(~0ull, a, s));
    if ((d & 31) == 0) sums[d >> 5] = a;
    __syncthreads();
    const float amax = fmaxf(fmaxf(sums[0], sums[1]), fmaxf(sums[2], sums[3]));
    const float sc = amax == 0.f ? 0.f : fmaxf(amax / 127.f, 1e-30f);
    const int q = sc == 0.f ? 0 : max(-127, min(127, __float2int_rn(v / sc)));
    out8[d] = (int8_t)q;
    if (d == 0 && out_scale) *out_scale = sc;
  }
  (void)theta;
}

__global__ void k_index_q(const float* proj, const float* norm, float* queries,
                           int P, float eps, double theta, const int* pos = nullptr,
                           int base = 0, const float2* cs_tab = nullptr,
                           const int* __restrict__ d_rdelta = nullptr,
                           const int* __restrict__ d_vb = nullptr,
                           uint16_t* queries16 = nullptr,
                           int8_t* queries8 = nullptr, float* queries_s = nullptr) {
  int t = blockIdx.x, h = blockIdx.y;
  if (d_vb) base = *d_vb;  // P3-A: device-mirrored base (graph-replayable)
  // d_rdelta (M-RoPE decode): rope angle position += request rope_delta.
  // Only passed by decode callers (cs_tab == nullptr there); the prefill
  // cs_tab path must keep position-base == batch-local row.
  int position = pos ? *pos : base + t;
  if (d_rdelta) position += *d_rdelta;
  const size_t qoff = (size_t)t * 512 + h * 128;
  index_norm_rope(proj[(size_t)t * 640 + h * 128 + threadIdx.x], norm,
                  queries ? queries + qoff : nullptr, position, eps,
                  theta, cs_tab, base,
                  queries16 ? queries16 + qoff : nullptr,
                  queries8 ? queries8 + qoff : nullptr,
                  queries_s ? queries_s + (size_t)t * 4 + h : nullptr);
}

// Pooled indexer keys: absolute 4-token blocks. base = absolute position of
// batch row 0; a block straddling the left edge (base % 4 != 0) reads its
// history rows from the raw ring (same values the decode path's
// k_index_append would see, summed in the same order -> bitwise identical).
__global__ void k_index_pool(const float* proj, const float* norm, float* keys,
                              float eps, double theta, int base = 0,
                              const float* ring = nullptr,
                              const float2* cs_tab = nullptr,
                              const int* __restrict__ ptab = nullptr,
                              const int* __restrict__ d_vb = nullptr,
                              uint16_t* keys16 = nullptr, int P_lim = 0,
                              int8_t* keys8 = nullptr, float* keys_s = nullptr) {
  if (d_vb) base = *d_vb;  // P3-A: device-mirrored base (graph-replayable)
  int b = blockIdx.x + (base / 4), d = threadIdx.x;  // absolute block id
  if (P_lim > 0 && b >= (base + P_lim) / 4) return;
  float v = 0.f;
  for (int j = 0; j < 4; j++) {
    int lt = b * 4 + j - base;  // batch-local row; < 0 -> history
    v += lt >= 0 ? proj[(size_t)lt * 640 + 512 + d]
                 : ring[(size_t)((b * 4 + j) % 4) * 128 + d];
  }
  const size_t pb = (size_t)ik_blk(ptab, b);
  const size_t blk = pb * 128;
  index_norm_rope(v * 0.25f, norm, keys ? keys + blk : nullptr, b * 4,
                  eps, theta, cs_tab, base, keys16 ? keys16 + blk : nullptr,
                  keys8 ? keys8 + blk : nullptr, keys_s ? keys_s + pb : nullptr);
}

__global__ void k_index_ring(const float* proj, float* ring, int P, int base = 0,
                             const int* __restrict__ d_vb = nullptr) {
  if (d_vb) base = *d_vb;  // P3-A: device-mirrored base (graph-replayable)
  int t = max(0, P - 4) + (int)blockIdx.x;
  if (t < P)
    ring[((base + t) % 4) * 128 + threadIdx.x] = proj[(size_t)t * 640 + 512 + threadIdx.x];
}

// Batched-verify multi-segment indexer pool and ring update (bit-exact with
// per-segment k_index_pool + k_index_ring).
__global__ void k_index_pool_vseg(const float* proj, const float* norm, float* keys,
                                  float eps, double theta, const float2* cs_tab,
                                  IdxVSegs sg, uint16_t* keys16 = nullptr,
                                  int8_t* keys8 = nullptr, float* keys_s = nullptr) {
  const int s = (int)blockIdx.y;
  if (s >= sg.n) return;
  const IdxVSeg& g = sg.s[s];
  const int b = (int)blockIdx.x + g.b0;
  if (b >= g.nb) return;
  const int d = threadIdx.x;
  const float* pseg = proj + (size_t)g.r0 * 640;
  float v = 0.f;
  for (int j = 0; j < 4; j++) {
    int lt = b * 4 + j - g.base;
    v += lt >= 0 ? pseg[(size_t)lt * 640 + 512 + d]
                 : g.ring[(size_t)((b * 4 + j) % 4) * 128 + d];
  }
  const size_t pb = (size_t)ik_blk(g.ptab, b);
  const size_t blk = pb * 128;
  index_norm_rope(v * 0.25f, norm, keys ? keys + blk : nullptr, b * 4,
                  eps, theta, cs_tab ? cs_tab + (size_t)g.r0 * 32 : nullptr, g.base,
                  keys16 ? keys16 + blk : nullptr,
                  keys8 ? keys8 + blk : nullptr, keys_s ? keys_s + pb : nullptr);
}

__global__ void k_index_ring_vseg(const float* proj, IdxVSegs sg) {
  const int s = (int)blockIdx.y;
  if (s >= sg.n) return;
  const IdxVSeg& g = sg.s[s];
  const int t = max(0, g.P - 4) + (int)blockIdx.x;
  if (t < g.P)
    g.ring[((g.base + t) % 4) * 128 + threadIdx.x] =
        proj[(size_t)(g.r0 + t) * 640 + 512 + threadIdx.x];
}

__global__ void k_index_append(const float* proj, const float* norm, float* ring,
                                float* keys, const int* pos, float eps, double theta,
                                const int* __restrict__ d_rdelta = nullptr,
                                const int* __restrict__ ptab = nullptr,
                                uint16_t* keys16 = nullptr,
                                int8_t* keys8 = nullptr, float* keys_s = nullptr) {
  int t = *pos, d = threadIdx.x;
  ring[(t % 4) * 128 + d] = proj[512 + d];
  __syncthreads();
  if (t % 4 != 3) return;
  float v = 0.f;
  for (int j = 0; j < 4; j++) v += ring[j * 128 + d];
  // d_rdelta (M-RoPE decode): pooled key's rope position is its first token's
  // cache position + request rope_delta (zero for text-only).
  int position = t - 3 + (d_rdelta ? *d_rdelta : 0);
  const size_t pb = (size_t)ik_blk(ptab, t / 4);
  const size_t blk = pb * 128;
  index_norm_rope(v * 0.25f, norm, keys ? keys + blk : nullptr,
                  position, eps, theta, nullptr, 0,
                  keys16 ? keys16 + blk : nullptr,
                  keys8 ? keys8 + blk : nullptr,
                  keys_s ? keys_s + pb : nullptr);
}

// Fused P=1 decode indexer Q (blocks 0..3) + pooled key append (block 4).
// ceil_probe 版：单 inorm 基址（q 用 inorm[0..128)，k 用 inorm[128..256)）。
__global__ void k_index_qa_p1(const float* __restrict__ proj,
                              const float* __restrict__ inorm,
                              float* __restrict__ queries,
                              float* __restrict__ ring,
                              float* __restrict__ keys,
                              const int* __restrict__ pos,
                              float eps, double theta,
                              const int* __restrict__ d_rdelta = nullptr,
                              const int* __restrict__ ptab = nullptr,
                              uint16_t* __restrict__ keys16 = nullptr,
                              int8_t* __restrict__ queries8 = nullptr,
                              float* __restrict__ queries_s = nullptr,
                              int8_t* __restrict__ keys8 = nullptr,
                              float* __restrict__ keys_s = nullptr) {
  const int t = *pos;
  if (blockIdx.x < 4) {
    const int h = blockIdx.x;
    int position = t + (d_rdelta ? *d_rdelta : 0);
    index_norm_rope(proj[h * 128 + threadIdx.x], inorm,
                    queries ? queries + h * 128 : nullptr,
                    position, eps, theta, nullptr, 0, nullptr,
                    queries8 ? queries8 + h * 128 : nullptr,
                    queries_s ? queries_s + h : nullptr);
    return;
  }
  const int d = threadIdx.x;
  ring[(t % 4) * 128 + d] = proj[512 + d];
  __syncthreads();
  if (t % 4 != 3) return;
  float v = 0.f;
  for (int j = 0; j < 4; j++) v += ring[j * 128 + d];
  int position = t - 3 + (d_rdelta ? *d_rdelta : 0);
  const size_t pb = (size_t)ik_blk(ptab, t / 4);
  const size_t blk = pb * 128;
  index_norm_rope(v * 0.25f, inorm + 128, keys ? keys + blk : nullptr,
                  position, eps, theta, nullptr, 0,
                  keys16 ? keys16 + blk : nullptr,
                  keys8 ? keys8 + blk : nullptr,
                  keys_s ? keys_s + pb : nullptr);
}

// Persistent grid-stride P=1 indexer score kernel: stages queries[512] in LDS,
// loads each pooled key block ONCE (instead of 4x), and writes combined ReLU scores.
__global__ __launch_bounds__(256) void k_index_scores_p1(
    const float* __restrict__ queries, const float* __restrict__ keys,
    float* __restrict__ scores, const int* __restrict__ pos,
    const int* __restrict__ ptab = nullptr) {
  const int t = *pos;
  if (t < qsa_index_first()) return;
  __shared__ float sq[512];
  for (int i = threadIdx.x; i < 512; i += 256) sq[i] = queries[i];
  __syncthreads();
  const int n = (t + 1) / 4;
  const int lane = threadIdx.x % warpSize;
  const int w = threadIdx.x / warpSize;
  const int gw0 = blockIdx.x * (256 / warpSize) + w;
  const int gstride = gridDim.x * (256 / warpSize);
  for (int b = gw0; b < n; b += gstride) {
    const float* kb = keys + (size_t)ik_blk(ptab, b) * 128;
    const float k0 = kb[lane];
    const float k1 = kb[lane + 32];
    const float k2 = kb[lane + 64];
    const float k3 = kb[lane + 96];
    float cs = 0.f;
#pragma unroll
    for (int h = 0; h < 4; h++) {
      const float* qh = sq + h * 128;
      float sum = 0.f;
      sum += qh[lane] * k0;
      sum += qh[lane + 32] * k1;
      sum += qh[lane + 64] * k2;
      sum += qh[lane + 96] * k3;
#pragma unroll
      for (int s = warpSize / 2; s > 0; s >>= 1)
        sum += __shfl_down_sync(~0ull, sum, s);
      if (!lane) cs += fmaxf(0.f, sum);
    }
    if (!lane) scores[b] = cs * 0.08838834764831845f;
  }
}

// Persistent grid-stride small-P verify indexer score kernel (single-graph verify):
// stages P*512 queries in LDS, reads each paged key block once via ptab (skipping
// k_ik_gather), and writes combined ReLU scores with fixed stride = index_blocks.
// Same per-(query, head, key) dot-product math as k_index_scores_p1 (row-invariant).
template <int MaxP = 8>
__global__ __launch_bounds__(256) void k_index_scores_vg(
    const float* __restrict__ queries, const float* __restrict__ keys,
    float* __restrict__ scores, int score_stride, int P, int base,
    const int* __restrict__ d_vb = nullptr,
    const int* __restrict__ ptab = nullptr) {
  if (d_vb) base = *d_vb;
  const int n = (base + P) / 4;
  __shared__ float sq[MaxP * 512];
  const int qtot = P * 512;
  for (int i = threadIdx.x; i < qtot; i += 256) sq[i] = queries[i];
  __syncthreads();
  const int lane = threadIdx.x % warpSize;
  const int w = threadIdx.x / warpSize;
  const int gw0 = blockIdx.x * (256 / warpSize) + w;
  const int gstride = gridDim.x * (256 / warpSize);
  for (int b = gw0; b < n; b += gstride) {
    const float* kb = keys + (size_t)ik_blk(ptab, b) * 128;
    const float k0 = kb[lane];
    const float k1 = kb[lane + 32];
    const float k2 = kb[lane + 64];
    const float k3 = kb[lane + 96];
    for (int q = 0; q < P; q++) {
      float cs = 0.f;
#pragma unroll
      for (int h = 0; h < 4; h++) {
        const float* qh = sq + (q * 4 + h) * 128;
        float sum = 0.f;
        sum += qh[lane] * k0;
        sum += qh[lane + 32] * k1;
        sum += qh[lane + 64] * k2;
        sum += qh[lane + 96] * k3;
#pragma unroll
        for (int s = warpSize / 2; s > 0; s >>= 1)
          sum += __shfl_down_sync(~0ull, sum, s);
        if (!lane) cs += fmaxf(0.f, sum);
      }
      if (!lane) scores[(size_t)q * score_stride + b] = cs * 0.08838834764831845f;
    }
  }
}

__global__ void k_index_scores(const float* queries, const float* keys, float* scores,
                                int stride, const int* pos,
                                const int* __restrict__ ptab = nullptr) {
  int b = blockIdx.x * (blockDim.x / warpSize) + threadIdx.x / warpSize;
  int lane = threadIdx.x % warpSize;
  if (*pos < qsa_index_first() || b >= (*pos + 1) / 4) return;
  const float* kb = keys + (size_t)ik_blk(ptab, b) * 128;
  for (int h = 0; h < 4; h++) {
    float sum = 0.f;
    for (int d = lane; d < 128; d += warpSize)
      sum += queries[h * 128 + d] * kb[d];
    for (int s = warpSize / 2; s; s >>= 1) sum += __shfl_down_sync(~0ull, sum, s);
    if (!lane) scores[h * stride + b] = sum;
  }
}

// Persistent grid-stride P=1 q8_128 indexer score kernel (gfx1151 8-lane uint4 sudot4):
// 1 wave32 processes one 16-block tmax group (always inside one physical KV_PAGE_BLOCKS=64
// page) as 4 iterations of 4 blocks; each lane loads 16B (uint4) = 16 int8s -> 4 sudot4
// per head and only 3 shfl_xor steps, plus optional tmax16[g] emission at zero read cost.
__global__ __launch_bounds__(256) void k_index_scores_p1_q8(
    const int8_t* __restrict__ q8, const float* __restrict__ qs,
    const int8_t* __restrict__ k8, const float* __restrict__ ks,
    float* __restrict__ scores, const int* __restrict__ pos,
    const int* __restrict__ ptab = nullptr, float* __restrict__ tmax16 = nullptr) {
  const int t = *pos;
  if (t < qsa_index_first()) return;
  __shared__ uint4 sq[32];  // 4 heads * 8 uint4 (= 512 B)
  __shared__ float sqs[4];
  if (threadIdx.x < 32)
    sq[threadIdx.x] = reinterpret_cast<const uint4*>(q8)[threadIdx.x];
  if (threadIdx.x < 4) sqs[threadIdx.x] = qs[threadIdx.x];
  __syncthreads();
  const int n = (t + 1) / 4;
  const int ng = (n + 15) >> 4;
  const int lane = threadIdx.x & 31;
  const int sub = lane >> 3;  // 0..3: block within 4-block sub-group
  const int sl = lane & 7;    // 0..7: 16B chunk within 128B block
  const int w = threadIdx.x >> 5;
  const int gw0 = blockIdx.x * 8 + w;
  const int gstride = gridDim.x * 8;
  const uint4 q0 = sq[sl];
  const uint4 q1 = sq[8 + sl];
  const uint4 q2 = sq[16 + sl];
  const uint4 q3 = sq[24 + sl];
  const float s0 = sqs[0], s1 = sqs[1], s2 = sqs[2], s3 = sqs[3];
  for (int g = gw0; g < ng; g += gstride) {
    const int b0 = g << 4;
    const size_t pb0 = (size_t)ik_blk(ptab, b0);
    float gmax = 0.f;
#pragma unroll
    for (int m = 0; m < 4; m++) {
      const int off = (m << 2) + sub;
      const int b = b0 + off;
      const bool valid = (b < n);
      uint4 kw = make_uint4(0, 0, 0, 0);
      float ksc = 0.f;
      if (valid) {
        const size_t pb = pb0 + (size_t)off;
        kw = reinterpret_cast<const uint4*>(k8 + pb * 128)[sl];
        ksc = ks[pb];
      }
      int a0 = __builtin_amdgcn_sudot4(true, (int)q0.x, true, (int)kw.x, 0, false);
      a0 = __builtin_amdgcn_sudot4(true, (int)q0.y, true, (int)kw.y, a0, false);
      a0 = __builtin_amdgcn_sudot4(true, (int)q0.z, true, (int)kw.z, a0, false);
      a0 = __builtin_amdgcn_sudot4(true, (int)q0.w, true, (int)kw.w, a0, false);
      int a1 = __builtin_amdgcn_sudot4(true, (int)q1.x, true, (int)kw.x, 0, false);
      a1 = __builtin_amdgcn_sudot4(true, (int)q1.y, true, (int)kw.y, a1, false);
      a1 = __builtin_amdgcn_sudot4(true, (int)q1.z, true, (int)kw.z, a1, false);
      a1 = __builtin_amdgcn_sudot4(true, (int)q1.w, true, (int)kw.w, a1, false);
      int a2 = __builtin_amdgcn_sudot4(true, (int)q2.x, true, (int)kw.x, 0, false);
      a2 = __builtin_amdgcn_sudot4(true, (int)q2.y, true, (int)kw.y, a2, false);
      a2 = __builtin_amdgcn_sudot4(true, (int)q2.z, true, (int)kw.z, a2, false);
      a2 = __builtin_amdgcn_sudot4(true, (int)q2.w, true, (int)kw.w, a2, false);
      int a3 = __builtin_amdgcn_sudot4(true, (int)q3.x, true, (int)kw.x, 0, false);
      a3 = __builtin_amdgcn_sudot4(true, (int)q3.y, true, (int)kw.y, a3, false);
      a3 = __builtin_amdgcn_sudot4(true, (int)q3.z, true, (int)kw.z, a3, false);
      a3 = __builtin_amdgcn_sudot4(true, (int)q3.w, true, (int)kw.w, a3, false);
#pragma unroll
      for (int s = 4; s > 0; s >>= 1) {
        a0 += __shfl_xor_sync(~0ull, a0, s);
        a1 += __shfl_xor_sync(~0ull, a1, s);
        a2 += __shfl_xor_sync(~0ull, a2, s);
        a3 += __shfl_xor_sync(~0ull, a3, s);
      }
      float sc = 0.f;
      if (valid && sl == 0) {
        const float cs = fmaxf(0.f, (float)a0 * (s0 * ksc)) +
                         fmaxf(0.f, (float)a1 * (s1 * ksc)) +
                         fmaxf(0.f, (float)a2 * (s2 * ksc)) +
                         fmaxf(0.f, (float)a3 * (s3 * ksc));
        sc = cs * 0.08838834764831845f;
        scores[b] = sc;
      }
      if (sl == 0) gmax = fmaxf(gmax, sc);
    }
    if (tmax16) {
      gmax = fmaxf(gmax, __shfl_xor_sync(~0ull, gmax, 8));
      gmax = fmaxf(gmax, __shfl_xor_sync(~0ull, gmax, 16));
      if (lane == 0) tmax16[g] = gmax;
    }
  }
}

// Persistent grid-stride small-P q8_128 verify/short-batch indexer score kernel:
// 8-lane sub-warp uint4 sudot4 matching k_index_scores_p1_q8 bitwise.
template <int MaxP = 8>
__global__ __launch_bounds__(256) void k_index_scores_vg_q8(
    const int8_t* __restrict__ q8, const float* __restrict__ qs,
    const int8_t* __restrict__ k8, const float* __restrict__ ks,
    float* __restrict__ scores, int score_stride, int P, int base,
    const int* __restrict__ d_vb = nullptr,
    const int* __restrict__ ptab = nullptr) {
  if (d_vb) base = *d_vb;
  const int n = (base + P) / 4;
  if (n <= 0) return;
  __shared__ uint4 sq[MaxP * 32];  // P * 4 heads * 8 uint4 (8 KiB at MaxP=16)
  __shared__ float sqs[MaxP * 4];
  const int qvecs = P * 32;
  const uint4* qv = reinterpret_cast<const uint4*>(q8);
  for (int i = threadIdx.x; i < qvecs; i += 256) sq[i] = qv[i];
  for (int i = threadIdx.x; i < P * 4; i += 256) sqs[i] = qs[i];
  __syncthreads();
  const int ng = (n + 15) >> 4;
  const int lane = threadIdx.x & 31;
  const int sub = lane >> 3;
  const int sl = lane & 7;
  const int w = threadIdx.x >> 5;
  const int gw0 = blockIdx.x * 8 + w;
  const int gstride = gridDim.x * 8;
  for (int g = gw0; g < ng; g += gstride) {
    const int b0 = g << 4;
    const size_t pb0 = (size_t)ik_blk(ptab, b0);
#pragma unroll
    for (int m = 0; m < 4; m++) {
      const int off = (m << 2) + sub;
      const int b = b0 + off;
      const bool valid = (b < n);
      uint4 kw = make_uint4(0, 0, 0, 0);
      float ksc = 0.f;
      if (valid) {
        const size_t pb = pb0 + (size_t)off;
        kw = reinterpret_cast<const uint4*>(k8 + pb * 128)[sl];
        ksc = ks[pb];
      }
      for (int q = 0; q < P; q++) {
        const uint4* qp = sq + q * 32;
        const uint4 q0 = qp[sl];
        const uint4 q1 = qp[8 + sl];
        const uint4 q2 = qp[16 + sl];
        const uint4 q3 = qp[24 + sl];
        int a0 = __builtin_amdgcn_sudot4(true, (int)q0.x, true, (int)kw.x, 0, false);
        a0 = __builtin_amdgcn_sudot4(true, (int)q0.y, true, (int)kw.y, a0, false);
        a0 = __builtin_amdgcn_sudot4(true, (int)q0.z, true, (int)kw.z, a0, false);
        a0 = __builtin_amdgcn_sudot4(true, (int)q0.w, true, (int)kw.w, a0, false);
        int a1 = __builtin_amdgcn_sudot4(true, (int)q1.x, true, (int)kw.x, 0, false);
        a1 = __builtin_amdgcn_sudot4(true, (int)q1.y, true, (int)kw.y, a1, false);
        a1 = __builtin_amdgcn_sudot4(true, (int)q1.z, true, (int)kw.z, a1, false);
        a1 = __builtin_amdgcn_sudot4(true, (int)q1.w, true, (int)kw.w, a1, false);
        int a2 = __builtin_amdgcn_sudot4(true, (int)q2.x, true, (int)kw.x, 0, false);
        a2 = __builtin_amdgcn_sudot4(true, (int)q2.y, true, (int)kw.y, a2, false);
        a2 = __builtin_amdgcn_sudot4(true, (int)q2.z, true, (int)kw.z, a2, false);
        a2 = __builtin_amdgcn_sudot4(true, (int)q2.w, true, (int)kw.w, a2, false);
        int a3 = __builtin_amdgcn_sudot4(true, (int)q3.x, true, (int)kw.x, 0, false);
        a3 = __builtin_amdgcn_sudot4(true, (int)q3.y, true, (int)kw.y, a3, false);
        a3 = __builtin_amdgcn_sudot4(true, (int)q3.z, true, (int)kw.z, a3, false);
        a3 = __builtin_amdgcn_sudot4(true, (int)q3.w, true, (int)kw.w, a3, false);
#pragma unroll
        for (int s = 4; s > 0; s >>= 1) {
          a0 += __shfl_xor_sync(~0ull, a0, s);
          a1 += __shfl_xor_sync(~0ull, a1, s);
          a2 += __shfl_xor_sync(~0ull, a2, s);
          a3 += __shfl_xor_sync(~0ull, a3, s);
        }
        if (valid && sl == 0) {
          const float cs = fmaxf(0.f, (float)a0 * (sqs[q * 4 + 0] * ksc)) +
                           fmaxf(0.f, (float)a1 * (sqs[q * 4 + 1] * ksc)) +
                           fmaxf(0.f, (float)a2 * (sqs[q * 4 + 2] * ksc)) +
                           fmaxf(0.f, (float)a3 * (sqs[q * 4 + 3] * ksc));
          scores[(size_t)q * score_stride + b] = cs * 0.08838834764831845f;
        }
      }
    }
  }
}

// Paged prefill q8_128 key gather: 1 wave32 per block (32 x 4B = 128B + 1 scale).
__global__ __launch_bounds__(256) void k_ik_gather8(
    const int8_t* __restrict__ src8, const float* __restrict__ srcs,
    const int* __restrict__ ptab, int8_t* __restrict__ dst8,
    float* __restrict__ dsts, int nb) {
  const int b = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (b >= nb) return;
  const int lane = threadIdx.x & 31;
  const size_t pb = (size_t)ik_blk(ptab, b);
  reinterpret_cast<uint32_t*>(dst8 + (size_t)b * 128)[lane] =
      reinterpret_cast<const uint32_t*>(src8 + pb * 128)[lane];
  if (lane == 0) dsts[b] = srcs[pb];
}

// Paged prefill: gather logical blocks [0, nb) of one layer's indexer keys
// into a contiguous scratch so the score sgemm / tiled kernel keep their
// exact shape (bit-identical to the unpaged layout). grid = nb, block = 128.
__global__ void k_ik_gather(const float* __restrict__ src,
                            const int* __restrict__ ptab,
                            float* __restrict__ dst, int nb) {
  int b = blockIdx.x;
  if (b >= nb) return;
  dst[(size_t)b * 128 + threadIdx.x] =
      src[(size_t)ik_blk(ptab, b) * 128 + threadIdx.x];
}
// C1 f16 twin gather (same layout, 16-bit elements)
__global__ void k_ik_gather16(const uint16_t* __restrict__ src,
                              const int* __restrict__ ptab,
                              uint16_t* __restrict__ dst, int nb) {
  int b = blockIdx.x;
  if (b >= nb) return;
  dst[(size_t)b * 128 + threadIdx.x] =
      src[(size_t)ik_blk(ptab, b) * 128 + threadIdx.x];
}
// C1: rebuild f16 twin blocks [0, nb) from the fp32 indexer keys (kvsnap
// restore writes only fp32 pages; twins are derived state, not saved).
__global__ void k_ik_twin_build(const float* __restrict__ src,
                                const int* __restrict__ ptab,
                                uint16_t* __restrict__ dst, int nb) {
  int b = blockIdx.x;
  if (b >= nb) return;
  const size_t blk = (size_t)ik_blk(ptab, b) * 128 + threadIdx.x;
  dst[blk] = __half_as_ushort(__float2half_rn(src[blk]));
}

// Exact top-K via bounded merges, using rocPRIM radix sort. Float scores are
// nonnegative; low bits break equal-score ties by smaller block id.
template <int Items, int IB, bool Combined = false>
__global__ void k_index_select(const float* scores, int stride, int* selected,
                                int first, const int* pos = nullptr) {
  static_assert(256 * Items > IB, "selector needs new score items");
  constexpr int IdItems = IB / 256;
  using TopSort = rocprim::block_radix_sort<uint64_t, 256, Items>;
  using IdSort = rocprim::block_radix_sort<int, 256, IdItems>;
  __shared__ union { typename TopSort::storage_type top; typename IdSort::storage_type ids; } storage;
  __shared__ uint64_t best[IB];
  int q = blockIdx.x, t = pos ? *pos : first + q, n = (t + 1) / 4;
  int tid = threadIdx.x;
  if (n <= IB) {
    for (int i = tid; i < IB; i += 256)
      selected[(size_t)q * IB + i] = i < n ? i : -1;
    return;
  }
  for (int i = tid; i < IB; i += 256) best[i] = 0;
  __syncthreads();
  for (int base = 0; base < n; base += 256 * Items - IB) {
    uint64_t items[Items];
    for (int i = 0; i < Items; i++) {
      int rank = tid * Items + i;
      if (rank < IB) items[i] = best[rank];
      else {
        int b = base + rank - IB;
        float s = 0.f;
        if constexpr (Combined) {
          if (b < n) s = scores[(size_t)q * stride + b];
        } else {
          if (b < n)
            for (int h = 0; h < 4; h++) s += fmaxf(0.f, scores[((size_t)q * 4 + h) * stride + b]);
          s *= 0.08838834764831845f;
        }
        items[i] = b < n ? ((uint64_t)__float_as_uint(s) << 32) | (0xffffffffu - (uint32_t)b) : 0;
      }
    }
    TopSort().sort_desc(items, storage.top);
    __syncthreads();
    for (int i = 0; i < Items; i++)
      if (tid * Items + i < IB) best[tid * Items + i] = items[i];
    __syncthreads();
  }
  int ids[IdItems];
  for (int i = 0; i < IdItems; i++)
    ids[i] = (int)(0xffffffffu - (uint32_t)best[tid * IdItems + i]);
  __syncthreads();
  IdSort().sort(ids, storage.ids);
  for (int i = 0; i < IdItems; i++)
    selected[(size_t)q * IB + tid * IdItems + i] = ids[i];
}

// k_index_select_rs / k_index_select_stream / k_index_scores_tiled and the
// faster bit-exact replacements live in 09_kernels_index.inc (standalone so
// tools/index_fast_test.cu can include them).

#ifndef QWENOX_SPLIT_TU
template <bool Combined>
static void index_select_rocprim(const float* scores, int stride, int* selected,
                                 int first, int count, const int* pos = nullptr) {
  if (g_index_budget == 512)
    k_index_select<4, 512, Combined><<<count, 256, 0, g_str>>>(
        scores, stride, selected, first, pos);
  else
    k_index_select<8, 1024, Combined><<<count, 256, 0, g_str>>>(
        scores, stride, selected, first, pos);
}

static void index_select(const float* scores, int stride, int* selected,
                         int first, int count, const int* pos = nullptr) {
  int n = pos ? stride : min(stride, (first + count) / 4);
  static bool old_sel = getenv("QWENOX_INDEX_OLDSEL") != nullptr;
  if (!old_sel && n > g_index_budget && n <= 8192) {
    k_index_select_rs<<<count, 256, 0, g_str>>>(scores, stride, selected, first,
                                                pos);
    return;
  }
  index_select_rocprim<false>(scores, stride, selected, first, count, pos);
}
#endif

__global__ void k_moe_route_pack(const int* ids, int* keys, int* values, int pairs, int k) {
  int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= pairs) return;
  keys[p] = ids[(p / k) * 16 + p % k];
  values[p] = p;
}

__global__ void k_moe_route_unpack(const int* keys, const int* values,
                                   const int* ids, const float* weights,
                                   int* tokidx, float* pw, int* eoff, int* pairids,
                                   int pairs, int k, int experts) {
  int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= pairs) return;
  int e = keys[p], original = values[p], t = original / k;
  tokidx[p] = t;
  pw[p] = weights[t * 16 + original % k];
  if (pairids) {
    int rank = 0;
    for (int s = 0; s < k; s++) rank += ids[t * 16 + s] < e;
    pairids[t * k + rank] = p;
  }
  // Fill offsets for empty experts as well; each boundary owns a disjoint range.
  int previous = p ? keys[p - 1] : -1;
  if (previous != e)
    for (int j = previous + 1; j <= e; j++) eoff[j] = p;
  if (p == pairs - 1)
    for (int j = e + 1; j <= experts; j++) eoff[j] = pairs;
}

#ifndef QWENOX_ENGINE_KERNELS_H
struct MoeTile { int expert, first, count; };
#endif

__global__ void k_moe_tiles(const int* eoff, MoeTile* tiles, int* total, int experts, int cap) {
  using Scan = rocprim::block_scan<int, 512>;
  __shared__ Scan::storage_type storage;
  int e = threadIdx.x;
  int first = e < experts ? eoff[e] : 0;
  int ne = e < experts ? eoff[e + 1] - first : 0;
  int count = (ne + cap - 1) / cap, begin;
  Scan().exclusive_scan(count, begin, 0, storage);
  if (e == 511) *total = begin + count;
  for (int j = 0; j < count; j++) tiles[begin + j] = {e, first + j * cap, min(cap, ne - j * cap)};
}

// Hybrid MoE tiling: each expert's rows become full 128-slot super-tiles (list
// B, BN=128 kernels); a remainder of 1..64 rows goes to list A (one BN=64 tile,
// higher occupancy, half the activation staging), a remainder of 65..127 rows
// stays a B tile. Every (slot, row) is still computed by exactly one tile with
// the baseline K order, so outputs equal the cap-64 / cap-128 tilings bit for bit.
__global__ void k_moe_tiles_hyb(const int* eoff, MoeTile* tb, int* nb, MoeTile* ta, int* na,
                                int experts) {
  using Scan = rocprim::block_scan<int, 512>;
  __shared__ Scan::storage_type storage;
  const int e = threadIdx.x;
  const int first = e < experts ? eoff[e] : 0;
  const int ne = e < experts ? eoff[e + 1] - first : 0;
  const int full = ne / 128, rem = ne - full * 128;
  const int cb = full + (rem > 64 ? 1 : 0), ca = (rem > 0 && rem <= 64) ? 1 : 0;
  int bb, ba;
  Scan().exclusive_scan(cb, bb, 0, storage);
  __syncthreads();
  Scan().exclusive_scan(ca, ba, 0, storage);
  if (e == 511) {
    *nb = bb + cb;
    *na = ba + ca;
  }
  for (int j = 0; j < cb; j++) tb[bb + j] = {e, first + j * 128, min(128, ne - j * 128)};
  if (ca) ta[ba] = {e, first + full * 128, rem};
}

#ifndef QWENOX_SPLIT_TU
struct GpuMoeRouting {
  int *keys_in = nullptr, *keys_out = nullptr, *values_in = nullptr, *values_out = nullptr;
  void* scratch = nullptr;
  size_t scratch_bytes = 0;
  unsigned bits = 0;

  void init(int capacity, int experts) {
    for (int v = experts - 1; v; v >>= 1) bits++;
    CK(hipMalloc(&keys_in, (size_t)capacity * sizeof(int)));
    CK(hipMalloc(&keys_out, (size_t)capacity * sizeof(int)));
    CK(hipMalloc(&values_in, (size_t)capacity * sizeof(int)));
    CK(hipMalloc(&values_out, (size_t)capacity * sizeof(int)));
    CK(rocprim::radix_sort_pairs(nullptr, scratch_bytes, keys_in, keys_out,
                                 values_in, values_out, capacity, 0, bits));
    CK(hipMalloc(&scratch, scratch_bytes));
  }

  void run(const int* ids, const float* weights, int* tokidx, float* pw,
           int* eoff, int* pairids, int P, int k, int experts) {
    int pairs = P * k;
    k_moe_route_pack<<<(pairs + 255) / 256, 256, 0, g_str>>>(ids, keys_in, values_in, pairs, k);
    // rocPRIM's stable sort preserves the original token/slot order per expert.
    CK(rocprim::radix_sort_pairs(scratch, scratch_bytes, keys_in, keys_out,
                                 values_in, values_out, pairs, 0, bits, g_str));
    k_moe_route_unpack<<<(pairs + 255) / 256, 256, 0, g_str>>>(
        keys_out, values_out, ids, weights, tokidx, pw, eoff, pairids, pairs, k, experts);
  }

  ~GpuMoeRouting() {
    if (scratch) {
      CK(hipFree(keys_in)); CK(hipFree(keys_out));
      CK(hipFree(values_in)); CK(hipFree(values_out)); CK(hipFree(scratch));
    }
  }
};
#endif  // QWENOX_SPLIT_TU
#endif  // !QWENOX_SPLIT_TU || QWENOX_INDEX_PLE_KERNELS_ONLY

#if defined(QWENOX_SPLIT_TU) && !defined(QWENOX_INDEX_PLE_KERNELS_ONLY)
inline void GpuMoeRouting::run(const int* ids, const float* weights, int* tokidx, float* pw,
                               int* eoff, int* pairids, int P, int k, int experts) {
  run_st(ids, weights, tokidx, pw, eoff, pairids, P, k, experts, g_str);
}
template <bool Combined>
static inline void index_select_rocprim(const float* scores, int stride, int* selected,
                                        int first, int count, const int* pos = nullptr) {
  index_select_rocprim_st(Combined, g_index_budget, scores, stride, selected, first, count, pos, g_str);
}
static inline void index_select(const float* scores, int stride, int* selected,
                                int first, int count, const int* pos = nullptr) {
  index_select_st(g_index_budget, scores, stride, selected, first, count, pos, g_str);
}
#endif


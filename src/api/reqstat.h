// reqstat: per-request statistics recorder. Appends fixed-size records to a
// single persistent file (default data/reqstat.bin) with a 256-byte header.
//
// File layout (all integers little-endian):
//   header 256B: magic u32 "GRQS" | version u16 | header_size u16 |
//     record_size u32 | file_seq u32 | record_count u64 | first_ts_ms u64 |
//     last_ts_ms u64 | created_ts_ms u64 | rotate_bytes u64 | reserved 200B
//   record (version 2: 80B, version 1: 64B) x N:
//     ts_ms u64 | req_seq u64 | n_prompt u32 | n_cached u32 | n_gen u32 |
//     proposed u32 | commit u32 | rounds u32 | prefill_us u32 | decode_us u32 |
//     ttft_us u32 | flags u32 |
//     v2: ng_rounds u32 | ng_proposed u32 | ng_accepted u32 | conc u32 |
//         crc16 u16 (over bytes 0..71) | pad u16 | reserved u32
//     v1: crc16 u16 (over bytes 0..55) | pad u16 | reserved u32
//   flags: bits 0-3 finish (1 stop / 2 length / 3 cancel / 4 error),
//          bits 4-7 drafter (0 serial / 1 mtp / 3 ngram / 4 chain), bit 8 vision.
//   proposed / commit / rounds cover every drafter; ng_* are the n-gram
//   (prompt lookup) rounds' share of them, so the draft head's own numbers are
//   proposed - ng_proposed and (commit - rounds) - ng_accepted.
//   conc packs three u8 (bits 0-7 / 8-15 / 16-23, top byte reserved): the
//   in-flight generation count at this request's generation start, the peak
//   while it generated, and the count at record time — self included, so
//   1/1/1 means it ran alone. All zero = not recorded (v1 files, and v2
//   files written before this field was defined: it reuses the reserved
//   word, so the record layout and version are unchanged and older readers
//   simply ignore it).
//   Version 1 files (no ng_* split) are still read; the writer only appends
//   version 2 and rotates a version 1 reqstat.bin away on open.
//
// Consistency rules: each record is written to disk and flushed together with
// the updated header before record() returns, so a completed request survives
// a process crash. Records are flushed before the header count is updated,
// so after a crash the header may lag; the truth is the file size
// (count = (size - 256) / 64, trailing partial bytes are truncated on open).
// A torn final record is detected by magic+crc16 and skipped by readers.
// Rotation: when the next record would exceed rotate_bytes the current file
// is renamed reqstat-<seq>.bin and a fresh reqstat.bin is started.
//
// Env: QWENOX_REQSTAT=0 disables; QWENOX_REQSTAT_DIR overrides the directory;
// QWENOX_REQSTAT_MAX_MB sets the rotation threshold (default 256, fractional
// values allowed for testing).
#pragma once
#include <cstdint>

namespace reqstat {

struct Entry {
  uint64_t ts_ms = 0;
  uint64_t req_seq = 0;
  uint32_t n_prompt = 0;
  uint32_t n_cached = 0;
  uint32_t n_gen = 0;
  uint32_t proposed = 0;
  uint32_t commit = 0;
  uint32_t rounds = 0;
  uint32_t prefill_us = 0;
  uint32_t decode_us = 0;
  uint32_t ttft_us = 0;
  uint32_t flags = 0;
  uint32_t ng_rounds = 0;    // n-gram rounds (subset of rounds)
  uint32_t ng_proposed = 0;  // drafts those rounds offered (subset of proposed)
  uint32_t ng_accepted = 0;  // drafts they committed (subset of commit - rounds)
  // In-flight generation count (self included) at generation start, its peak
  // while generating, and at record time. 0 = unknown (see the conc layout
  // note above); 1/1/1 = ran without concurrency.
  uint32_t conc_start = 0;
  uint32_t conc_peak = 0;
  uint32_t conc_end = 0;
};

// Record one completed request. Thread-safe; never throws. The record is on
// disk before this returns (one write syscall per request).
void record(const Entry& e);

}  // namespace reqstat

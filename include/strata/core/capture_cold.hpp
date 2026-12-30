// include/strata/core/capture_cold.hpp - record E of the capture (docs/SPEC-capture.md): cold-expert samples.
//
// A cold expert is one whose blob was read from the SSD (the file tier, page cache or direct read) for this window: not a VRAM
// slot, not the RAM tier.  Its CPU computation is sampled 1 in STRATA_CAPTURE_COLD_EVERY (default 64): the expert id, its input
// x (the normed row it was computed on) and its output y (before the router weight), as fp16, plus the stand-in the router
// would have used for that pick (-1 when not known on the host).
//
// Opt-in: STRATA_CAPTURE=1 and STRATA_CAPTURE_FD (an open, writable fd the server gives the engine).  Off: cold_capture_on() is
// one cached flag test and nothing else runs.
//
// The records leave the engine as the bytes serve/capture_format.py's encode_record writes ("u32 body length | u32 crc32 | body",
// kind code 5): a host thread drains a bounded CaptureRing (capture_ring.hpp) to the fd between windows; the server reads
// them with capture.read_engine_frames and gives them to Capture.add_engine_record.  Each frame carries the per-reply id
// ("reply", LOOP-SIGNAL-2 §5.1) so its samples join to the reply they were taken in.
#pragma once

#include <cstdint>
#include <vector>

namespace strata::core {

/// True when the cold-expert capture is on (STRATA_CAPTURE=1 with a usable STRATA_CAPTURE_FD).  Read once.
bool cold_capture_on();

/// One cold-expert entry the CPU computed: `x` (n_x floats, the input row) and `y` (n_y floats, the output before the router
/// weight).  `standin` is the resident expert the device stand-in rule would have substituted for this pick (-1: none: a
/// refused candidate, a rank the rule does not reach, or the pick was itself a substitute); `standin_rule_on` is false when the
/// stand-in rule is off altogether (then `standin` is -1 and the record says "standin_rule":"off").
/// Samples 1 in STRATA_CAPTURE_COLD_EVERY of the calls; a sampled one is packed and put in the ring (never waits).
/// Host only: no CUDA call, and it is run from the CPU path after the expert's computation.
void cold_capture_sample(int64_t layer, int64_t expert, int64_t token, int64_t standin, bool standin_rule_on, const float* x,
                         int64_t n_x, const float* y, int64_t n_y);

/// The frame for one sample, exactly as serve/capture_format.py's encode_record writes it.  x and y are fp16 bit patterns.
std::vector<uint8_t> cold_pack_frame(int64_t layer, int64_t expert, int64_t token, int64_t standin, bool standin_rule_on,
                                     const uint16_t* x, int64_t n_x, const uint16_t* y, int64_t n_y);

/// IEEE binary16 bits of a float (round to nearest even).
uint16_t cold_to_half(float f);

}  // namespace strata::core

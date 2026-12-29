// DeepSeek's Engram rows for the host's tokens, as a third input of the donor's forward map.  Each Qwen token is turned into
// DeepSeek ids through a fixed lookup table (its bytes tokenised alone); the last 4 ids of (two previous tokens, this token)
// are hashed as DeepSeek hashes them, and the 24 rows of 256 values are read from the donor's files.  The map was fitted on
// exactly these values, and the value projection (wkv) is folded into its weights, so no arithmetic is done here.
#pragma once

#include <cstdint>
#include <string>

namespace strata::qdh {

/// Opens the feed once per process (later calls with the same files are no-ops).  lookup: int32 npy [qwen vocab][4], -1 padded;
/// pack: the donor pack (engram.bin, tensors.txt); shard_dir: its model files; layer: the donor's Engram layer (e.g. 14).
bool engram_feed_open(const std::string& lookup, const std::string& pack, const std::string& shard_dir, int layer, int max_t,
                      std::string& err);
bool engram_feed_on();
int engram_feed_dim();   ///< values per token (24 * 256)
/// Window row t: the token and its two predecessors (-1: none).  Writes the row's values into the pinned buffer.
void engram_feed_row(int t, int32_t prev2, int32_t prev1, int32_t token);
const float* engram_feed_rows();   ///< pinned [max_t][engram_feed_dim()]

}  // namespace strata::qdh

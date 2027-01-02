// include/strata/nemochonk/engine.hpp - the NemoChonk Nano engine path (strata switches to it for a nemochonk
// model; the reference decoder `strata nemo` in src/nemochonk/native.cpp stays the CPU oracle).
#pragma once

namespace strata::nemochonk {

int run(int argc, char** argv);

}  // namespace strata::nemochonk

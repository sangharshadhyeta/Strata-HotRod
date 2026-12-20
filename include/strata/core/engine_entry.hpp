// include/strata/core/engine_entry.hpp - the two engines' entry points, for the one-process executable (strata-duo).
// Each is the engine's old main(): same arguments, same behaviour; the channel carries its stdin / stdout.
#pragma once

#include "strata/core/io_channel.hpp"

int qwen_main(int argc, char** argv, strata::core::IoChannel& io);   // src/program/generate.cpp
int ds4_main(int argc, char** argv, strata::core::IoChannel& io);    // src/dsv41/ds4_main.cpp

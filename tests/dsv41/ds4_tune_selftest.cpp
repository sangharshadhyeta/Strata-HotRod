// Strata. Q6: the DeepSeek tuner's paired tests, vetoes, pooled estimates and saved control ring on built-in examples (no GPU, no model).
#include "ds4_tune_selftest.hpp"

int main() { return strata::ds4::tune_selftest() ? 0 : 1; }

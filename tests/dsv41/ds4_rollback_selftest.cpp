// Strata. DS4_ROLLBACK: the restore-point ring, the choice of point on synthetic flip positions and the hold-back (no GPU, no model).
#include "ds4_rollback.hpp"

int main() { return strata::ds4::rb::selftest() ? 0 : 1; }

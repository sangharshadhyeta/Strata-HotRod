// S14: the pure parts of a request's own stand-in strictness (clamping, applying and restoring); the same run as DS4_STANDIN_REQ_SELFTEST=2.
#include "ds4_standin_req.hpp"

int main() { return strata::ds4::standin_req::selftest() ? 0 : 1; }

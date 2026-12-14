# Speculative verifier exception include

Restore the missing `#include <exception>` in
`src/runtime/speculative/speculative_verifier.hpp`. The public declarations,
inline bodies and token contracts are unchanged; the include only declares
`std::exception_ptr`, whose pointer members and `std::current_exception()`
call the header already used, so the revision advance is procedural.

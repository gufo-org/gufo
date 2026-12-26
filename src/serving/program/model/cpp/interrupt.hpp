#ifndef GUFO_CLI_INTERRUPT_HPP_
#define GUFO_CLI_INTERRUPT_HPP_

namespace gufo::cli {

/// `GufoCliHost::catch_interrupt`: while on, Ctrl-C is kept for `Interrupted`
/// instead of ending the process. Turning it on forgets an earlier Ctrl-C.
void CatchInterrupt(bool on) noexcept;
/// Whether Ctrl-C came since it was last turned on. Models poll it.
bool Interrupted() noexcept;

}  // namespace gufo::cli

#endif  // GUFO_CLI_INTERRUPT_HPP_

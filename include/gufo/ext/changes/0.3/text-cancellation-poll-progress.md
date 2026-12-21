# Text cancellation polls count as progress

`TextRunnerState::SetCancellationCheck` (`src/ext/text.hpp`) now documents
its contract. A runner may poll the installed check between device calls and
stop when it returns true. The serve scheduler counts each poll as progress
for `--stall-timeout-ms`, so a long prompt pass that keeps polling is not
reported as a stall.

A runner must not poll the check while it waits for a device call to
complete, such as in an event or fence query loop. A hung device would then
look like progress and `--stall-timeout-ms` would never fire. Poll before or
after the wait instead.

Migration: runners that poll the check inside a device wait move the poll
outside it. Other runners compile and behave unchanged.

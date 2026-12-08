# Runner SSD statistics report

Add `TextModelRunner::SsdStatsReport()`, an optional diagnostic report for a
runner that streams expert weights from SSD. The default is an empty string;
runners without SSD streaming keep their existing behavior.

The report is read by serving after the HTTP server has stopped. It is
telemetry only and does not change scheduling, inference, or output contracts.
Extensions must rebuild against the updated text runner interface.

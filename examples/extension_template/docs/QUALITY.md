# Template model quality

Record what proves the model correct, and keep failed results visible:

- the independent reference you compare against (configuration, tokenizer,
  operators) and the tolerance of each comparison;
- GPU results against a CPU reference;
- the HTTP checks you ran: streaming, cancellation, concurrent requests and
  every mode the extension advertises;
- known gaps and limits.

The template registers metadata only, so there are no results yet.

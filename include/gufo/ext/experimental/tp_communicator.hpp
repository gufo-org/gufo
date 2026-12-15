#pragma once

// The TP2 tensor transport for a model that runs as a pair: the communicator
// serving's pair sets up (CreatePairCommunicator) and the GPU side of its
// queued exchanges and gathers.
#include "src/runtime/distributed/pair_communicator.hpp"
#include "src/runtime/distributed/tp_all_reduce.hpp"
#include "src/runtime/distributed/tp_exchange_kernels.hpp"

#ifndef GUFO_TP_PAIR_H_
#define GUFO_TP_PAIR_H_

#include <gufo/tp_wire.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The C interface of the Rust side of a TP=2 pair: pairing, the TCP link and
   the bulk connection. src/serving/text/tp_link.cpp supplies the sockets and
   the RDMA link and wraps the rest.

   Functions that can fail return 1, or 0 after handing the reason to `error`.
   A callback that fails does the same. Callbacks never unwind. Sockets are
   the operating system's handles as int64_t, -1 for none. Timeouts are in
   milliseconds; 0 waits without a limit. */

/* What a failed socket call ran into. */
enum {
  GUFO_TP_SOCKET_INTERRUPTED = 1,
  GUFO_TP_SOCKET_TIMED_OUT = 2,
  GUFO_TP_SOCKET_OTHER = 3,
};

/* Sockets, from src/platform/os/net.hpp. The table lives as long as the
   process. */
typedef struct GufoTpNet {
  /* Bytes sent or received; negative after a failure, named in `failure`. */
  int64_t (*send)(int64_t socket, const uint8_t* data, size_t len,
                  int* failure);
  int64_t (*receive)(int64_t socket, uint8_t* data, size_t len, int* failure);
  /* The last failure on this thread, as "operation: reason". */
  void (*error_text)(GufoTpText operation, GufoTpSink text);
  void (*set_timeouts)(int64_t socket, int milliseconds);
  void (*set_receive_timeout)(int64_t socket, int milliseconds);
  void (*shut_down)(int64_t socket);
  void (*close)(int64_t socket);
  int64_t (*listen)(GufoTpText address, uint16_t port, int backlog,
                    GufoTpSink error);
  uint16_t (*local_port)(int64_t listener);
  /* 1 readable, 0 timed out, -1 failed. */
  int (*wait_readable)(int64_t socket, int milliseconds);
  int64_t (*accept)(int64_t listener);
  int64_t (*connect)(GufoTpText host, uint16_t port, int milliseconds,
                     GufoTpSink error);
  /* Buffers and keepalive of a connection of the pair. */
  void (*configure)(int64_t socket);
  /* 1 once `data` holds bytes of the system's secure source. */
  int (*random)(uint8_t* data, size_t len);
  void (*warn)(GufoTpText message);
} GufoTpNet;

/* A paired connection's byte stream. One thread may send while another
   receives; gufo_tp_link_shut_down may come from any thread. */
typedef struct GufoTpLink GufoTpLink;

/* A link that C++ implements: RDMA. `free` ends it and closes its socket. */
typedef struct GufoTpForeignLink {
  void* context;
  /* Connects the queue pair to the peer's; once, before any send. */
  int (*connect)(void* context, const GufoTpLinkInfo* peer, GufoTpSink error);
  int (*send)(void* context, const uint8_t* data, size_t len, GufoTpSink error);
  int (*receive)(void* context, uint8_t* data, size_t len, GufoTpSink error);
  void (*set_receive_timeout)(void* context, int64_t milliseconds);
  void (*shut_down)(void* context);
  /* 1 once the peer has every byte sent, 0 when it does not in time. */
  int (*drain)(void* context, int64_t milliseconds);
  int (*intact)(void* context);
  void (*free)(void* context);
  int64_t watch_socket;
} GufoTpForeignLink;

typedef struct GufoTpTransport {
  /* 1 for RDMA, 0 for the TCP connection itself. */
  uint8_t rdma;
  /* 1 when an RDMA device is named. */
  uint8_t has_device;
} GufoTpTransport;

/* What the owner of a connection adds to pairing. */
typedef struct GufoTpHooks {
  void* context;
  /* Null, or runs once on the proven TCP connection, before it moves to the
     transport left in `transport`. The handles are lent for the call. */
  int (*settle)(void* context, GufoTpLink* link, GufoTpSealer* sealer,
                GufoTpOpener* opener, GufoTpTransport* transport,
                GufoTpSink error);
  /* Makes this rank's half of the RDMA link, which owns `socket` from the
     call on, also when it fails. */
  int (*prepare_rdma)(void* context, int64_t socket, GufoTpLinkInfo* local,
                      GufoTpForeignLink* link, GufoTpSink error);
} GufoTpHooks;

typedef struct GufoTpPairOptions {
  GufoTpText bind_address;
  GufoTpText host;
  /* The shared secret; never sent or logged. */
  GufoTpText token;
  int64_t pair_timeout;
  int64_t proof_timeout;
  int64_t send_timeout;
  uint16_t port;
  GufoTpTransport transport;
} GufoTpPairOptions;

/* A paired connection; the caller frees each handle, or hands all three to
   gufo_tp_bulk_new. */
typedef struct GufoTpPairing {
  GufoTpLink* link;
  GufoTpSealer* sealer;
  GufoTpOpener* opener;
  /* The port rank 0 listened on. */
  uint16_t port;
} GufoTpPairing;

/* Rank 0's listener, or -1. */
int64_t gufo_tp_bind(const GufoTpNet* net, const GufoTpPairOptions* options,
                     GufoTpSink error);
/* Rank 0: accepts connections on `listener`, which this closes, until one
   proves the token. `channel` is GUFO_TP_CHANNEL_CONTROL or _BULK. */
int gufo_tp_accept(const GufoTpNet* net, const GufoTpPairOptions* options,
                   GufoTpHooks hooks, uint8_t channel, int64_t listener,
                   GufoTpPairing* pairing, GufoTpSink error);
/* Rank 1: connects to the host and proves the token. */
int gufo_tp_connect(const GufoTpNet* net, const GufoTpPairOptions* options,
                    GufoTpHooks hooks, uint8_t channel, GufoTpPairing* pairing,
                    GufoTpSink error);

int gufo_tp_link_send(const GufoTpLink* link, const uint8_t* data, size_t len,
                      GufoTpSink error);
/* Fills `data`. */
int gufo_tp_link_receive(const GufoTpLink* link, uint8_t* data, size_t len,
                         GufoTpSink error);
void gufo_tp_link_set_receive_timeout(const GufoTpLink* link,
                                      int64_t milliseconds);
void gufo_tp_link_shut_down(const GufoTpLink* link);
/* Before an orderly end: 1 once the peer has every byte sent, 0 when it does
   not within `milliseconds`. */
int gufo_tp_link_drain(const GufoTpLink* link, int64_t milliseconds);
/* The TCP connection that reports a lost peer. */
int64_t gufo_tp_link_watch_socket(const GufoTpLink* link);
/* 0 once a send failed part way. */
int gufo_tp_link_intact(const GufoTpLink* link);
void gufo_tp_link_free(GufoTpLink* link);

/* The bulk connection. One thread may send while another receives; sends go
   out in the order their callers came. */
typedef struct GufoTpBulk GufoTpBulk;

/* Takes the pairing's handles, also when it returns null. */
GufoTpBulk* gufo_tp_bulk_new(const GufoTpPairing* pairing);
int gufo_tp_bulk_send(const GufoTpBulk* bulk, const GufoTpBulkHeader* header,
                      const uint8_t* payload, size_t len, GufoTpSink error);
int gufo_tp_bulk_receive_header(const GufoTpBulk* bulk,
                                GufoTpBulkHeader* header, GufoTpSink error);
/* The next `len` bytes of the current frame's payload. */
int gufo_tp_bulk_receive_payload(const GufoTpBulk* bulk, uint8_t* data,
                                 size_t len, GufoTpSink error);
/* Wakes both directions; every later send fails. */
void gufo_tp_bulk_shut_down(const GufoTpBulk* bulk);
/* Before an orderly end: 1 once the peer has every frame sent, 0 when it does
   not within `milliseconds`. */
int gufo_tp_bulk_drain(const GufoTpBulk* bulk, int64_t milliseconds);
void gufo_tp_bulk_free(GufoTpBulk* bulk);

#ifdef __cplusplus
}
#endif

#endif /* GUFO_TP_PAIR_H_ */

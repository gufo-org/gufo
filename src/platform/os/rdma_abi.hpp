#ifndef GUFO_CORE_PLATFORM_RDMA_ABI_HPP_
#define GUFO_CORE_PLATFORM_RDMA_ABI_HPP_

// The libibverbs ABI the RDMA leaf uses, transcribed from rdma-core's
// include/infiniband/verbs.h: Copyright (c) 2004, 2005 Topspin
// Communications, (c) 2004, 2011-2012, 2020 Intel Corporation, (c) 2005-2007
// Cisco Systems, (c) 2005 PathScale; OpenIB.org BSD license, see
// licenses/rdma-core.txt. The library is loaded at run time, so the build
// needs no rdma-core headers. These layouts are part of libibverbs' stable
// ABI; the data-path calls (poll, post, notify) are inline in verbs.h and
// dispatch through the context's ops table, as here.
//
// A struct that libibverbs only hands out is transcribed up to the last field
// the leaf reads; one the leaf passes in is complete. Every transcribed field
// and constant is checked against rdma-core's own header by
// tests/platform/os/platform_rdma_abi_test.cpp: a new verb, struct or field
// needs a line there too.
//
// Linux only; included by rdma_linux.cpp and the layout test.

#include <cstddef>
#include <cstdint>

namespace gufo::platform::rdma::abi {

struct ibv_device;
struct ibv_pd;
struct ibv_cq;
struct ibv_qp;
struct ibv_send_wr;
struct ibv_recv_wr;
struct ibv_wc;

struct ibv_context_ops {
  void* compat_before_poll[11];
  int (*poll_cq)(ibv_cq* cq, int num_entries, ibv_wc* wc);
  int (*req_notify_cq)(ibv_cq* cq, int solicited_only);
  void* compat_before_post[12];
  int (*post_send)(ibv_qp* qp, ibv_send_wr* wr, ibv_send_wr** bad_wr);
  int (*post_recv)(ibv_qp* qp, ibv_recv_wr* wr, ibv_recv_wr** bad_wr);
  void* compat_after_post[5];
};

struct ibv_context {
  ibv_device* device;
  ibv_context_ops ops;
  int cmd_fd;
  int async_fd;
  // num_comp_vectors, mutex and abi_compat follow; the leaf reads only the
  // fields above.
};

struct ibv_comp_channel {
  ibv_context* context;
  int fd;
  int refcnt;
};

struct ibv_mr {
  ibv_context* context;
  ibv_pd* pd;
  void* addr;
  std::size_t length;
  std::uint32_t handle;
  std::uint32_t lkey;
  std::uint32_t rkey;
};

struct ibv_qp {
  ibv_context* context;
  void* qp_context;
  ibv_pd* pd;
  ibv_cq* send_cq;
  ibv_cq* recv_cq;
  void* srq;
  std::uint32_t handle;
  std::uint32_t qp_num;
};

struct ibv_cq {
  ibv_context* context;
};

struct ibv_qp_cap {
  std::uint32_t max_send_wr;
  std::uint32_t max_recv_wr;
  std::uint32_t max_send_sge;
  std::uint32_t max_recv_sge;
  std::uint32_t max_inline_data;
};

struct ibv_qp_init_attr {
  void* qp_context;
  ibv_cq* send_cq;
  ibv_cq* recv_cq;
  void* srq;
  ibv_qp_cap cap;
  int qp_type;
  int sq_sig_all;
};

struct ibv_global_route {
  // union ibv_gid, which holds two 64-bit words: 8-byte aligned.
  alignas(8) std::uint8_t dgid[16];
  std::uint32_t flow_label;
  std::uint8_t sgid_index;
  std::uint8_t hop_limit;
  std::uint8_t traffic_class;
};

struct ibv_ah_attr {
  ibv_global_route grh;
  std::uint16_t dlid;
  std::uint8_t sl;
  std::uint8_t src_path_bits;
  std::uint8_t static_rate;
  std::uint8_t is_global;
  std::uint8_t port_num;
};

struct ibv_qp_attr {
  int qp_state;
  int cur_qp_state;
  int path_mtu;
  int path_mig_state;
  std::uint32_t qkey;
  std::uint32_t rq_psn;
  std::uint32_t sq_psn;
  std::uint32_t dest_qp_num;
  unsigned int qp_access_flags;
  ibv_qp_cap cap;
  ibv_ah_attr ah_attr;
  ibv_ah_attr alt_ah_attr;
  std::uint16_t pkey_index;
  std::uint16_t alt_pkey_index;
  std::uint8_t en_sqd_async_notify;
  std::uint8_t sq_draining;
  std::uint8_t max_rd_atomic;
  std::uint8_t max_dest_rd_atomic;
  std::uint8_t min_rnr_timer;
  std::uint8_t port_num;
  std::uint8_t timeout;
  std::uint8_t retry_cnt;
  std::uint8_t rnr_retry;
  std::uint8_t alt_port_num;
  std::uint8_t alt_timeout;
  std::uint32_t rate_limit;
};

struct ibv_sge {
  std::uint64_t addr;
  std::uint32_t length;
  std::uint32_t lkey;
};

struct ibv_send_wr {
  std::uint64_t wr_id;
  ibv_send_wr* next;
  ibv_sge* sg_list;
  int num_sge;
  int opcode;
  unsigned int send_flags;
  /// Network byte order.
  std::uint32_t imm_data;
  struct {
    std::uint64_t remote_addr;
    std::uint32_t rkey;
    std::uint8_t rest_of_union[20];
  } wr;
  std::uint32_t qp_type;
  std::uint8_t trailing_union[48];
};

struct ibv_recv_wr {
  std::uint64_t wr_id;
  ibv_recv_wr* next;
  ibv_sge* sg_list;
  int num_sge;
};

struct ibv_wc {
  std::uint64_t wr_id;
  int status;
  int opcode;
  std::uint32_t vendor_err;
  std::uint32_t byte_len;
  /// Network byte order.
  std::uint32_t imm_data;
  std::uint32_t qp_num;
  std::uint32_t src_qp;
  unsigned int wc_flags;
  std::uint16_t pkey_index;
  std::uint16_t slid;
  std::uint8_t sl;
  std::uint8_t dlid_path_bits;
};

struct ibv_port_attr {
  int state;
  int max_mtu;
  int active_mtu;
  int gid_tbl_len;
  std::uint32_t port_cap_flags;
  std::uint32_t max_msg_sz;
  std::uint32_t bad_pkey_cntr;
  std::uint32_t qkey_viol_cntr;
  std::uint16_t pkey_tbl_len;
  std::uint16_t lid;
  std::uint16_t sm_lid;
  std::uint8_t lmc;
  std::uint8_t max_vl_num;
  std::uint8_t sm_sl;
  std::uint8_t subnet_timeout;
  std::uint8_t init_type_reply;
  std::uint8_t active_width;
  std::uint8_t active_speed;
  std::uint8_t phys_state;
  std::uint8_t link_layer;
  std::uint8_t flags;
  std::uint16_t port_cap_flags2;
  std::uint32_t active_speed_ex;
};

struct ibv_device_attr {
  char fw_ver[64];
  std::uint64_t node_guid;
  std::uint64_t sys_image_guid;
  std::uint64_t max_mr_size;
  std::uint64_t page_size_cap;
  std::uint32_t vendor_id;
  std::uint32_t vendor_part_id;
  std::uint32_t hw_ver;
  int max_qp;
  int max_qp_wr;
  unsigned int device_cap_flags;
  int max_sge;
  int max_sge_rd;
  int max_cq;
  int max_cqe;
  int max_mr;
  int max_pd;
  int max_qp_rd_atom;
  int max_ee_rd_atom;
  int max_res_rd_atom;
  int max_qp_init_rd_atom;
  int max_ee_init_rd_atom;
  int atomic_cap;
  int max_ee;
  int max_rdd;
  int max_mw;
  int max_raw_ipv6_qp;
  int max_raw_ethy_qp;
  int max_mcast_grp;
  int max_mcast_qp_attach;
  int max_total_mcast_qp_attach;
  int max_ah;
  int max_fmr;
  int max_map_per_fmr;
  int max_srq;
  int max_srq_wr;
  int max_srq_sge;
  std::uint16_t max_pkeys;
  std::uint8_t local_ca_ack_delay;
  std::uint8_t phys_port_cnt;
};

struct ibv_gid_entry {
  std::uint8_t gid[16];
  std::uint32_t gid_index;
  std::uint32_t port_num;
  std::uint32_t gid_type;
  std::uint32_t ndev_ifindex;
};

struct ibv_async_event {
  union {
    ibv_cq* cq;
    ibv_qp* qp;
    void* srq;
    void* wq;
    int port_num;
  } element;
  int event_type;
};

static_assert(sizeof(ibv_send_wr) == 128);
static_assert(sizeof(ibv_wc) == 48);
static_assert(offsetof(ibv_context_ops, poll_cq) == 11 * sizeof(void*));
static_assert(offsetof(ibv_context_ops, post_send) == 25 * sizeof(void*));
static_assert(offsetof(ibv_qp, qp_num) == 52);
static_assert(sizeof(ibv_qp_attr) == 144);

// enum ibv_port_state
constexpr int kPortActive = 4;
// enum ibv_qp_type
constexpr int kQpTypeRc = 2;
// enum ibv_qp_state
constexpr int kStateInit = 1;
constexpr int kStateReadyToReceive = 2;
constexpr int kStateReadyToSend = 3;
// enum ibv_wr_opcode
constexpr int kOpcodeWrite = 0;
constexpr int kOpcodeWriteWithImmediate = 1;
constexpr int kOpcodeSend = 2;
constexpr int kOpcodeSendWithImmediate = 3;
// enum ibv_wc_opcode
constexpr int kCompletionSend = 0;
constexpr int kCompletionWrite = 1;
constexpr int kCompletionReceive = 1 << 7;
constexpr int kCompletionReceiveWriteWithImmediate = kCompletionReceive + 1;
// enum ibv_wc_status
constexpr int kStatusWorkRequestFlushed = 5;
constexpr int kStatusRetryExceeded = 12;
// enum ibv_wc_flags
constexpr unsigned kCompletionWithImmediate = 1U << 1;
// enum ibv_send_flags
constexpr unsigned kSendSignaled = 1U << 1;
// enum ibv_access_flags
constexpr unsigned kAccessLocalWrite = 1;
constexpr unsigned kAccessRemoteWrite = 1U << 1;
// enum ibv_qp_attr_mask
constexpr int kAttrState = 1 << 0;
constexpr int kAttrAccessFlags = 1 << 3;
constexpr int kAttrPkeyIndex = 1 << 4;
constexpr int kAttrPort = 1 << 5;
constexpr int kAttrAddress = 1 << 7;
constexpr int kAttrPathMtu = 1 << 8;
constexpr int kAttrTimeout = 1 << 9;
constexpr int kAttrRetryCount = 1 << 10;
constexpr int kAttrRnrRetry = 1 << 11;
constexpr int kAttrReceiveSequence = 1 << 12;
constexpr int kAttrMaxReadAtomic = 1 << 13;
constexpr int kAttrMinRnrTimer = 1 << 15;
constexpr int kAttrSendSequence = 1 << 16;
constexpr int kAttrMaxDestReadAtomic = 1 << 17;
constexpr int kAttrDestination = 1 << 20;
// IBV_LINK_LAYER_*
constexpr int kLinkLayerUnspecified = 0;
constexpr int kLinkLayerInfiniBand = 1;
constexpr int kLinkLayerEthernet = 2;
// enum ibv_gid_type
constexpr int kGidTypeInfiniBand = 0;
constexpr int kGidTypeRoceV1 = 1;
constexpr int kGidTypeRoceV2 = 2;
// enum ibv_event_type
constexpr int kEventCqError = 0;
constexpr int kEventQpFatal = 1;
constexpr int kEventQpRequestError = 2;
constexpr int kEventQpAccessError = 3;
constexpr int kEventDeviceFatal = 8;
constexpr int kEventPortActive = 9;
constexpr int kEventPortError = 10;
constexpr int kEventGidChange = 18;

}  // namespace gufo::platform::rdma::abi

#endif  // GUFO_CORE_PLATFORM_RDMA_ABI_HPP_

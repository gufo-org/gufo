// Checks the libibverbs ABI transcribed in src/platform/os/rdma_abi.hpp
// against rdma-core's own header: every transcribed field's offset and size,
// the size of every struct the leaf passes in or receives in arrays, every
// constant, and the signatures of the exported verbs it calls. Compared
// wherever the compiler finds rdma-core's headers (the Nix test build has
// them); without them the test reports a skip.

#include <cstdio>

#if GUFO_RDMA_VERBS_HEADER

#include <infiniband/verbs.h>

#include <cstddef>
#include <type_traits>
#include <utility>

#include "src/platform/os/rdma_abi.hpp"

namespace ours = gufo::platform::rdma::abi;

namespace {

#define GUFO_SAME_SIZE(type)                          \
  static_assert(sizeof(ours::type) == sizeof(::type), \
                #type " differs in size from rdma-core's")

#define GUFO_SAME_FIELD_AS(type, our_field, field)                          \
  static_assert(offsetof(ours::type, our_field) == offsetof(::type, field), \
                #type "." #field " differs in offset from rdma-core's");    \
  static_assert(sizeof(std::declval<ours::type&>().our_field) ==            \
                    sizeof(std::declval<::type&>().field),                  \
                #type "." #field " differs in size from rdma-core's")

#define GUFO_SAME_FIELD(type, field) GUFO_SAME_FIELD_AS(type, field, field)

#define GUFO_SAME_VALUE(ours_constant, value)                  \
  static_assert(static_cast<long long>(ours::ours_constant) == \
                    static_cast<long long>(value),             \
                #ours_constant " differs from rdma-core's " #value)

#define GUFO_SAME_SIGNATURE(function, ...)                                    \
  static_assert(std::is_same_v<decltype(&::function), __VA_ARGS__>, #function \
                " differs in signature from the one the leaf "                \
                "loads")

// Called through the context's ops table.
GUFO_SAME_SIZE(ibv_context_ops);
GUFO_SAME_FIELD(ibv_context_ops, poll_cq);
GUFO_SAME_FIELD(ibv_context_ops, req_notify_cq);
GUFO_SAME_FIELD(ibv_context_ops, post_send);
GUFO_SAME_FIELD(ibv_context_ops, post_recv);
GUFO_SAME_FIELD(ibv_context, device);
GUFO_SAME_FIELD(ibv_context, ops);
GUFO_SAME_FIELD(ibv_context, cmd_fd);
GUFO_SAME_FIELD(ibv_context, async_fd);

GUFO_SAME_SIZE(ibv_comp_channel);
GUFO_SAME_FIELD(ibv_comp_channel, context);
GUFO_SAME_FIELD(ibv_comp_channel, fd);
GUFO_SAME_FIELD(ibv_comp_channel, refcnt);

GUFO_SAME_SIZE(ibv_mr);
GUFO_SAME_FIELD(ibv_mr, context);
GUFO_SAME_FIELD(ibv_mr, pd);
GUFO_SAME_FIELD(ibv_mr, addr);
GUFO_SAME_FIELD(ibv_mr, length);
GUFO_SAME_FIELD(ibv_mr, handle);
GUFO_SAME_FIELD(ibv_mr, lkey);
GUFO_SAME_FIELD(ibv_mr, rkey);

GUFO_SAME_FIELD(ibv_qp, context);
GUFO_SAME_FIELD(ibv_qp, qp_context);
GUFO_SAME_FIELD(ibv_qp, pd);
GUFO_SAME_FIELD(ibv_qp, send_cq);
GUFO_SAME_FIELD(ibv_qp, recv_cq);
GUFO_SAME_FIELD(ibv_qp, srq);
GUFO_SAME_FIELD(ibv_qp, handle);
GUFO_SAME_FIELD(ibv_qp, qp_num);
GUFO_SAME_FIELD(ibv_cq, context);

GUFO_SAME_SIZE(ibv_qp_cap);
GUFO_SAME_FIELD(ibv_qp_cap, max_send_wr);
GUFO_SAME_FIELD(ibv_qp_cap, max_recv_wr);
GUFO_SAME_FIELD(ibv_qp_cap, max_send_sge);
GUFO_SAME_FIELD(ibv_qp_cap, max_recv_sge);
GUFO_SAME_FIELD(ibv_qp_cap, max_inline_data);

GUFO_SAME_SIZE(ibv_qp_init_attr);
GUFO_SAME_FIELD(ibv_qp_init_attr, qp_context);
GUFO_SAME_FIELD(ibv_qp_init_attr, send_cq);
GUFO_SAME_FIELD(ibv_qp_init_attr, recv_cq);
GUFO_SAME_FIELD(ibv_qp_init_attr, srq);
GUFO_SAME_FIELD(ibv_qp_init_attr, cap);
GUFO_SAME_FIELD(ibv_qp_init_attr, qp_type);
GUFO_SAME_FIELD(ibv_qp_init_attr, sq_sig_all);

GUFO_SAME_SIZE(ibv_global_route);
GUFO_SAME_FIELD(ibv_global_route, dgid);
GUFO_SAME_FIELD(ibv_global_route, flow_label);
GUFO_SAME_FIELD(ibv_global_route, sgid_index);
GUFO_SAME_FIELD(ibv_global_route, hop_limit);
GUFO_SAME_FIELD(ibv_global_route, traffic_class);

GUFO_SAME_SIZE(ibv_ah_attr);
GUFO_SAME_FIELD(ibv_ah_attr, grh);
GUFO_SAME_FIELD(ibv_ah_attr, dlid);
GUFO_SAME_FIELD(ibv_ah_attr, sl);
GUFO_SAME_FIELD(ibv_ah_attr, src_path_bits);
GUFO_SAME_FIELD(ibv_ah_attr, static_rate);
GUFO_SAME_FIELD(ibv_ah_attr, is_global);
GUFO_SAME_FIELD(ibv_ah_attr, port_num);

GUFO_SAME_SIZE(ibv_qp_attr);
GUFO_SAME_FIELD(ibv_qp_attr, qp_state);
GUFO_SAME_FIELD(ibv_qp_attr, cur_qp_state);
GUFO_SAME_FIELD(ibv_qp_attr, path_mtu);
GUFO_SAME_FIELD(ibv_qp_attr, path_mig_state);
GUFO_SAME_FIELD(ibv_qp_attr, qkey);
GUFO_SAME_FIELD(ibv_qp_attr, rq_psn);
GUFO_SAME_FIELD(ibv_qp_attr, sq_psn);
GUFO_SAME_FIELD(ibv_qp_attr, dest_qp_num);
GUFO_SAME_FIELD(ibv_qp_attr, qp_access_flags);
GUFO_SAME_FIELD(ibv_qp_attr, cap);
GUFO_SAME_FIELD(ibv_qp_attr, ah_attr);
GUFO_SAME_FIELD(ibv_qp_attr, alt_ah_attr);
GUFO_SAME_FIELD(ibv_qp_attr, pkey_index);
GUFO_SAME_FIELD(ibv_qp_attr, alt_pkey_index);
GUFO_SAME_FIELD(ibv_qp_attr, en_sqd_async_notify);
GUFO_SAME_FIELD(ibv_qp_attr, sq_draining);
GUFO_SAME_FIELD(ibv_qp_attr, max_rd_atomic);
GUFO_SAME_FIELD(ibv_qp_attr, max_dest_rd_atomic);
GUFO_SAME_FIELD(ibv_qp_attr, min_rnr_timer);
GUFO_SAME_FIELD(ibv_qp_attr, port_num);
GUFO_SAME_FIELD(ibv_qp_attr, timeout);
GUFO_SAME_FIELD(ibv_qp_attr, retry_cnt);
GUFO_SAME_FIELD(ibv_qp_attr, rnr_retry);
GUFO_SAME_FIELD(ibv_qp_attr, alt_port_num);
GUFO_SAME_FIELD(ibv_qp_attr, alt_timeout);
GUFO_SAME_FIELD(ibv_qp_attr, rate_limit);

GUFO_SAME_SIZE(ibv_sge);
GUFO_SAME_FIELD(ibv_sge, addr);
GUFO_SAME_FIELD(ibv_sge, length);
GUFO_SAME_FIELD(ibv_sge, lkey);

GUFO_SAME_SIZE(ibv_send_wr);
GUFO_SAME_FIELD(ibv_send_wr, wr_id);
GUFO_SAME_FIELD(ibv_send_wr, next);
GUFO_SAME_FIELD(ibv_send_wr, sg_list);
GUFO_SAME_FIELD(ibv_send_wr, num_sge);
GUFO_SAME_FIELD(ibv_send_wr, opcode);
GUFO_SAME_FIELD(ibv_send_wr, send_flags);
GUFO_SAME_FIELD(ibv_send_wr, imm_data);
GUFO_SAME_FIELD_AS(ibv_send_wr, wr.remote_addr, wr.rdma.remote_addr);
GUFO_SAME_FIELD_AS(ibv_send_wr, wr.rkey, wr.rdma.rkey);
GUFO_SAME_FIELD(ibv_send_wr, qp_type);

GUFO_SAME_SIZE(ibv_recv_wr);
GUFO_SAME_FIELD(ibv_recv_wr, wr_id);
GUFO_SAME_FIELD(ibv_recv_wr, next);
GUFO_SAME_FIELD(ibv_recv_wr, sg_list);
GUFO_SAME_FIELD(ibv_recv_wr, num_sge);

// Polled into arrays: the size must match exactly.
GUFO_SAME_SIZE(ibv_wc);
GUFO_SAME_FIELD(ibv_wc, wr_id);
GUFO_SAME_FIELD(ibv_wc, status);
GUFO_SAME_FIELD(ibv_wc, opcode);
GUFO_SAME_FIELD(ibv_wc, vendor_err);
GUFO_SAME_FIELD(ibv_wc, byte_len);
GUFO_SAME_FIELD(ibv_wc, imm_data);
GUFO_SAME_FIELD(ibv_wc, qp_num);
GUFO_SAME_FIELD(ibv_wc, src_qp);
GUFO_SAME_FIELD(ibv_wc, wc_flags);
GUFO_SAME_FIELD(ibv_wc, pkey_index);
GUFO_SAME_FIELD(ibv_wc, slid);
GUFO_SAME_FIELD(ibv_wc, sl);
GUFO_SAME_FIELD(ibv_wc, dlid_path_bits);

// Filled by the library into a buffer with headroom: fields only.
GUFO_SAME_FIELD(ibv_port_attr, state);
GUFO_SAME_FIELD(ibv_port_attr, max_mtu);
GUFO_SAME_FIELD(ibv_port_attr, active_mtu);
GUFO_SAME_FIELD(ibv_port_attr, gid_tbl_len);
GUFO_SAME_FIELD(ibv_port_attr, lid);
GUFO_SAME_FIELD(ibv_port_attr, link_layer);
GUFO_SAME_FIELD(ibv_port_attr, flags);
GUFO_SAME_FIELD(ibv_device_attr, fw_ver);
GUFO_SAME_FIELD(ibv_device_attr, max_qp);
GUFO_SAME_FIELD(ibv_device_attr, max_cqe);
GUFO_SAME_FIELD(ibv_device_attr, atomic_cap);
GUFO_SAME_FIELD(ibv_device_attr, max_pkeys);
GUFO_SAME_FIELD(ibv_device_attr, phys_port_cnt);

// Its size is passed to _ibv_query_gid_ex.
GUFO_SAME_SIZE(ibv_gid_entry);
GUFO_SAME_FIELD(ibv_gid_entry, gid);
GUFO_SAME_FIELD(ibv_gid_entry, gid_index);
GUFO_SAME_FIELD(ibv_gid_entry, port_num);
GUFO_SAME_FIELD(ibv_gid_entry, gid_type);
GUFO_SAME_FIELD(ibv_gid_entry, ndev_ifindex);

GUFO_SAME_SIZE(ibv_async_event);
GUFO_SAME_FIELD(ibv_async_event, element);
GUFO_SAME_FIELD(ibv_async_event, event_type);
GUFO_SAME_FIELD_AS(ibv_async_event, element.qp, element.qp);
GUFO_SAME_FIELD_AS(ibv_async_event, element.port_num, element.port_num);

GUFO_SAME_VALUE(kPortActive, IBV_PORT_ACTIVE);
GUFO_SAME_VALUE(kQpTypeRc, IBV_QPT_RC);
GUFO_SAME_VALUE(kStateInit, IBV_QPS_INIT);
GUFO_SAME_VALUE(kStateReadyToReceive, IBV_QPS_RTR);
GUFO_SAME_VALUE(kStateReadyToSend, IBV_QPS_RTS);
GUFO_SAME_VALUE(kOpcodeWrite, IBV_WR_RDMA_WRITE);
GUFO_SAME_VALUE(kOpcodeWriteWithImmediate, IBV_WR_RDMA_WRITE_WITH_IMM);
GUFO_SAME_VALUE(kOpcodeSend, IBV_WR_SEND);
GUFO_SAME_VALUE(kOpcodeSendWithImmediate, IBV_WR_SEND_WITH_IMM);
GUFO_SAME_VALUE(kCompletionSend, IBV_WC_SEND);
GUFO_SAME_VALUE(kCompletionWrite, IBV_WC_RDMA_WRITE);
GUFO_SAME_VALUE(kCompletionReceive, IBV_WC_RECV);
GUFO_SAME_VALUE(kCompletionReceiveWriteWithImmediate,
                IBV_WC_RECV_RDMA_WITH_IMM);
GUFO_SAME_VALUE(kCompletionWithImmediate, IBV_WC_WITH_IMM);
GUFO_SAME_VALUE(kStatusWorkRequestFlushed, IBV_WC_WR_FLUSH_ERR);
GUFO_SAME_VALUE(kStatusRetryExceeded, IBV_WC_RETRY_EXC_ERR);
GUFO_SAME_VALUE(kSendSignaled, IBV_SEND_SIGNALED);
GUFO_SAME_VALUE(kAccessLocalWrite, IBV_ACCESS_LOCAL_WRITE);
GUFO_SAME_VALUE(kAccessRemoteWrite, IBV_ACCESS_REMOTE_WRITE);
GUFO_SAME_VALUE(kAttrState, IBV_QP_STATE);
GUFO_SAME_VALUE(kAttrAccessFlags, IBV_QP_ACCESS_FLAGS);
GUFO_SAME_VALUE(kAttrPkeyIndex, IBV_QP_PKEY_INDEX);
GUFO_SAME_VALUE(kAttrPort, IBV_QP_PORT);
GUFO_SAME_VALUE(kAttrAddress, IBV_QP_AV);
GUFO_SAME_VALUE(kAttrPathMtu, IBV_QP_PATH_MTU);
GUFO_SAME_VALUE(kAttrTimeout, IBV_QP_TIMEOUT);
GUFO_SAME_VALUE(kAttrRetryCount, IBV_QP_RETRY_CNT);
GUFO_SAME_VALUE(kAttrRnrRetry, IBV_QP_RNR_RETRY);
GUFO_SAME_VALUE(kAttrReceiveSequence, IBV_QP_RQ_PSN);
GUFO_SAME_VALUE(kAttrMaxReadAtomic, IBV_QP_MAX_QP_RD_ATOMIC);
GUFO_SAME_VALUE(kAttrMinRnrTimer, IBV_QP_MIN_RNR_TIMER);
GUFO_SAME_VALUE(kAttrSendSequence, IBV_QP_SQ_PSN);
GUFO_SAME_VALUE(kAttrMaxDestReadAtomic, IBV_QP_MAX_DEST_RD_ATOMIC);
GUFO_SAME_VALUE(kAttrDestination, IBV_QP_DEST_QPN);
GUFO_SAME_VALUE(kLinkLayerUnspecified, IBV_LINK_LAYER_UNSPECIFIED);
GUFO_SAME_VALUE(kLinkLayerInfiniBand, IBV_LINK_LAYER_INFINIBAND);
GUFO_SAME_VALUE(kLinkLayerEthernet, IBV_LINK_LAYER_ETHERNET);
GUFO_SAME_VALUE(kGidTypeInfiniBand, IBV_GID_TYPE_IB);
GUFO_SAME_VALUE(kGidTypeRoceV1, IBV_GID_TYPE_ROCE_V1);
GUFO_SAME_VALUE(kGidTypeRoceV2, IBV_GID_TYPE_ROCE_V2);
GUFO_SAME_VALUE(kEventCqError, IBV_EVENT_CQ_ERR);
GUFO_SAME_VALUE(kEventQpFatal, IBV_EVENT_QP_FATAL);
GUFO_SAME_VALUE(kEventQpRequestError, IBV_EVENT_QP_REQ_ERR);
GUFO_SAME_VALUE(kEventQpAccessError, IBV_EVENT_QP_ACCESS_ERR);
GUFO_SAME_VALUE(kEventDeviceFatal, IBV_EVENT_DEVICE_FATAL);
GUFO_SAME_VALUE(kEventPortActive, IBV_EVENT_PORT_ACTIVE);
GUFO_SAME_VALUE(kEventPortError, IBV_EVENT_PORT_ERR);
GUFO_SAME_VALUE(kEventGidChange, IBV_EVENT_GID_CHANGE);

// The exported verbs rdma_linux.cpp resolves by name, in rdma-core's types.
// Verbs that verbs.h wraps in macros or inline functions (ibv_reg_mr,
// ibv_query_port) keep their exported IBVERBS_1.1 prototypes and are covered
// by the struct checks above.
GUFO_SAME_SIGNATURE(ibv_get_device_list, ::ibv_device** (*)(int*));
GUFO_SAME_SIGNATURE(ibv_free_device_list, void (*)(::ibv_device**));
GUFO_SAME_SIGNATURE(ibv_get_device_name, const char* (*)(::ibv_device*));
GUFO_SAME_SIGNATURE(ibv_open_device, ::ibv_context* (*)(::ibv_device*));
GUFO_SAME_SIGNATURE(ibv_close_device, int (*)(::ibv_context*));
GUFO_SAME_SIGNATURE(ibv_query_device,
                    int (*)(::ibv_context*, ::ibv_device_attr*));
GUFO_SAME_SIGNATURE(ibv_query_gid,
                    int (*)(::ibv_context*, std::uint8_t, int, ::ibv_gid*));
GUFO_SAME_SIGNATURE(ibv_get_async_event,
                    int (*)(::ibv_context*, ::ibv_async_event*));
GUFO_SAME_SIGNATURE(ibv_ack_async_event, void (*)(::ibv_async_event*));
GUFO_SAME_SIGNATURE(ibv_alloc_pd, ::ibv_pd* (*)(::ibv_context*));
GUFO_SAME_SIGNATURE(ibv_dealloc_pd, int (*)(::ibv_pd*));
GUFO_SAME_SIGNATURE(ibv_dereg_mr, int (*)(::ibv_mr*));
GUFO_SAME_SIGNATURE(ibv_reg_dmabuf_mr,
                    ::ibv_mr* (*)(::ibv_pd*, std::uint64_t, std::size_t,
                                  std::uint64_t, int, int));
GUFO_SAME_SIGNATURE(ibv_create_comp_channel,
                    ::ibv_comp_channel* (*)(::ibv_context*));
GUFO_SAME_SIGNATURE(ibv_destroy_comp_channel, int (*)(::ibv_comp_channel*));
GUFO_SAME_SIGNATURE(ibv_create_cq, ::ibv_cq* (*)(::ibv_context*, int, void*,
                                                 ::ibv_comp_channel*, int));
GUFO_SAME_SIGNATURE(ibv_destroy_cq, int (*)(::ibv_cq*));
GUFO_SAME_SIGNATURE(ibv_get_cq_event,
                    int (*)(::ibv_comp_channel*, ::ibv_cq**, void**));
GUFO_SAME_SIGNATURE(ibv_ack_cq_events, void (*)(::ibv_cq*, unsigned int));
GUFO_SAME_SIGNATURE(ibv_create_qp,
                    ::ibv_qp* (*)(::ibv_pd*, ::ibv_qp_init_attr*));
GUFO_SAME_SIGNATURE(ibv_destroy_qp, int (*)(::ibv_qp*));
GUFO_SAME_SIGNATURE(ibv_modify_qp, int (*)(::ibv_qp*, ::ibv_qp_attr*, int));
GUFO_SAME_SIGNATURE(_ibv_query_gid_ex,
                    int (*)(::ibv_context*, std::uint32_t, std::uint32_t,
                            ::ibv_gid_entry*, std::uint32_t, std::size_t));

}  // namespace

int main() {
  return 0;
}

#else

int main() {
  std::puts("skipped: rdma-core's infiniband/verbs.h was not found");
  return 77;
}

#endif

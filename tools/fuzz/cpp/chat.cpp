#include <gufo/chat_request.h>

#include <cstddef>
#include <cstdint>

// Chat, Responses and Messages bodies, through the decoder's C interface with
// a host that accepts everything.
extern "C" void fuzz_chat(std::uint8_t route, const std::uint8_t* data,
                          std::size_t len) {
  static constexpr std::uint8_t kModel[] = {'m', 'o', 'd', 'e', 'l'};
  const GufoChatDefaults defaults{
      .model_id = {kModel, sizeof kModel},
      .reasoning = {.enabled = -1, .effort = -1, .preserve_thinking = -1},
      .lora_count = 2,
  };
  const GufoChatHost host{
      .serves_model = [](void*, const uint8_t*, size_t) { return 1; },
      .read_image =
          [](void*, const uint8_t*, size_t, uint32_t* id,
             const GufoChatMessage*) {
            *id = 0;
            return 0;
          },
      .compile_schema = [](void*, const uint8_t*, size_t,
                           const GufoChatMessage*) { return 0; },
      .host_field = [](void*, GufoChatHostField, int32_t, const uint8_t*,
                       size_t) { return GUFO_CHAT_HOST_OK; },
      .sampling = [](void*, int32_t, const GufoChatSampling*) { return 0; },
      .emit = [](void*, const GufoChatEvent*) { return 0; },
      .reject = [](void*, const GufoChatRejection*) {},
  };
  (void)gufo_chat_decode(static_cast<GufoChatApi>(route % 3), data, len,
                         &defaults, &host, nullptr);
}

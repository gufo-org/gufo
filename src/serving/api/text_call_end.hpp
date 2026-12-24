#ifndef GUFO_SERVING_API_TEXT_CALL_END_HPP_
#define GUFO_SERVING_API_TEXT_CALL_END_HPP_

#include <gufo/api.h>

#include <cstdint>
#include <exception>
#include <stdexcept>
#include <string>
#include <string_view>

#include "src/formats/json/cpp/json.hpp"
#include "src/serving/api/model_service_host.hpp"
#include "src/serving/text/chat_request.hpp"
#include "src/serving/text/sampling_request.hpp"

namespace gufo::server {

/// The sink of one call.
struct End {
  GufoApiTextEndedFn ended;
  void* out;

  void operator()(std::uint32_t end, std::string_view text = {}) const {
    Send({.end = end, .text = Slice(text)});
  }
  void Count(std::uint64_t count, const std::uint32_t* tokens = nullptr) const {
    GufoApiTextEnded value{};
    value.count = count;
    value.tokens = tokens;
    Send(value);
  }
  void Reject(const RefusedRequest& reply) const {
    const auto body = json::parse(reply.body);
    const auto* error = body.find("error");
    const std::string code =
        error == nullptr ? std::string() : error->member_str("code");
    GufoApiTextEnded value{};
    value.end = GUFO_API_END_REJECTED;
    value.text = Slice(reply.body);
    value.status = reply.status;
    value.code = Slice(code);
    Send(value);
  }
  void RejectSampling(const SamplingRequestError& error) const {
    GufoApiTextEnded value{};
    value.end = GUFO_API_END_REJECTED;
    value.text = Slice(error.message);
    value.status = 400;
    value.code = Slice(error.code);
    Send(value);
  }
  void Fail(const TextGenerationError& error) const {
    Send({.end = GUFO_API_END_GENERATION,
          .text = Slice(std::string_view(error.what())),
          .status = error.http_status(),
          .code = Slice(std::string_view(error.stable_code())),
          .retryable = error.retryable(),
          .has_required_bytes = error.required_bytes().has_value(),
          .has_remaining_bytes = error.remaining_bytes().has_value(),
          .required_bytes = error.required_bytes().value_or(0),
          .remaining_bytes = error.remaining_bytes().value_or(0)});
  }

private:
  void Send(const GufoApiTextEnded& value) const { ended(out, &value); }
};

/// Runs a call and sends how an exception ended it.
template<class F>
void Guard(const End& end, const F& call) noexcept {
  try {
    call();
  } catch (const TextGenerationError& error) {
    end.Fail(error);
  } catch (const std::length_error& error) {
    end(GUFO_API_END_TOO_LONG, error.what());
  } catch (const std::invalid_argument& error) {
    end(GUFO_API_END_INVALID, error.what());
  } catch (const std::exception& error) {
    end(GUFO_API_END_THREW, error.what());
  } catch (...) {
    end(GUFO_API_END_UNKNOWN);
  }
}

}  // namespace gufo::server

#endif  // GUFO_SERVING_API_TEXT_CALL_END_HPP_

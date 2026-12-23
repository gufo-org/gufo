#ifndef GUFO_TESTS_SUPPORT_MODEL_API_TEST_SUPPORT_HPP_
#define GUFO_TESTS_SUPPORT_MODEL_API_TEST_SUPPORT_HPP_

// In-tree test support fixtures for model API tests.
// Wraps HTTP and serving internals so model test sources do not include
// headers under src/cli/. Excluded from the public extension API and production
// builds.

#include "src/serving/api/api_routes.hpp"
#include "src/serving/api/audio_asr_api.hpp"
#include "src/serving/api/audio_tts_api.hpp"
#include "src/serving/api/embeddings_api.hpp"
#include "src/serving/api/image_api.hpp"
#include "src/serving/api/sdapi.hpp"
#include "src/serving/audio/cpp/asr_service.hpp"
#include "src/serving/audio/cpp/audio_stream.hpp"
#include "src/serving/audio/cpp/tts_service.hpp"
#include "src/serving/embed/cpp/embedding_service.hpp"

namespace gufo::test {

// Test support marker function verifying link against gufo_test_support.
const char* ModelApiTestSupportVersion();

}  // namespace gufo::test

#endif  // GUFO_TESTS_SUPPORT_MODEL_API_TEST_SUPPORT_HPP_

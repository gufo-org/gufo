#ifndef GUFO_RUNTIME_CONSTRAINT_CONSTRAINT_ERROR_HPP_
#define GUFO_RUNTIME_CONSTRAINT_CONSTRAINT_ERROR_HPP_

#include <stdexcept>

namespace gufo::sampling {

/// A constraint that cannot go on while a request decodes: a grammar or
/// token-mask work limit, no valid next token, or a token it refuses. It
/// follows from the request's grammar, state and the vocabulary alone, so it
/// fails that request only; under TP=2 both ranks reach it at the same point.
class ConstraintRuntimeError : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

/// The schema is valid but no value satisfies it.
class JsonSchemaEmpty : public std::invalid_argument {
public:
  using std::invalid_argument::invalid_argument;
};

}  // namespace gufo::sampling

#endif  // GUFO_RUNTIME_CONSTRAINT_CONSTRAINT_ERROR_HPP_

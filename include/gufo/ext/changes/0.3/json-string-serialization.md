# Ordered JSON string serialization

Extensions using `<gufo/ext/json.hpp>` can rebuild to pick up faster `Value::dump()` and `Value::tojson()` for strings and object keys that require no JSON escaping. Both methods preserve member order, number spelling modes, spacing and escaping.

#include "src/runtime/constraint/json_tool_tags.hpp"

#include <set>
#include <stdexcept>
#include <utility>

#include "src/runtime/constraint/json_schema_work.hpp"

namespace gufo::sampling {
namespace {

[[noreturn]] void Invalid(std::string_view message) {
  throw std::invalid_argument("JSON Schema: " + std::string(message));
}

// llama.cpp's COMMON_RECURSIVE_LIMIT; deeper schemas are not strings, and
// deeper values are JSON.
constexpr std::size_t kMaxDepth = 64;

// The string formats llama.cpp's schema reader knows.
bool StringFormat(const json::Value& schema) {
  const auto* format = schema.find("format");
  if (format == nullptr || !format->is_string())
    return false;
  const auto& name = format->str();
  return name == "date" || name == "time" || name == "date-time" ||
         name == "uuid" ||
         (name.size() == 5 && name.starts_with("uuid") && name[4] >= '1' &&
          name[4] <= '5');
}

bool HasProperties(const json::Value& schema) {
  const auto* extra = schema.find("additionalProperties");
  return schema.contains("properties") ||
         (extra != nullptr && !(extra->is_bool() && extra->as_bool()));
}

// `schema` as llama.cpp reads it with no constraint at all.
bool Unconstrained(const json::Value& schema) {
  if (schema.is_bool())
    return schema.as_bool();
  if (!schema.is_object())
    return false;
  for (const auto* key :
       {"$ref", "oneOf", "anyOf", "type", "const", "enum", "allOf", "items",
        "prefixItems", "pattern", "minLength", "maxLength"})
    if (schema.contains(key))
      return false;
  return !HasProperties(schema) && !StringFormat(schema);
}

const json::Value* Target(const json::Value& root, const json::Value& schema,
                          JsonSchemaWork& work) {
  try {
    return JsonConstraint::ResolveReference(root, *schema.find("$ref"), work);
  } catch (const std::invalid_argument&) {
    return nullptr;
  }
}

class StringCheck {
public:
  StringCheck(const json::Value& root, JsonSchemaWork& work)
      : root_(root), work_(work) {}

  // With `kind`, one alternative of the schema's type list.
  bool MayBe(const json::Value& schema, const json::Value* kind = nullptr) {
    if (++depth_ > kMaxDepth || !schema.is_object()) {
      --depth_;
      return false;
    }
    const bool result = Classify(schema, kind);
    --depth_;
    return result;
  }

private:
  bool Classify(const json::Value& schema, const json::Value* kind) {
    work_.Search(schema);
    if (kind == nullptr) {
      if (schema.contains("$ref")) {
        // A cycle is taken as not a string, as in llama.cpp.
        const auto* target = Target(root_, schema, work_);
        if (target == nullptr || !visited_.insert(target).second)
          return false;
        const bool result = MayBe(*target);
        visited_.erase(target);
        return result;
      }
      const auto* choices = schema.find("oneOf");
      if (choices == nullptr)
        choices = schema.find("anyOf");
      if (choices != nullptr) {
        if (!choices->is_array())
          return false;
        for (const auto& choice : choices->items())
          if (MayBe(choice))
            return true;
        return false;
      }
      if (const auto* kinds = schema.find("type");
          kinds != nullptr && kinds->is_array()) {
        for (const auto& alternative : kinds->items())
          if (alternative.is_string() && MayBe(schema, &alternative))
            return true;
        return false;
      }
    }
    if (const auto* constant = schema.find("const"))
      return constant->is_string();
    if (const auto* values = schema.find("enum")) {
      if (!values->is_array())
        return false;
      work_.Search(*values);
      for (const auto& value : values->items())
        if (value.is_string())
          return true;
      return false;
    }
    if (kind == nullptr)
      kind = schema.find("type");
    const std::string type =
        kind != nullptr && kind->is_string() ? kind->str() : "";
    const bool all_of = schema.contains("allOf");
    if (type == "string")
      return !all_of || Parts(schema);
    if (type == "object")
      return !HasProperties(schema) && all_of && Parts(schema);
    if (!type.empty() || HasProperties(schema))
      return false;
    if (all_of)
      return Parts(schema);
    if (schema.contains("items") || schema.contains("prefixItems"))
      return false;
    return schema.contains("pattern") || schema.contains("minLength") ||
           schema.contains("maxLength") || StringFormat(schema);
  }

  // Every constraining part of an allOf allows a string, and one does.
  bool Parts(const json::Value& schema) {
    const auto* parts = schema.find("allOf");
    if (!parts->is_array())
      return false;
    work_.Search(*parts);
    bool any = false;
    for (const auto& part : parts->items()) {
      work_.Search(part);
      if (Unconstrained(part))
        continue;
      if (!MayBe(part))
        return false;
      any = true;
    }
    return any;
  }

  const json::Value& root_;
  JsonSchemaWork& work_;
  std::set<const json::Value*> visited_;
  std::size_t depth_{0};
};

XmlValue Json(const json::Value* schema) {
  return {.kind = XmlValue::Kind::kJson, .schema = schema};
}

XmlValue Plan(const json::Value& root, const json::Value& schema,
              std::string_view item, const XmlSchemaStore& store,
              JsonSchemaWork& work, std::size_t depth) {
  if (MayBeString(root, schema, work))
    return {.kind = XmlValue::Kind::kText};
  if (!schema.is_object())
    return Json(nullptr);
  work.Search(schema);
  // A reference, an intersection, a const or enum, a tuple, an object
  // without declared properties and a scalar are JSON, as in llama.cpp,
  // whose value_of follows no reference.
  if (depth > kMaxDepth || schema.contains("$ref"))
    return Json(&schema);
  const auto* choices = schema.find("oneOf");
  if (choices == nullptr)
    choices = schema.find("anyOf");
  if (choices != nullptr && choices->is_array()) {
    XmlValue choice{.kind = XmlValue::Kind::kChoice};
    for (const auto& alternative : choices->items())
      choice.children.push_back(
          Plan(root, alternative, item, store, work, depth + 1));
    return choice;
  }
  if (const auto* kinds = schema.find("type");
      kinds != nullptr && kinds->is_array()) {
    // {"type": ["a", "b"], ...} is {"anyOf": [{"type": "a", ...}, ...]}.
    XmlValue choice{.kind = XmlValue::Kind::kChoice};
    for (const auto& kind : kinds->items()) {
      // Each type reads only its own keywords, as llama.cpp's builders do.
      work.Search(schema);
      const std::string type = kind.is_string() ? kind.str() : "";
      auto alternative = json::Value::object();
      for (const auto& [key, value] : schema.members()) {
        const bool applies = key == "properties" || key == "required" ||
                                     key == "additionalProperties"
                                 ? type == "object"
                             : key == "items" || key == "prefixItems" ||
                                     key == "minItems" || key == "maxItems"
                                 ? type == "array"
                             : key == "minimum" || key == "maximum" ||
                                     key == "exclusiveMinimum" ||
                                     key == "exclusiveMaximum" ||
                                     key == "multipleOf"
                                 ? type == "integer" || type == "number"
                             : key == "pattern" || key == "format" ||
                                     key == "minLength" || key == "maxLength"
                                 ? type == "string"
                                 : true;
        if (!applies)
          continue;
        work.Charge(detail::kByteWork * key.size());
        work.Copy(value);
        alternative.append_member(key, value);
      }
      alternative["type"] = kind;
      choice.children.push_back(Plan(root, store(std::move(alternative)), item,
                                     store, work, depth + 1));
    }
    return choice;
  }
  if (schema.contains("const") || schema.contains("enum"))
    return Json(&schema);
  const auto* kind = schema.find("type");
  const std::string type =
      kind != nullptr && kind->is_string() ? kind->str() : "";
  const bool all_of = schema.contains("allOf");
  const bool object = type == "object" ? HasProperties(schema) || !all_of
                                       : type.empty() && HasProperties(schema);
  const bool array =
      type == "array" ||
      (type.empty() && !object && !all_of &&
       (schema.contains("items") || schema.contains("prefixItems")));
  XmlValue elements{.kind = XmlValue::Kind::kElements};
  if (object) {
    const auto* properties = schema.find("properties");
    if (properties == nullptr || !properties->is_object() ||
        properties->empty())
      return Json(&schema);
    std::set<std::string> required;
    if (const auto* names = schema.find("required");
        names != nullptr && names->is_array()) {
      work.Copy(*names);
      for (const auto& name : names->items())
        if (name.is_string())
          required.insert(name.str());
    }
    for (const auto& [name, property] : properties->members()) {
      auto value = Plan(root, property, item, store, work, depth + 1);
      value.tag = name;
      value.required = required.contains(name);
      elements.children.push_back(std::move(value));
    }
    return elements;
  }
  if (array) {
    // "items" wins over "prefixItems"; a list of schemas is a tuple.
    const auto* items = schema.find("items");
    if (items == nullptr)
      items = schema.find("prefixItems");
    if (items != nullptr && items->is_array())
      return Json(&schema);
    auto value = items != nullptr
                     ? Plan(root, *items, item, store, work, depth + 1)
                     : Json(nullptr);
    value.tag = std::string(item);
    elements.children.push_back(std::move(value));
    return elements;
  }
  return Json(&schema);
}

}  // namespace

void CheckTaggedArguments(const JsonConstraint::TaggedArguments& tags) {
  // A closer is value_close or, instead, both per-key parts.
  const bool keyed = !tags.value_close_prefix.empty();
  if (tags.parameter_open.empty() || tags.raw_value_open.empty() ||
      tags.typed_value_open.empty() ||
      tags.raw_value_open.front() != tags.typed_value_open.front() ||
      tags.value_close.empty() != keyed ||
      keyed == tags.value_close_suffix.empty())
    Invalid(
        "tagged arguments need nonempty tags whose value openers share their "
        "first byte, and value_close or value_close_prefix/_suffix");
  // Nested elements close with their own keys, and their tags carry no type.
  if (!tags.xml_item.empty() &&
      (!keyed || tags.raw_value_open != tags.typed_value_open))
    Invalid("xml_item needs equal value openers and per-key closers");
}

bool MayBeString(const json::Value& root, const json::Value& schema,
                 JsonSchemaWork& work) {
  return StringCheck(root, work).MayBe(schema);
}

XmlValue PlanXmlValue(const json::Value& root, const json::Value& schema,
                      std::string_view item, const XmlSchemaStore& store,
                      JsonSchemaWork& work) {
  return Plan(root, schema, item, store, work, 0);
}

}  // namespace gufo::sampling

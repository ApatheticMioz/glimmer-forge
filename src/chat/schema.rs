//! ATEM parameter-schema classification and typed value decoding.

use rustc_hash::FxHashMap;
use serde_json::Value;

/// Expected JSONSchema parameter type for schema-aware ATEM parameter decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ParamSchemaKind {
    StringOnly,
    NumberOrInt,
    Boolean,
    JsonStructured,
    Any,
}

pub(crate) fn build_param_schema_map(tools: Option<&[Value]>) -> FxHashMap<(String, String), ParamSchemaKind> {
    let mut map = FxHashMap::default();
    let Some(tlist) = tools else {
        return map;
    };

    let mut register_fn = |fname: &str, f: &Value| {
        let params = f.get("parameters").or_else(|| f.get("input_schema"));
        let Some(props) = params.and_then(|p| p.get("properties")).and_then(|v| v.as_object()) else {
            return;
        };
        for (pname, pschema) in props {
            let kind = classify_param_schema(pschema);
            map.insert((fname.to_string(), pname.clone()), kind);
        }
    };

    for tool in tlist {
        if tool.get("type").and_then(|v| v.as_str()) == Some("namespace") {
            let ns = tool.get("name").and_then(|v| v.as_str()).unwrap_or("");
            if let Some(mems) = tool.get("tools").and_then(|v| v.as_array()) {
                for m in mems {
                    let f = m.get("function").unwrap_or(m);
                    let mname = f.get("name").and_then(|v| v.as_str()).unwrap_or("");
                    if !mname.is_empty() {
                        register_fn(&format!("{}.{}", ns, mname), f);
                        register_fn(mname, f);
                    }
                }
            }
        } else {
            let f = tool.get("function").unwrap_or(tool);
            if let Some(fname) = f.get("name").and_then(|v| v.as_str()) {
                if !fname.is_empty() {
                    register_fn(fname, f);
                }
            }
        }
    }
    map
}

pub(crate) fn classify_param_schema(schema: &Value) -> ParamSchemaKind {
    if let Some(t) = schema.get("type") {
        match t {
            Value::String(s) => match s.as_str() {
                "string" => return ParamSchemaKind::StringOnly,
                "integer" | "number" => return ParamSchemaKind::NumberOrInt,
                "boolean" => return ParamSchemaKind::Boolean,
                "array" | "object" => return ParamSchemaKind::JsonStructured,
                _ => return ParamSchemaKind::Any,
            },
            Value::Array(arr) => {
                let non_null: Vec<&str> = arr
                    .iter()
                    .filter_map(|v| v.as_str())
                    .filter(|&s| s != "null")
                    .collect();
                if non_null.len() == 1 {
                    return match non_null[0] {
                        "string" => ParamSchemaKind::StringOnly,
                        "integer" | "number" => ParamSchemaKind::NumberOrInt,
                        "boolean" => ParamSchemaKind::Boolean,
                        "array" | "object" => ParamSchemaKind::JsonStructured,
                        _ => ParamSchemaKind::Any,
                    };
                }
            }
            _ => {}
        }
    }
    ParamSchemaKind::Any
}

/// Decode an `<atem:parameter>` raw body without ever stripping leading/trailing whitespace on strings!
pub(crate) fn decode_atem_param_value(raw_val: &str, kind: ParamSchemaKind) -> Value {
    match kind {
        ParamSchemaKind::StringOnly => Value::String(raw_val.to_string()),
        ParamSchemaKind::Boolean => {
            let t = raw_val.trim();
            match t {
                "true" => Value::Bool(true),
                "false" => Value::Bool(false),
                "null" => Value::Null,
                _ => Value::String(raw_val.to_string()),
            }
        }
        ParamSchemaKind::NumberOrInt => {
            let t = raw_val.trim();
            if t == "null" {
                return Value::Null;
            }
            if let Ok(v) = serde_json::from_str::<Value>(t) {
                if v.is_number() {
                    return v;
                }
            }
            Value::String(raw_val.to_string())
        }
        ParamSchemaKind::JsonStructured => {
            let t = raw_val.trim();
            if let Ok(v) = serde_json::from_str::<Value>(t) {
                if v.is_object() || v.is_array() || v.is_null() {
                    return v;
                }
            }
            Value::String(raw_val.to_string())
        }
        ParamSchemaKind::Any => {
            // Preserve exact whitespace on strings; only parse unambiguous JSON structures/scalars
            let t = raw_val.trim();
            if t.is_empty() {
                return Value::String(raw_val.to_string());
            }
            // If raw_val itself has leading/trailing spaces around non-bracket text, treat as string!
            let starts_struct = t.starts_with('{') || t.starts_with('[');
            if starts_struct {
                if let Ok(v) = serde_json::from_str::<Value>(t) {
                    return v;
                }
            } else if raw_val == t {
                if let Ok(v) = serde_json::from_str::<Value>(t) {
                    if v.is_boolean() || v.is_number() || v.is_null() {
                        return v;
                    }
                }
            }
            Value::String(raw_val.to_string())
        }
    }
}

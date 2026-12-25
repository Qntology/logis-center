use super::canonical::RELAY_ZERO_EMPTY_KEYS;
use serde_json::Value;

pub fn merge_node(obj1: &Value, obj2: &Value) -> Value {
    let mut merged = obj1.clone();
    if let (Some(m_obj), Some(o2_obj)) = (merged.as_object_mut(), obj2.as_object()) {
        for (k, v) in logis_schema::json_order::sorted_iter(o2_obj) {
            let is_empty = match v {
                Value::Null => true,
                Value::String(s) => s.is_empty(),
                // 0 이 "아직 모름"인 것은 연결 · 상태 · 시각뿐입니다. 재고와 할인의 0 은 화면이 말한 값입니다(품절)
                Value::Number(n) => n.as_f64() == Some(0.0) && RELAY_ZERO_EMPTY_KEYS.contains(&k.as_str()),
                _ => false,
            };
            if !is_empty {
                m_obj.insert(k.clone(), v.clone());
            }
        }
    }
    merged
}
import json
import unittest

from llm.json_repair import (
    MultipleJSONObjectsError,
    NoJSONObjectError,
    extract_single_json_object,
    json_loads_single_object,
)


class JSONRepairTest(unittest.TestCase):
    def test_extracts_single_fenced_json_object(self):
        result = extract_single_json_object(
            '```json\n{"type":"final_response","content":"ok"}\n```'
        )

        self.assertTrue(result.repaired)
        self.assertEqual(result.json_text, '{"type":"final_response","content":"ok"}')
        self.assertIn("Markdown", result.repair_reason)

    def test_extracts_single_json_object_with_wrapping_text(self):
        payload, result = json_loads_single_object(
            '结果如下：\n{"needs_tools": true, "categories": [], "keywords": [], "reason": "ok"}\n请查收。'
        )

        self.assertTrue(result.repaired)
        self.assertTrue(payload["needs_tools"])
        self.assertIn("非 JSON 文本", result.repair_reason)

    def test_accepts_unescaped_control_characters_in_json_string(self):
        payload, result = json_loads_single_object(
            '{"type": "final_response", "content": "第一行\n第二行"}'
        )

        self.assertEqual(payload["content"], "第一行\n第二行")
        self.assertFalse(result.repaired)

    def test_repairs_bare_string_object_as_list(self):
        payload, result = json_loads_single_object(
            '{"boundary_conditions": {"第一项", "第二项"}, "count": 1}'
        )

        self.assertTrue(result.repaired)
        self.assertEqual(payload["boundary_conditions"], ["第一项", "第二项"])
        self.assertIn("裸字符串", result.repair_reason)

    def test_rejects_multiple_json_objects(self):
        with self.assertRaises(MultipleJSONObjectsError):
            extract_single_json_object(
                '{"type":"tool_call","tool_name":"echo","arguments":{},"reason":"a"}\n'
                '{"type":"tool_call","tool_name":"echo","arguments":{},"reason":"a"}'
            )

    def test_does_not_fix_malformed_json(self):
        with self.assertRaises(json.JSONDecodeError):
            extract_single_json_object('{"type":"final_response","content":"ok",}')

    def test_rejects_missing_json_object(self):
        with self.assertRaises(NoJSONObjectError):
            extract_single_json_object("not json")


if __name__ == "__main__":
    unittest.main()

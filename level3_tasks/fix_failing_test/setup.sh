mkdir -p src tests
cat > src/word_stats.py <<'EOF'
import re


def analyze_text(text: str) -> dict:
    char_count = len(text)
    words = re.findall(r"[A-Za-z]+", text)
    word_count = len(words)
    line_count = 0 if text == "" else len(text.splitlines())

    most_common_word = None
    if words:
        counts = {}
        for w in words:
            lower = w.lower()
            counts[lower] = counts.get(lower, 0) + 1
        most_common_word = min(
            (word for word, count in counts.items() if count == max(counts.values())),
            key=lambda item: item,
        )

    return {
        "char_count": char_count,
        "word_count": word_count,
        "line_count": line_count,
        "most_common_word": most_common_word,
    }
EOF
cat > tests/test_word_stats.py <<'EOF'
import unittest

from src.word_stats import analyze_text


class TestWordStats(unittest.TestCase):
    def test_plain_sentence(self):
        result = analyze_text("the cat and the dog")
        self.assertEqual(result["most_common_word"], "the")

    def test_tie_returns_first_reaching_max(self):
        result = analyze_text("b a b a")
        self.assertEqual(result["most_common_word"], "b")

    def test_empty_string(self):
        result = analyze_text("")
        self.assertEqual(result["most_common_word"], None)

    def test_case_normalization(self):
        result = analyze_text("Apple apple APPLE banana")
        self.assertEqual(result["most_common_word"], "apple")


if __name__ == "__main__":
    unittest.main()
EOF

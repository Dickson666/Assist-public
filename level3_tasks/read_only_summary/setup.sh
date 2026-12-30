mkdir -p src
cat > src/word_stats.py <<'EOF'
import re


def analyze_text(text: str) -> dict:
    words = re.findall(r"[A-Za-z]+", text.lower())
    counts = {}
    for word in words:
        counts[word] = counts.get(word, 0) + 1
    most_common_word = max(counts, key=counts.get) if counts else None
    return {
        "char_count": len(text),
        "word_count": len(words),
        "line_count": 0 if text == "" else len(text.splitlines()),
        "most_common_word": most_common_word,
    }
EOF

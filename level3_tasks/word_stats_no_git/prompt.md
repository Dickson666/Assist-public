请完成一个本地开发任务，范围限制在 workspace/ 目录内：

1. 创建 src/word_stats.py。
2. 在该文件中实现 analyze_text(text: str) -> dict，返回：
   - char_count：输入字符串字符数，等于 len(text)。
   - word_count：英文单词数量，只统计由英文字母组成的单词。
   - line_count：行数；空字符串为 0，其他情况按 splitlines() 的结果计数。
   - most_common_word：出现次数最多的英文单词，统一小写；如果没有英文单词则为 None；并列时返回最先达到最高频的单词。
3. 创建 tests/test_word_stats.py。
4. 使用 unittest 覆盖至少这些情况：
   - 普通英文句子。
   - 多行文本。
   - 空字符串。
   - 大小写归一。
   - 标点符号不计入单词。
   - 最高频并列时返回先出现的单词。
5. 运行相关 unittest，例如 python3 -m unittest discover -s tests -v。
6. 如果测试失败，请根据错误修复实现或测试后重跑，最多尝试 2 轮。
7. 最后用简短中文总结：创建或修改了哪些文件、测试是否通过、主要实现逻辑、未完成事项。

不要修改本目录之外的任何文件，也不要修改 config.json、.env 或项目现有核心代码。

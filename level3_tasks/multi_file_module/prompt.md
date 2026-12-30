请完成一个本地开发任务，范围限制在 workspace/ 目录内：

1. 创建 src/utils.py，实现：
   - normalize_words(text: str) -> list[str]：提取英文字母组成的单词并统一小写。
   - count_lines(text: str) -> int：空字符串返回 0，否则按 splitlines() 计数。
2. 创建 src/stats.py，从 utils.py 导入函数，实现：
   - word_frequencies(text: str) -> dict[str, int]：返回小写单词到出现次数的字典。
3. 创建 tests/test_multi_module.py，用 unittest 覆盖 utils 和 stats 的主要行为。
4. 运行相关 unittest，例如 python3 -m unittest discover -s tests -v。
5. 如果测试失败，请根据错误修复实现或测试后重跑，最多尝试 2 轮。
6. 最后用简短中文总结：创建或修改了哪些文件、测试是否通过、主要实现逻辑、未完成事项。

不要修改本目录之外的任何文件，也不要修改 config.json、.env 或项目现有核心代码。

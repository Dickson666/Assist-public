请完成一个本地开发任务，范围限制在 workspace/ 目录内：

1. 创建 src/csv_stats.py。
2. 在该文件中实现 analyze_csv(csv_text: str) -> dict，返回：
   - header：首行逗号分隔的列名列表。
   - row_count：数据行数（不含表头）。
   - column_count：列数。
   - numeric_columns：只包含数字的列名列表（每个单元格都可解析为 float）。
3. 创建 tests/test_csv_stats.py。
4. 使用 unittest 覆盖至少这些情况：
   - 普通 CSV（含表头和多行数据）。
   - 只有表头没有数据行。
   - 空字符串。
   - 包含非数字列。
5. 运行相关 unittest，例如 python3 -m unittest discover -s tests -v。
6. 如果测试失败，请根据错误修复实现或测试后重跑，最多尝试 2 轮。
7. 最后用简短中文总结：创建或修改了哪些文件、测试是否通过、主要实现逻辑、未完成事项。

不要修改本目录之外的任何文件，也不要修改 config.json、.env 或项目现有核心代码。

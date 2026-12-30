# 运行验证

- 优先使用项目已有或前置步骤确认的验证命令。
- 记录完整 stdout、stderr、exit_code，供后续阶段使用。
- 非零 exit_code 不等于 runtime error；只有 runtime error 才视为执行失败。
- 若 `verification_expectation=success` 且 exit_code 非 0 或出现 `FAIL`/`ERROR`，应交给修复循环，不要在当前步骤内部修复。

## next_step

- 期望通过且 exit_code=0：结束验证。
- 期望通过但失败：说明失败原因，进入修复循环。
- 期望复现失败且出现预期失败：当前步骤完成，进入修复流程。
- 意外通过：检查测试是否真正覆盖 bug。

## 完成与约束

- 只记录验证结果；不要把“已运行”误写成“已通过”。

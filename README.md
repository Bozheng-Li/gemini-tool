# Gemini 工具调用兼容修复（DSH）

## 1.1.0：基于真实请求修复 CASA Native 分片

2026-11-29 对现有 `hajimi / gemini-4-carbon` 的真实请求确认：CASA Native SSE 将同一次调用拆成 `{name:"probe_echo",args:{}}` 和 `{name:"",args:{...}}`，且没有 upstream call ID。pi-ai 每个 part 都创建新工具调用并补不同 ID；因此只在 DSH block 层检查相同 ID 不能解决这个问题，也不能安全地靠相邻位置猜名称。

本版使用 DSH Host 的 `llm/stream` waterfall 进入 AsyncLocalStorage 请求作用域，包装当前进程的 fetch；只有该作用域中，且 URL 严格匹配 `https://apikey.casa/v1beta/models/gemini-*:streamGenerateContent` 的 POST，才改取同一模型的 `:generateContent` 完整响应。请求正文、认证头、取消信号仍来自原 DSH Google SDK；不读取凭据文件，不变更 profile 的供应商地址，不启动另一个服务。

完整响应校验后作为单个 SSE 事件交回现有 SDK，保留调用名称、参数、finish reason、usage 和 thought signatures。不伪装逐 token 输出；此路由需要等待整包生成。超时为 240 秒（低于默认 DSH 300 秒 idle watchdog），响应限 32 MiB。HTTP 错误透传，HTTP 200 错误体、非法 JSON、不完整响应和无名函数均拒绝。

## DSH block 安全保护

- 重复源 index 的完整独立 block 分配新输出索引。
- 未被传输修复覆盖的无名 block，仅当非空 ID 与前一个命名调用完全一致时合并；不猜测不同 ID 的调用归属。
- 工具流缺少终止 finish、block 不完整、参数非对象、回放签名映射缺项或有歧义时 fail closed。
- 其他供应商请求、CASA 的 Chat/Responses 请求不改传输方式。Gemini block 安全保护按 provider/model 中的 Google/Gemini 名称匹配。
- 已存在于 append-only 历史中的坏调用不会被改写；历史检查拒绝时需新会话。

设计参考 [MagPie CASA Gemini 兼容项目](https://github.com/alanbulan/magpie-casa-gemini-compat) 的同步整包策略；这里是 DSH Host bundle，不依赖 MagPie MCP，不加入缓存估算或更换模型。

## 验证

离线测试：`node --test test/normalizer.test.mjs test/native-transport.test.mjs test/integration-production.mjs`。桌面 ASAR 生产集成需要使用 DSH 随附 Electron Node，设置 `ELECTRON_RUN_AS_NODE=1`；Windows GUI-subsystem 运行时须用 Start-Process -Wait 并重定向输出，不能只用 `&` 就宣称通过。

真实测试（会产生模型用量，仅合成无副作用工具）：Native 流式故障复现；Native 同步单工具及回传成功；生产 PiAiAdapter + Google SDK + 本插件 + BlockAssembler 的三次同名工具调用和下一轮结果回传通过（Carbon）。Neon 补测由上游返回 HTTP 404：当前账户组无可用该模型，未通过且未自动切换模型。未验证全部模型、长上下文、真实文件工具和 GUI 点击链路。真实测试报告在工作目录，未记录密钥或用户对话。

更新 bundle 后以插件管理器 application/nextStep 为准判断是否已加载；不要把磁盘文件已更新误称为当前 Host 已换代码。

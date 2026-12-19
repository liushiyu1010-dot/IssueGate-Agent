# IssueGate Agent

IssueGate 是面向 GitHub Issue 的证据驱动分诊与研发准入 Agent。它读取 Issue、评论、源码和文档等上下文，通过混合检索与有预算约束的工作流生成可追溯的处理建议，帮助维护者判断任务是否适合进入后续开发。

## 产品界面与系统架构

### Windows 客户端工作台

![IssueGate Windows 客户端工作台](assets/showcase/issuegate-client-workbench.png)

### 系统框架

![IssueGate 系统框架图](assets/showcase/issuegate-system-architecture.png)

## 能力概览

- FastAPI 提供网页与分析 API，并以只读方式访问 GitHub。
- 使用 SQLite FTS5/BM25 做关键词检索，结合 BGE-M3 语义向量检索，并以 RRF 合并候选。
- 使用 LangGraph 编排理解、规划、取证、证据评估和决策步骤，配置工具调用与重规划上限。
- 将模型结构化输出通过 Pydantic 校验，并以确定性规则检查开发准入条件。
- 展示证据引用、信息缺口和人工可复核的处理建议。

## 架构流程

```text
GitHub Issue
    -> 读取问题、评论及仓库资料
    -> BM25 + BGE-M3 混合检索
    -> LangGraph 工具编排和证据评估
    -> Pydantic 输出校验与开发准入规则
    -> 展示结论、引用和下一步建议
```

## 本地运行

需要 Python 3.10 或更高版本。

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,hybrid]"
$env:DEEPSEEK_API_KEY="your-key"
uvicorn issuegate.api:app --host 127.0.0.1 --port 8000
```

打开 `http://127.0.0.1:8000` 使用网页界面，`http://127.0.0.1:8000/docs` 查看 API 文档。实时分析需要配置 DeepSeek API Key；分析 GitHub 仓库时，可选配置 `GITHUB_TOKEN` 以提高公开 API 限额。`.env.example` 列出支持的环境变量。请通过环境变量或本地密钥管理工具配置凭据，不要提交实际密钥。

运行单元测试：

```powershell
python -m pip install -e ".[dev,hybrid]"
pytest
```

## 评测与使用边界

仓库不包含原项目内部使用的冻结评测集、服务器镜像、生产部署凭据或部署快照。该代码是项目源码展示版。分析结果仅供维护者复核，不能替代代码审查、测试或人工决策；评测样本不代表生产请求分布或线上服务指标。

## 许可证

本源码采用 MIT License。第三方 Python 依赖及预训练模型遵循各自的许可证和使用条款。

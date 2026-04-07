# OntA2A — 增强版论文大纲
# 包含三个加强点：SHACL 约束、置信度建模、真实数据

## 论文标题
OntA2A: Multi-Layer Neurosymbolic Verification of Agent Interoperability in the Agent2Agent Protocol

## 论文结构 (LNCS, 15页)

### 1. Introduction (2页)
- Agentic AI 兴起 → A2A 协议让 Agent 互相发现协作
- 痛点: LLM 推荐的 Agent 可能模态不兼容、组合不可行
- **新增痛点**: 即使类型匹配，细粒度约束也可能不满足（如语言对、文件格式）
- 我们的贡献:
  1. Neurosymbolic 框架: LLM 发现 + OWL/SHACL 双层验证
  2. 带置信度的自动形式化（解决 error propagation）
  3. 在合成+真实 Agent Card 上的评估

### 2. Related Work (2页)
- 2.1 Agent Interoperability (A2A, MCP, ACP, FIPA)
- 2.2 Semantic Web Service Matching (OWL-S, WSMO) — 解释区别
- 2.3 Neurosymbolic AI for Verification
- **2.4 SHACL for Data Quality** — SHACL 在数据验证中的应用（新增小节）

### 3. Background (1页)
- 3.1 A2A Protocol 和 Agent Card
- 3.2 OWL Subsumption
- **3.3 SHACL Shapes** — 简要介绍 SHACL 约束语言

### 4. OntA2A Framework (3.5页 — 核心)
- 4.1 Agent Capability Ontology (ACO)
  - 任务类型层次 (30 类)
  - 模态分类 (14 类)
  - 协作模式 (5 类)
  - **数据属性** (8 个，支撑 SHACL 约束)

- 4.2 Confidence-Aware Auto-Formalization (加强)
  - LLM 自报置信度
  - Self-consistency 多次采样
  - 低置信度 → 人工审核队列
  - 扩展元数据提取 (语言、格式、延迟等)

- 4.3 Two-Layer Verification (核心贡献)
  - Layer 1: OWL Subsumption — 类型兼容性 (粗粒度)
    - 任务类型匹配
    - 模态兼容性
    - 组合链验证
  - Layer 2: SHACL Constraints — 值域约束 (细粒度)
    - 翻译 agent 必须声明语言对
    - 文档 agent 必须声明支持格式
    - 异步 agent 必须声明预估时间
    - 批处理 agent 必须声明最大批量
  - 推理链生成 (proof trace)

- 4.4 Full Pipeline
  - Phase 1: LLM 宽松发现 (top-10)
  - Phase 2: 自动形式化 (带置信度)
  - Phase 3: OWL 粗粒度过滤
  - Phase 4: SHACL 细粒度验证
  - Phase 5: 排序 + 解释输出

### 5. Evaluation (4页)
8 个实验:

| 实验 | 内容 | 对应论文表格 |
|------|------|-------------|
| Exp 1-2 | Agent Discovery (P@k, R@k, MRR) | Table 1 |
| Exp 3 | Incompatibility Detection (P/R/F1/FNR) | Table 2 (核心) |
| Exp 4 | Composition Verification Accuracy | Table 3 |
| Exp 5 | Auto-Formalization Quality | Table 4 |
| **Exp 6** | **SHACL Constraint Violation Analysis** | **Table 5 (新)** |
| **Exp 7** | **Confidence vs Accuracy Correlation** | **Figure 2 (新)** |
| **Exp 8** | **Real vs Synthetic Agent Cards** | **Table 6 (新)** |

关键论点:
- Exp 3: LLM 漏检率 >> OWL 漏检率 → 形式化验证必要性
- Exp 6: SHACL 在 OWL 通过的基础上额外过滤 X% → 双层验证必要性
- Exp 7: 高置信度标注准确率显著高于低置信度 → 置信度建模有效
- Exp 8: 真实 Agent Card 的 SHACL 违反率低于合成数据 → 真实数据更规范

### 6. Discussion + Limitations (1.5页)
- OWL 验证的 false positive 分析
- SHACL shapes 的可扩展性（新领域需要新 shapes）
- 置信度校准问题（LLM 自报置信度可能过高）
- Auto-formalization 误差传播（置信度建模如何缓解）
- 本体需要领域定制
- 未来: 动态能力建模、运行时验证

### 7. Conclusion (0.5页)

## 核心卖点（审稿人视角）

1. **双层验证是新的**: OWL subsumption + SHACL constraints 的组合在 agent 发现领域没人做过
2. **置信度建模回应了最大质疑**: "auto-grounding 不准怎么办？" → 我们量化了不确定性
3. **真实数据增加了可信度**: 不是纯合成实验
4. **SHACL 增加了技术深度**: 不再只是简单的 issubclass 检查

## 摘要模板（更新版）

The Agent2Agent (A2A) protocol enables AI agents to discover and
collaborate across platforms by publishing Agent Cards. While LLM-based
matching effectively identifies candidate agents, it cannot guarantee
formal compatibility — LLMs may recommend agents with incompatible
modalities, unsupported languages, or infeasible composition chains.
We present OntA2A, a neurosymbolic framework featuring two-layer
verification: OWL subsumption for type-level compatibility and SHACL
constraints for fine-grained requirement validation. OntA2A employs
confidence-aware auto-formalization to map Agent Cards to ontology
instances, flagging uncertain annotations for human review. Evaluation
on [N] Agent Cards (including [R] real-world cards) and [M] test
scenarios shows that two-layer verification reduces incompatibility
false negatives from [X]% (LLM) to [Y]%, SHACL catches [Z]% additional
violations missed by OWL alone, and confidence-aware grounding achieves
[W]% accuracy on high-confidence annotations vs [V]% on low-confidence
ones.

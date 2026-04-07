"""
SHACL Constraint Validator
用 SHACL shapes 定义细粒度的 Agent Card 兼容性约束。
比 OWL subsumption 更强：能验证值域约束、基数约束、条件约束等。

技术贡献：
- OWL subsumption 回答 "这个 agent 是不是 NLP 类型？"
- SHACL shapes 回答 "这个 NLP agent 的配置是否满足具体要求？"
  例如：翻译 agent 是否支持目标语言？是否声明了最大延迟？
"""
import json
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class SHACLViolation:
    """一条 SHACL 约束违反"""
    shape_id: str
    severity: str  # "Violation" | "Warning" | "Info"
    focus_node: str  # agent_id
    path: str  # 违反的属性路径
    message: str
    value: Optional[str] = None


@dataclass
class SHACLReport:
    """SHACL 验证报告"""
    conforms: bool
    violations: List[SHACLViolation] = field(default_factory=list)

    @property
    def critical_violations(self):
        return [v for v in self.violations if v.severity == "Violation"]

    @property
    def warnings(self):
        return [v for v in self.violations if v.severity == "Warning"]


# ============================================================
# SHACL Shape 定义（用 Python dict 表示，不依赖 pyshacl）
# 这样避免了额外的 Java/RDF 依赖，同时保留了 SHACL 的语义
# ============================================================

SHAPES = {
    # Shape 1: 翻译 Agent 必须声明支持的语言对
    "TranslationAgentShape": {
        "target_capability": "TextTranslation",
        "constraints": [
            {
                "path": "supported_languages",
                "min_count": 1,
                "severity": "Violation",
                "message": "Translation agent MUST declare supported language pairs"
            },
            {
                "path": "supported_languages",
                "min_count": 2,
                "severity": "Warning",
                "message": "Translation agent SHOULD support at least 2 languages"
            }
        ]
    },

    # Shape 2: 接受 DocumentInput 的 Agent 必须声明支持的文件格式
    "DocumentInputShape": {
        "target_input": "DocumentInput",
        "constraints": [
            {
                "path": "supported_formats",
                "min_count": 1,
                "severity": "Violation",
                "message": "Agent accepting DocumentInput MUST declare supported file formats (pdf, docx, etc.)"
            }
        ]
    },

    # Shape 3: 异步 Agent 必须声明预估处理时间
    "AsyncAgentShape": {
        "target_collaboration": "AsynchronousTask",
        "constraints": [
            {
                "path": "estimated_duration_seconds",
                "severity": "Warning",
                "message": "Async agent SHOULD declare estimated processing duration"
            }
        ]
    },

    # Shape 4: BatchProcessing Agent 必须声明最大批量大小
    "BatchAgentShape": {
        "target_collaboration": "BatchProcessing",
        "constraints": [
            {
                "path": "max_batch_size",
                "severity": "Warning",
                "message": "Batch processing agent SHOULD declare maximum batch size"
            }
        ]
    },

    # Shape 5: 输出 StructuredDataOutput 的 Agent 必须声明 schema
    "StructuredOutputShape": {
        "target_output": "StructuredDataOutput",
        "constraints": [
            {
                "path": "output_schema",
                "severity": "Warning",
                "message": "Agent producing structured output SHOULD declare output schema format"
            }
        ]
    },

    # Shape 6: StreamingResponse Agent 必须声明是否支持取消
    "StreamingAgentShape": {
        "target_collaboration": "StreamingResponse",
        "constraints": [
            {
                "path": "supports_cancellation",
                "severity": "Info",
                "message": "Streaming agent SHOULD declare whether cancellation is supported"
            }
        ]
    },

    # Shape 7: 多轮对话 Agent 必须声明最大轮次
    "MultiTurnShape": {
        "target_collaboration": "MultiTurnDialogue",
        "constraints": [
            {
                "path": "max_turns",
                "severity": "Warning",
                "message": "Multi-turn agent SHOULD declare maximum conversation turns"
            }
        ]
    },

    # Shape 8: 代码生成 Agent 必须声明支持的编程语言
    "CodeGenShape": {
        "target_capability": "CodeGeneration",
        "constraints": [
            {
                "path": "supported_programming_languages",
                "min_count": 1,
                "severity": "Violation",
                "message": "Code generation agent MUST declare supported programming languages"
            }
        ]
    },

    # Shape 9: 组合兼容性 — 输出模态必须与下游输入模态匹配
    "CompositionCompatibilityShape": {
        "type": "composition_rule",
        "rule": "output_modality_base == input_modality_base",
        "severity": "Violation",
        "message": "Chain link output modality must be compatible with next agent's input modality"
    },

    # Shape 10: Agent Card 完整性 — 必须有 name, description, 至少一个 skill
    "AgentCardCompletenessShape": {
        "type": "card_completeness",
        "constraints": [
            {"path": "name", "min_length": 1, "severity": "Violation",
             "message": "Agent Card MUST have a non-empty name"},
            {"path": "description", "min_length": 10, "severity": "Violation",
             "message": "Agent Card MUST have a description (>=10 chars)"},
            {"path": "skills", "min_count": 1, "severity": "Violation",
             "message": "Agent Card MUST declare at least one skill"},
        ]
    }
}


class SHACLValidator:
    """
    基于 SHACL shapes 的 Agent Card 约束验证器。
    不依赖 pyshacl 库，用 Python 直接实现 SHACL 语义。
    """

    def __init__(self, shapes: dict = None):
        self.shapes = shapes or SHAPES

    def validate_card_completeness(self, card: dict) -> SHACLReport:
        """验证 Agent Card 的基本完整性"""
        violations = []
        shape = self.shapes["AgentCardCompletenessShape"]

        for constraint in shape["constraints"]:
            path = constraint["path"]
            value = card.get(path)

            if "min_length" in constraint:
                if not value or len(str(value)) < constraint["min_length"]:
                    violations.append(SHACLViolation(
                        shape_id="AgentCardCompletenessShape",
                        severity=constraint["severity"],
                        focus_node=card.get("id", "unknown"),
                        path=path,
                        message=constraint["message"],
                        value=str(value)[:50] if value else "None"
                    ))
            elif "min_count" in constraint:
                items = value if isinstance(value, list) else []
                if len(items) < constraint["min_count"]:
                    violations.append(SHACLViolation(
                        shape_id="AgentCardCompletenessShape",
                        severity=constraint["severity"],
                        focus_node=card.get("id", "unknown"),
                        path=path,
                        message=constraint["message"],
                        value=str(len(items))
                    ))

        return SHACLReport(
            conforms=not any(v.severity == "Violation" for v in violations),
            violations=violations
        )

    def validate_annotation_constraints(self, agent_id: str,
                                         annotation: dict,
                                         extended_metadata: dict = None) -> SHACLReport:
        """
        验证一个 Agent 的标注是否满足其类型对应的 SHACL 约束。
        extended_metadata: 额外的元数据（如 supported_languages, max_batch_size 等）
        """
        violations = []
        metadata = extended_metadata or {}

        for shape_id, shape in self.shapes.items():
            if shape.get("type") in ("composition_rule", "card_completeness"):
                continue

            # 检查这个 shape 是否适用于当前 agent
            applicable = False

            if "target_capability" in shape:
                if shape["target_capability"] in annotation.get("capabilities", []):
                    applicable = True
            if "target_input" in shape:
                if shape["target_input"] in annotation.get("input_modalities", []):
                    applicable = True
            if "target_output" in shape:
                if shape["target_output"] in annotation.get("output_modalities", []):
                    applicable = True
            if "target_collaboration" in shape:
                if shape["target_collaboration"] in annotation.get("collaboration_patterns", []):
                    applicable = True

            if not applicable:
                continue

            # 检查约束
            for constraint in shape.get("constraints", []):
                path = constraint["path"]
                value = metadata.get(path)

                if "min_count" in constraint:
                    items = value if isinstance(value, list) else ([] if value is None else [value])
                    if len(items) < constraint["min_count"]:
                        violations.append(SHACLViolation(
                            shape_id=shape_id,
                            severity=constraint["severity"],
                            focus_node=agent_id,
                            path=path,
                            message=constraint["message"],
                            value=str(items)
                        ))
                elif value is None:
                    # 属性缺失
                    violations.append(SHACLViolation(
                        shape_id=shape_id,
                        severity=constraint["severity"],
                        focus_node=agent_id,
                        path=path,
                        message=constraint["message"],
                        value="missing"
                    ))

        return SHACLReport(
            conforms=not any(v.severity == "Violation" for v in violations),
            violations=violations
        )

    def validate_query_agent_match(self, query_constraints: dict,
                                    agent_id: str,
                                    annotation: dict,
                                    extended_metadata: dict = None) -> SHACLReport:
        """
        验证一个 Agent 是否满足查询的细粒度约束。
        query_constraints 示例:
        {
            "required_languages": ["zh", "en"],
            "required_formats": ["pdf"],
            "max_latency_ms": 5000,
            "required_batch_support": True
        }
        """
        violations = []
        metadata = extended_metadata or {}

        # 语言约束检查
        req_langs = query_constraints.get("required_languages")
        if req_langs:
            agent_langs = set(metadata.get("supported_languages", []))
            missing = set(req_langs) - agent_langs
            if missing:
                violations.append(SHACLViolation(
                    shape_id="LanguageConstraint",
                    severity="Violation",
                    focus_node=agent_id,
                    path="supported_languages",
                    message=f"Agent missing required languages: {missing}",
                    value=str(agent_langs)
                ))

        # 文件格式约束检查
        req_formats = query_constraints.get("required_formats")
        if req_formats:
            agent_formats = set(metadata.get("supported_formats", []))
            missing = set(req_formats) - agent_formats
            if missing:
                violations.append(SHACLViolation(
                    shape_id="FormatConstraint",
                    severity="Violation",
                    focus_node=agent_id,
                    path="supported_formats",
                    message=f"Agent missing required formats: {missing}",
                    value=str(agent_formats)
                ))

        # 延迟约束检查
        max_latency = query_constraints.get("max_latency_ms")
        if max_latency is not None:
            agent_latency = metadata.get("estimated_latency_ms")
            if agent_latency and agent_latency > max_latency:
                violations.append(SHACLViolation(
                    shape_id="LatencyConstraint",
                    severity="Warning",
                    focus_node=agent_id,
                    path="estimated_latency_ms",
                    message=f"Agent latency {agent_latency}ms exceeds required {max_latency}ms",
                    value=str(agent_latency)
                ))

        # 批处理约束
        if query_constraints.get("required_batch_support"):
            if "BatchProcessing" not in annotation.get("collaboration_patterns", []):
                violations.append(SHACLViolation(
                    shape_id="BatchConstraint",
                    severity="Violation",
                    focus_node=agent_id,
                    path="collaboration_patterns",
                    message="Query requires batch processing but agent doesn't support it",
                    value=str(annotation.get("collaboration_patterns", []))
                ))

        return SHACLReport(
            conforms=not any(v.severity == "Violation" for v in violations),
            violations=violations
        )


if __name__ == "__main__":
    validator = SHACLValidator()

    # 测试 1: Card 完整性
    good_card = {"id": "test1", "name": "Translator", "description": "Translates text between languages",
                 "skills": [{"id": "s1", "name": "translate"}]}
    bad_card = {"id": "test2", "name": "", "description": "short", "skills": []}

    r1 = validator.validate_card_completeness(good_card)
    r2 = validator.validate_card_completeness(bad_card)
    print(f"Good card conforms: {r1.conforms}")  # True
    print(f"Bad card conforms: {r2.conforms}, violations: {len(r2.violations)}")  # False

    # 测试 2: 标注约束
    ann = {"capabilities": ["TextTranslation"], "input_modalities": ["TextInput"],
           "output_modalities": ["TextOutput"], "collaboration_patterns": ["SynchronousRequest"]}

    # 没有声明 supported_languages → 违反 TranslationAgentShape
    r3 = validator.validate_annotation_constraints("translator", ann, {})
    print(f"\nTranslator without languages: conforms={r3.conforms}")
    for v in r3.violations:
        print(f"  [{v.severity}] {v.message}")

    # 声明了 supported_languages → 通过
    r4 = validator.validate_annotation_constraints("translator", ann,
                                                    {"supported_languages": ["en", "zh", "ja"]})
    print(f"\nTranslator with languages: conforms={r4.conforms}")

    # 测试 3: 查询约束匹配
    query_req = {"required_languages": ["zh", "ko"]}
    r5 = validator.validate_query_agent_match(query_req, "translator", ann,
                                               {"supported_languages": ["en", "zh"]})
    print(f"\nQuery needs zh+ko, agent has en+zh: conforms={r5.conforms}")
    for v in r5.violations:
        print(f"  [{v.severity}] {v.message}")

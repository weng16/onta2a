"""
Phase 2: 自动形式化 — 用 LLM 将 Agent Card 自然语言描述映射到本体概念
这解决了 scalability 问题：新 Agent 上线时自动标注，不需人工

加强点: 置信度建模
- LLM 同时输出每个维度的置信度 (0-1)
- 低置信度标注被标记为 "needs_review"
- 支持多次调用取一致性作为置信度估计 (self-consistency)
"""
import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from pipeline.llm_client import call_llm_json

# 本体概念列表（从 build_ontology.py 的定义中提取）
TASK_TYPES = [
    "NLPTask", "TextTranslation", "TextSummarization", "SentimentAnalysis",
    "NamedEntityRecognition", "QuestionAnswering", "TextGeneration",
    "TextClassification", "LanguageDetection", "GrammarCorrection",
    "VisionTask", "ImageClassification", "ObjectDetection", "OCR",
    "ImageGeneration", "ImageEditing", "VideoAnalysis",
    "DataTask", "DataAnalysis", "DatabaseQuery", "DataVisualization",
    "DataCleaning", "SpreadsheetProcessing",
    "CommunicationTask", "EmailDrafting", "MeetingScheduling",
    "CustomerSupport", "DocumentGeneration",
    "ReasoningTask", "CodeGeneration", "CodeReview", "MathSolving",
    "LegalAnalysis", "FinancialAnalysis", "MedicalDiagnosis",
    "CreativeTask", "ContentWriting", "DesignGeneration",
    "MusicGeneration", "AudioGeneration"
]

INPUT_MODALITIES = [
    "TextInput", "ImageInput", "AudioInput", "VideoInput",
    "StructuredDataInput", "DocumentInput", "CodeInput"
]

OUTPUT_MODALITIES = [
    "TextOutput", "ImageOutput", "AudioOutput", "VideoOutput",
    "StructuredDataOutput", "DocumentOutput", "CodeOutput"
]

COLLAB_PATTERNS = [
    "SynchronousRequest", "AsynchronousTask", "StreamingResponse",
    "MultiTurnDialogue", "BatchProcessing"
]

# 置信度阈值
CONFIDENCE_THRESHOLD_AUTO = 0.7   # 高于此值自动接受
CONFIDENCE_THRESHOLD_REJECT = 0.3  # 低于此值标记为不可靠


@dataclass
class GroundingResult:
    """带置信度的标注结果"""
    annotation: dict
    confidence: dict  # 每个维度的置信度
    overall_confidence: float
    needs_review: bool
    review_reasons: List[str] = field(default_factory=list)
    # 扩展元数据（SHACL 用）
    extended_metadata: dict = field(default_factory=dict)


def formalize_agent_card_with_confidence(card: dict, n_samples: int = 1) -> GroundingResult:
    """
    将一个 Agent Card 自动映射到本体概念，带置信度估计。

    置信度来源:
    1. LLM 自报置信度 (self-reported)
    2. 多次采样一致性 (self-consistency, 当 n_samples > 1)
    """
    prompt = f"""You are an ontology annotation system. Map this AI agent description to formal concepts.

Agent: {card['name']}
Description: {card['description']}
Skills: {json.dumps(card.get('skills', []))}

TASK TYPES (pick 1-3 most specific): {TASK_TYPES}
INPUT MODALITIES (what the agent accepts): {INPUT_MODALITIES}
OUTPUT MODALITIES (what the agent produces): {OUTPUT_MODALITIES}
COLLABORATION PATTERNS: {COLLAB_PATTERNS}

Return ONLY valid JSON:
{{
  "capabilities": ["Type1"],
  "input_modalities": ["Mod1"],
  "output_modalities": ["Mod1"],
  "collaboration_patterns": ["Pattern1"],
  "confidence": {{
    "capabilities": 0.9,
    "input_modalities": 0.9,
    "output_modalities": 0.8,
    "collaboration_patterns": 0.7
  }},
  "extended_metadata": {{
    "supported_languages": ["en", "zh"],
    "supported_formats": ["pdf"],
    "estimated_duration_seconds": null,
    "max_batch_size": null,
    "supported_programming_languages": null
  }}
}}

Rules:
- Use ONLY names from the lists above, spelled exactly
- Pick the MOST SPECIFIC type (e.g. TextTranslation not NLPTask)
- confidence: 0.0-1.0, how sure you are about each dimension
  - 0.9+: very clear from description
  - 0.7-0.9: reasonable inference
  - 0.5-0.7: uncertain, could be wrong
  - <0.5: guessing
- extended_metadata: fill in what you can infer, use null for unknown
- If the agent clearly accepts text input, include TextInput
- If the description mentions streaming, include StreamingResponse"""

    if n_samples == 1:
        # 单次调用，用 LLM 自报置信度
        result = call_llm_json(prompt)
        return _parse_grounding_result(card['id'], result)
    else:
        # 多次采样，用一致性估计置信度
        samples = []
        for _ in range(n_samples):
            r = call_llm_json(prompt)
            samples.append(r)
        return _aggregate_samples(card['id'], samples)


def _parse_grounding_result(agent_id: str, result: dict) -> GroundingResult:
    """解析单次 LLM 输出为 GroundingResult"""
    # 验证概念名合法性
    annotation = {
        "capabilities": [c for c in result.get("capabilities", []) if c in TASK_TYPES],
        "input_modalities": [m for m in result.get("input_modalities", []) if m in INPUT_MODALITIES],
        "output_modalities": [m for m in result.get("output_modalities", []) if m in OUTPUT_MODALITIES],
        "collaboration_patterns": [p for p in result.get("collaboration_patterns", []) if p in COLLAB_PATTERNS],
    }

    # 默认值
    if not annotation["capabilities"]:
        annotation["capabilities"] = ["AITask"]
    if not annotation["input_modalities"]:
        annotation["input_modalities"] = ["TextInput"]
    if not annotation["output_modalities"]:
        annotation["output_modalities"] = ["TextOutput"]
    if not annotation["collaboration_patterns"]:
        annotation["collaboration_patterns"] = ["SynchronousRequest"]

    # 置信度
    raw_conf = result.get("confidence", {})
    confidence = {
        "capabilities": float(raw_conf.get("capabilities", 0.5)),
        "input_modalities": float(raw_conf.get("input_modalities", 0.5)),
        "output_modalities": float(raw_conf.get("output_modalities", 0.5)),
        "collaboration_patterns": float(raw_conf.get("collaboration_patterns", 0.5)),
    }

    overall = sum(confidence.values()) / len(confidence)

    # 判断是否需要人工审核
    review_reasons = []
    for dim, conf in confidence.items():
        if conf < CONFIDENCE_THRESHOLD_REJECT:
            review_reasons.append(f"{dim}: confidence={conf:.2f} (very low)")
        elif conf < CONFIDENCE_THRESHOLD_AUTO:
            review_reasons.append(f"{dim}: confidence={conf:.2f} (uncertain)")

    needs_review = overall < CONFIDENCE_THRESHOLD_AUTO or len(review_reasons) > 0

    # 扩展元数据
    ext = result.get("extended_metadata", {})
    extended_metadata = {k: v for k, v in ext.items() if v is not None}

    return GroundingResult(
        annotation=annotation,
        confidence=confidence,
        overall_confidence=overall,
        needs_review=needs_review,
        review_reasons=review_reasons,
        extended_metadata=extended_metadata
    )


def _aggregate_samples(agent_id: str, samples: list) -> GroundingResult:
    """多次采样聚合，用一致性作为置信度"""
    from collections import Counter

    # 对每个维度统计出现频率
    dim_counts = {
        "capabilities": Counter(),
        "input_modalities": Counter(),
        "output_modalities": Counter(),
        "collaboration_patterns": Counter()
    }

    for s in samples:
        for dim in dim_counts:
            for val in s.get(dim, []):
                dim_counts[dim][val] += 1

    n = len(samples)
    annotation = {}
    confidence = {}

    for dim, counter in dim_counts.items():
        # 取出现超过半数的概念
        valid_pool = TASK_TYPES if dim == "capabilities" else \
                     INPUT_MODALITIES if dim == "input_modalities" else \
                     OUTPUT_MODALITIES if dim == "output_modalities" else COLLAB_PATTERNS

        selected = []
        max_conf = 0
        for concept, count in counter.items():
            if concept in valid_pool and count > n / 2:
                selected.append(concept)
                max_conf = max(max_conf, count / n)

        annotation[dim] = selected if selected else (["AITask"] if dim == "capabilities" else
                                                      ["TextInput"] if dim == "input_modalities" else
                                                      ["TextOutput"] if dim == "output_modalities" else
                                                      ["SynchronousRequest"])
        confidence[dim] = max_conf if max_conf > 0 else 0.3

    overall = sum(confidence.values()) / len(confidence)
    review_reasons = [f"{d}: consistency={c:.2f}" for d, c in confidence.items() if c < CONFIDENCE_THRESHOLD_AUTO]

    return GroundingResult(
        annotation=annotation,
        confidence=confidence,
        overall_confidence=overall,
        needs_review=overall < CONFIDENCE_THRESHOLD_AUTO,
        review_reasons=review_reasons
    )


# === 保留原有的简单接口（向后兼容）===

def formalize_agent_card(card: dict) -> dict:
    """向后兼容：返回纯 annotation dict"""
    result = formalize_agent_card_with_confidence(card, n_samples=1)
    return result.annotation


def formalize_query(query: str) -> dict:
    """将用户查询映射到本体概念需求"""
    prompt = f"""Map this task request to formal ontology requirements.

Request: "{query}"

TASK TYPES: {TASK_TYPES}
INPUT MODALITIES: {INPUT_MODALITIES}
OUTPUT MODALITIES: {OUTPUT_MODALITIES}
COLLABORATION PATTERNS: {COLLAB_PATTERNS}

Return ONLY valid JSON:
{{"required_task": "TaskType or null", "required_input": "InputModality or null", "required_output": "OutputModality or null", "required_collaboration": "CollaborationPattern or null", "fine_grained_constraints": {{"required_languages": null, "required_formats": null, "max_latency_ms": null}}}}

Rules:
- Use null if the request doesn't specify that dimension
- Use the MOST SPECIFIC matching type
- fine_grained_constraints: extract specific requirements like languages, formats, latency"""

    return call_llm_json(prompt)


def batch_formalize(agent_cards: list, n_samples: int = 1) -> tuple:
    """
    批量标注所有 Agent Cards，返回 (annotations, grounding_report)
    grounding_report 包含每个 agent 的置信度和审核状态
    """
    annotations = {}
    grounding_report = {}

    for i, card in enumerate(agent_cards):
        print(f"  Formalizing {i+1}/{len(agent_cards)}: {card['name']}...")
        result = formalize_agent_card_with_confidence(card, n_samples=n_samples)
        annotations[card['id']] = result.annotation
        grounding_report[card['id']] = {
            "confidence": result.confidence,
            "overall_confidence": result.overall_confidence,
            "needs_review": result.needs_review,
            "review_reasons": result.review_reasons,
            "extended_metadata": result.extended_metadata
        }

    # 统计
    total = len(grounding_report)
    needs_review = sum(1 for r in grounding_report.values() if r["needs_review"])
    avg_conf = sum(r["overall_confidence"] for r in grounding_report.values()) / total if total else 0

    print(f"\n  Grounding Summary:")
    print(f"    Total agents: {total}")
    print(f"    Auto-accepted: {total - needs_review} ({(total-needs_review)/total*100:.1f}%)")
    print(f"    Needs review: {needs_review} ({needs_review/total*100:.1f}%)")
    print(f"    Average confidence: {avg_conf:.3f}")

    return annotations, grounding_report


if __name__ == "__main__":
    # 测试带置信度的标注
    test_card = {
        "id": "test", "name": "English-Chinese Translator",
        "description": "Translates text between English and Chinese",
        "skills": [{"id": "t1", "name": "Translation", "description": "Translate text"}]
    }
    result = formalize_agent_card_with_confidence(test_card)
    print(f"Annotation: {json.dumps(result.annotation, indent=2)}")
    print(f"Confidence: {result.confidence}")
    print(f"Overall: {result.overall_confidence:.3f}")
    print(f"Needs review: {result.needs_review}")
    print(f"Extended metadata: {result.extended_metadata}")
    if result.review_reasons:
        print(f"Review reasons: {result.review_reasons}")

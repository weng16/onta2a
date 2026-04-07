"""
Phase 3: OWL Formal Verifier
核心贡献：LLM 做不到的形式化兼容性验证
"""
import json
from owlready2 import *
from dataclasses import dataclass, field
from typing import List


@dataclass
class VerificationResult:
    is_compatible: bool
    issues: List[dict] = field(default_factory=list)
    proof_trace: List[str] = field(default_factory=list)

    @property
    def has_critical_issues(self):
        return any(i['severity'] == 'CRITICAL' for i in self.issues)


class OWLVerifier:
    def __init__(self, ontology_path: str = "ontology/aco.owl"):
        self.onto = get_ontology(ontology_path).load()

    def _find_class(self, name: str):
        """按名称查找本体类"""
        return self.onto.search_one(iri=f"*{name}")

    def _is_subtype(self, child_name: str, parent_name: str) -> bool:
        """检查 child 是否是 parent 的子类（或相等）"""
        child = self._find_class(child_name)
        parent = self._find_class(parent_name)
        if child is None or parent is None:
            return False
        try:
            return issubclass(child, parent) or child == parent
        except TypeError:
            return False

    def _get_all_subtypes(self, class_name: str) -> set:
        """获取某个类的所有子类名（含自身）"""
        cls = self._find_class(class_name)
        if cls is None:
            return {class_name}
        result = set()
        def collect(c):
            result.add(c.name)
            for sub in c.subclasses():
                collect(sub)
        collect(cls)
        return result

    # ========================================
    # 核心功能 1: 单 Agent 兼容性验证
    # ========================================
    def verify_agent_compatibility(self, query_req: dict, agent_ann: dict) -> VerificationResult:
        """
        验证一个 Agent 是否与用户需求兼容。
        返回带推理链的验证结果。
        """
        issues = []
        trace = []

        # Check 1: Task type
        req_task = query_req.get('required_task')
        if req_task:
            task_match = False
            for cap in agent_ann.get('capabilities', []):
                if self._is_subtype(cap, req_task):
                    task_match = True
                    trace.append(f"TASK_OK: agent.{cap} <= required.{req_task}")
                    break
                elif self._is_subtype(req_task, cap):
                    task_match = True
                    trace.append(f"TASK_GENERAL: required.{req_task} <= agent.{cap} (agent more general)")
                    break
            if not task_match:
                issues.append({
                    'type': 'TASK_INCOMPATIBLE', 'severity': 'CRITICAL',
                    'detail': f"Agent capabilities {agent_ann.get('capabilities',[])} do not cover {req_task}"
                })
                trace.append(f"TASK_FAIL: no subsumption path to {req_task}")

        # Check 2: Input modality
        req_input = query_req.get('required_input')
        if req_input:
            input_match = False
            for mod in agent_ann.get('input_modalities', []):
                if self._is_subtype(mod, req_input) or self._is_subtype(req_input, mod):
                    input_match = True
                    trace.append(f"INPUT_OK: agent accepts {mod}, compatible with {req_input}")
                    break
            if not input_match:
                issues.append({
                    'type': 'INPUT_INCOMPATIBLE', 'severity': 'CRITICAL',
                    'detail': f"Agent accepts {agent_ann.get('input_modalities',[])}, but user provides {req_input}"
                })
                trace.append(f"INPUT_FAIL: {req_input} not in {agent_ann.get('input_modalities',[])}")

        # Check 3: Output modality
        req_output = query_req.get('required_output')
        if req_output:
            output_match = False
            for mod in agent_ann.get('output_modalities', []):
                if self._is_subtype(mod, req_output) or self._is_subtype(req_output, mod):
                    output_match = True
                    trace.append(f"OUTPUT_OK: agent produces {mod}, compatible with {req_output}")
                    break
            if not output_match:
                issues.append({
                    'type': 'OUTPUT_INCOMPATIBLE', 'severity': 'WARNING',
                    'detail': f"Agent produces {agent_ann.get('output_modalities',[])}, but user wants {req_output}"
                })
                trace.append(f"OUTPUT_WARN: {req_output} not in {agent_ann.get('output_modalities',[])}")

        # Check 4: Collaboration pattern
        req_collab = query_req.get('required_collaboration')
        if req_collab:
            if req_collab not in agent_ann.get('collaboration_patterns', []):
                issues.append({
                    'type': 'COLLABORATION_INCOMPATIBLE', 'severity': 'WARNING',
                    'detail': f"Agent supports {agent_ann.get('collaboration_patterns',[])}, not {req_collab}"
                })
                trace.append(f"COLLAB_WARN: {req_collab} not supported")
            else:
                trace.append(f"COLLAB_OK: {req_collab} supported")

        return VerificationResult(
            is_compatible=not any(i['severity'] == 'CRITICAL' for i in issues),
            issues=issues,
            proof_trace=trace
        )

    # ========================================
    # 核心功能 2: Agent 链组合验证
    # ========================================
    def verify_composition(self, chain: list, annotations: dict) -> VerificationResult:
        """
        验证 Agent 链 [A, B, C] 的模态兼容性。
        检查每对相邻 Agent 的 output→input 是否类型兼容。
        """
        issues = []
        trace = []

        for i in range(len(chain) - 1):
            a_id, b_id = chain[i], chain[i+1]
            a_ann = annotations.get(a_id, {})
            b_ann = annotations.get(b_id, {})

            a_outputs = a_ann.get('output_modalities', [])
            b_inputs = b_ann.get('input_modalities', [])

            # 检查是否有兼容的模态对
            compatible = False
            for a_out in a_outputs:
                for b_in in b_inputs:
                    a_base = a_out.replace("Output", "")
                    b_base = b_in.replace("Input", "")
                    if a_base == b_base:
                        compatible = True
                        trace.append(f"CHAIN_OK: {a_id}.{a_out} -> {b_id}.{b_in} [type compatible]")
                        break
                if compatible:
                    break

            if not compatible:
                issues.append({
                    'type': 'CHAIN_BREAK', 'severity': 'CRITICAL',
                    'position': f"{a_id} -> {b_id}",
                    'detail': f"{a_id} outputs {a_outputs} but {b_id} requires {b_inputs}"
                })
                trace.append(f"CHAIN_FAIL: {a_id}.output({a_outputs}) -/-> {b_id}.input({b_inputs})")

        return VerificationResult(
            is_compatible=not any(i['severity'] == 'CRITICAL' for i in issues),
            issues=issues,
            proof_trace=trace
        )

    # ========================================
    # 核心功能 3: 层次发现（基于 subsumption）
    # ========================================
    def discover_by_subsumption(self, task_type: str, annotations: dict) -> list:
        """
        给定一个任务类型（如 NLPTask），返回所有能力被该类型包含的 Agent。
        利用本体的 subsumption 关系。
        """
        valid_subtypes = self._get_all_subtypes(task_type)
        matches = []
        for agent_id, ann in annotations.items():
            for cap in ann.get('capabilities', []):
                if cap in valid_subtypes:
                    matches.append((agent_id, cap))
                    break
        return matches


if __name__ == "__main__":
    v = OWLVerifier()

    # 测试 1: 兼容性检查
    req = {"required_task": "TextTranslation", "required_input": "ImageInput"}
    ann = {"capabilities": ["TextTranslation"], "input_modalities": ["TextInput"],
           "output_modalities": ["TextOutput"], "collaboration_patterns": ["SynchronousRequest"]}
    result = v.verify_agent_compatibility(req, ann)
    print("Test 1 - Translation agent with image input:")
    print(f"  Compatible: {result.is_compatible}")  # False
    print(f"  Issues: {result.issues}")
    print(f"  Trace: {result.proof_trace}")

    # 测试 2: 组合验证
    test_annotations = {
        "ocr": {"output_modalities": ["TextOutput"], "input_modalities": ["ImageInput"]},
        "translator": {"input_modalities": ["TextInput"], "output_modalities": ["TextOutput"]},
        "img_gen": {"input_modalities": ["TextInput"], "output_modalities": ["ImageOutput"]},
        "tts": {"input_modalities": ["TextInput"], "output_modalities": ["AudioOutput"]}
    }

    r1 = v.verify_composition(["ocr", "translator"], test_annotations)
    print(f"\nTest 2a - OCR -> Translator: feasible={r1.is_compatible}")  # True

    r2 = v.verify_composition(["img_gen", "translator"], test_annotations)
    print(f"Test 2b - ImgGen -> Translator: feasible={r2.is_compatible}")  # False

    # 测试 3: Subsumption 发现
    test_anns = {
        "a1": {"capabilities": ["TextTranslation"]},
        "a2": {"capabilities": ["SentimentAnalysis"]},
        "a3": {"capabilities": ["ImageClassification"]},
    }
    matches = v.discover_by_subsumption("NLPTask", test_anns)
    print(f"\nTest 3 - NLPTask subtypes: {matches}")  # a1 和 a2

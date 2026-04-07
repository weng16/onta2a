"""
完整 OntA2A Pipeline:
  Phase 1: LLM 发现候选 Agent
  Phase 2: LLM 自动形式化查询
  Phase 3: OWL 验证兼容性，过滤不兼容的
"""
import json
from pipeline.llm_client import call_llm_json
from pipeline.auto_formalize import formalize_query
from pipeline.owl_verifier import OWLVerifier


class OntA2APipeline:
    def __init__(self, agent_cards: list, annotations: dict,
                 ontology_path: str = "ontology/aco.owl"):
        self.cards = {c['id']: c for c in agent_cards}
        self.annotations = annotations
        self.verifier = OWLVerifier(ontology_path)

    def run(self, query: str, top_k: int = 5) -> dict:
        """运行完整 pipeline"""

        # Phase 1: LLM 发现 (宽松，多选)
        cards_text = "\n".join([
            f"- {c['id']}: {c['name']} -- {c['description']}"
            for c in self.cards.values()
        ])
        prompt = f"""Find the top 10 most relevant agents for this task. Be inclusive.
Task: "{query}"
Agents:
{cards_text}
Return ONLY a JSON array of agent IDs: ["id1", "id2", ...]"""

        candidates = call_llm_json(prompt)
        if isinstance(candidates, dict):
            candidates = candidates.get("agents", [])
        if not isinstance(candidates, list):
            candidates = []

        # Phase 2: 形式化查询
        query_req = formalize_query(query)

        # Phase 3: OWL 验证每个候选
        verified = []
        rejected = []
        for cid in candidates:
            if cid not in self.annotations:
                continue
            result = self.verifier.verify_agent_compatibility(
                query_req, self.annotations[cid]
            )
            entry = {
                "agent_id": cid,
                "compatible": result.is_compatible,
                "issues": result.issues,
                "proof_trace": result.proof_trace
            }
            if result.is_compatible:
                verified.append(entry)
            else:
                rejected.append(entry)

        return {
            "query": query,
            "formalized_query": query_req,
            "candidates_from_llm": candidates,
            "verified_agents": verified[:top_k],
            "rejected_agents": rejected,
            "stats": {
                "llm_candidates": len(candidates),
                "passed_verification": len(verified),
                "rejected": len(rejected)
            }
        }


if __name__ == "__main__":
    with open("data/agent_cards.json") as f:
        cards = json.load(f)
    with open("data/annotations.json") as f:
        anns = json.load(f)

    pipe = OntA2APipeline(cards, anns)

    # 测试: 用户要翻译图片中的文字
    result = pipe.run("Translate the text in this image to English")
    print(json.dumps(result, indent=2))
    # 预期: LLM 可能推荐 translate_en_zh, 但 OWL 验证会拒绝它
    # (因为 translate_en_zh 接受 TextInput，不接受 ImageInput)

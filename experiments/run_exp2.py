"""只重跑 Exp 2 — Pipeline 对比（修复后的 OWL 验证）"""
import json, os, sys
import numpy as np
import pandas as pd

sys.stdout.reconfigure(line_buffering=True)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline.llm_client import call_llm_json
from pipeline.owl_verifier import OWLVerifier
from pipeline.auto_formalize import formalize_query
from baselines.all_baselines import SBERTMatcher

with open("data/agent_cards.json") as f:
    cards = json.load(f)
with open("data/annotations.json") as f:
    annotations = json.load(f)
with open("data/test_scenarios.json") as f:
    scenarios = json.load(f)

verifier = OWLVerifier()
shared_sbert = SBERTMatcher(cards)

disc_scenarios = [s for s in scenarios if s['category'] in ('exact', 'subsumption')]

def precision_at_k(pred, gt, k):
    pk = pred[:k]
    return len(set(pk) & set(gt)) / len(pk) if pk else 0.0

def recall_at_k(pred, gt, k):
    return len(set(pred[:k]) & set(gt)) / len(gt) if gt else 0.0

def mrr(pred, gt):
    for i, p in enumerate(pred):
        if p in gt:
            return 1.0 / (i + 1)
    return 0.0

# ============================================================
# Pipeline 定义
# ============================================================
def no_verify(query, candidates, top_k=5):
    return candidates[:top_k], []

def llm_verify(query, candidates, top_k=5):
    verified = []
    card_dict = {c['id']: c for c in cards}
    for cid, score in candidates:
        if cid not in card_dict: continue
        card = card_dict[cid]
        prompt = f"""Is this agent compatible with: "{query}"?
Agent: {card['name']} -- {card['description']}
Skills: {json.dumps(card.get('skills', []))}
Answer ONLY JSON: {{"compatible": true/false}}"""
        r = call_llm_json(prompt)
        if r.get('compatible', True):
            verified.append((cid, score))
        if len(verified) >= top_k:
            break
    return verified, []

def cot_verify(query, candidates, top_k=5):
    verified = []
    card_dict = {c['id']: c for c in cards}
    for cid, score in candidates:
        if cid not in card_dict: continue
        card = card_dict[cid]
        prompt = f"""Check compatibility step by step.
Request: "{query}"
Agent: {card['name']} -- {card['description']}
Skills: {json.dumps(card.get('skills', []))}
Check: 1) TASK? 2) INPUT? 3) OUTPUT? 4) Collaboration?
Be strict. Return ONLY JSON: {{"task_ok": true, "input_ok": true, "output_ok": true, "collab_ok": true, "compatible": true}}"""
        r = call_llm_json(prompt)
        if r.get('compatible', False):
            verified.append((cid, score))
        if len(verified) >= top_k:
            break
    return verified, []

def owl_verify(query, candidates, top_k=5):
    query_req = formalize_query(query)
    q_lower = query.lower()

    # subsumption 查询只验证 task
    sub_kws = ['i need a', 'i need an', 'any agent', 'agent for',
               'agent that', 'looking for a', 'looking for an']
    is_sub = any(kw in q_lower for kw in sub_kws)

    if is_sub:
        query_req['required_input'] = None
        query_req['required_output'] = None
        query_req['required_collaboration'] = None
    else:
        inp_kws = ['image','photo','picture','audio','voice','recording',
                   'video','pdf','document','csv','spreadsheet','excel','code','script']
        if not any(kw in q_lower for kw in inp_kws):
            query_req['required_input'] = None
        out_kws = ['chart','image','audio','pdf','document','code','speech']
        if not any(kw in q_lower for kw in out_kws):
            query_req['required_output'] = None
        col_kws = ['streaming','real-time','batch','interactive','multi-turn','async','synchronous']
        if not any(kw in q_lower for kw in col_kws):
            query_req['required_collaboration'] = None

    verified = []
    rejected = []
    for cid, score in candidates:
        ann = annotations.get(cid, {})
        if not ann:
            verified.append((cid, score))
            continue
        result = verifier.verify_agent_compatibility(query_req, ann)
        if result.is_compatible:
            boost = 1.05 if not result.issues else 1.0
            verified.append((cid, score * boost))
        elif result.has_critical_issues:
            rejected.append((cid, result.issues))
        else:
            verified.append((cid, score))

    verified.sort(key=lambda x: x[1], reverse=True)
    return verified[:top_k], rejected

# ============================================================
# 跑实验
# ============================================================
pipelines = {
    "SBERT only": no_verify,
    "SBERT + LLM verify": llm_verify,
    "SBERT + CoT verify": cot_verify,
    "SBERT + OWL (OntA2A)": owl_verify,
}

results = []
for pipe_name, verify_fn in pipelines.items():
    print(f"Running: {pipe_name}...")
    for cat in ['exact', 'subsumption']:
        cat_s = [s for s in disc_scenarios if s['category'] == cat]
        mrrs, p1s, p3s, p5s, r5s = [], [], [], [], []
        for s in cat_s:
            candidates = shared_sbert.match(s['query'], top_k=10)
            verified, _ = verify_fn(s['query'], candidates, top_k=5)
            pred_ids = [v[0] for v in verified]
            gt = s['ground_truth_agents']
            mrrs.append(mrr(pred_ids, gt))
            p1s.append(precision_at_k(pred_ids, gt, 1))
            p3s.append(precision_at_k(pred_ids, gt, 3))
            p5s.append(precision_at_k(pred_ids, gt, 5))
            r5s.append(recall_at_k(pred_ids, gt, 5))
        results.append({
            "Pipeline": pipe_name, "Category": cat,
            "P@1": np.mean(p1s), "P@3": np.mean(p3s),
            "P@5": np.mean(p5s), "R@5": np.mean(r5s), "MRR": np.mean(mrrs)
        })
        print(f"  {cat}: MRR={np.mean(mrrs):.3f}, P@1={np.mean(p1s):.3f}")

df = pd.DataFrame(results)
df.to_csv("results/tables/exp2_pipeline.csv", index=False)
print("\nSaved exp2_pipeline.csv")
print("DONE!")

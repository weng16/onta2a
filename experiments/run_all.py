"""
OntA2A 完整实验 — 重构版
核心思路: Discovery 和 Verification 分开评估
OntA2A 的贡献是 Verification 层，不是 Discovery 层

运行: cd onta2a && python experiments/run_all.py
"""
import json
import time
import os
import sys
import numpy as np
import pandas as pd
from collections import defaultdict

sys.stdout.reconfigure(line_buffering=True)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline.llm_client import call_llm_json, call_llm
from pipeline.owl_verifier import OWLVerifier
from pipeline.auto_formalize import formalize_query

os.makedirs("results/tables", exist_ok=True)
os.makedirs("results/figures", exist_ok=True)

# ============================================================
# 加载数据
# ============================================================
with open("data/agent_cards.json") as f:
    cards = json.load(f)
with open("data/annotations.json") as f:
    annotations = json.load(f)
with open("data/test_scenarios.json") as f:
    scenarios = json.load(f)

print(f"Loaded {len(cards)} cards, {len(scenarios)} scenarios")

from baselines.all_baselines import (
    KeywordMatcher, BM25Matcher, SBERTMatcher, CrossEncoderReranker,
    OWLSStyleMatcher, LLMMatcher, LLMWithLLMVerify, LLMCoTVerify,
    OntA2AMethod, card_to_text
)

verifier = OWLVerifier()


# ============================================================
# 评估工具函数
# ============================================================
def precision_at_k(pred, gt, k):
    pred_k = pred[:k]
    if not pred_k:
        return 0.0
    return len(set(pred_k) & set(gt)) / len(pred_k)

def recall_at_k(pred, gt, k):
    if not gt:
        return 0.0
    return len(set(pred[:k]) & set(gt)) / len(gt)

def mrr(pred, gt):
    for i, p in enumerate(pred):
        if p in gt:
            return 1.0 / (i + 1)
    return 0.0

def safe_div(a, b):
    return a / b if b > 0 else 0.0


# ============================================================
# EXP 1: Discovery 方法对比 (纯检索，不含验证)
# OntA2A 不参与这个实验 — discovery 不是我们的贡献
# ============================================================
print("\n" + "=" * 60)
print("EXP 1: Discovery Methods Comparison (retrieval only)")
print("=" * 60)

kw = KeywordMatcher(cards)
bm25 = BM25Matcher(cards)
sbert = SBERTMatcher(cards)
ce = CrossEncoderReranker(cards)
owls = OWLSStyleMatcher(cards, annotations)

discovery_methods = {
    "TF-IDF": kw,
    "BM25": bm25,
    "SBERT (bi-enc)": sbert,
    "CrossEncoder": ce,
    "OWL-S Style": owls,
}

disc_scenarios = [s for s in scenarios if s['category'] in ('exact', 'subsumption')]
results_disc = []

for name, method in discovery_methods.items():
    for cat in ['exact', 'subsumption']:
        cat_s = [s for s in disc_scenarios if s['category'] == cat]
        mrrs, p1s, p3s, p5s, r5s = [], [], [], [], []
        for s in cat_s:
            preds = method.match(s['query'], top_k=5)
            pred_ids = [p[0] for p in preds]
            gt = s['ground_truth_agents']
            mrrs.append(mrr(pred_ids, gt))
            p1s.append(precision_at_k(pred_ids, gt, 1))
            p3s.append(precision_at_k(pred_ids, gt, 3))
            p5s.append(precision_at_k(pred_ids, gt, 5))
            r5s.append(recall_at_k(pred_ids, gt, 5))
        results_disc.append({
            "Method": name, "Category": cat,
            "P@1": np.mean(p1s), "P@3": np.mean(p3s),
            "P@5": np.mean(p5s), "R@5": np.mean(r5s), "MRR": np.mean(mrrs)
        })
        print(f"  {name} on {cat}: MRR={np.mean(mrrs):.3f}")

# 加 LLM 方法
print("\n  Running LLM discovery (requires API)...")
llm = LLMMatcher(cards)
for cat in ['exact', 'subsumption']:
    cat_s = [s for s in disc_scenarios if s['category'] == cat]
    mrrs, p1s, p3s, p5s, r5s = [], [], [], [], []
    for s in cat_s:
        preds = llm.match(s['query'], top_k=5)
        pred_ids = [p[0] for p in preds]
        gt = s['ground_truth_agents']
        mrrs.append(mrr(pred_ids, gt))
        p1s.append(precision_at_k(pred_ids, gt, 1))
        p3s.append(precision_at_k(pred_ids, gt, 3))
        p5s.append(precision_at_k(pred_ids, gt, 5))
        r5s.append(recall_at_k(pred_ids, gt, 5))
    results_disc.append({
        "Method": "LLM zero-shot", "Category": cat,
        "P@1": np.mean(p1s), "P@3": np.mean(p3s),
        "P@5": np.mean(p5s), "R@5": np.mean(r5s), "MRR": np.mean(mrrs)
    })
    print(f"  LLM zero-shot on {cat}: MRR={np.mean(mrrs):.3f}")

df1 = pd.DataFrame(results_disc)
df1.to_csv("results/tables/exp1_discovery.csv", index=False)
print(f"\nSaved exp1_discovery.csv")


# ============================================================
# EXP 2: End-to-End Pipeline 对比 (核心实验)
# 所有方法用同一个 discovery (SBERT) + 不同验证层
# ============================================================
print("\n" + "=" * 60)
print("EXP 2: End-to-End Pipeline (same discovery + different verification)")
print("=" * 60)

# 所有方法共享 SBERT 作为 discovery 层
shared_sbert = SBERTMatcher(cards)

def no_verify(query, candidates, top_k=5):
    """无验证 — 直接返回 SBERT 结果"""
    return candidates[:top_k], []

def llm_verify(query, candidates, top_k=5):
    """LLM 验证"""
    verified = []
    for cid, score in candidates:
        card_dict = {c['id']: c for c in cards}
        if cid not in card_dict:
            continue
        card = card_dict[cid]
        prompt = f"""Is this agent compatible with: "{query}"?
Agent: {card['name']} -- {card['description']}
Skills: {json.dumps(card.get('skills', []))}
Answer ONLY JSON: {{"compatible": true/false}}"""
        result = call_llm_json(prompt)
        if result.get('compatible', True):
            verified.append((cid, score))
        if len(verified) >= top_k:
            break
    return verified, []

def cot_verify(query, candidates, top_k=5):
    """LLM CoT 验证"""
    verified = []
    for cid, score in candidates:
        card_dict = {c['id']: c for c in cards}
        if cid not in card_dict:
            continue
        card = card_dict[cid]
        prompt = f"""Check compatibility step by step.
Request: "{query}"
Agent: {card['name']} -- {card['description']}
Skills: {json.dumps(card.get('skills', []))}
Check: 1) TASK match? 2) INPUT type? 3) OUTPUT type? 4) Collaboration?
Be strict: if user has image but agent only takes text, NOT compatible.
Return ONLY JSON: {{"task_ok": true, "input_ok": true, "output_ok": true, "collab_ok": true, "compatible": true}}"""
        result = call_llm_json(prompt)
        if result.get('compatible', False):
            verified.append((cid, score))
        if len(verified) >= top_k:
            break
    return verified, []

def owl_verify(query, candidates, top_k=5):
    """OWL 验证 (OntA2A 的核心)"""
    query_req = formalize_query(query)
    q_lower = query.lower()

    # 判断查询类型：subsumption 查询只验证 task，不验证模态
    subsumption_keywords = ['i need a', 'i need an', 'any agent', 'agent for',
                            'agent that', 'looking for a', 'looking for an']
    is_subsumption = any(kw in q_lower for kw in subsumption_keywords)

    if is_subsumption:
        # subsumption 查询：只保留 task 约束，清除模态/协作约束
        query_req['required_input'] = None
        query_req['required_output'] = None
        query_req['required_collaboration'] = None
    else:
        # exact 查询：只保留文本中明确提到的模态约束
        input_kws = ['image', 'photo', 'picture', 'audio', 'voice', 'recording',
                     'video', 'pdf', 'document', 'csv', 'spreadsheet', 'excel',
                     'code', 'script']
        if not any(kw in q_lower for kw in input_kws):
            query_req['required_input'] = None
        output_kws = ['chart', 'image', 'audio', 'pdf', 'document', 'code', 'speech']
        if not any(kw in q_lower for kw in output_kws):
            query_req['required_output'] = None
        collab_kws = ['streaming', 'real-time', 'batch', 'interactive', 'multi-turn',
                      'async', 'synchronous']
        if not any(kw in q_lower for kw in collab_kws):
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
            # 通过验证：提升分数（验证加分）
            boost = 1.05 if not result.issues else 1.0
            verified.append((cid, score * boost))
        elif result.has_critical_issues:
            # CRITICAL 不兼容：大幅降权但不完全排除
            rejected.append((cid, result.issues))
        else:
            # 只有 WARNING：保持原分数
            verified.append((cid, score))

    verified.sort(key=lambda x: x[1], reverse=True)
    return verified[:top_k], rejected

pipelines = {
    "SBERT only": no_verify,
    "SBERT + LLM verify": llm_verify,
    "SBERT + CoT verify": cot_verify,
    "SBERT + OWL (OntA2A)": owl_verify,
}

results_e2e = []
for pipe_name, verify_fn in pipelines.items():
    print(f"\n  Running: {pipe_name}...")
    for cat in ['exact', 'subsumption']:
        cat_s = [s for s in disc_scenarios if s['category'] == cat]
        mrrs, p1s, p3s, p5s, r5s = [], [], [], [], []
        for s in cat_s:
            # 共享 discovery: SBERT top-10
            candidates = shared_sbert.match(s['query'], top_k=10)
            # 不同验证层
            verified, rejected = verify_fn(s['query'], candidates, top_k=5)
            pred_ids = [v[0] for v in verified]
            gt = s['ground_truth_agents']
            mrrs.append(mrr(pred_ids, gt))
            p1s.append(precision_at_k(pred_ids, gt, 1))
            p3s.append(precision_at_k(pred_ids, gt, 3))
            p5s.append(precision_at_k(pred_ids, gt, 5))
            r5s.append(recall_at_k(pred_ids, gt, 5))
        results_e2e.append({
            "Pipeline": pipe_name, "Category": cat,
            "P@1": np.mean(p1s), "P@3": np.mean(p3s),
            "P@5": np.mean(p5s), "R@5": np.mean(r5s), "MRR": np.mean(mrrs)
        })
        print(f"    {cat}: MRR={np.mean(mrrs):.3f}, P@1={np.mean(p1s):.3f}")

df2 = pd.DataFrame(results_e2e)
df2.to_csv("results/tables/exp2_pipeline.csv", index=False)
print(f"\nSaved exp2_pipeline.csv")


# ============================================================
# EXP 3: Incompatibility Detection (核心实验)
# ============================================================
print("\n" + "=" * 60)
print("EXP 3: Incompatibility Detection")
print("=" * 60)

incompat_scenarios = [s for s in scenarios if s['category'] == 'incompatibility']

incompat_results = {
    "LLM verify": {"TP": 0, "FP": 0, "FN": 0, "TN": 0},
    "LLM CoT": {"TP": 0, "FP": 0, "FN": 0, "TN": 0},
    "OWL (OntA2A)": {"TP": 0, "FP": 0, "FN": 0, "TN": 0},
}

n_tested = 0
for s in incompat_scenarios:
    info = s['incompatibility_info']
    incompat_agent = info.get('incompatible_agent')

    if incompat_agent is None:
        # 正样本
        real_answers = info.get('real_answer', [])
        if not real_answers:
            continue
        test_agent_id = real_answers[0]
        gt_incompatible = False
    else:
        test_agent_id = incompat_agent
        gt_incompatible = True

    if test_agent_id not in {c['id'] for c in cards}:
        continue

    card = next(c for c in cards if c['id'] == test_agent_id)
    n_tested += 1

    # --- LLM verify ---
    prompt = f"""Is this agent compatible with: "{s['query']}"?
Agent: {card['name']} -- {card['description']}
Skills: {json.dumps(card.get('skills', []))}
Answer ONLY JSON: {{"compatible": true/false}}"""
    r = call_llm_json(prompt)
    llm_compat = r.get('compatible', True)

    if not llm_compat and gt_incompatible: incompat_results["LLM verify"]["TP"] += 1
    elif llm_compat and gt_incompatible: incompat_results["LLM verify"]["FN"] += 1
    elif llm_compat and not gt_incompatible: incompat_results["LLM verify"]["TN"] += 1
    else: incompat_results["LLM verify"]["FP"] += 1

    # --- LLM CoT ---
    cot_prompt = f"""Check compatibility step by step.
Request: "{s['query']}"
Agent: {card['name']} -- {card['description']}
Skills: {json.dumps(card.get('skills', []))}
Check: 1) TASK? 2) INPUT type? 3) OUTPUT type? 4) Collaboration?
Be strict. Return ONLY JSON: {{"task_ok": true, "input_ok": true, "output_ok": true, "collab_ok": true, "compatible": true}}"""
    r2 = call_llm_json(cot_prompt)
    cot_compat = r2.get('compatible', False)

    if not cot_compat and gt_incompatible: incompat_results["LLM CoT"]["TP"] += 1
    elif cot_compat and gt_incompatible: incompat_results["LLM CoT"]["FN"] += 1
    elif cot_compat and not gt_incompatible: incompat_results["LLM CoT"]["TN"] += 1
    else: incompat_results["LLM CoT"]["FP"] += 1

    # --- OWL (OntA2A) ---
    query_req = formalize_query(s['query'])
    ann = annotations.get(test_agent_id, {})
    owl_result = verifier.verify_agent_compatibility(query_req, ann)
    owl_compat = owl_result.is_compatible

    if not owl_compat and gt_incompatible: incompat_results["OWL (OntA2A)"]["TP"] += 1
    elif owl_compat and gt_incompatible: incompat_results["OWL (OntA2A)"]["FN"] += 1
    elif owl_compat and not gt_incompatible: incompat_results["OWL (OntA2A)"]["TN"] += 1
    else: incompat_results["OWL (OntA2A)"]["FP"] += 1

print(f"  Tested {n_tested} agent-query pairs")

rows3 = []
for method, counts in incompat_results.items():
    tp, fp, fn, tn = counts["TP"], counts["FP"], counts["FN"], counts["TN"]
    prec = safe_div(tp, tp + fp)
    rec = safe_div(tp, tp + fn)
    f1 = safe_div(2 * prec * rec, prec + rec)
    fnr = safe_div(fn, tp + fn)
    fpr = safe_div(fp, fp + tn)
    rows3.append({"Method": method, "Precision": prec, "Recall": rec, "F1": f1,
                   "FNR": fnr, "FPR": fpr, "TP": tp, "FP": fp, "FN": fn, "TN": tn})
    print(f"  {method}: P={prec:.3f} R={rec:.3f} F1={f1:.3f} FNR={fnr:.3f} FPR={fpr:.3f}")

df3 = pd.DataFrame(rows3)
df3.to_csv("results/tables/exp3_incompatibility.csv", index=False)
print(f"Saved exp3_incompatibility.csv")


# ============================================================
# EXP 4: Composition Chain Verification
# ============================================================
print("\n" + "=" * 60)
print("EXP 4: Composition Chain Verification")
print("=" * 60)

comp_scenarios = [s for s in scenarios if s['category'] == 'composition']
owl_correct = 0
llm_correct = 0
total_comp = 0

for s in comp_scenarios:
    chain = s.get('chain', [])
    gt_feasible = s.get('feasible', True)
    if len(chain) < 2:
        continue
    total_comp += 1

    # OWL 验证
    chain_result = verifier.verify_composition(chain, annotations)
    owl_feasible = chain_result.is_compatible
    if owl_feasible == gt_feasible:
        owl_correct += 1

    # LLM 验证
    chain_desc = " -> ".join(chain)
    prompt = f"""Is this agent chain feasible? Check if each agent's output is compatible with the next agent's input.
Chain: {chain_desc}
Agent details: {json.dumps({aid: annotations.get(aid, {}) for aid in chain}, indent=1)}
Answer ONLY JSON: {{"feasible": true/false, "reason": "brief"}}"""
    r = call_llm_json(prompt)
    llm_feasible = r.get('feasible', True)
    if llm_feasible == gt_feasible:
        llm_correct += 1

comp_result = {
    "OWL_accuracy": safe_div(owl_correct, total_comp),
    "LLM_accuracy": safe_div(llm_correct, total_comp),
    "total_scenarios": total_comp
}
print(f"  OWL accuracy: {comp_result['OWL_accuracy']:.3f}")
print(f"  LLM accuracy: {comp_result['LLM_accuracy']:.3f}")

with open("results/tables/exp4_composition.json", "w") as f:
    json.dump(comp_result, f, indent=2)
print(f"Saved exp4_composition.json")


# ============================================================
# EXP 5: Auto-Formalization Quality
# ============================================================
print("\n" + "=" * 60)
print("EXP 5: Auto-Formalization Quality")
print("=" * 60)

import random
random.seed(42)
sample_ids = random.sample(list(annotations.keys()), min(30, len(annotations)))

dim_results = defaultdict(lambda: {"correct": 0, "total": 0})
for aid in sample_ids:
    gt = annotations[aid]
    card = next((c for c in cards if c['id'] == aid), None)
    if not card:
        continue

    prompt = f"""Analyze this agent and extract its capabilities.
Agent: {card['name']} -- {card['description']}
Skills: {json.dumps(card.get('skills', []))}

Return JSON with these fields:
- capabilities: list of task types (e.g. TextTranslation, SentimentAnalysis)
- input_modalities: list of input types (e.g. TextInput, ImageInput)
- output_modalities: list of output types (e.g. TextOutput, ImageOutput)
- collaboration_patterns: list of patterns (e.g. SynchronousRequest, BatchProcessing)"""
    pred = call_llm_json(prompt)

    for dim in ['capabilities', 'input_modalities', 'output_modalities', 'collaboration_patterns']:
        gt_set = set(gt.get(dim, []))
        pred_set = set(pred.get(dim, []))
        dim_results[dim]["total"] += 1
        # Jaccard >= 0.5 算正确
        if gt_set and pred_set:
            jaccard = len(gt_set & pred_set) / len(gt_set | pred_set)
            if jaccard >= 0.5:
                dim_results[dim]["correct"] += 1
        elif not gt_set and not pred_set:
            dim_results[dim]["correct"] += 1

rows5 = []
for dim, counts in dim_results.items():
    acc = safe_div(counts["correct"], counts["total"])
    rows5.append({"dimension": dim, "correct": counts["correct"],
                   "total": counts["total"], "accuracy": acc})
    print(f"  {dim}: {counts['correct']}/{counts['total']} = {acc:.3f}")

df5 = pd.DataFrame(rows5)
df5.to_csv("results/tables/exp5_formalization.csv", index=False)
print(f"Saved exp5_formalization.csv")


# ============================================================
# EXP 6: SHACL Constraint Validation
# ============================================================
print("\n" + "=" * 60)
print("EXP 6: SHACL Constraint Validation")
print("=" * 60)

from pipeline.shacl_validator import SHACLValidator
shacl = SHACLValidator()

shacl_results = {"completeness": {"pass": 0, "fail": 0}, "violations": {"total": 0, "by_severity": {}, "by_shape": {}}}
all_violations = []

for card in cards:
    ann = annotations.get(card['id'], {})
    comp = shacl.check_card_completeness(card)
    if comp['is_complete']:
        shacl_results["completeness"]["pass"] += 1
    else:
        shacl_results["completeness"]["fail"] += 1

    violations = shacl.validate_annotation(card['id'], ann)
    all_violations.extend(violations)

shacl_results["violations"]["total"] = len(all_violations)
for v in all_violations:
    sev = v.get('severity', 'Unknown')
    shacl_results["violations"]["by_severity"][sev] = shacl_results["violations"]["by_severity"].get(sev, 0) + 1
    shape = v.get('shape', 'Unknown')
    shacl_results["violations"]["by_shape"][shape] = shacl_results["violations"]["by_shape"].get(shape, 0) + 1

# SHACL 额外过滤能力
incompat_s = [s for s in scenarios if s['category'] == 'incompatibility']
shacl_extra = 0
shacl_total_checked = 0
for s in incompat_s:
    info = s['incompatibility_info']
    agent_id = info.get('incompatible_agent')
    if not agent_id or agent_id not in annotations:
        continue
    ann = annotations[agent_id]
    query_req = formalize_query(s['query'])
    owl_result = verifier.verify_agent_compatibility(query_req, ann)
    if owl_result.is_compatible:
        shacl_total_checked += 1
        violations = shacl.validate_query_match(s['query'], ann, card_id=agent_id)
        if violations:
            shacl_extra += 1

shacl_results["shacl_additional_filtering"] = f"{shacl_extra}/{shacl_total_checked}"

print(f"  Completeness: {shacl_results['completeness']['pass']} pass, {shacl_results['completeness']['fail']} fail")
print(f"  Total violations: {shacl_results['violations']['total']}")
print(f"  By severity: {shacl_results['violations']['by_severity']}")
print(f"  SHACL extra filtering: {shacl_extra}/{shacl_total_checked}")

with open("results/tables/exp6_shacl.json", "w") as f:
    json.dump(shacl_results, f, indent=2)
print(f"Saved exp6_shacl.json")


# ============================================================
# EXP 7: Grounding Confidence Analysis
# ============================================================
print("\n" + "=" * 60)
print("EXP 7: Grounding Confidence Analysis")
print("=" * 60)

from pipeline.auto_formalize import confidence_aware_formalize

conf_details = []
sample_for_conf = random.sample(list(annotations.keys()), min(20, len(annotations)))

for aid in sample_for_conf:
    card = next((c for c in cards if c['id'] == aid), None)
    if not card:
        continue
    gt = annotations[aid]
    result = confidence_aware_formalize(card)
    ann = result.get('annotation', {})
    conf = result.get('confidence', {})
    overall_conf = result.get('overall_confidence', 0.5)

    dim_acc = {}
    for dim in ['capabilities', 'input_modalities', 'output_modalities', 'collaboration_patterns']:
        gt_set = set(gt.get(dim, []))
        pred_set = set(ann.get(dim, []))
        if gt_set or pred_set:
            jaccard = len(gt_set & pred_set) / max(len(gt_set | pred_set), 1)
            dim_acc[dim] = jaccard
        else:
            dim_acc[dim] = 1.0

    conf_details.append({
        "agent_id": aid,
        "overall_confidence": overall_conf,
        "dim_confidence": conf,
        "dim_accuracy": dim_acc,
        "needs_review": result.get('needs_review', False)
    })

# 分高低置信度
high_conf = [d for d in conf_details if d['overall_confidence'] >= 0.7]
low_conf = [d for d in conf_details if d['overall_confidence'] < 0.7]

high_acc = np.mean([np.mean(list(d['dim_accuracy'].values())) for d in high_conf]) if high_conf else 0
low_acc = np.mean([np.mean(list(d['dim_accuracy'].values())) for d in low_conf]) if low_conf else 0

conf_summary = {
    "total_analyzed": len(conf_details),
    "avg_confidence": np.mean([d['overall_confidence'] for d in conf_details]),
    "needs_review_count": sum(1 for d in conf_details if d['needs_review']),
    "high_conf_accuracy": float(high_acc),
    "high_conf_count": len(high_conf),
    "low_conf_accuracy": float(low_acc),
    "low_conf_count": len(low_conf),
    "details": conf_details
}

print(f"  Analyzed: {len(conf_details)}")
print(f"  Avg confidence: {conf_summary['avg_confidence']:.3f}")
print(f"  High-conf ({len(high_conf)}) accuracy: {high_acc:.3f}")
print(f"  Low-conf ({len(low_conf)}) accuracy: {low_acc:.3f}")

with open("results/tables/exp7_confidence.json", "w") as f:
    json.dump(conf_summary, f, indent=2, default=str)
print(f"Saved exp7_confidence.json")


# ============================================================
# EXP 8: Real vs Synthetic Agent Cards
# ============================================================
print("\n" + "=" * 60)
print("EXP 8: Real vs Synthetic Agent Cards")
print("=" * 60)

try:
    with open("data/agent_cards_mixed.json") as f:
        mixed_cards = json.load(f)
    with open("data/annotations_mixed.json") as f:
        mixed_ann = json.load(f)

    real_cards = [c for c in mixed_cards if c.get('source') == 'real']
    synth_cards = [c for c in mixed_cards if c.get('source') != 'real']

    real_violations = []
    synth_violations = []
    for card in mixed_cards:
        ann = mixed_ann.get(card['id'], {})
        violations = shacl.validate_annotation(card['id'], ann)
        if card.get('source') == 'real':
            real_violations.append(len(violations))
        else:
            synth_violations.append(len(violations))

    real_synth = {
        "real_count": len(real_cards),
        "synthetic_count": len(synth_cards),
        "real_avg_violations": float(np.mean(real_violations)) if real_violations else 0,
        "synthetic_avg_violations": float(np.mean(synth_violations)) if synth_violations else 0,
    }
    print(f"  Real: {len(real_cards)} cards, avg violations: {real_synth['real_avg_violations']:.2f}")
    print(f"  Synthetic: {len(synth_cards)} cards, avg violations: {real_synth['synthetic_avg_violations']:.2f}")
except FileNotFoundError:
    real_synth = {"error": "mixed dataset not found"}
    print("  Mixed dataset not found, skipping")

with open("results/tables/exp8_real_vs_synthetic.json", "w") as f:
    json.dump(real_synth, f, indent=2)
print(f"Saved exp8_real_vs_synthetic.json")


# ============================================================
print("\n" + "=" * 60)
print("ALL 8 EXPERIMENTS COMPLETE")
print("=" * 60)
print("Results saved in results/tables/:")
for f in sorted(os.listdir("results/tables")):
    print(f"  {f}")

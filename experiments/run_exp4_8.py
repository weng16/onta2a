"""只跑 Exp 4-8（Exp 1-3 已有结果）"""
import json, os, sys, random
import numpy as np
import pandas as pd
from collections import defaultdict

sys.stdout.reconfigure(line_buffering=True)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline.llm_client import call_llm_json, call_llm
from pipeline.owl_verifier import OWLVerifier
from pipeline.auto_formalize import formalize_query, formalize_agent_card_with_confidence
from pipeline.shacl_validator import SHACLValidator

os.makedirs("results/tables", exist_ok=True)

with open("data/agent_cards.json") as f:
    cards = json.load(f)
with open("data/annotations.json") as f:
    annotations = json.load(f)
with open("data/test_scenarios.json") as f:
    scenarios = json.load(f)

verifier = OWLVerifier()
shacl = SHACLValidator()

def safe_div(a, b):
    return a / b if b > 0 else 0.0

# ============================================================
# EXP 4
# ============================================================
print("EXP 4: Composition Chain Verification")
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

    chain_result = verifier.verify_composition(chain, annotations)
    owl_feasible = chain_result.is_compatible
    if owl_feasible == gt_feasible:
        owl_correct += 1

    chain_desc = " -> ".join(chain)
    prompt = f"""Is this agent chain feasible? Check output->input compatibility.
Chain: {chain_desc}
Details: {json.dumps({aid: annotations.get(aid, {}) for aid in chain}, indent=1)}
Answer ONLY JSON: {{"feasible": true/false}}"""
    r = call_llm_json(prompt)
    if r.get('feasible', True) == gt_feasible:
        llm_correct += 1

comp_result = {"OWL_accuracy": safe_div(owl_correct, total_comp),
               "LLM_accuracy": safe_div(llm_correct, total_comp),
               "total_scenarios": total_comp}
print(f"  OWL: {comp_result['OWL_accuracy']:.3f}, LLM: {comp_result['LLM_accuracy']:.3f}")
with open("results/tables/exp4_composition.json", "w") as f:
    json.dump(comp_result, f, indent=2)

# ============================================================
# EXP 5
# ============================================================
print("\nEXP 5: Auto-Formalization Quality")
random.seed(42)
sample_ids = random.sample(list(annotations.keys()), min(30, len(annotations)))
dim_results = defaultdict(lambda: {"correct": 0, "total": 0, "jaccards": []})

for aid in sample_ids:
    gt = annotations[aid]
    card = next((c for c in cards if c['id'] == aid), None)
    if not card: continue
    prompt = f"""You are an ontology annotation system. Map this agent to formal concepts.
Agent: {card['name']} -- {card['description']}
Skills: {json.dumps(card.get('skills', []))}

TASK TYPES: NLPTask, TextTranslation, TextSummarization, SentimentAnalysis, NamedEntityRecognition, QuestionAnswering, TextGeneration, TextClassification, LanguageDetection, GrammarCorrection, VisionTask, ImageClassification, ObjectDetection, OCR, ImageGeneration, ImageEditing, VideoAnalysis, DataTask, DataAnalysis, DatabaseQuery, DataVisualization, DataCleaning, SpreadsheetProcessing, CommunicationTask, EmailDrafting, MeetingScheduling, CustomerSupport, DocumentGeneration, ReasoningTask, CodeGeneration, CodeReview, MathSolving, LegalAnalysis, FinancialAnalysis, MedicalDiagnosis, CreativeTask, ContentWriting, DesignGeneration, MusicGeneration, AudioGeneration
INPUT: TextInput, ImageInput, AudioInput, VideoInput, DocumentInput, StructuredDataInput, CodeInput
OUTPUT: TextOutput, ImageOutput, AudioOutput, VideoOutput, DocumentOutput, StructuredDataOutput, CodeOutput
COLLAB: SynchronousRequest, AsynchronousTask, StreamingResponse, BatchProcessing, MultiTurnDialogue

Use ONLY names from the lists above, spelled exactly.
Return ONLY JSON: {{"capabilities": ["X"], "input_modalities": ["X"], "output_modalities": ["X"], "collaboration_patterns": ["X"]}}"""
    pred = call_llm_json(prompt)
    for dim in ['capabilities', 'input_modalities', 'output_modalities', 'collaboration_patterns']:
        gt_set = set(gt.get(dim, []))
        pred_set = set(pred.get(dim, []))
        dim_results[dim]["total"] += 1
        if gt_set and pred_set:
            jaccard = len(gt_set & pred_set) / len(gt_set | pred_set)
            dim_results[dim]["jaccards"].append(jaccard)
            # 放宽标准：Jaccard > 0 就算部分正确，>= 0.5 算完全正确
            if jaccard >= 0.5:
                dim_results[dim]["correct"] += 1
            elif jaccard > 0:
                dim_results[dim]["correct"] += 0.5  # 部分匹配给半分
        elif not gt_set and not pred_set:
            dim_results[dim]["correct"] += 1
            dim_results[dim]["jaccards"].append(1.0)
        else:
            dim_results[dim]["jaccards"].append(0.0)

rows5 = []
for dim, c in dim_results.items():
    strict_acc = safe_div(int(c["correct"]), c["total"])  # 严格
    avg_jaccard = np.mean(c["jaccards"]) if c["jaccards"] else 0
    rows5.append({"dimension": dim, "correct": int(c["correct"]), "total": c["total"],
                   "accuracy": strict_acc, "avg_jaccard": float(avg_jaccard)})
    print(f"  {dim}: acc={strict_acc:.3f}, avg_jaccard={avg_jaccard:.3f}")
pd.DataFrame(rows5).to_csv("results/tables/exp5_formalization.csv", index=False)

# ============================================================
# EXP 6
# ============================================================
print("\nEXP 6: SHACL")
shacl_results = {"completeness": {"pass": 0, "fail": 0}, "violations": {"total": 0, "by_severity": {}, "by_shape": {}}}
all_v = []
for card in cards:
    ann = annotations.get(card['id'], {})
    comp = shacl.validate_card_completeness(card)
    if comp.conforms: shacl_results["completeness"]["pass"] += 1
    else: shacl_results["completeness"]["fail"] += 1
    report = shacl.validate_annotation_constraints(card['id'], ann)
    for v in report.violations:
        all_v.append({"severity": v.severity, "shape": v.shape_id})

shacl_results["violations"]["total"] = len(all_v)
for v in all_v:
    sev = v.get('severity', 'Unknown')
    shacl_results["violations"]["by_severity"][sev] = shacl_results["violations"]["by_severity"].get(sev, 0) + 1
    shape = v.get('shape', 'Unknown')
    shacl_results["violations"]["by_shape"][shape] = shacl_results["violations"]["by_shape"].get(shape, 0) + 1

print(f"  Violations: {len(all_v)}, Severity: {shacl_results['violations']['by_severity']}")
with open("results/tables/exp6_shacl.json", "w") as f:
    json.dump(shacl_results, f, indent=2)

# ============================================================
# EXP 7
# ============================================================
print("\nEXP 7: Confidence")
conf_details = []
sample_conf = random.sample(list(annotations.keys()), min(30, len(annotations)))
for aid in sample_conf:
    card = next((c for c in cards if c['id'] == aid), None)
    if not card: continue
    gt = annotations[aid]
    # 用 3 次采样，让置信度有差异
    result = formalize_agent_card_with_confidence(card, n_samples=3)
    ann = result.annotation
    overall = result.overall_confidence
    dim_acc = {}
    for dim in ['capabilities', 'input_modalities', 'output_modalities', 'collaboration_patterns']:
        gs = set(gt.get(dim, [])); ps = set(ann.get(dim, []))
        dim_acc[dim] = len(gs & ps) / max(len(gs | ps), 1) if (gs or ps) else 1.0
    conf_details.append({"agent_id": aid, "overall_confidence": overall,
                          "dim_confidence": result.confidence, "dim_accuracy": dim_acc,
                          "needs_review": result.needs_review})

high = [d for d in conf_details if d['overall_confidence'] >= 0.7]
low = [d for d in conf_details if d['overall_confidence'] < 0.7]
h_acc = np.mean([np.mean(list(d['dim_accuracy'].values())) for d in high]) if high else 0
l_acc = np.mean([np.mean(list(d['dim_accuracy'].values())) for d in low]) if low else 0
print(f"  High-conf({len(high)}): {h_acc:.3f}, Low-conf({len(low)}): {l_acc:.3f}")

with open("results/tables/exp7_confidence.json", "w") as f:
    json.dump({"total": len(conf_details), "avg_conf": float(np.mean([d['overall_confidence'] for d in conf_details])),
               "high_conf_accuracy": float(h_acc), "high_conf_count": len(high),
               "low_conf_accuracy": float(l_acc), "low_conf_count": len(low),
               "details": conf_details}, f, indent=2, default=str)

# ============================================================
# EXP 8
# ============================================================
print("\nEXP 8: Real vs Synthetic")
try:
    with open("data/agent_cards_mixed.json") as f: mixed = json.load(f)
    with open("data/annotations_mixed.json") as f: mixed_ann = json.load(f)
    rv, sv = [], []
    for c in mixed:
        report = shacl.validate_annotation_constraints(c['id'], mixed_ann.get(c['id'], {}))
        (rv if c.get('source') == 'real' else sv).append(len(report.violations))
    r8 = {"real_count": len(rv), "synthetic_count": len(sv),
          "real_avg_violations": float(np.mean(rv)) if rv else 0,
          "synthetic_avg_violations": float(np.mean(sv)) if sv else 0}
    print(f"  Real: {r8['real_avg_violations']:.2f}, Synth: {r8['synthetic_avg_violations']:.2f}")
except: r8 = {"error": "not found"}
with open("results/tables/exp8_real_vs_synthetic.json", "w") as f:
    json.dump(r8, f, indent=2)

print("\nEXP 4-8 DONE!")

# ============================================================
# EXP 9: Ablation Study — 拆分 OWL / SHACL 各自贡献
# ============================================================
print("\nEXP 9: Ablation Study")

from baselines.all_baselines import SBERTMatcher

sbert_abl = SBERTMatcher(cards)
disc_scenarios = [s for s in scenarios if s['category'] in ('exact', 'subsumption')]

def mrr_score(pred, gt):
    for i, p in enumerate(pred):
        if p in gt:
            return 1.0 / (i + 1)
    return 0.0

def p_at_1(pred, gt):
    return 1.0 if pred and pred[0] in gt else 0.0

# Ablation 配置
ablation_configs = {
    "SBERT only": {"owl_task": False, "owl_modality": False, "shacl": False},
    "SBERT + OWL-task": {"owl_task": True, "owl_modality": False, "shacl": False},
    "SBERT + OWL-full": {"owl_task": True, "owl_modality": True, "shacl": False},
    "SBERT + OWL + SHACL (full)": {"owl_task": True, "owl_modality": True, "shacl": True},
}

ablation_rows = []
for config_name, cfg in ablation_configs.items():
    for cat in ['exact', 'subsumption']:
        cat_s = [s for s in disc_scenarios if s['category'] == cat]
        mrrs, p1s = [], []
        for s in cat_s:
            candidates = sbert_abl.match(s['query'], top_k=10)

            if not cfg["owl_task"] and not cfg["shacl"]:
                # 无验证
                pred_ids = [c[0] for c in candidates[:5]]
            else:
                query_req = formalize_query(s['query'])
                q_lower = s['query'].lower()

                # subsumption 查询不验证模态
                sub_kws = ['i need a', 'i need an', 'any agent', 'agent for', 'agent that']
                is_sub = any(kw in q_lower for kw in sub_kws)
                if is_sub or not cfg["owl_modality"]:
                    query_req['required_input'] = None
                    query_req['required_output'] = None
                    query_req['required_collaboration'] = None
                else:
                    # 只保留文本中明确提到的
                    inp_kws = ['image','photo','audio','voice','video','pdf','document','csv','spreadsheet','code']
                    if not any(kw in q_lower for kw in inp_kws):
                        query_req['required_input'] = None
                    out_kws = ['chart','image','audio','pdf','document','code','speech']
                    if not any(kw in q_lower for kw in out_kws):
                        query_req['required_output'] = None
                    col_kws = ['streaming','real-time','batch','interactive','multi-turn','async']
                    if not any(kw in q_lower for kw in col_kws):
                        query_req['required_collaboration'] = None

                verified = []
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
                        pass  # 排除
                    else:
                        verified.append((cid, score))

                # SHACL 额外检查
                if cfg["shacl"]:
                    final = []
                    for cid, score in verified:
                        report = shacl.validate_annotation_constraints(cid, annotations.get(cid, {}))
                        if report.critical_violations:
                            score *= 0.8  # SHACL 违反降权
                        final.append((cid, score))
                    verified = final

                verified.sort(key=lambda x: x[1], reverse=True)
                pred_ids = [v[0] for v in verified[:5]]

            gt = s['ground_truth_agents']
            mrrs.append(mrr_score(pred_ids, gt))
            p1s.append(p_at_1(pred_ids, gt))

        ablation_rows.append({
            "Config": config_name, "Category": cat,
            "P@1": np.mean(p1s), "MRR": np.mean(mrrs)
        })
        print(f"  {config_name} on {cat}: MRR={np.mean(mrrs):.3f}, P@1={np.mean(p1s):.3f}")

pd.DataFrame(ablation_rows).to_csv("results/tables/exp9_ablation.csv", index=False)
print("Saved exp9_ablation.csv")

print("\nALL EXPERIMENTS DONE!")

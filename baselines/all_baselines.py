"""
8 个 Baseline 方法 + 我们的方法，统一接口

B1: TF-IDF (keyword)
B2: BM25 (improved keyword)
B3: Sentence-BERT (bi-encoder)
B4: Cross-Encoder reranker
B5: OWL-S style semantic matching (经典语义网)
B6: LLM zero-shot
B7: LLM + LLM verify
B8: LLM + CoT structured verification
Ours: OntA2A (LLM + OWL + SHACL)
"""
import json
import math
import re
import numpy as np
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer, CrossEncoder
from pipeline.llm_client import call_llm_json, call_llm
from pipeline.owl_verifier import OWLVerifier
from pipeline.auto_formalize import formalize_query


def card_to_text(card):
    skills = ' '.join(s.get('description', '') for s in card.get('skills', []))
    return f"{card['name']} {card['description']} {skills}"


class KeywordMatcher:
    """B1: TF-IDF"""
    def __init__(self, cards):
        self.ids = [c['id'] for c in cards]
        texts = [card_to_text(c) for c in cards]
        self.vec = TfidfVectorizer(stop_words='english', ngram_range=(1, 2))
        self.matrix = self.vec.fit_transform(texts)

    def match(self, query, top_k=5):
        q = self.vec.transform([query])
        scores = cosine_similarity(q, self.matrix)[0]
        idx = np.argsort(scores)[::-1][:top_k]
        return [(self.ids[i], float(scores[i])) for i in idx]


class BM25Matcher:
    """B2: BM25 — 比 TF-IDF 更强的经典 IR baseline"""
    def __init__(self, cards, k1=1.5, b=0.75):
        self.ids = [c['id'] for c in cards]
        self.docs = [card_to_text(c).lower().split() for c in cards]
        self.k1 = k1
        self.b = b
        self.avgdl = np.mean([len(d) for d in self.docs])
        self.N = len(self.docs)
        # 计算 IDF
        self.idf = {}
        for doc in self.docs:
            for w in set(doc):
                self.idf[w] = self.idf.get(w, 0) + 1
        for w in self.idf:
            self.idf[w] = math.log((self.N - self.idf[w] + 0.5) / (self.idf[w] + 0.5) + 1)

    def _score(self, query_terms, doc):
        dl = len(doc)
        tf_map = Counter(doc)
        score = 0.0
        for q in query_terms:
            if q not in self.idf:
                continue
            tf = tf_map.get(q, 0)
            numerator = tf * (self.k1 + 1)
            denominator = tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
            score += self.idf[q] * numerator / denominator
        return score

    def match(self, query, top_k=5):
        q_terms = query.lower().split()
        scores = [self._score(q_terms, doc) for doc in self.docs]
        idx = np.argsort(scores)[::-1][:top_k]
        return [(self.ids[i], float(scores[i])) for i in idx]


class SBERTMatcher:
    """B3: Sentence-BERT (bi-encoder)"""
    def __init__(self, cards):
        self.ids = [c['id'] for c in cards]
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        texts = [card_to_text(c) for c in cards]
        self.embs = self.model.encode(texts, normalize_embeddings=True)

    def match(self, query, top_k=5):
        q = self.model.encode([query], normalize_embeddings=True)
        scores = np.dot(self.embs, q.T).flatten()
        idx = np.argsort(scores)[::-1][:top_k]
        return [(self.ids[i], float(scores[i])) for i in idx]


class CrossEncoderReranker:
    """B4: SBERT bi-encoder 初筛 + Cross-Encoder 精排"""
    def __init__(self, cards):
        self.ids = [c['id'] for c in cards]
        self.texts = [card_to_text(c) for c in cards]
        self.bi_encoder = SentenceTransformer('all-MiniLM-L6-v2')
        self.cross_encoder = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
        self.embs = self.bi_encoder.encode(self.texts, normalize_embeddings=True)

    def match(self, query, top_k=5):
        # Stage 1: bi-encoder 取 top-20
        q = self.bi_encoder.encode([query], normalize_embeddings=True)
        scores = np.dot(self.embs, q.T).flatten()
        top20_idx = np.argsort(scores)[::-1][:20]

        # Stage 2: cross-encoder 精排
        pairs = [(query, self.texts[i]) for i in top20_idx]
        ce_scores = self.cross_encoder.predict(pairs)
        reranked = sorted(zip(top20_idx, ce_scores), key=lambda x: -x[1])

        return [(self.ids[i], float(s)) for i, s in reranked[:top_k]]


class OWLSStyleMatcher:
    """B5: OWL-S style semantic matching (经典语义网方法)
    模拟 OWL-S 的 service matching：基于本体概念的 subsumption 匹配
    不用 LLM，纯基于本体推理 + 关键词到概念的映射
    """
    def __init__(self, cards, annotations, ontology_path="ontology/aco.owl"):
        self.ids = [c['id'] for c in cards]
        self.cards = {c['id']: c for c in cards}
        self.annotations = annotations
        self.verifier = OWLVerifier(ontology_path)

        # 构建关键词到本体概念的静态映射（模拟 OWL-S 的 service profile）
        self.keyword_to_concept = {
            'translate': 'TextTranslation', 'translation': 'TextTranslation',
            'summarize': 'TextSummarization', 'summary': 'TextSummarization',
            'sentiment': 'SentimentAnalysis',
            'entity': 'NamedEntityRecognition', 'ner': 'NamedEntityRecognition',
            'question': 'QuestionAnswering', 'qa': 'QuestionAnswering', 'answer': 'QuestionAnswering',
            'classify': 'TextClassification', 'classification': 'TextClassification',
            'grammar': 'GrammarCorrection', 'spelling': 'GrammarCorrection',
            'language': 'LanguageDetection', 'detect': 'LanguageDetection',
            'image': 'VisionTask', 'photo': 'VisionTask', 'picture': 'VisionTask',
            'object': 'ObjectDetection',
            'ocr': 'OCR', 'scan': 'OCR',
            'generate image': 'ImageGeneration',
            'edit image': 'ImageEditing',
            'video': 'VideoAnalysis',
            'data': 'DataTask', 'analysis': 'DataAnalysis', 'analyze': 'DataAnalysis',
            'database': 'DatabaseQuery', 'sql': 'DatabaseQuery', 'query': 'DatabaseQuery',
            'chart': 'DataVisualization', 'visualization': 'DataVisualization', 'visualize': 'DataVisualization',
            'clean': 'DataCleaning',
            'spreadsheet': 'SpreadsheetProcessing', 'excel': 'SpreadsheetProcessing',
            'email': 'EmailDrafting', 'draft': 'EmailDrafting',
            'meeting': 'MeetingScheduling', 'schedule': 'MeetingScheduling',
            'support': 'CustomerSupport', 'customer': 'CustomerSupport',
            'document': 'DocumentGeneration', 'report': 'DocumentGeneration',
            'code': 'CodeGeneration', 'program': 'CodeGeneration',
            'review': 'CodeReview', 'bug': 'CodeReview',
            'math': 'MathSolving', 'equation': 'MathSolving', 'calculus': 'MathSolving',
            'legal': 'LegalAnalysis', 'law': 'LegalAnalysis', 'contract': 'LegalAnalysis',
            'financial': 'FinancialAnalysis', 'finance': 'FinancialAnalysis',
            'medical': 'MedicalDiagnosis', 'health': 'MedicalDiagnosis', 'symptom': 'MedicalDiagnosis',
            'write': 'ContentWriting', 'story': 'ContentWriting', 'creative': 'ContentWriting',
            'design': 'DesignGeneration', 'logo': 'DesignGeneration', 'mockup': 'DesignGeneration',
            'music': 'MusicGeneration',
            'speech': 'AudioGeneration', 'tts': 'AudioGeneration', 'audio': 'AudioGeneration',
            'nlp': 'NLPTask', 'text': 'NLPTask',
        }

        # 输入模态关键词
        self.input_keywords = {
            'image': 'ImageInput', 'photo': 'ImageInput', 'picture': 'ImageInput',
            'audio': 'AudioInput', 'recording': 'AudioInput', 'voice': 'AudioInput',
            'video': 'VideoInput',
            'pdf': 'DocumentInput', 'document': 'DocumentInput', 'docx': 'DocumentInput',
            'csv': 'StructuredDataInput', 'json': 'StructuredDataInput', 'data': 'StructuredDataInput',
            'spreadsheet': 'StructuredDataInput', 'excel': 'StructuredDataInput',
            'code': 'CodeInput', 'script': 'CodeInput',
        }

    def _extract_concepts(self, query):
        """从查询中提取本体概念"""
        q_lower = query.lower()
        task = None
        input_mod = None

        # 匹配任务类型（优先长匹配）
        for kw, concept in sorted(self.keyword_to_concept.items(), key=lambda x: -len(x[0])):
            if kw in q_lower:
                task = concept
                break

        # 匹配输入模态
        for kw, mod in self.input_keywords.items():
            if kw in q_lower:
                input_mod = mod
                break

        return task, input_mod

    def match(self, query, top_k=5):
        task, input_mod = self._extract_concepts(query)
        scored = []

        for aid in self.ids:
            ann = self.annotations.get(aid, {})
            score = 0.0

            # 任务匹配（subsumption）
            if task:
                for cap in ann.get('capabilities', []):
                    if self.verifier._is_subtype(cap, task):
                        score += 1.0  # exact or subtype match
                        break
                    elif self.verifier._is_subtype(task, cap):
                        score += 0.5  # agent is more general
                        break

            # 输入模态匹配
            if input_mod:
                if input_mod in ann.get('input_modalities', []):
                    score += 0.3
                else:
                    score -= 0.5  # 不兼容惩罚

            # 没有匹配到任何概念时，退回到关键词匹配
            if score == 0:
                card = self.cards.get(aid, {})
                card_text = card_to_text(card).lower()
                q_words = set(query.lower().split())
                overlap = len(q_words & set(card_text.split()))
                score = overlap * 0.05

            scored.append((aid, score))

        scored.sort(key=lambda x: -x[1])
        return scored[:top_k]


class LLMMatcher:
    """B6: LLM zero-shot"""
    def __init__(self, cards):
        self.ids = [c['id'] for c in cards]
        self.cards_text = "\n".join(
            f"- {c['id']}: {c['name']} -- {c['description']}" for c in cards
        )

    def match(self, query, top_k=5):
        prompt = f"""Return the top {top_k} most relevant agents for: "{query}"
Agents:
{self.cards_text}
Return ONLY JSON array of IDs: ["id1","id2",...]"""
        result = call_llm_json(prompt)
        if isinstance(result, list):
            return [(r, 1.0 - i * 0.1) for i, r in enumerate(result[:top_k])]
        return []


class LLMWithLLMVerify:
    """B7: LLM 发现 + LLM 验证（非符号验证）"""
    def __init__(self, cards):
        self.llm = LLMMatcher(cards)
        self.cards = {c['id']: c for c in cards}

    def match_and_verify(self, query, top_k=5):
        candidates = self.llm.match(query, top_k=7)
        verified = []
        for cid, score in candidates:
            if cid not in self.cards:
                continue
            card = self.cards[cid]
            prompt = f"""Is this agent compatible with the request?
Request: "{query}"
Agent: {card['name']} -- {card['description']}
Skills: {json.dumps(card.get('skills', []))}
Answer ONLY with JSON: {{"compatible": true/false, "reason": "brief reason"}}"""
            result = call_llm_json(prompt)
            if result.get('compatible', True):
                verified.append((cid, score))
            if len(verified) >= top_k:
                break
        return verified


class LLMCoTVerify:
    """B8: LLM + Chain-of-Thought structured verification
    让 LLM 按维度逐步检查兼容性（模拟形式化验证但用自然语言）
    """
    def __init__(self, cards):
        self.llm = LLMMatcher(cards)
        self.cards = {c['id']: c for c in cards}

    def match_and_verify(self, query, top_k=5):
        candidates = self.llm.match(query, top_k=7)
        verified = []
        for cid, score in candidates:
            if cid not in self.cards:
                continue
            card = self.cards[cid]
            prompt = f"""Check if this agent is compatible with the request by checking each dimension.

Request: "{query}"
Agent: {card['name']} -- {card['description']}
Skills: {json.dumps(card.get('skills', []))}

Check these 4 dimensions and answer true/false for each:
1. TASK: Does the agent's capability match the requested task type?
2. INPUT: Can the agent accept the input type the user has? (e.g. if user has an image but agent only takes text, input_ok=false)
3. OUTPUT: Does the agent produce the output type the user needs?
4. COLLABORATION: Does the agent support the needed interaction pattern?

IMPORTANT: Be strict. If the user has an image but the agent only accepts text, that is NOT compatible.

Return ONLY a JSON object (no other text): {{"task_ok": true, "input_ok": true, "output_ok": true, "collab_ok": true, "compatible": true}}
Set compatible=false if ANY dimension is false."""
            result = call_llm_json(prompt)
            # 默认 False — 解析失败视为不兼容
            is_compatible = result.get('compatible', False)
            if is_compatible:
                verified.append((cid, score))
            if len(verified) >= top_k:
                break
        return verified


class OntA2AMethod:
    """Our method: LLM discover + OWL verify + SHACL + re-rank"""
    def __init__(self, cards, annotations, ontology_path="ontology/aco.owl"):
        self.llm = LLMMatcher(cards)
        self.annotations = annotations
        self.verifier = OWLVerifier(ontology_path)

    def match_and_verify(self, query, top_k=5):
        # LLM 宽松发现 — 扩大初筛范围
        candidates = self.llm.match(query, top_k=min(20, len(self.annotations)))

        # 形式化查询
        query_req = formalize_query(query)

        # 对 subsumption 类查询（只要求 task type），不推断模态约束
        # 避免过度过滤
        if query_req.get('required_input') is None and query_req.get('required_output') is None:
            # 纯任务类型查询，只验证 task 维度
            pass
        # 如果 LLM 推断了模态但查询文本中没有明确提到，清除推断
        q_lower = query.lower()
        modality_keywords = {
            'image': True, 'photo': True, 'picture': True,
            'audio': True, 'voice': True, 'recording': True,
            'video': True, 'pdf': True, 'document': True,
            'csv': True, 'spreadsheet': True, 'excel': True,
            'code': True, 'script': True,
        }
        has_input_hint = any(kw in q_lower for kw in modality_keywords)
        if not has_input_hint:
            query_req['required_input'] = None

        has_output_keywords = {'chart': True, 'image': True, 'audio': True,
                               'pdf': True, 'document': True, 'code': True}
        has_output_hint = any(kw in q_lower for kw in has_output_keywords)
        if not has_output_hint:
            query_req['required_output'] = None

        # OWL 验证 + 重排序
        verified = []
        demoted = []
        hard_rejected = []

        for cid, score in candidates:
            if cid not in self.annotations:
                continue
            result = self.verifier.verify_agent_compatibility(
                query_req, self.annotations[cid]
            )
            if result.is_compatible:
                # 通过验证：保持原分数（不再区分有无 warning）
                verified.append((cid, score, result.proof_trace))
            elif result.has_critical_issues:
                # 有 CRITICAL issue：降权但不完全排除
                demoted.append((cid, score * 0.3, result.proof_trace))
                hard_rejected.append((cid, result.issues, result.proof_trace))
            else:
                # 只有 WARNING：轻微降权
                verified.append((cid, score * 0.9, result.proof_trace))

        # 合并排序
        final = verified + demoted
        final.sort(key=lambda x: x[1], reverse=True)

        return final[:top_k], hard_rejected

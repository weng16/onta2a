"""
Agent Capability Ontology (ACO) 构建脚本
运行: cd onta2a && python ontology/build_ontology.py
输出: ontology/aco.owl

本体包含 4 个维度共 62 个类：
- 任务类型 (30 个类，3 层层次)
- 输入模态 (7 个类)
- 输出模态 (7 个类)
- 协作模式 (5 个类)
另外定义 4 个对象属性连接 Agent 与各维度
"""
from owlready2 import *
import os

onto = get_ontology("http://onta2a.org/aco#")

with onto:
    # ==== 顶层 ====
    class Agent(Thing):
        comment = ["An A2A-compliant AI agent"]

    # ==== 任务类型层次（支撑 subsumption 推理）====
    class AITask(Thing):
        comment = ["Any task an AI agent can perform"]

    # -- NLP --
    class NLPTask(AITask):
        comment = ["Natural language processing task"]
    class TextTranslation(NLPTask): pass
    class TextSummarization(NLPTask): pass
    class SentimentAnalysis(NLPTask): pass
    class NamedEntityRecognition(NLPTask): pass
    class QuestionAnswering(NLPTask): pass
    class TextGeneration(NLPTask): pass
    class TextClassification(NLPTask): pass
    class LanguageDetection(NLPTask): pass
    class GrammarCorrection(NLPTask): pass

    # -- Vision --
    class VisionTask(AITask):
        comment = ["Computer vision task"]
    class ImageClassification(VisionTask): pass
    class ObjectDetection(VisionTask): pass
    class OCR(VisionTask): pass
    class ImageGeneration(VisionTask): pass
    class ImageEditing(VisionTask): pass
    class VideoAnalysis(VisionTask): pass

    # -- Data --
    class DataTask(AITask):
        comment = ["Data processing and analysis task"]
    class DataAnalysis(DataTask): pass
    class DatabaseQuery(DataTask): pass
    class DataVisualization(DataTask): pass
    class DataCleaning(DataTask): pass
    class SpreadsheetProcessing(DataTask): pass

    # -- Communication --
    class CommunicationTask(AITask):
        comment = ["Communication and coordination task"]
    class EmailDrafting(CommunicationTask): pass
    class MeetingScheduling(CommunicationTask): pass
    class CustomerSupport(CommunicationTask): pass
    class DocumentGeneration(CommunicationTask): pass

    # -- Reasoning --
    class ReasoningTask(AITask):
        comment = ["Complex reasoning task"]
    class CodeGeneration(ReasoningTask): pass
    class CodeReview(ReasoningTask): pass
    class MathSolving(ReasoningTask): pass
    class LegalAnalysis(ReasoningTask): pass
    class FinancialAnalysis(ReasoningTask): pass
    class MedicalDiagnosis(ReasoningTask): pass

    # -- Creative --
    class CreativeTask(AITask):
        comment = ["Creative content generation task"]
    class ContentWriting(CreativeTask): pass
    class DesignGeneration(CreativeTask): pass
    class MusicGeneration(CreativeTask): pass
    class AudioGeneration(CreativeTask): pass

    # ==== 输入模态 ====
    class InputModality(Thing):
        comment = ["Type of input an agent can accept"]
    class TextInput(InputModality): pass
    class ImageInput(InputModality): pass
    class AudioInput(InputModality): pass
    class VideoInput(InputModality): pass
    class StructuredDataInput(InputModality):
        comment = ["JSON, CSV, or tabular data"]
    class DocumentInput(InputModality):
        comment = ["PDF, DOCX, or similar documents"]
    class CodeInput(InputModality):
        comment = ["Source code in any programming language"]

    # ==== 输出模态 ====
    class OutputModality(Thing):
        comment = ["Type of output an agent produces"]
    class TextOutput(OutputModality): pass
    class ImageOutput(OutputModality): pass
    class AudioOutput(OutputModality): pass
    class VideoOutput(OutputModality): pass
    class StructuredDataOutput(OutputModality):
        comment = ["JSON, CSV, or tabular output"]
    class DocumentOutput(OutputModality):
        comment = ["PDF, DOCX output"]
    class CodeOutput(OutputModality):
        comment = ["Source code output"]

    # ==== 协作模式 ====
    class CollaborationPattern(Thing):
        comment = ["How the agent interacts with clients"]
    class SynchronousRequest(CollaborationPattern):
        comment = ["Simple request-response, returns immediately"]
    class AsynchronousTask(CollaborationPattern):
        comment = ["Long-running task with status updates"]
    class StreamingResponse(CollaborationPattern):
        comment = ["Real-time streaming output"]
    class MultiTurnDialogue(CollaborationPattern):
        comment = ["Back-and-forth conversation"]
    class BatchProcessing(CollaborationPattern):
        comment = ["Bulk operations on multiple inputs"]

    # ==== 对象属性 ====
    class hasCapability(ObjectProperty):
        domain = [Agent]
        range = [AITask]
    class acceptsInput(ObjectProperty):
        domain = [Agent]
        range = [InputModality]
    class producesOutput(ObjectProperty):
        domain = [Agent]
        range = [OutputModality]
    class supportsCollaboration(ObjectProperty):
        domain = [Agent]
        range = [CollaborationPattern]

    # ==== 数据属性（支撑 SHACL 细粒度约束）====
    class supportedLanguage(DataProperty, FunctionalProperty):
        domain = [Agent]
        range = [str]
        comment = ["Language codes supported by the agent (e.g. en, zh, ja)"]

    class supportedFormat(DataProperty):
        domain = [Agent]
        range = [str]
        comment = ["File formats supported (e.g. pdf, docx, csv)"]

    class estimatedLatencyMs(DataProperty, FunctionalProperty):
        domain = [Agent]
        range = [int]
        comment = ["Estimated response latency in milliseconds"]

    class estimatedDurationSeconds(DataProperty, FunctionalProperty):
        domain = [Agent]
        range = [int]
        comment = ["Estimated processing duration for async tasks"]

    class maxBatchSize(DataProperty, FunctionalProperty):
        domain = [Agent]
        range = [int]
        comment = ["Maximum number of items in a batch request"]

    class supportedProgrammingLanguage(DataProperty):
        domain = [Agent]
        range = [str]
        comment = ["Programming languages supported (e.g. python, javascript)"]

    class maxConversationTurns(DataProperty, FunctionalProperty):
        domain = [Agent]
        range = [int]
        comment = ["Maximum conversation turns for multi-turn agents"]

    class supportsCancellation(DataProperty, FunctionalProperty):
        domain = [Agent]
        range = [bool]
        comment = ["Whether the agent supports task cancellation"]

# 保存
os.makedirs("ontology", exist_ok=True)
onto.save(file="ontology/aco.owl", format="rdfxml")

# 验证
print("=== Ontology built successfully ===")
print(f"Total classes: {len(list(onto.classes()))}")
print(f"AITask subtree: {len(list(onto.AITask.descendants()))} classes")
print(f"Object properties: {len(list(onto.object_properties()))}")
print(f"Data properties: {len(list(onto.data_properties()))}")

# 测试推理
print("\n=== Testing subsumption ===")
print(f"TextTranslation <= NLPTask? {issubclass(onto.TextTranslation, onto.NLPTask)}")
print(f"TextTranslation <= AITask? {issubclass(onto.TextTranslation, onto.AITask)}")
print(f"TextTranslation <= VisionTask? {issubclass(onto.TextTranslation, onto.VisionTask)}")
print(f"ImageClassification <= NLPTask? {issubclass(onto.ImageClassification, onto.NLPTask)}")

# 列出 NLPTask 的所有子类
nlp_subs = [c.name for c in onto.NLPTask.descendants() if c != onto.NLPTask]
print(f"\nAll NLPTask subtypes: {nlp_subs}")

print("\n=== Done. Ontology saved to ontology/aco.owl ===")

"""
llm_openai.py 사용 예시
"""

from llm_openai import TaxExpertRAG, chat_with_tax_expert

# ==================== 방법 1: 간단한 사용 ====================
print("=" * 50)
print("방법 1: 간단한 함수 사용")
print("=" * 50)

query = "연봉5천만원 직장인의 소득세는?"
answer = chat_with_tax_expert(query)
print(f"질문: {query}")
print(f"답변: {answer}\n")


# ==================== 방법 2: 클래스 인스턴스 사용 ====================
print("=" * 50)
print("방법 2: 클래스 인스턴스 사용 (전체 파이프라인)")
print("=" * 50)

rag = TaxExpertRAG()
query = "연봉5천만원 직장인의 소득세는?"
answer = rag.answer(query)
print(f"질문: {query}")
print(f"답변: {answer}\n")


# ==================== 방법 3: RAG 단계별 실행 ====================
print("=" * 50)
print("방법 3: RAG 단계별 실행")
print("=" * 50)

rag = TaxExpertRAG()

query = "연봉5천만원 직장인의 소득세는?"

# Step 1: Retrieval
print("Step 1: Retrieval - 관련 문서 검색")
docs = rag.retrieval(query)
print(f"검색된 문서 개수: {len(docs)}")
for i, doc in enumerate(docs, 1):
    print(f"  문서 {i}: {doc.page_content[:100]}...")
print()

# Step 2: Augmentation
print("Step 2: Augmentation - 문서를 컨텍스트로 변환")
augmented = rag.augmentation(query, docs)
print(f"컨텍스트 길이: {len(augmented['context'])} 문자")
print(f"컨텍스트 미리보기: {augmented['context'][:200]}...")
print()

# Step 3: Generation
print("Step 3: Generation - LLM으로 답변 생성")
answer = rag.generation(query, augmented["context"])
print(f"답변: {answer}\n")


# ==================== 방법 4: 단계별 결과 모두 포함 ====================
print("=" * 50)
print("방법 4: 단계별 결과 모두 포함")
print("=" * 50)

rag = TaxExpertRAG()
query = "연봉5천만원 직장인의 소득세는?"

result = rag.answer_with_steps(query)
print(f"질문: {result['query']}")
print(f"검색된 문서 개수: {len(result['retrieved_docs'])}")
print(f"컨텍스트 길이: {len(result['context'])} 문자")
print(f"답변: {result['answer']}\n")


# ==================== 방법 5: 채팅 히스토리 사용 ====================
print("=" * 50)
print("방법 5: 채팅 히스토리 사용 (문맥 연결)")
print("=" * 50)

rag = TaxExpertRAG(enable_history=True)

# 첫 번째 질문
query1 = "연봉5천만원 직장인의 소득세는?"
print(f"\n[질문 1] {query1}")
answer1 = rag.answer(query1)
print(f"[답변 1] {answer1[:100]}...")
print(f"히스토리 개수: {rag.get_history_count()}")

# 두 번째 질문 (이전 대화 참고)
query2 = "그럼 3천만원은?"
print(f"\n[질문 2] {query2}")
answer2 = rag.answer(query2)
print(f"[답변 2] {answer2[:100]}...")
print(f"히스토리 개수: {rag.get_history_count()}")

# 히스토리 확인
print("\n[전체 히스토리]")
for i, (q, a) in enumerate(rag.get_history(), 1):
    print(f"  {i}. Q: {q}")
    print(f"     A: {a[:50]}...")

# 히스토리 초기화
rag.clear_history()
print(f"\n히스토리 초기화 후 개수: {rag.get_history_count()}\n")


# ==================== 방법 6: 히스토리 없이 사용 ====================
print("=" * 50)
print("방법 6: 히스토리 없이 사용")
print("=" * 50)

rag = TaxExpertRAG(enable_history=False)
query = "연봉5천만원 직장인의 소득세는?"
answer = rag.answer(query, use_history=False)
print(f"질문: {query}")
print(f"답변: {answer[:100]}...")
print(f"히스토리 개수: {rag.get_history_count()}\n")


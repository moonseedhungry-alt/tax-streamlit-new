# 💰 소득세법 전문가 AI - RAG 시스템

소득세법 문서를 기반으로 한 질의응답 시스템입니다. RAG(Retrieval-Augmented Generation) 기술을 활용하여 정확하고 문맥에 맞는 답변을 제공합니다.

## 📋 목차

- [주요 기능](#주요-기능)
- [시스템 구조](#시스템-구조)
- [설치 방법](#설치-방법)
- [환경 설정](#환경-설정)
- [사용 방법](#사용-방법)
- [프로젝트 구조](#프로젝트-구조)
- [API 문서](#api-문서)
- [예시](#예시)

## ✨ 주요 기능

- 🔍 **문서 검색 (Retrieval)**: Pinecone 벡터 데이터베이스에서 관련 문서 자동 검색
- 📝 **문맥 보강 (Augmentation)**: 검색된 문서를 프롬프트에 통합
- 🤖 **답변 생성 (Generation)**: OpenAI GPT 모델을 통한 자연스러운 답변 생성
- 💬 **채팅 히스토리**: 이전 대화 내용을 기억하여 문맥에 맞는 연속 대화 지원
- 🌐 **Streamlit 웹 인터페이스**: 사용자 친화적인 웹 UI 제공

## 🏗️ 시스템 구조

```
사용자 질문
    ↓
[Retrieval] → Pinecone 벡터 검색 → 관련 문서 추출
    ↓
[Augmentation] → 문서를 컨텍스트로 변환 → 프롬프트 구성
    ↓
[Generation] → OpenAI LLM → 최종 답변 생성
    ↓
답변 반환 + 히스토리 저장
```

## 📦 설치 방법

### 1. 저장소 클론

```bash
git clone <repository-url>
cd rag_test9
```

### 2. 가상 환경 생성 및 활성화

```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# Linux/Mac
python -m venv .venv
source .venv/bin/activate
```

### 3. 필요한 패키지 설치

```bash
pip install langchain
pip install langchain-openai
pip install langchain-pinecone
pip install python-dotenv
pip install streamlit
```

또는 `requirements.txt`가 있다면:

```bash
pip install -r requirements.txt
```

## ⚙️ 환경 설정

프로젝트 루트에 `.env` 파일을 생성하고 다음 환경 변수를 설정하세요:

```env
# OpenAI API Key
OPENAI_API_KEY=your_openai_api_key_here

# Pinecone API Key
PINECONE_API_KEY=your_pinecone_api_key_here

# Pinecone Index Name (선택사항, 기본값: tax-index-openai-large)
PINECONE_INDEX_NAME=tax-index-openai-large
```

## 🚀 사용 방법

### 방법 1: Streamlit 웹 인터페이스 (추천)

가장 간단한 방법으로 웹 브라우저를 통해 사용할 수 있습니다.

```bash
streamlit run streamlit_chat.py
```

브라우저에서 `http://localhost:8501`로 접속하여 사용하세요.

**주요 기능:**
- 실시간 채팅 인터페이스
- 채팅 히스토리 자동 관리
- 검색된 문서 확인
- 대화 기록 초기화

### 방법 2: Python 스크립트에서 직접 사용

#### 간단한 사용

```python
from llm_openai import chat_with_tax_expert

query = "연봉5천만원 직장인의 소득세는?"
answer = chat_with_tax_expert(query)
print(answer)
```

#### 클래스 인스턴스 사용

```python
from llm_openai import TaxExpertRAG

# RAG 시스템 초기화
rag = TaxExpertRAG(
    index_name="tax-index-openai-large",
    embedding_model="text-embedding-3-large",
    llm_model="gpt-4.1",
    temperature=0,
    top_k=3,
    enable_history=True
)

# 질문하기
answer = rag.answer("연봉5천만원 직장인의 소득세는?")
print(answer)
```

#### RAG 단계별 실행

```python
rag = TaxExpertRAG()

# Step 1: Retrieval - 문서 검색
docs = rag.retrieval("연봉5천만원 직장인의 소득세는?")

# Step 2: Augmentation - 컨텍스트 변환
augmented = rag.augmentation("연봉5천만원 직장인의 소득세는?", docs)

# Step 3: Generation - 답변 생성
answer = rag.generation("연봉5천만원 직장인의 소득세는?", augmented["context"])
```

### 방법 3: 예시 파일 실행

```bash
python example_usage.py
```

다양한 사용 예시를 확인할 수 있습니다.

## 📁 프로젝트 구조

```
rag_test9/
├── llm_openai.py              # RAG 시스템 핵심 클래스
├── streamlit_chat.py          # Streamlit 웹 인터페이스
├── example_usage.py           # 사용 예시 코드
├── test.ipynb                 # 테스트 노트북
├── tax_pinecone_openai.py     # 기타 유틸리티
├── .env                       # 환경 변수 (gitignore에 포함)
└── README.md                  # 프로젝트 문서
```

## 📚 API 문서

### `TaxExpertRAG` 클래스

#### 초기화

```python
TaxExpertRAG(
    index_name: str = None,
    embedding_model: str = "text-embedding-3-large",
    llm_model: str = "gpt-4.1",
    temperature: float = 0,
    top_k: int = 3,
    enable_history: bool = True
)
```

**파라미터:**
- `index_name`: Pinecone 인덱스 이름 (기본값: 환경변수 또는 "tax-index-openai-large")
- `embedding_model`: Embedding 모델 이름
- `llm_model`: LLM 모델 이름
- `temperature`: LLM temperature (0~1)
- `top_k`: 검색할 문서 개수
- `enable_history`: 채팅 히스토리 사용 여부

#### 주요 메서드

##### `answer(query: str, use_history: bool = None) -> str`
전체 RAG 파이프라인을 실행하여 답변을 생성합니다.

```python
rag = TaxExpertRAG()
answer = rag.answer("연봉5천만원 직장인의 소득세는?")
```

##### `retrieval(query: str) -> List[Document]`
관련 문서를 검색합니다 (RAG Step 1).

```python
docs = rag.retrieval("소득세 세율은?")
```

##### `augmentation(query: str, docs: List[Document] = None) -> Dict[str, Any]`
검색된 문서를 컨텍스트로 변환합니다 (RAG Step 2).

```python
augmented = rag.augmentation("소득세 세율은?", docs)
context = augmented["context"]
```

##### `generation(query: str, context: str = None, chat_history: List[Tuple[str, str]] = None) -> str`
LLM으로 답변을 생성합니다 (RAG Step 3).

```python
answer = rag.generation("소득세 세율은?", context)
```

##### `answer_with_steps(query: str, use_history: bool = None) -> Dict[str, Any]`
단계별 결과를 모두 포함하여 답변을 생성합니다.

```python
result = rag.answer_with_steps("소득세 세율은?")
print(result["retrieved_docs"])  # 검색된 문서
print(result["context"])          # 컨텍스트
print(result["answer"])           # 답변
print(result["chat_history"])     # 히스토리
```

#### 채팅 히스토리 관리 메서드

##### `clear_history()`
채팅 히스토리를 초기화합니다.

```python
rag.clear_history()
```

##### `get_history() -> List[Tuple[str, str]]`
현재 채팅 히스토리를 반환합니다.

```python
history = rag.get_history()
for question, answer in history:
    print(f"Q: {question}")
    print(f"A: {answer}")
```

##### `set_history(history: List[Tuple[str, str]])`
채팅 히스토리를 설정합니다.

```python
rag.set_history([("질문1", "답변1"), ("질문2", "답변2")])
```

##### `add_to_history(question: str, answer: str)`
히스토리에 수동으로 추가합니다.

```python
rag.add_to_history("질문", "답변")
```

##### `get_history_count() -> int`
현재 히스토리의 대화 횟수를 반환합니다.

```python
count = rag.get_history_count()
```

## 💡 예시

### 예시 1: 기본 사용

```python
from llm_openai import TaxExpertRAG

rag = TaxExpertRAG()
answer = rag.answer("연봉5천만원 직장인의 소득세는?")
print(answer)
```

### 예시 2: 채팅 히스토리 활용

```python
rag = TaxExpertRAG(enable_history=True)

# 첫 번째 질문
answer1 = rag.answer("연봉5천만원 직장인의 소득세는?")

# 두 번째 질문 (이전 대화 참고)
answer2 = rag.answer("그럼 3천만원은?")  # "그럼"이 이전 대화를 참조

# 히스토리 확인
print(f"대화 횟수: {rag.get_history_count()}")
```

### 예시 3: 단계별 실행

```python
rag = TaxExpertRAG()

# Step 1: 문서 검색
docs = rag.retrieval("소득세 세율")

# Step 2: 컨텍스트 변환
augmented = rag.augmentation("소득세 세율", docs)

# Step 3: 답변 생성
answer = rag.generation("소득세 세율", augmented["context"])
```

### 예시 4: 히스토리 관리

```python
rag = TaxExpertRAG()

# 질문하기
rag.answer("소득세란 무엇인가요?")
rag.answer("세율은 어떻게 되나요?")

# 히스토리 확인
history = rag.get_history()
for i, (q, a) in enumerate(history, 1):
    print(f"{i}. Q: {q}")
    print(f"   A: {a[:50]}...")

# 히스토리 초기화
rag.clear_history()
```

## 🔧 설정 옵션

### Embedding 모델
- `text-embedding-3-large` (기본값, 3072 차원)
- `text-embedding-3-small`
- `text-embedding-ada-002`

### LLM 모델
- `gpt-4.1` (기본값)
- `gpt-4`
- `gpt-3.5-turbo`

### Pinecone 인덱스
- 인덱스 차원은 Embedding 모델과 일치해야 합니다
- `text-embedding-3-large`: 3072 차원
- 인덱스 이름은 환경변수 `PINECONE_INDEX_NAME`으로 설정 가능

## ⚠️ 주의사항

1. **API 키 보안**: `.env` 파일은 절대 Git에 커밋하지 마세요
2. **인덱스 차원**: Embedding 모델과 Pinecone 인덱스의 차원이 일치해야 합니다
3. **비용 관리**: OpenAI API와 Pinecone 사용량을 모니터링하세요
4. **히스토리 관리**: 긴 대화는 토큰 사용량이 증가하므로 주의하세요

## 🐛 문제 해결

### Pinecone 차원 오류
```
Vector dimension 3072 does not match the dimension of the index 4096
```
**해결**: Embedding 모델과 인덱스 차원을 확인하세요. `text-embedding-3-large`는 3072 차원입니다.

### API 키 오류
```
PINECONE_API_KEY가 환경 변수에 설정되지 않았습니다.
```
**해결**: `.env` 파일에 올바른 API 키가 설정되어 있는지 확인하세요.

## 📝 라이선스

이 프로젝트는 개인 사용 목적으로 제작되었습니다.

## 👥 기여

버그 리포트나 기능 제안은 이슈로 등록해주세요.

## 📞 문의

프로젝트 관련 문의사항이 있으시면 이슈를 생성해주세요.

---

**Made with ❤️ using LangChain, OpenAI, and Pinecone**

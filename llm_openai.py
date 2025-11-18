import os
from typing import List, Dict, Any, Optional, Tuple
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_pinecone import PineconeVectorStore
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
from operator import itemgetter

load_dotenv()


class TaxExpertRAG:
    """소득세법 전문가 RAG 시스템"""
    
    def __init__(
        self,
        index_name: str = None,
        embedding_model: str = "text-embedding-3-large",
        llm_model: str = "gpt-4.1",
        temperature: float = 0,
        top_k: int = 3,
        enable_history: bool = True
    ):
        """
        RAG 시스템 초기화
        
        Args:
            index_name: Pinecone 인덱스 이름 (None이면 환경변수에서 가져옴)
            embedding_model: Embedding 모델 이름
            llm_model: LLM 모델 이름
            temperature: LLM temperature
            top_k: 검색할 문서 개수
            enable_history: 채팅 히스토리 사용 여부
        """
        # 환경 변수 확인
        if not os.getenv("PINECONE_API_KEY"):
            raise ValueError("❌ Error: PINECONE_API_KEY가 환경 변수에 설정되지 않았습니다.")
        
        # 설정
        self.index_name = index_name or os.getenv("PINECONE_INDEX_NAME", "tax-index-openai-large")
        self.embedding_model = embedding_model
        self.llm_model = llm_model
        self.temperature = temperature
        self.top_k = top_k
        self.enable_history = enable_history
        
        # 채팅 히스토리 초기화
        self.chat_history: List[Tuple[str, str]] = []  # [(질문, 답변), ...]
        
        # 컴포넌트 초기화
        self._initialize_components()
    
    def _initialize_components(self):
        """RAG 컴포넌트 초기화"""
        print(f"🌲 Pinecone 인덱스 로딩: {self.index_name}")
        
        # Embedding 모델 초기화
        self.embeddings = OpenAIEmbeddings(model=self.embedding_model)
        
        # Vector Store 초기화
        self.vector_store = PineconeVectorStore.from_existing_index(
            index_name=self.index_name,
            embedding=self.embeddings
        )
        
        # Retriever 초기화
        self.retriever = self.vector_store.as_retriever(
            search_kwargs={"k": self.top_k}
        )
        
        # LLM 초기화
        self.llm = ChatOpenAI(
            model=self.llm_model,
            temperature=self.temperature
        )
        
        # 프롬프트 템플릿 초기화
        self.prompt = self._create_prompt_template()
        
        # RAG 체인 구성
        self.rag_chain = self._build_rag_chain()
    
    def _create_prompt_template(self) -> ChatPromptTemplate:
        """프롬프트 템플릿 생성 (채팅 히스토리 지원)"""
        system_message = """당신은 대한민국 소득세법 전문가 AI입니다.
아래 제공된 [문맥(Context)]을 바탕으로 사용자의 질문에 명확하고 친절하게 답변하세요.
만약 제공된 문맥에 정답이 없다면, "제공된 문서에서 관련 내용을 찾을 수 없습니다."라고 솔직하게 답변하세요.
이전 대화 내용을 참고하여 문맥에 맞는 답변을 제공하세요.

[문맥(Context)]:
{context}"""
        
        if self.enable_history:
            # 채팅 히스토리를 포함하는 프롬프트
            return ChatPromptTemplate.from_messages([
                ("system", system_message),
                MessagesPlaceholder(variable_name="chat_history"),
                ("human", "{question}")
            ])
        else:
            # 히스토리 없이 사용하는 프롬프트
            return ChatPromptTemplate.from_messages([
                ("system", system_message),
                ("human", "{question}")
            ])
    
    def _format_docs(self, docs: List[Document]) -> str:
        """검색된 문서들을 하나의 문자열로 포맷팅"""
        return "\n".join([doc.page_content for doc in docs])
    
    def _format_chat_history(self, history: Optional[List[Tuple[str, str]]] = None) -> List[BaseMessage]:
        """
        채팅 히스토리를 LangChain 메시지 형식으로 변환
        
        Args:
            history: 채팅 히스토리 리스트 [(질문, 답변), ...] (None이면 self.chat_history 사용)
            
        Returns:
            LangChain 메시지 리스트
        """
        if history is None:
            history = self.chat_history
        
        messages = []
        for question, answer in history:
            messages.append(HumanMessage(content=question))
            messages.append(AIMessage(content=answer))
        
        return messages
    
    def _build_rag_chain(self):
        """RAG 체인 구성 (히스토리 미포함 버전)"""
        # 히스토리 없는 간단한 체인 (answer_with_history에서 직접 처리)
        return None
    
    # ==================== RAG 단계별 함수 ====================
    
    def retrieval(self, query: str) -> List[Document]:
        """
        RAG Step 1: Retrieval - 관련 문서 검색
        
        Args:
            query: 사용자 질문
            
        Returns:
            검색된 문서 리스트
        """
        docs = self.retriever.invoke(query)
        return docs
    
    def augmentation(self, query: str, docs: List[Document] = None) -> Dict[str, Any]:
        """
        RAG Step 2: Augmentation - 검색된 문서를 프롬프트에 추가
        
        Args:
            query: 사용자 질문
            docs: 검색된 문서 (None이면 자동으로 검색)
            
        Returns:
            프롬프트에 전달할 딕셔너리 (context, question 포함)
        """
        if docs is None:
            docs = self.retrieval(query)
        
        context = self._format_docs(docs)
        
        return {
            "context": context,
            "question": query
        }
    
    def generation(
        self, 
        query: str, 
        context: str = None,
        chat_history: Optional[List[Tuple[str, str]]] = None
    ) -> str:
        """
        RAG Step 3: Generation - LLM으로 답변 생성
        
        Args:
            query: 사용자 질문
            context: 검색된 문서 컨텍스트 (None이면 자동으로 검색)
            chat_history: 채팅 히스토리 (None이면 self.chat_history 사용)
            
        Returns:
            LLM이 생성한 답변
        """
        if context is None:
            # Augmentation 단계를 통해 context 가져오기
            augmented = self.augmentation(query)
            context = augmented["context"]
        
        # 프롬프트 변수 준비
        prompt_vars = {
            "context": context,
            "question": query
        }
        
        # 채팅 히스토리 추가
        if self.enable_history:
            if chat_history is None:
                chat_history = self.chat_history
            prompt_vars["chat_history"] = self._format_chat_history(chat_history)
        
        # 프롬프트 체인 구성 및 LLM 호출
        chain = self.prompt | self.llm
        response = chain.invoke(prompt_vars)
        
        # 문자열로 변환
        if hasattr(response, 'content'):
            return response.content
        return str(response)
    
    def answer(
        self, 
        query: str,
        use_history: bool = None
    ) -> str:
        """
        전체 RAG 파이프라인 실행 (Retrieval -> Augmentation -> Generation)
        
        Args:
            query: 사용자 질문
            use_history: 히스토리 사용 여부 (None이면 self.enable_history 사용)
            
        Returns:
            최종 답변
        """
        if use_history is None:
            use_history = self.enable_history
        
        # Step 1: Retrieval
        docs = self.retrieval(query)
        
        # Step 2: Augmentation
        context = self._format_docs(docs)
        
        # Step 3: Generation
        chat_history = self.chat_history if use_history else []
        answer = self.generation(query, context, chat_history)
        
        # 히스토리에 추가
        if use_history:
            self.chat_history.append((query, answer))
        
        return answer
    
    def answer_with_steps(
        self, 
        query: str,
        use_history: bool = None
    ) -> Dict[str, Any]:
        """
        RAG 단계별 결과를 포함하여 답변 생성
        
        Args:
            query: 사용자 질문
            use_history: 히스토리 사용 여부 (None이면 self.enable_history 사용)
            
        Returns:
            각 단계별 결과를 포함한 딕셔너리
        """
        if use_history is None:
            use_history = self.enable_history
        
        # Step 1: Retrieval
        docs = self.retrieval(query)
        
        # Step 2: Augmentation
        augmented = self.augmentation(query, docs)
        
        # Step 3: Generation
        chat_history = self.chat_history if use_history else []
        answer = self.generation(query, augmented["context"], chat_history)
        
        # 히스토리에 추가
        if use_history:
            self.chat_history.append((query, answer))
        
        return {
            "query": query,
            "retrieved_docs": docs,
            "context": augmented["context"],
            "chat_history": self.chat_history.copy() if use_history else [],
            "answer": answer
        }
    
    # ==================== 채팅 히스토리 관리 메서드 ====================
    
    def clear_history(self):
        """채팅 히스토리 초기화"""
        self.chat_history = []
    
    def get_history(self) -> List[Tuple[str, str]]:
        """
        현재 채팅 히스토리 반환
        
        Returns:
            채팅 히스토리 리스트 [(질문, 답변), ...]
        """
        return self.chat_history.copy()
    
    def set_history(self, history: List[Tuple[str, str]]):
        """
        채팅 히스토리 설정
        
        Args:
            history: 채팅 히스토리 리스트 [(질문, 답변), ...]
        """
        self.chat_history = history.copy()
    
    def add_to_history(self, question: str, answer: str):
        """
        채팅 히스토리에 수동으로 추가
        
        Args:
            question: 질문
            answer: 답변
        """
        self.chat_history.append((question, answer))
    
    def get_history_count(self) -> int:
        """
        현재 히스토리의 대화 횟수 반환
        
        Returns:
            대화 횟수
        """
        return len(self.chat_history)


# ==================== 편의 함수 ====================

# 전역 인스턴스 (선택적 사용)
_rag_instance = None

def get_rag_instance(**kwargs) -> TaxExpertRAG:
    """RAG 인스턴스 싱글톤 패턴"""
    global _rag_instance
    if _rag_instance is None:
        _rag_instance = TaxExpertRAG(**kwargs)
    return _rag_instance

def chat_with_tax_expert(
    query: str, 
    use_history: bool = True,
    **kwargs
) -> str:
    """
    간단한 인터페이스로 RAG 답변 생성
    
    Args:
        query: 사용자 질문
        use_history: 히스토리 사용 여부
        **kwargs: TaxExpertRAG 초기화 파라미터
        
    Returns:
        답변 문자열
    """
    rag = get_rag_instance(**kwargs)
    return rag.answer(query, use_history=use_history)

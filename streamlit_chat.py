import streamlit as st
from llm_openai import TaxExpertRAG, chat_with_tax_expert

# 페이지 설정
st.set_page_config(
    page_title="소득세법 전문가 AI",
    page_icon="💰",
    layout="wide"
)

st.title("💰 소득세법 전문가 AI")
st.markdown("소득세 관련 질문을 입력하시면 전문가가 답변해드립니다.")

# RAG 인스턴스 초기화 (세션 상태에 저장)
@st.cache_resource
def get_rag():
    """RAG 인스턴스를 캐시하여 재사용 (채팅 히스토리 활성화)"""
    return TaxExpertRAG(enable_history=True)

# 세션 상태 초기화
if "messages" not in st.session_state:
    st.session_state.messages = []
if "rag" not in st.session_state:
    st.session_state.rag = get_rag()

# 채팅 기록 표시
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 사용자 입력
if prompt := st.chat_input("소득세 관련 질문을 입력하세요..."):
    # 사용자 메시지 추가
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # RAG를 통한 답변 생성 (채팅 히스토리 자동 사용)
    with st.chat_message("assistant"):
        with st.spinner("답변을 생성하는 중..."):
            # RAG 답변 생성 (히스토리 자동 포함)
            result = st.session_state.rag.answer_with_steps(prompt)
            answer = result["answer"]
            
            # 검색된 문서 정보 표시 (선택적)
            with st.expander("📄 참고 문서 보기"):
                for i, doc in enumerate(result["retrieved_docs"], 1):
                    st.markdown(f"**문서 {i}**")
                    st.text(doc.page_content[:200] + "...")
                    if doc.metadata:
                        st.caption(f"출처: {doc.metadata.get('source', 'N/A')}")
        
        st.markdown(answer)
    
    # 어시스턴트 메시지 추가
    st.session_state.messages.append({"role": "assistant", "content": answer})

# 사이드바에 정보 표시
with st.sidebar:
    st.header("ℹ️ 사용 방법")
    st.markdown("""
    1. 아래 입력창에 소득세 관련 질문을 입력하세요
    2. AI가 관련 문서를 검색하여 답변을 생성합니다
    3. '참고 문서 보기'를 클릭하면 검색된 문서를 확인할 수 있습니다
    """)
    
    st.markdown("---")
    st.markdown(f"**대화 횟수:** {st.session_state.rag.get_history_count()}")
    
    if st.button("🗑️ 대화 기록 지우기"):
        st.session_state.messages = []
        st.session_state.rag.clear_history()
        st.rerun()
    
    # 히스토리 확인 (디버깅용)
    with st.expander("🔍 채팅 히스토리 확인"):
        history = st.session_state.rag.get_history()
        if history:
            for i, (q, a) in enumerate(history, 1):
                st.markdown(f"**{i}. 질문:** {q}")
                st.markdown(f"**답변:** {a[:100]}...")
        else:
            st.info("히스토리가 없습니다.")


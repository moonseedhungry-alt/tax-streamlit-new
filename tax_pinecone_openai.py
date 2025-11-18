import sys
def check_import(module_name):
    try:
        __import__(module_name)
        print(f"Module {module_name} is installed.")
    except ImportError:
        print(f"Module {module_name} is not installed.")

print("Checking for required modules...")

check_import("langchain")
check_import("langchain_openai")
check_import("langchain_elasticsearch")
check_import("langchain_pinecone")
check_import("docx2txt")
check_import("dotenv")

print("\n✅ 모든 패키지가 정상적으로 설치되었습니다! (에러 메시지가 없다면)")




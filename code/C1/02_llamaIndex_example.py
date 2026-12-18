import os
os.environ['HF_ENDPOINT']='https://hf-mirror.com'
from dotenv import load_dotenv
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings 
from llama_index.llms.openai_like import OpenAILike
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

load_dotenv()

# 使用 AIHubmix
# Settings.llm = OpenAILike(
#     model="qwen3.6-plus-preview-free",
#     # model="qwen2.5:3b",
#     # api_key=os.getenv("DEEPSEEK_API_KEY"),
#     # api_key="AAAAC3NzaC1lZDI1NTE5AAAAIMY686nwWrBoWXsVyAaacoI8qJ+hfmqxoe7xzlpZi39b",
#     api_key="sk-ydbpEFWEJ1Eg3o3Z0647AfA96c8c488aAeA7E53a528d6cB0",
#     base_url="https://aihubmix.com/v1",
#     # base_url="http://127.0.0.1:11434/v1",
#     is_chat_model=True
# )

Settings.llm = OpenAILike(
    # model="glm-4.7-flash-free",
    model="qwen2.5:3b",
    temperature=0.7,
    # max_tokens=4096,
    # api_key=os.getenv("DEEPSEEK_API_KEY"),
    api_key="AAAAC3NzaC1lZDI1NTE5AAAAIMY686nwWrBoWXsVyAaacoI8qJ+hfmqxoe7xzlpZi39b",
    # api_key="ollama",
    # base_url="https://aihubmix.com/v1"
    base_url="http://127.0.0.1:11434/v1",
    is_chat_model=True
)

# Settings.llm = OpenAI(
#     model="deepseek-chat",
#     api_key=os.getenv("DEEPSEEK_API_KEY"),
#     api_base="https://api.deepseek.com"
# )
Settings.embed_model = HuggingFaceEmbedding("BAAI/bge-small-zh-v1.5")

docs = SimpleDirectoryReader(input_files=["../../data/C1/markdown/easy-rl-chapter1.md"]).load_data()

index = VectorStoreIndex.from_documents(docs)

query_engine = index.as_query_engine()

print(query_engine.get_prompts())

print(query_engine.query("文中举了哪些例子?"))
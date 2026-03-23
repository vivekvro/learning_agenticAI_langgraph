from langchain_huggingface import HuggingFaceEndpoint,ChatHuggingFace
import os
from dotenv import load_dotenv
load_dotenv()
from langchain_groq import ChatGroq
oss_key = os.getenv("OPENAI_GPT_OSS")
def HuggingFaceChatModel(repo_id=oss_key,temperature=0.9,task='text-generation',max_new_tokens=512,return_full_text=False):
    llm = HuggingFaceEndpoint(
        repo_id=repo_id,
        temperature=temperature,
        task=task,
        max_new_tokens=max_new_tokens,
        return_full_text=return_full_text,
    streaming=False
        )
    return ChatHuggingFace(llm=llm)



groq_models = [
    # LLaMA 3
    "llama3-8b-8192",
    "llama3-70b-8192",

    # LLaMA 3.1
    "llama-3.1-8b-instant",
    "llama-3.3-70b-versatile",

    # LLaMA 3.2 (preview / small)
    "llama-3.2-1b-preview",
    "llama-3.2-3b-preview",

    # Mixtral (Mistral)
    "mixtral-8x7b-32768",

    # Gemma
    "gemma-7b-it"
]
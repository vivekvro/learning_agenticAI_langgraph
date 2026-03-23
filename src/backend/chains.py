from src.core.rag.retrievers import FaissRetriever,get_retrieverContent
from langchain_core.runnables import RunnableBranch,RunnableLambda,RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from src.core.rag.prompts import RetrieverPrompt



def get_rag_chain(Retriever,model):
    return (
        {
            "context": Retriever | RunnableLambda(get_retrieverContent),
            "userquery":RunnablePassthrough()
        }
        | RetrieverPrompt
        | model
        | StrOutputParser()

    )
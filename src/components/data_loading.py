import os
from dotenv import load_dotenv
from src.common.logger import get_logger
from src.common.custom_exception import CustomException
# Import the new smart loader instead of only single-file loader
from src.components.data_ingestion import load_documents  
from src.components.data_embedding import prepare_text_chunks_with_embeddings
from src.components.vector import store_documents_in_pinecone
from src.config.config import filepath


logger = get_logger(__name__)

def run_llmops_data_pipeline(file_path: str, index_name: str = "test-txt-chatbot1"):
    """
    Runs the complete LLMOps pipeline from data ingestion to Pinecone vector storage.
    Automatically handles single files, directories, or glob patterns.
    """
    try:
        logger.info("🚀 Starting the LLMOps data pipeline...")

        # Step 1: Load and filter documents (smart loader)
        docs = load_documents(file_path)
        if not docs:
            raise CustomException("No documents loaded. Please check your input path.")

        # Step 2: Text chunking and embedding
        texts_chunk, embedding = prepare_text_chunks_with_embeddings(docs)
        if not texts_chunk or embedding is None:
            raise CustomException("Text chunking or embedding failed.")

        # Step 3: Store in Pinecone
        docsearch = store_documents_in_pinecone(
            texts_chunk=texts_chunk,
            embedding=embedding,
            index_name=index_name
        )

        if docsearch:
            logger.info("✅ Pipeline completed and documents stored in Pinecone.")
        else:
            logger.warning("⚠️ Pipeline completed but failed to store documents in Pinecone.")

    except Exception as e:
        logger.error(f"❌ Pipeline failed with error: {e}")


#  Add this to allow direct execution
if __name__ == "__main__":
    load_dotenv()  

    # You can use a directory, a single file, or a glob like "*.txt"
    file_path = r"C:\Users\aswin\OneDrive\Documents\Data Science\Gen AI\GOV_Study_Buddy\txt_output"
    index_name = "test-txt-chatbot1"

    run_llmops_data_pipeline(file_path, index_name)

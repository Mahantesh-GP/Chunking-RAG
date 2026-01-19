import os
import chromadb
from llama_index.core import Settings, VectorStoreIndex, StorageContext
from llama_index.vector_stores.chroma import ChromaVectorStore
import rag_utils

def evaluate_fixed_size_chunks():
    # Configuration
    PDF_PATH = "sample_data/input_doc.pdf" 
    GT_PATH = "sample_data/ground_truth.csv"
    CHUNK_SIZES = [256, 512, 1024]
    
    if not os.path.exists(PDF_PATH) or not os.path.exists(GT_PATH):
        print(f"Please ensure {PDF_PATH} and {GT_PATH} exist.")
        return

    try:
        documents = rag_utils.load_data(PDF_PATH)
        df_gt = rag_utils.load_ground_truth(GT_PATH)
        
        llm = rag_utils.get_azure_llm()
        embed_model = rag_utils.get_azure_embedding()
        
        # Configure global settings for embedding and LLM
        Settings.llm = llm
        Settings.embed_model = embed_model
        
        # Clear previous results if you want clean slate valid for this run
        if os.path.exists("fixed_chunk_results.csv"):
            os.remove("fixed_chunk_results.csv")

        for chunk_size in CHUNK_SIZES:
            print(f"\n--- Evaluating Chunk Size: {chunk_size} (Overlap: 0) ---")
            
            # 1. Configure Settings
            Settings.chunk_size = chunk_size
            Settings.chunk_overlap = 0 # Explicitly set to 0 as requested
            
            # 2. Setup Vector Store (ChromaDB - Ephemeral)
            collection_name = f"fixed_{chunk_size}"
            chroma_client = chromadb.EphemeralClient()
            try:
                chroma_client.delete_collection(collection_name)
            except:
                pass
            chroma_collection = chroma_client.create_collection(collection_name)
            vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
            storage_context = StorageContext.from_defaults(vector_store=vector_store)
            
            # 3. Build Index
            print("Building Index...")
            index = VectorStoreIndex.from_documents(
                documents, storage_context=storage_context
            )
            
            # 4. Evaluate
            results = rag_utils.evaluate_rag_system(
                index, df_gt, llm, strategy_name=f"fixed_{chunk_size}"
            )
            
            # 5. Save Results
            rag_utils.save_results(results, filename="fixed_chunk_results.csv")
            
    except Exception as e:
        print(f"An error occurred: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    evaluate_fixed_size_chunks()

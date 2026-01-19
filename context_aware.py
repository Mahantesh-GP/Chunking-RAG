import os
import chromadb
from llama_index.core import Settings, VectorStoreIndex, StorageContext
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core.schema import TextNode
import rag_utils

# Import Docling and Transformers
try:
    from docling.chunking import HybridChunker
    from transformers import AutoTokenizer
except ImportError:
    print("Warning: docling or transformers not installed. SmartChunker will fail.")

class SmartChunker:
    def __init__(self, max_tokens=512):
        self.chunker = None
        try:
            # Use actual tokenizer, not character counts (using a standard model for generic tokenization)
            self.tokenizer = AutoTokenizer.from_pretrained(
                "sentence-transformers/all-MiniLM-L6-v2"
            )
            self.chunker = HybridChunker(
                tokenizer=self.tokenizer,
                max_tokens=max_tokens,
                merge_peers=True  # Combine small adjacent chunks
            )
        except Exception as e:
            print(f"Error initializing SmartChunker: {e}")

    def chunk_documents(self, documents):
        """
        Chunks documents using Docling's HybridChunker and returns LlamaIndex Nodes.
        """
        if not self.chunker:
            raise ValueError("SmartChunker not properly initialized.")
        
        all_nodes = []
        # Group by file path to avoid re-reading same file multiple times if split
        file_paths = set(d.metadata.get('file_path') for d in documents if 'file_path' in d.metadata)
        
        if not file_paths:
             # Fallback if no file paths (e.g. in-memory docs)
             print("SmartChunker requires file_path in metadata to re-parse structure.")
             return []

        # We need DocumentConverter to make 'dl_doc'
        from docling.document_converter import DocumentConverter
        converter = DocumentConverter()
        
        for fp in file_paths:
            print(f"SmartChunker: Re-parsing {fp} for structural analysis...")
            dl_doc = converter.convert(fp).document
            
            chunks = list(self.chunker.chunk(dl_doc=dl_doc))
            
            for chunk in chunks:
                text = self.chunker.contextualize(chunk=chunk)
                node = TextNode(text=text)
                node.metadata = {"file_path": fp}
                all_nodes.append(node)
                
        return all_nodes

def evaluate_context_aware_chunking():
    # Configuration
    PDF_PATH = "sample_data/input_doc.pdf" 
    GT_PATH = "sample_data/ground_truth.csv"
    
    if not os.path.exists(PDF_PATH) or not os.path.exists(GT_PATH):
        print(f"Please ensure {PDF_PATH} and {GT_PATH} exist.")
        return

    try:
        documents = rag_utils.load_data(PDF_PATH)
        df_gt = rag_utils.load_ground_truth(GT_PATH)
        
        llm = rag_utils.get_azure_llm()
        embed_model = rag_utils.get_azure_embedding()
        
        # Configure global settings
        Settings.llm = llm
        Settings.embed_model = embed_model
        
        print("\n--- Evaluating Context-Aware SmartChunker ---")
        
        # 1. Chunking
        print("Applying SmartChunker...")
        smart_chunker = SmartChunker(max_tokens=512)
        nodes = smart_chunker.chunk_documents(documents)
        
        # 2. Setup Vector Store (ChromaDB - Ephemeral)
        collection_name = "context_aware_smart"
        chroma_client = chromadb.EphemeralClient()
        try:
            chroma_client.delete_collection(collection_name)
        except:
            pass
        chroma_collection = chroma_client.create_collection(collection_name)
        vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        
        # 3. Build Index from Nodes
        print("Building Index from Nodes...")
        index = VectorStoreIndex(
            nodes, storage_context=storage_context
        )
        
        # 4. Evaluate
        results = rag_utils.evaluate_rag_system(
            index, df_gt, llm, strategy_name="smart_chunker_512"
        )
        
        # 5. Save Results
        # Save to detailed results
        rag_utils.save_results(results, filename="context_aware_results.csv")
            
    except Exception as e:
        print(f"An error occurred: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    evaluate_context_aware_chunking()

import os
import pandas as pd
import nest_asyncio
from dotenv import load_dotenv
from llama_index.core import (
    SimpleDirectoryReader,
    VectorStoreIndex,
    StorageContext,
    Settings,
)
from llama_index.core.evaluation import CorrectnessEvaluator
from llama_index.llms.azure_openai import AzureOpenAI
from llama_index.embeddings.azure_openai import AzureOpenAIEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore
import chromadb

# Apply nest_asyncio logic
nest_asyncio.apply()

# Load environment variables
load_dotenv()

def get_azure_llm():
    """Returns an AzureOpenAI LLM instance."""
    return AzureOpenAI(
        engine=os.getenv("AZURE_DEPLOYMENT_NAME"),
        model=os.getenv("AZURE_DEPLOYMENT_NAME"),
        api_key=os.getenv("AZURE_OPENAI_API_KEY"),
        azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
        api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
        temperature=0.0
    )

def get_azure_embedding():
    """Returns an AzureOpenAIEmbedding instance."""
    return AzureOpenAIEmbedding(
        model=os.getenv("AZURE_EMBEDDING_DEPLOYMENT_NAME"),
        deployment_name=os.getenv("AZURE_EMBEDDING_DEPLOYMENT_NAME"),
        api_key=os.getenv("AZURE_OPENAI_API_KEY"),
        azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
        api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
    )

def load_data(pdf_path):
    """Loads documents from a single PDF file."""
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")
    print(f"Loading data from {pdf_path}...")
    loader = SimpleDirectoryReader(input_files=[pdf_path])
    return loader.load_data()

def load_ground_truth(csv_path):
    """
    Loads ground truth from a CSV or Excel file.
    Expected columns: 'question', 'ground_truth'
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Ground truth file not found: {csv_path}")
    
    print(f"Loading ground truth from {csv_path}...")
    if csv_path.endswith('.csv'):
        df = pd.read_csv(csv_path)
    else:
        df = pd.read_excel(csv_path)
        
    # Standardize column names
    df.columns = [c.lower().strip() for c in df.columns]
    
    if 'question' not in df.columns or 'ground_truth' not in df.columns:
        raise ValueError("Ground Truth file must contain 'question' and 'ground_truth' columns.")
        
    return df

def evaluate_rag_system(index, df_ground_truth, llm, strategy_name):
    """
    Evaluates a built RAG index against ground truth.
    """
    query_engine = index.as_query_engine()
    evaluator = CorrectnessEvaluator(llm=llm)
    
    results = []
    print("Running Evaluation...")
    
    for _, row in df_ground_truth.iterrows():
        question = row['question']
        ground_truth = row['ground_truth']
        
        # Query
        response = query_engine.query(question)
        
        # Evaluate
        eval_result = evaluator.evaluate(
            query=question,
            response=response.response, 
            reference=ground_truth
        )
        
        results.append({
            "strategy": strategy_name,
            "question": question,
            "generated_answer": response.response,
            "ground_truth": ground_truth,
            "score": eval_result.score,
            "feedback": eval_result.feedback
        })
        print(f"  Q: {question[:30]}... | Score: {eval_result.score}")
        
    return results

def save_results(results, filename="evaluation_results.csv"):
    """Saves results to a CSV file."""
    df = pd.DataFrame(results)
    
    # Check if file exists to append or write new
    if os.path.exists(filename):
        # Read existing to append safely or just append mode
        # For simplicity in this PoC, we append
        df.to_csv(filename, mode='a', header=False, index=False)
    else:
        df.to_csv(filename, index=False)
        
    print(f"\nResults saved/appended to '{filename}'")
    
    # Print summary
    avg_score = df["score"].mean()
    print(f"Average Score for this run: {avg_score}")

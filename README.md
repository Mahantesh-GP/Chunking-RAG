# RAG Chunk Size Evaluation PoC

This project allows you to evaluate different chunk sizes for a RAG system using Azure OpenAI and ChromaDB. It takes a PDF as input and evaluates the generated answers against a ground truth CSV using an LLM as a judge.

## Prerequisites

- Python 3.10+
- Azure OpenAI Account

## Setup

1. **Clone/Download the repository**
2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
3. **Configure Environment Variables**:
   Create a `.env` file in the root directory with the following keys:
   ```env
   AZURE_OPENAI_API_KEY=your_key_here
   AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
   AZURE_OPENAI_API_VERSION=2024-02-15-preview
   AZURE_DEPLOYMENT_NAME=gpt-4  # Name of your LLM deployment
   AZURE_EMBEDDING_DEPLOYMENT_NAME=text-embedding-ada-002 # Name of your Embedding deployment
   ```

## Usage

1. **Prepare Data**:
   - Place your PDF file in `sample_data/` (e.g., `sample_data/input_doc.pdf`).
   - Place your Ground Truth CSV in `sample_data/` (e.g., `sample_data/ground_truth.csv`).
   - The CSV must have two columns: `question` and `ground_truth`.

2. **Run the Script**:
### Standard Fixed Chunking
   ```bash
   python fixed_size_chunk.py
   ```
   Evaluates 256, 512, and 1024 token chunks with 0 overlap.

   ### Context-Aware Chunking
   ```bash
   python context_aware.py
   ```
   Evaluates SmartChunker strategy using Docling.

3. **View Results**:
   - The script will print a summary table to the console.
   - Detailed results will be saved to `evaluation_results.csv`.

## Customization

- Open `fixed_size_chunk.py` to modify `CHUNK_SIZES`.
- Open `rag_utils.py` to modify evaluation logic.

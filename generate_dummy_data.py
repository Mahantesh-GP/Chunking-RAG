from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import letter
import os

def create_pdf(filename):
    c = canvas.Canvas(filename, pagesize=letter)
    width, height = letter
    
    content = """Chunking – the process of splitting documents into smaller pieces for retrieval – has become a critical component of Retrieval-Augmented Generation (RAG) systems.

The core problem we are addressing is this:
How can we chunk documents in a way that maximizes retrieval of all and only the relevant information for a user query—while improving accuracy and reducing hallucinations in the LLM’s response?
This problem becomes harder when we consider the variety of document types we deal with—PDFs, policies, research papers, contracts—and the wide range of query intents users have.

In short, the quality of an LLM’s answer is tightly coupled with how well we chunk and retrieve context.
Effective chunking is essential because it determines how much relevant information can be fetched for a query and how coherently that information is presented to the language model. If chunking is done poorly, even the most powerful LLM will struggle, because it never sees the right information at the right time.

A smart chunking strategy improves both precision and coherence.
Precision means we retrieve only what is relevant.
Coherence means the retrieved content still makes sense when read together.

One key challenge is that not all queries are the same.
Some queries are fact-based, such as: “What is the policy effective date?”
Others are analytical or synthetic, such as: “Summarize the risks described across the document.”

There is no universal chunk size that works for every scenario.
Different documents and query types require different chunking strategies:
• Fixed-size chunks
• Overlapping chunks
• Structure-aware chunks (sections, headings)
• Semantic or context-aware chunks

To summarize:
• Chunking is a critical component of RAG systems
• Poor chunking leads to missing context, incorrect answers, and hallucinations
• Smart chunking improves retrieval precision and contextual coherence
• Query intent and document structure must guide chunking decisions
"""
    
    text_object = c.beginText(40, height - 40)
    text_object.setFont("Helvetica", 12)
    
    for line in content.split('\n'):
        text_object.textLine(line)
        
    c.drawText(text_object)
    c.save()
    print(f"Created {filename}")

if __name__ == "__main__":
    if not os.path.exists("sample_data"):
        os.makedirs("sample_data")
    create_pdf("sample_data/input_doc.pdf")

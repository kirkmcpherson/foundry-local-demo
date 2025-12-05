from langchain_openai import ChatOpenAI
from foundry_local import FoundryLocalManager
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate
from pathlib import Path

alias = "qwen2.5-0.5b"

manager = FoundryLocalManager(alias)

# Configure ChatOpenAI to use your locally-running model
llm = ChatOpenAI(
    model=manager.get_model_info(alias).id,
    base_url=manager.endpoint,
    api_key=manager.api_key,
    temperature=0.6,
    streaming=False
)

def main():
    pdf_path = Path("Nike-Inc-2025_10K.pdf")

    if not Path(pdf_path).exists():
        print(f"PDF file not found at {pdf_path}")
        return

    # Load PDF documents
    loader = PyPDFLoader(pdf_path)
    all_documents = loader.load()

    # Only use the first 20 pages
    documents = all_documents[:20]
    print(f"Successfully loaded Nike PDF with {len(all_documents)} pages (using first {len(documents)} pages)")
    total_chars = sum(len(doc.page_content) for doc in documents)
    print(f"Total characters: {total_chars}")

    # Create a prompt template for summarization
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a helpful assistant that summarizes documents.  Summarize the document and return the summary only.  Do not include any other text in your response."
        ),
        ("human", "{input}")
    ])

    # Build a simple chain by connecting the prompt to the language model
    chain = prompt | llm

    print(f"Summarizing the document in chunks...")

    # Process documents in chunks to avoid token limit
    chunk_size = 5  # Summarize 5 pages at a time
    summaries = []

    for i in range(0, len(documents), chunk_size):
        chunk = documents[i:i+chunk_size]
        chunk_content = "\n".join([doc.page_content for doc in chunk])

        print(f"Summarizing pages {i+1}-{min(i+chunk_size, len(documents))}...")

        # Run the chain with the chunk content as input
        ai_msg = chain.invoke({
            "input": chunk_content
        })

        summaries.append(ai_msg.content)

    # Display all summaries
    print(f"\n{'='*60}")
    print("CHUNK SUMMARIES:")
    print(f"{'='*60}\n")
    for idx, summary in enumerate(summaries, 1):
        print(f"--- Chunk {idx} ---")
        print(summary)
        print()


if __name__ == "__main__":
    main()



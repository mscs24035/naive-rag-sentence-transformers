from rag_engine import NaiveRAG


def main():
    rag = NaiveRAG("../RAG_and_Power_BI_Assignment.pdf")
    print("Naive Dense-Vector RAG")
    print("Type 'exit' to quit.\n")
    while True:
        query = input("Question: ").strip()
        if query.lower() in {"exit", "quit"}:
            break
        if not query:
            continue
        answer, sources = rag.generate(query)
        print("\nAnswer:\n" + answer)
        print("\nRetrieved sources:")
        for source in sources:
            print(
                f"- {source['source']} page {source['page']} "
                f"(score: {source['score']})"
            )
        print()


if __name__ == "__main__":
    main()

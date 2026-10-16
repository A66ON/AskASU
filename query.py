import sys
from retrieve import retrieve

TOP_K = 5


def main():
    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
    else:
        question = input("Ask a question: ")

    results = retrieve(question, top_k=TOP_K)
    exact = [r for r in results if r["match_type"] == "exact"]
    semantic = [r for r in results if r["match_type"] == "semantic"]

    if exact:
        print(f"\nExact course-code match(es) for: {question!r}\n")
        for chunk in exact:
            print(f"[exact] {chunk['source']} (page {chunk['page']})")
            print(chunk["text"][:400])
            print("-" * 60)

    print(f"\nTop {len(semantic)} semantic matches for: {question!r}\n")
    for rank, chunk in enumerate(semantic, start=1):
        print(f"[{rank}] {chunk['source']} (page {chunk['page']}) - distance {chunk['distance']:.3f}")
        print(chunk["text"][:400])
        print("-" * 60)


if __name__ == "__main__":
    main()

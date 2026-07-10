"""
demo_cli.py
-----------
Small interactive command-line demo of the AI ticket router.

Usage:
    python src/demo_cli.py
Then paste a ticket subject and body when prompted. Type 'quit' to exit.
"""

from router import TicketRouter


def print_result(result: dict):
    cat = result["category"]
    pri = result["priority"]
    sent = result["sentiment"]

    print("\n----------------------------------------")
    print(f"Predicted category : {cat['prediction']}  (confidence {cat['confidence']:.0%})")
    top2 = cat["top_2_suggestions"]
    print(f"  top-2 suggestions : {top2[0]['label']} ({top2[0]['confidence']:.0%}), "
          f"{top2[1]['label']} ({top2[1]['confidence']:.0%})")
    print(f"  because of words  : {', '.join(cat['top_words']) or 'n/a'}")
    print(f"Predicted priority : {pri['prediction']}  (confidence {pri['confidence']:.0%})")
    print(f"  because of words  : {', '.join(pri['top_words']) or 'n/a'}")
    print(f"Predicted sentiment: {sent['prediction']}  (confidence {sent['confidence']:.0%})")
    print(f"  because of words  : {', '.join(sent['top_words']) or 'n/a'}")
    print("----------------------------------------\n")


def main():
    print("Loading models...")
    router = TicketRouter()
    print("Ready. Type 'quit' at any prompt to exit.\n")

    while True:
        subject = input("Ticket subject: ").strip()
        if subject.lower() == "quit":
            break
        body = input("Ticket body: ").strip()
        if body.lower() == "quit":
            break

        result = router.route(subject, body)
        print_result(result)


if __name__ == "__main__":
    main()

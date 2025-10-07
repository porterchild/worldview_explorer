import argparse
import os
import textwrap
from llm_client import call_llm

def main():
    parser = argparse.ArgumentParser(description="Distill worldview content into facts and relationships using LLM.")
    parser.add_argument("file_path", help="Path to the txt file containing worldview content")
    args = parser.parse_args()

    if not os.path.exists(args.file_path):
        print(f"Error: File {args.file_path} does not exist.")
        return

    with open(args.file_path, 'r', encoding='utf-8') as f:
        content = f.read()

    prompt = textwrap.dedent(f"""
    Analyze the following corpus of text and extract the world view contained: key facts and relationships.
    Present them in a structured format, such as a list of facts and a network of relationships.

    Text:
    {content}
    """)

    messages = [{"role": "user", "content": prompt}]
    try:
        response = call_llm(messages)
        print("Distilled Facts and Relationships:")
        print(response)
    except Exception as e:
        print(f"Error during LLM call: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
import json
import os

from docling.document_converter import DocumentConverter


def convert_docs(sources):
    converter = DocumentConverter()
    results = converter.convert_all(sources)

    if not os.path.exists("articles"):
        os.makedirs("articles")

    for result in results:
        doc_dict = result.document.export_to_dict()
        output_path = os.path.join(
            "articles",
            os.path.basename(result.input.file) + ".json"
            )
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump({
            "source": str(result.input.file),
            "content": doc_dict
        }, f, ensure_ascii=False, indent=2)

sources = [
    # Path to files
]


if __name__ == "__main__":
    convert_docs(sources)

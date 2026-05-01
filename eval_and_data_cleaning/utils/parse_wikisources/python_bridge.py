import subprocess
import json
import os
import sys
import pandas as pd
import datasets
import re

# removes the <section end="Лисиця й осел"/> and <section begin="Лисиця й осел"/> tags
section_tag_re = re.compile(r"<section (begin|end)=[^>]*>")

class NodeParser:
    def __init__(self, script_path):
        # Start the Node.js process
        self.process = subprocess.Popen(
            ["node", script_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,  # Forward stderr to python's stderr
            text=True,
            bufsize=1,  # Line buffered
        )

    def parse(self, text: str) -> str:
        """Sends text to Node.js and returns the parsed result."""
        # Send data as JSON line
        payload = json.dumps({"text": text}) + "\n"
        try:
            self.process.stdin.write(payload)
            self.process.stdin.flush()

            # Read response
            response_line = self.process.stdout.readline()
            if not response_line:
                raise RuntimeError("Node process closed the stream unexpectedly.")
            response_json = json.loads(response_line)

            if "error" in response_json:
                raise RuntimeError(response_json["error"] + "\n\n" + text)

            clean_text = response_json["text_clean"]

            return self.additional_cleanup(clean_text)
        except BrokenPipeError:
            print("Error: Node process disconnected.")
            breakpoint()
            return None
        except json.JSONDecodeError:
            print("Error: Node process broken.")
            breakpoint()
            return None
        except RuntimeError:
            print("Parsing error")
            breakpoint()
            return None

    def additional_cleanup(self, text: str) -> str:
        text = section_tag_re.sub("", text)
        text = text.replace("\u00A0", " ") # replace non-breaking spaces with spaces
        return text

    def close(self):
        """Clean up the process."""
        if self.process:
            self.process.stdin.close()
            self.process.terminate()
            self.process.wait()

script_path = os.path.join(os.path.dirname(__file__), "stream_parser.js")

def dataset_parser():
    parser = NodeParser(script_path)

    def data_parser_internal(row: pd.Series):
        row["Text_Cleaned"] = parser.parse(row["Text"])

        if "UNSUPPORTED TEMPLATE" in row["Text_Cleaned"] or "undefined" in row["Text_Cleaned"]:
            
            print("Unsupported template in text:\n", row["Text"])
            print()
            print("=" * 25)
            print()
            print("Clean text:\n", row["Text_Cleaned"])
            breakpoint()

        row["Title_Cleaned"] = parser.parse(row["Title"])
        return row

    return parser, data_parser_internal


if __name__ == "__main__":
    dataset = datasets.load_dataset(
        # "bicolino34/Wikisource-OCR-uk",
        "lapa-llm/Wikisource-OCR-uk-PT2",
        streaming=False,
        split="train",
    )

    parser, parsing_function = dataset_parser()
    dataset = dataset.map(parsing_function)
    dataset.to_parquet('dataset.parquet')

    parser.close()

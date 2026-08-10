import json
import os
import glob
import re


COMMON_SOLUTION_IMPORTS = """import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F
import math

"""

def parse_notebook_template(filepath: str) -> dict:
    """
    Parses a Jupyter Notebook template to extract the problem description and initial code.
    """
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            nb = json.load(f)

        description = ""
        initial_code = ""

        for cell in nb.get("cells", []):
            if cell["cell_type"] == "markdown":
                # Only take the first markdown block (usually the problem statement)
                if not description:
                    source = cell.get("source", [])
                    # Filter out Colab badge lines
                    filtered_source = [
                        line for line in source
                        if "![Open In Colab]" not in line
                    ]
                    description = "".join(filtered_source).strip()

            elif cell["cell_type"] == "code":
                source = cell.get("source", [])
                source_str = "".join(source)

                # Check for the implementation placeholder
                if "# ✏️ YOUR IMPLEMENTATION HERE" in source_str:
                    initial_code = "import torch\nimport torch.nn as nn\nimport torch.nn.functional as F\nimport math\n\n" + source_str

        return {
            "description": description,
            "initial_code": initial_code
        }
    except Exception as e:
        print(f"Error parsing {filepath}: {e}")
        return {
            "description": "Error loading description.",
            "initial_code": "# Error loading template code."
        }


def parse_notebook_solution(filepath: str) -> str:
    """Extract the canonical solution cell from a solution notebook."""
    try:
        with open(filepath, "r", encoding="utf-8") as file:
            notebook = json.load(file)

        for cell in notebook.get("cells", []):
            if cell.get("cell_type") != "code":
                continue
            source = "".join(cell.get("source", []))
            if "# ✅ SOLUTION" not in source:
                continue
            solution = source.replace("# ✅ SOLUTION", "", 1).strip()
            return COMMON_SOLUTION_IMPORTS + solution
    except Exception as error:
        print(f"Error parsing solution {filepath}: {error}")
    return ""

# Template filenames whose stem doesn't match their torch_judge task module name
TASK_ID_ALIASES = {
    "multihead_attention": "mha",
}

def get_all_templates(templates_dir: str = "../templates") -> dict:
    """
    Returns a dictionary mapping task_ids to their extracted template data.
    task_id is inferred from the filename (e.g., '01_relu.ipynb' -> 'relu').
    """
    templates = {}

    # Resolve absolute path based on current directory
    base_dir = os.path.dirname(os.path.abspath(__file__))
    templates_path = os.path.join(base_dir, templates_dir)

    for filepath in sorted(glob.glob(os.path.join(templates_path, "*.ipynb"))):
        filename = os.path.basename(filepath)
        if filename == "00_welcome.ipynb":
            continue

        # Extract task_id (e.g. 01_relu.ipynb -> relu)
        match = re.match(r"^\d+_(.+)\.ipynb$", filename)
        if match:
            task_id = match.group(1)
            task_id = TASK_ID_ALIASES.get(task_id, task_id)
            templates[task_id] = parse_notebook_template(filepath)

    return templates


def get_all_solutions(solutions_dir: str = "../solutions") -> dict[str, str]:
    """Return task IDs mapped to self-contained canonical solution code."""
    solutions = {}
    base_dir = os.path.dirname(os.path.abspath(__file__))
    solutions_path = os.path.join(base_dir, solutions_dir)

    for filepath in sorted(glob.glob(os.path.join(solutions_path, "*_solution.ipynb"))):
        filename = os.path.basename(filepath)
        match = re.match(r"^\d+_(.+)_solution\.ipynb$", filename)
        if not match:
            continue
        task_id = TASK_ID_ALIASES.get(match.group(1), match.group(1))
        solutions[task_id] = parse_notebook_solution(filepath)
    return solutions

if __name__ == "__main__":
    # Test parser
    res = get_all_templates()
    if "relu" in res:
        print("Successfully parsed relu:")
        print("Description:", res["relu"]["description"][:100], "...")
        print("Code:", res["relu"]["initial_code"][:50], "...")

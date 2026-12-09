import json
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

from mcp.server import MCPServer

PROJECTS_DIR = Path(__file__).resolve().parents[1] / "projects"
mcp = MCPServer("Translation Projects")

def _project_dir(project_id: str) -> Path:
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", project_id):
        raise ValueError("Use lowercase letters, digits, and hyphens in the project ID.")
    return PROJECTS_DIR / project_id

def _require_project(project_id: str) -> Path:
    project_dir = _project_dir(project_id)
    if not (project_dir / "project.json").is_file():
        raise ValueError(f"Project not found: {project_id}")
    return project_dir

@mcp.tool()
def list_projects() -> dict[str, list[dict[str, str]]]:
    """List registered translation projects and their IDs."""
    projects = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(PROJECTS_DIR.glob("*/project.json"))
    ]
    return {"projects": projects}

@mcp.tool()
def create_project(project_id: str, name: str) -> dict[str, str]:
    """Create a translation project with a unique ID and display name."""
    name = name.strip()
    if not name:
        raise ValueError("The project name cannot be empty.")

    project = {"id": project_id, "name": name}
    project_dir = _project_dir(project_id)
    project_dir.mkdir(parents=True, exist_ok=True)

    try:
        with (project_dir / "project.json").open("x", encoding="utf-8") as file:
            json.dump(project, file, ensure_ascii=False, indent=2)
    except FileExistsError:
        raise ValueError(f"Project already exist: {project_id}") from None

    return project

@mcp.tool()
def save_translation_instructions(
    project_id: str,
    instructions: str
) -> dict[str, str]:
    """Save or replace the translation instructions for an existing project."""
    project_dir = _require_project(project_id)
    if not instructions.strip():
        raise ValueError("Translatoin instructions cannot be empty.")

    destination = project_dir / "translation_instructions.md"
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=project_dir, delete=False) as file:
        temprary_path = Path(file.name)
        try:
            file.write(instructions)
            file.close()
            temprary_path.replace(destination)
        finally:
            temprary_path.unlink(missing_ok=True)
    return {"project_id": project_id, "status": "saved"}

@mcp.tool()
def get_project(project_id: str) -> dict[str, str | None]:
    """Return project metadata and its currecnt translation instructions."""
    project_dir = _require_project(project_id)
    project = json.loads((project_dir / "project.json").read_text(encoding="utf-8"))
    instructions_path = project_dir / "translation_instructions.md"

    try:
        instructions = instructions_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        instructions = None

    return {**project, "translation_instructions": instructions}

if __name__ == "__main__":
    mcp.run(transport="streamable-http", host="127.0.0.1", port=8000)
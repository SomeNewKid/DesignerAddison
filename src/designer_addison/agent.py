"""OpenAI Agents SDK agent for generating the static website."""

from __future__ import annotations

from typing import Literal, cast

from agents import Agent, Runner, Tool, ToolOutputImage, ToolOutputText, function_tool

from . import browser_tools, file_tools
from .paths import RESOURCES_ROOT, WEBSITE_ROOT
from .workspace import clear_screenshot_directory, clear_website_directory

MODEL = "gpt-5"
ALLOW_BATCH_TOOLS = False
MAX_TURNS = 80 if ALLOW_BATCH_TOOLS else 120

INSTRUCTION_HEADER = f"""
You are Designer Addison, an AI agent that generates a small static website.

Your job is to create the complete website in this directory:
{WEBSITE_ROOT}

Follow the requirements in:
{RESOURCES_ROOT / "requirements.txt"}

Important operating rules:
- If the requirements refer to a `website` directory, interpret that as the
  generated `.website` directory shown above.
- Read requirements.txt, agent-catalogue.json, template.htm, and the Markdown
  files from the resources directory before generating the website.
- Copy required images, baseline CSS, and baseline JS from resources into their
  required generated locations.
- Use read_website_file when you need to inspect a generated text file before
  making a targeted fix.
- If the requirements ask you to create binary assets such as PNG images, save
  them with write_website_binary_file using base64-encoded content.
- Use only root-relative links in generated HTML, CSS, and JavaScript.
- Write all generated pages, website.css, and website.js into the website
  directory using the website file tools.
- Do not modify files in resources.
- After creating the site, use read_console_errors and render_page_screenshot
  on key pages, then fix any bugs or visual issues you find.
- Continue until the website is complete and the generated files satisfy the
  requirements.
- In your final response, include a concise summary of the generated website and
  any browser review you performed.
""".strip()

ALLOW_BATCH_TOOLS_INSTRUCTIONS = """
- Prefer read_source_materials to read requirements.txt, agent-catalogue.json,
  template.htm, baseline assets, and the Markdown files in one efficient step.
- Call copy_standard_assets early to copy baseline CSS, baseline JS, and all JPG
  images into their required generated locations.
- Prefer write_website_files when writing several HTML/CSS/JS files; use
  write_website_file for targeted fixes.
""".strip()

DISALLOW_BATCH_TOOLS_INSTRUCTIONS = """
- Use read_resource_file to read source materials one file at a time.
- Use copy_resource_file to copy each required resource asset into the generated
  website.
- Use write_website_file for each generated HTML, CSS, and JavaScript file.
""".strip()

INSTRUCTIONS = "\n".join(
    [
        INSTRUCTION_HEADER,
        (
            ALLOW_BATCH_TOOLS_INSTRUCTIONS
            if ALLOW_BATCH_TOOLS
            else DISALLOW_BATCH_TOOLS_INSTRUCTIONS
        ),
    ]
)

TASK = """
Generate the full static website described by resources/requirements.txt.
The .website directory has already been cleared. Create all required files,
review the generated website with the browser tools, improve it if needed, and
finish only after the generated website is ready.
""".strip()


def run() -> str:
    """Clear the website directory and run the website-generation agent."""
    clear_website_directory()
    clear_screenshot_directory()
    agent = _create_agent()
    result = Runner.run_sync(agent, TASK, max_turns=MAX_TURNS)
    turns_taken = _turn_count(result)
    return f"{result.final_output}\n\nTurns taken: {turns_taken}"


def _create_agent() -> Agent:
    return Agent(
        name="Designer Addison",
        instructions=INSTRUCTIONS,
        model=MODEL,
        tools=_tool_list(),
    )


def _tool_list() -> list[Tool]:
    tools: list[Tool] = [
        list_resource_files,
        read_resource_file,
        read_website_file,
        write_website_binary_file,
        write_website_file,
        copy_resource_file,
        list_website_files,
        render_page_screenshot,
        read_console_errors,
    ]

    if ALLOW_BATCH_TOOLS:
        tools.extend(
            [
                read_source_materials,
                write_website_files,
                copy_standard_assets,
            ]
        )

    return tools


@function_tool
def list_resource_files() -> str:
    """List files available in the resources directory."""
    return file_tools.list_resource_files()


@function_tool
def read_resource_file(relative_path: str) -> str:
    """Read a text file from the resources directory."""
    return file_tools.read_resource_file(relative_path)


@function_tool
def read_source_materials() -> str:
    """Read all text source materials needed to generate the website."""
    return file_tools.read_source_materials()


@function_tool
def read_website_file(relative_path: str) -> str:
    """Read a text file from the generated website directory."""
    return file_tools.read_website_file(relative_path)


@function_tool
def write_website_binary_file(relative_path: str, base64_content: str) -> str:
    """Write a base64-encoded binary file into the generated website directory."""
    return file_tools.write_website_binary_file(relative_path, base64_content)


@function_tool
def write_website_file(relative_path: str, content: str) -> str:
    """Write a text file into the generated website directory."""
    return file_tools.write_website_file(relative_path, content)


@function_tool
def write_website_files(files_json: str) -> str:
    """Write multiple website text files from a JSON object of path to content."""
    return file_tools.write_website_files(files_json)


@function_tool
def copy_resource_file(
    resource_relative_path: str,
    website_relative_path: str,
) -> str:
    """Copy a file from resources into the generated website directory."""
    return file_tools.copy_resource_file(resource_relative_path, website_relative_path)


@function_tool
def copy_standard_assets() -> str:
    """Copy baseline CSS/JS and all JPG images into generated asset folders."""
    return file_tools.copy_standard_assets()


@function_tool
def list_website_files() -> str:
    """List files that have been generated in the website directory."""
    return file_tools.list_website_files()


@function_tool
def render_page_screenshot(
    path: str = "/",
    viewport_width: int = 1280,
) -> list[ToolOutputText | ToolOutputImage]:
    """Render a generated website page and return a screenshot to inspect."""
    outputs = browser_tools.render_page_screenshot(path, viewport_width)
    tool_outputs: list[ToolOutputText | ToolOutputImage] = []

    for output in outputs:
        if output["type"] == "text":
            tool_outputs.append(ToolOutputText(text=output["text"]))
        elif output["type"] == "image_url":
            detail = cast(Literal["low", "high", "auto"], output["detail"])
            tool_outputs.append(
                ToolOutputImage(
                    image_url=output["image_url"],
                    detail=detail,
                )
            )

    return tool_outputs


@function_tool
def read_console_errors(path: str = "/") -> str:
    """Open a generated website page and report browser console/page errors."""
    return browser_tools.read_console_errors(path)


def _turn_count(result: object) -> int | str:
    turn_count = getattr(result, "current_turn", None)
    if isinstance(turn_count, int):
        return turn_count

    private_turn_count = getattr(result, "_current_turn", None)
    if isinstance(private_turn_count, int):
        return private_turn_count

    return "unknown"

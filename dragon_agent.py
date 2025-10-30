import typeimport subprocess
import requests
import os
import json
from pathlib import Path
from google import genai
from google.genai.errors import APIError
from google.genai import types
from typing import Optional
from pydantic import BaseModel, Field
from typing import List
from bs4 import BeautifulSoup
import importlib.util
import inspect

# --- Configuration and Paths ---

APP_NAME = "dragon-agent-cli"
CONFIG_DIR = Path.home() / f".{APP_NAME}"
CONFIG_FILE = CONFIG_DIR / "config.json"
SESSIONS_DIR = CONFIG_DIR / "sessions"
DEFAULT_MODEL = "gemini-2.5-pro" # Pro is better for complex tool use
PLUGINS_DIR = Path(__file__).parent / "plugins"

# --- Utility Functions ---

def get_config():
    """Reads the configuration file."""
    if CONFIG_FILE.exists():
        with open(CONFIG_FILE, "r") as f:
            return json.load(f)
    return {}

def save_config(config):
    """Writes the configuration file."""
    CONFIG_DIR.mkdir(exist_ok=True)
    with open(CONFIG_FILE, "w") as f:
        json.dump(config, f, indent=4)

def get_gemini_api_key():
    """Gets the API key from environment variable or config file."""
    # 1. Check environment variable (highest priority)
    env_key = os.getenv("GEMINI_API_KEY")
    if env_key:
        return env_key
    
    # 2. Check configuration file
    config = get_config()
    return config.get("api_key")

def load_plugins() -> dict:
    """Dynamically loads tool functions from the plugins directory."""
    loaded_tools = {}
    PLUGINS_DIR.mkdir(exist_ok=True)
    
    for item in PLUGINS_DIR.iterdir():
        if item.is_file() and item.suffix == ".py" and item.name != "__init__.py":
            module_name = item.stem
            spec = importlib.util.spec_from_file_location(module_name, item)
            if spec and spec.loader:
                module = importlib.util.module_from_spec(spec)
                try:
                    spec.loader.exec_module(module)
                    
                    for name, obj in inspect.getmembers(module):
                        # Check if it's a function and has a docstring (assumed to be a tool)
                        if inspect.isfunction(obj) and obj.__doc__ and name.startswith("tool_"):
                            # The tool name exposed to the LLM is the function name without the 'tool_' prefix
                            tool_name = name[5:] 
                            loaded_tools[tool_name] = obj
                            console.print(f"🔌 [bold green]Plugin loaded:[/bold green] {tool_name} from {item.name}")
                except Exception as e:
                    console.print(f"❌ [bold red]Error loading plugin {item.name}:[/bold red] {e}")
                    
    return loaded_tools

# --- Pydantic Model for Improvement Suggestions ---

class ImprovementSuggestion(BaseModel):
    id: int = Field(..., description="A unique ID for the suggestion, starting from 1.")
    title: str = Field(..., description="A concise title for the improvement (e.g., 'Add Git Status Tool').")
    description: str = Field(..., description="A detailed description of what the improvement entails and how it benefits the Agent.")

class ImprovementList(BaseModel):
    suggestions: List[ImprovementSuggestion] = Field(..., description="A list of 3-5 distinct suggestions for improving the Dragon Agent's capabilities or code.")

# --- Improvement Suggestion Function ---

def suggest_improvements(client) -> ImprovementList:
    """Uses Gemini to generate a list of suggestions for improving the Dragon Agent."""
    console.print("\n✨ [bold yellow]Dragon Agent is thinking of improvements...[/bold yellow]")
    
    # Provide the model with its current tools and code structure for context
    tool_names = list(TOOL_FUNCTIONS.keys())
    code_summary = "The agent is a Python CLI. It uses Typer, Rich, and Gemini's Function Calling. It currently has the following tools: " + ", ".join(tool_names)
    
    prompt = f"""
    Based on the Dragon Agent's current capabilities, generate a list of 3 to 5 distinct, valuable, and technically feasible suggestions for improvement.
    The agent is self-modifying, so suggestions can include adding new tools (functions) or refactoring existing code.
    Current context: {code_summary}
    """
    
    response = client.models.generate_content(
        model=DEFAULT_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=ImprovementList,
        ),
    )
    
    return ImprovementList.model_validate_json(response.text)

# --- Gemini Client Initialization ---

def get_gemini_client():
    """Initializes and returns the Gemini client."""
    api_key = get_gemini_api_key()
    
    if not api_key:
        typer.echo("Error: GEMINI_API_KEY is not set.", err=True)
        typer.echo("Please set it as an environment variable or use 'dragon config set-key <YOUR_KEY>'", err=True)
        raise typer.Exit(code=1)
        
    try:
        # Pass the API key explicitly to the client
        client = genai.Client(api_key=api_key)
        return client
    except Exception as e:
        typer.echo(f"Error initializing Gemini client: {e}", err=True)
        raise typer.Exit(code=1)

# --- Typer App Initialization ---

app = typer.Typer(name="dragon", help="Dragon Agent: An advanced AI-CLI for development and project management, powered by Gemini.")

# --- Configuration Command Group ---

config_app = typer.Typer(name="config", help="Manage CLI configuration.")
app.add_typer(config_app)

@config_app.command(name="set-key")
def set_api_key(key: str = typer.Argument(..., help="Your Gemini API Key.")):
    """Sets and saves the Gemini API Key locally."""
    config = get_config()
    config["api_key"] = key
    save_config(config)
    typer.echo("✅ Gemini API Key saved successfully.")
    typer.echo("You can now use the 'dragon run' and other commands.")

@config_app.command(name="show")
def show_config():
    """Shows the current configuration."""
    config = get_config()
    key = config.get("api_key", "N/A")
    if key != "N/A":
        key = key[:4] + "..." + key[-4:] # Mask the key
        
    typer.echo(f"Configuration Directory: {CONFIG_DIR}")
    typer.echo(f"API Key Status: {'Set (Masked)' if key != 'N/A' else 'Not Set'}")

# --- Chat Command (Stateless) ---

# --- Project Scaffolding Command ---

# --- Agent Tools (Functions for Gemini) ---

# --- New Tool: Web Search ---

def web_search(query: str) -> str:
    """
    Performs a web search for the given query and returns a summary of the results.
    Use this tool to get up-to-date information, documentation, or external knowledge.
    """
    typer.echo(f"\n🌐 [TOOL: web_search] Searching for: {query}")
    try:
        # Using a simple web search API (e.g., Google Search API or a custom one if available)
        # For simplicity in this sandbox, we will simulate a search or use a generic search tool if available.
        # Since a dedicated search tool is not available in the agent's internal toolset, 
        # we will use a simulated search or an external API if one is implicitly available (like the one used by the main agent).
        
        # Fallback: Use the agent's internal search capability if possible.
        # Since the internal search tool is not callable from Python code, we will simulate the search
        # or use a simple requests-based search on a well-known site for a demonstration.
        
        # *** SIMULATED SEARCH ***
        # In a real-world CLI, this would call a dedicated search API (e.g., Google Custom Search, Bing, etc.)
        
        # For a more realistic simulation, we will use a simple request to a search engine and scrape the titles/snippets
        
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }
        
        # Encode the query for a simple Google search URL
        search_url = f"https://www.google.com/search?q={requests.utils.quote(query)}"
        
        response = requests.get(search_url, headers=headers, timeout=10)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.text, 'html.parser')
        
        results = []
        for g in soup.find_all('div', class_='g'):
            title_tag = g.find('h3')
            snippet_tag = g.find('span', class_='st')
            
            if title_tag and snippet_tag:
                results.append({
                    "title": title_tag.get_text(),
                    "snippet": snippet_tag.get_text()
                })
                if len(results) >= 3:
                    break
        
        if not results:
            return f"Web search for '{query}' returned no relevant snippets."
            
        summary = f"Web Search Results for '{query}':\n"
        for i, res in enumerate(results):
            summary += f"{i+1}. Title: {res['title']}\n   Snippet: {res['snippet']}\n"
            
        console.print("✅ [bold green]Tool execution successful.[/bold green]")
        return summary

    except requests.exceptions.RequestException as e:
        return f"Error performing web search: {e}"
    except Exception as e:
        return f"An unexpected error occurred during web search: {e}"

# --- New Tool: File System Operations ---

def list_files(path: str = ".") -> str:
    """
    Lists the files and directories in the specified path.
    Use this to inspect the current project structure or verify file creation.
    """
    typer.echo(f"\n📁 [TOOL: list_files] Listing files in: {path}")
    try:
        path_obj = Path(path)
        if not path_obj.exists():
            return f"Error: Path '{path}' does not exist."
            
        items = [item.name for item in path_obj.iterdir()]
        
        console.print("✅ [bold green]Tool execution successful.[/bold green]")
        return "Files and directories found:\n" + "\n".join(items)
    except Exception as e:
        console.print("❌ [bold red]Tool execution failed.[/bold red]")
        return f"Error listing files in '{path}': {e}"

def read_file(filename: str) -> str:
    """
    Reads the content of a specified file.
    Use this to check the contents of a file before modifying it or to get code context.
    """
    typer.echo(f"\n📖 [TOOL: read_file] Reading file: {filename}")
    try:
        path_obj = Path(filename)
        if not path_obj.exists():
            return f"Error: File '{filename}' does not exist."
            
        with open(path_obj, "r", encoding="utf-8") as f:
            content = f.read()
            
        console.print("✅ [bold green]Tool execution successful.[/bold green]")
        return f"Content of '{filename}':\n{content}"
    except Exception as e:
        console.print("❌ [bold red]Tool execution failed.[/bold red]")
        return f"Error reading file '{filename}': {e}"

def append_to_file(filename: str, content: str) -> str:
    """
    Appends the specified content to the end of a file. Creates the file if it does not exist.
    Use this to add logs, new functions, or configuration lines to an existing file.
    """
    typer.echo(f"\n✍️ [TOOL: append_to_file] Appending to file: {filename}")
    try:
        path_obj = Path(filename)
        path_obj.parent.mkdir(parents=True, exist_ok=True)
        
        with open(path_obj, "a", encoding="utf-8") as f:
            f.write(content)
            
        console.print("✅ [bold green]Tool execution successful.[/bold green]")
        return f"Content successfully appended to file '{filename}'."
    except Exception as e:
        console.print("❌ [bold red]Tool execution failed.[/bold red]")
        return f"Error appending to file '{filename}': {e}"

# --- Existing Tool: Shell Command ---

def run_shell_command(command: str) -> str:
    """
    Executes a shell command on the user's system and returns the output.
    Use this for tasks like installing packages, running scripts, or checking file contents.
    Always ask the user for confirmation before running sensitive commands.
    """
    console.print(f"\n🚀 [bold cyan]TOOL: run_shell_command[/bold cyan] Executing: [yellow]{command}[/yellow]")
    try:
        # Execute the command
        result = subprocess.run(command, shell=True, check=True, text=True, capture_output=True, timeout=60)
        
        output = f"Command executed successfully.\nStdout:\n{result.stdout}\nStderr:\n{result.stderr}"
        console.print("✅ [bold green]Tool execution successful.[/bold green]")
        return output
    except subprocess.CalledProcessError as e:
        error_output = f"Command failed with error code {e.returncode}.\nStdout:\n{e.stdout}\nStderr:\n{e.stderr}"
        console.print("❌ [bold red]Tool execution failed.[/bold red]")
        return error_output
    except Exception as e:
        return f"An unexpected error occurred during command execution: {e}"

# --- New Tool: Self-Modification Tool ---

def modify_self_code(filename: str, old_code: str, new_code: str) -> str:
    """
    Finds and replaces a specific block of code within the Dragon Agent's source file or a plugin file.
    This tool is used by the Agent for self-improvement based on user suggestions.
    """
    console.print(f"\n🛠️ [bold red]SELF-MODIFYING TOOL[/bold red] Modifying file: [yellow]{filename}[/yellow]")
    
    # Security check: Only allow modification of the agent's main file or plugin files
    agent_file = Path(__file__).resolve()
    target_file = Path(filename).resolve()
    
    if target_file != agent_file and not target_file.is_relative_to(PLUGINS_DIR.resolve()):
        return f"Error: Cannot modify file '{filename}'. Self-modification is restricted to the agent's main file or files within the 'plugins' directory."
        
    try:
        with open(target_file, "r", encoding="utf-8") as f:
            content = f.read()
            
        if old_code not in content:
            return f"Error: Old code block not found in file '{filename}'. Cannot perform modification."
            
        # Replace only the first occurrence to avoid unintended global changes
        new_content = content.replace(old_code, new_code, 1)
        
        with open(target_file, "w", encoding="utf-8") as f:
            f.write(new_content)
            
        console.print("✅ [bold green]Self-modification successful.[/bold green] Restart the CLI to apply changes.")
        return f"File '{filename}' successfully modified. Restart the Dragon Agent to load the new code."
    except Exception as e:
        console.print("❌ [bold red]Self-modification failed.[/bold red]")
        return f"Error modifying file '{filename}': {e}"

# --- Existing Tool: Project File Creation ---

def create_project_file(filename: str, content: str, project_path: str = ".") -> str:
    """
    Creates a new file or overwrites an existing file with the specified content
    in the current working directory or a specified project path.
    Use this for creating source code, configuration files, or documentation.
    """
    try:
        file_path = Path(project_path) / filename
        file_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(content)
        
        console.print(f"📄 [bold cyan]TOOL: create_project_file[/bold cyan] Created/Updated file: [yellow]{file_path}[/yellow]")
        return f"File '{filename}' created successfully at path '{file_path}'."
    except Exception as e:
        console.print("❌ [bold red]Tool execution failed.[/bold red]")
        return f"Error creating file '{filename}': {e}"

# Map of tool names to their functions
# Load plugins and combine with built-in tools
BUILT_IN_TOOLS = {
    "run_shell_command": run_shell_command,
    "create_project_file": create_project_file,
    "web_search": web_search,
    "list_files": list_files,
    "read_file": read_file,
    "append_to_file": append_to_file,
    "modify_self_code": modify_self_code, # New self-modification tool
}

PLUGIN_TOOLS = load_plugins()
TOOL_FUNCTIONS = {**BUILT_IN_TOOLS, **PLUGIN_TOOLS}

# --- Unified Agent Command (run) ---

@app.command(name="run")
def unified_agent_run(
    prompt: str = typer.Argument(..., help="The prompt or request for the Dragon Agent."),
    session_name: str = typer.Option("default", "--session", "-s", help="Name of the chat session to use (for long-term memory and context)."),
    model: str = typer.Option("gemini-2.5-pro", "--model", "-m", help="The Gemini model to use (Pro recommended for better tool use)."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Execute shell commands without asking for confirmation."),
):
    """
    The main unified command for the Dragon Agent.
    Handles chat, project creation, and command execution automatically.
    """
    try:
        client = get_gemini_client()
        
        # 1. Load or create chat session (for memory)
        chat, session_file = get_chat_session(client, session_name, model, tools=list(TOOL_FUNCTIONS.values()))
        
        console.print(f"💬 Session '[bold magenta]{session_name}[/bold magenta]' loaded. Sending request to Dragon Agent...")
        
        # Check for /imp command
        if prompt.startswith("/imp"):
            parts = prompt.split()
            if len(parts) == 1:
                # /imp: Show suggestions
                suggestions = suggest_improvements(client)
                console.print(Panel(Text("Dragon Agent Improvement Suggestions", style="bold cyan"), title="[bold cyan] /imp [/bold cyan]"))
                
                table = Table(show_header=True, header_style="bold magenta")
                table.add_column("ID", style="dim", width=4)
                table.add_column("Title", style="yellow")
                table.add_column("Description", style="green")
                
                for suggestion in suggestions.suggestions:
                    table.add_row(str(suggestion.id), suggestion.title, suggestion.description)
                    
                console.print(table)
                console.print("\nTo apply an improvement, use: [bold yellow]/imp <ID>[/bold yellow]")
                return
            
            elif len(parts) == 2 and parts[1].isdigit():
                # /imp <ID>: Apply improvement
                suggestion_id = int(parts[1])
                suggestions = suggest_improvements(client)
                
                selected_suggestion = next((s for s in suggestions.suggestions if s.id == suggestion_id), None)
                
                if selected_suggestion:
                    # Overwrite the prompt with the self-modification task
                    prompt = f"The user has selected the following improvement: '{selected_suggestion.title}: {selected_suggestion.description}'. Your task is to use the 'modify_self_code' tool to implement this improvement in the 'dragon_agent.py' file. You must first use 'read_file' to locate the code block to be modified."
                    console.print(Panel(Text(f"Applying Improvement #{suggestion_id}: {selected_suggestion.title}", style="bold green"), title="[bold green] Self-Modification Task [/bold green]"))
                    console.print(f"New Agent Goal: {prompt}")
                else:
                    console.print(Panel(Text(f"Error: Suggestion ID {suggestion_id} not found.", style="bold red"), title="[bold red] /imp Error [/bold red]"))
                    return
            else:
                console.print(Panel(Text("Invalid /imp command format. Use /imp or /imp <ID>.", style="bold red"), title="[bold red] /imp Error [/bold red]"))
                return
        
        # 2. Send the message to the model
        
        # 2. Send the message to the model
        response = chat.send_message(prompt)
        
        # 3. Agent Loop for Tool Use
        while response.function_calls:
            tool_calls = response.function_calls
            tool_outputs = []
            
            console.print("\n🐉 [bold yellow]Dragon Agent wants to use tools...[/bold yellow]")
            
            for tool_call in tool_calls:
                tool_name = tool_call.name
                tool_args = dict(tool_call.args)
                
                console.print(f"   -> Tool: [cyan]{tool_name}[/cyan]")
                console.print(f"   -> Args: [dim]{tool_args}[/dim]")
                
                # Special handling for shell commands (confirmation)
                if tool_name == "run_shell_command":
                    command = tool_args.get("command", "")
                    if not yes:
                        confirm = typer.confirm(f"Do you want to execute this command: '{command}'?")
                        if not confirm:
                            console.print("[bold red]Execution cancelled by user. Returning cancellation to Agent.[/bold red]")
                            tool_output = types.Part.from_function_response(
                                name=tool_name,
                                response={"result": "User cancelled the command execution."}
                            )
                            tool_outputs.append(tool_output)
                            continue # Skip execution
                
                # Check if the agent is modifying its own code
                is_self_modifying = (tool_name == "modify_self_code")
                
                # Execute the tool function
                if tool_name in TOOL_FUNCTIONS:
                    tool_func = TOOL_FUNCTIONS[tool_name]
                    result = tool_func(**tool_args)
                    
                    tool_output = types.Part.from_function_response(
                        name=tool_name,
                        response={"result": result}
                    )
                    tool_outputs.append(tool_output)

                    # If self-modification occurred, we must exit and prompt for restart
                    if is_self_modifying:
                        console.print(Panel(Text("🚨 Agent Code Modified! Please restart the Dragon Agent to load the new code and complete the improvement task.", style="bold yellow"), title="[bold red]RESTART REQUIRED[/bold red]"))
                        return # Exit the function to force a restart
                else:
                    typer.echo(f"⚠️ Unknown tool: {tool_name}")
                    tool_output = types.Part.from_function_response(
                        name=tool_name,
                        response={"result": f"Error: Unknown tool {tool_name}"}
                    )
                    tool_outputs.append(tool_output)
            
            # Send tool outputs back to the model
            console.print("\n🔁 [bold yellow]Sending tool results back to Dragon Agent...[/bold yellow]")
            response = chat.send_message(tool_outputs)
            
        # 4. Final Text Response
        console.print(Panel(title="[bold green]Dragon Agent Response[/bold green]", title_align="left", border_style="green"))
        console.print(response.text)
        console.print("[bold green]---------------------------[/bold green]\n")

    except APIError as e:
        console.print(Panel(Text(f"Gemini API Error: {e}", style="bold red"), title="[bold red]API Error[/bold red]"), err=True)
        raise typer.Exit(code=1)
    except Exception as e:
        console.print(Panel(Text(f"An unexpected error occurred: {e}", style="bold red"), title="[bold red]Critical Error[/bold red]"), err=True)
        raise typer.Exit(code=1)
    finally:
        # Save history if chat object exists
        if 'chat' in locals():
            save_chat_history(chat, session_file)
        console.print("👋 [bold green]Session context saved.[/bold green]")

# --- Cleaning up old commands ---







# --- Utility Commands ---


# --- Chat Session Command (Stateful/Long-Term Memory) ---

def get_chat_session(client, session_name: str, model: str, tools: Optional[list] = None):
    """Loads or creates a chat session with long-term memory."""
    SESSIONS_DIR.mkdir(exist_ok=True)
    session_file = SESSIONS_DIR / f"{session_name}.json"
    
    # Load history if file exists
    history = []
    if session_file.exists():
        with open(session_file, "r") as f:
            try:
                # Load parts from the saved JSON history
                saved_history = json.load(f)
                for part in saved_history:
                    role = part.get("role")
                    text = part.get("text")
                    if role and text:
                        history.append(types.Content(role=role, parts=[types.Part.from_text(text)]))
                console.print(f"💬 Session '[bold magenta]{session_name}[/bold magenta]' loaded with [yellow]{len(history)}[/yellow] previous turns.")
            except json.JSONDecodeError:
                console.print(f"⚠️ [bold yellow]Could not load history from {session_file}. Starting new session.[/bold yellow]")
    else:
        console.print(f"✨ [bold green]Starting new session: '{session_name}'.[/bold green]")

    # Create the chat session
    chat = client.chats.create(model=model, history=history, tools=tools)
    return chat, session_file

def save_chat_history(chat, session_file):
    """Saves the chat history to a file."""
    # Convert history to a simple serializable format
    serializable_history = []
    for message in chat.get_history():
        # Assuming only text parts for simplicity in this CLI
        text_parts = [part.text for part in message.parts if hasattr(part, 'text')]
        if text_parts:
            serializable_history.append({
                "role": message.role,
                "text": "\n".join(text_parts)
            })
            
    with open(session_file, "w") as f:
        json.dump(serializable_history, f, indent=4)
    console.print(f"\n💾 [bold green]Session saved to {session_file}[/bold green]")},{find:



                
    except typer.Exit:
        pass # Handle clean exit from get_gemini_client
    finally:
        # Ensure history is saved on exit
        if 'chat' in locals():
            save_chat_history(chat, session_file)
        typer.echo("👋 Session ended.")


# --- Utility Commands ---

# --- Utility Commands ---

@app.command(name="version")
def version_command():
    """Prints the version of the CLI."""
    typer.echo("Dragon Agent CLI v1.0.0 (Powered by Gemini)")

# --- Main Execution ---

# --- Main Execution ---

if __name__ == "__main__":
    app()

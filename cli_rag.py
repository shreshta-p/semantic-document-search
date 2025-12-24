"""
Enhanced RAG-Powered CLI Chatbot with Beautiful Terminal Output
Uses Rich library for colors, progress bars, panels, and animations
"""

import sys
import os
from search_engine import SearchEngine
from typing import Optional, List, Dict
import time

# Load environment variables from .env file
from dotenv import load_dotenv
load_dotenv()  # Load .env file if present

# Check if rich is available, fall back to basic if not
try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn
    from rich.table import Table
    from rich.markdown import Markdown
    from rich import box
    from rich.live import Live
    from rich.spinner import Spinner
    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False
    print("💡 Tip: Install 'rich' for better visuals: pip install rich")


class EnhancedRAGChatbot:
    def __init__(self, llm_provider: str = "ollama", model: str = None):
        """Initialize Enhanced RAG chatbot"""
        self.search_engine: Optional[SearchEngine] = None
        self.llm_provider = llm_provider
        self.llm_client = None
        self.model = model
        self.conversation_history = []
        self.show_sources = True

        # Initialize rich console if available
        if RICH_AVAILABLE:
            self.console = Console()
        else:
            self.console = None

        self.load_search_engine()
        self.setup_llm()

    def print(self, *args, **kwargs):
        """Print with rich if available, otherwise standard print"""
        if self.console:
            self.console.print(*args, **kwargs)
        else:
            print(*args, **kwargs)

    def load_search_engine(self):
        """Load search engine with progress indicator"""
        try:
            if not os.path.exists("index.faiss") or not os.path.exists("chunks.json"):
                if self.console:
                    self.console.print(Panel(
                        "[red]Search index not found![/red]\n\n"
                        "Required files:\n"
                        "  [red]✗[/red] index.faiss\n"
                        "  [red]✗[/red] chunks.json\n\n"
                        "[yellow]Solution:[/yellow]\n"
                        "  Run: [cyan]python index_builder.py[/cyan]",
                        title="❌ Error",
                        border_style="red"
                    ))
                else:
                    print("\n" + "=" * 60)
                    print("ERROR: Search index not found!")
                    print("=" * 60)
                    print("\nPlease run: python index_builder.py")
                    print("=" * 60)
                sys.exit(1)

            if RICH_AVAILABLE:
                with self.console.status("[cyan]Initializing search engine...", spinner="dots"):
                    self.search_engine = SearchEngine()
                self.console.print("✓ Search engine ready!", style="green")
            else:
                print("\nInitializing search engine...")
                self.search_engine = SearchEngine()
                print("✓ Search engine ready!")

        except Exception as e:
            if self.console:
                self.console.print(Panel(
                    f"[red]{str(e)}[/red]",
                    title="❌ Error Loading Search Engine",
                    border_style="red"
                ))
            else:
                print(f"\n❌ Error loading search engine: {e}")
            sys.exit(1)

    def setup_llm(self):
        """Setup LLM with progress"""
        try:
            if self.llm_provider == "openai":
                self.setup_openai()
            elif self.llm_provider == "anthropic":
                self.setup_anthropic()
            elif self.llm_provider == "ollama":
                self.setup_ollama()
            else:
                raise ValueError(f"Unknown provider: {self.llm_provider}")
        except Exception as e:
            if self.console:
                self.console.print(Panel(
                    f"[red]{str(e)}[/red]\n\n"
                    "[yellow]Setup options:[/yellow]\n"
                    "  • Ollama (local): https://ollama.ai\n"
                    "  • OpenAI: Set OPENAI_API_KEY\n"
                    "  • Anthropic: Set ANTHROPIC_API_KEY",
                    title="❌ LLM Setup Error",
                    border_style="red"
                ))
            else:
                print(f"\n❌ Error setting up LLM: {e}")
            sys.exit(1)

    def setup_openai(self):
        """Setup OpenAI"""
        try:
            from openai import OpenAI
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OPENAI_API_KEY not set")
            self.llm_client = OpenAI(api_key=api_key)
            self.model = self.model or "gpt-4o-mini"
            self.print(f"✓ OpenAI ready ([cyan]{self.model}[/cyan])", style="green")
        except ImportError:
            raise ImportError("pip install openai")

    def setup_anthropic(self):
        """Setup Anthropic"""
        try:
            from anthropic import Anthropic
            api_key = os.getenv("ANTHROPIC_API_KEY")
            if not api_key:
                raise ValueError("ANTHROPIC_API_KEY not set")
            self.llm_client = Anthropic(api_key=api_key)
            self.model = self.model or "claude-3-5-sonnet-20241022"
            self.print(f"✓ Anthropic ready ([cyan]{self.model}[/cyan])", style="green")
        except ImportError:
            raise ImportError("pip install anthropic")

    def setup_ollama(self):
        """Setup Ollama"""
        try:
            import requests
            response = requests.get("http://localhost:11434/api/tags", timeout=2)
            if response.status_code == 200:
                models = response.json().get('models', [])
                if not models:
                    raise ConnectionError("No Ollama models found. Run: ollama pull llama3.2")
                self.model = self.model or models[0]['name']
                self.print(f"✓ Ollama ready ([cyan]{self.model}[/cyan])", style="green")
            else:
                raise ConnectionError("Ollama not responding")
        except Exception as e:
            raise ConnectionError(f"Ollama error: {e}")

    def print_welcome(self):
        """Print enhanced welcome screen"""
        if RICH_AVAILABLE:
            # Get index stats
            import json
            try:
                with open("chunks.json", 'r') as f:
                    chunks = json.load(f)
                    num_chunks = len(chunks)
                    num_docs = len(set(c['file'] for c in chunks))
            except:
                num_chunks = "?"
                num_docs = "?"

            welcome_text = (
                f"\n[bold cyan]🤖 RAG-Powered Semantic Search Chatbot[/bold cyan]\n\n"
                f"[dim]AI Model:[/dim]  {self.llm_provider.title()} ([cyan]{self.model}[/cyan])\n"
                f"[dim]Search:[/dim]   FAISS + SentenceTransformers\n"
                f"[dim]Index:[/dim]    {num_docs} documents, {num_chunks} chunks\n"
            )

            self.console.print(Panel(
                welcome_text,
                box=box.DOUBLE,
                border_style="cyan",
                padding=(1, 2)
            ))

            self.console.print("\n[yellow]💡 Tip:[/yellow] Type [cyan]help[/cyan] for commands or just ask a question!\n")
        else:
            # Fallback to basic
            print("\n" + "=" * 70)
            print("  RAG-POWERED SEMANTIC SEARCH CHATBOT")
            print("=" * 70)
            print(f"\n🤖 LLM: {self.llm_provider.upper()} ({self.model})")
            print("🔍 Search: FAISS + SentenceTransformers\n")
            print("Commands: help, sources, stats, clear, quit\n")
            print("=" * 70 + "\n")

    def print_help(self):
        """Print help menu"""
        if RICH_AVAILABLE:
            help_text = """
[bold]How It Works[/bold]
  1. You ask a question
  2. System searches documents → finds top 5 matches
  3. AI generates natural language answer

[bold]Commands[/bold]
  [cyan]help[/cyan]      Show this help menu
  [cyan]sources[/cyan]   Toggle source display
  [cyan]stats[/cyan]     Show index statistics
  [cyan]clear[/cyan]     Clear the screen
  [cyan]quit[/cyan]      Exit chatbot

[bold]Example Questions[/bold]
  • What is RAG?
  • Explain vector databases
  • How does semantic search work?
"""
            self.console.print(Panel(
                help_text,
                title="💡 Help",
                border_style="yellow",
                padding=(1, 2)
            ))
        else:
            print("\n" + "=" * 70)
            print("HELP")
            print("=" * 70)
            print("\nCommands: help, sources, stats, clear, quit")
            print("\nJust type your question to search!")
            print("=" * 70 + "\n")

    def print_stats(self):
        """Print index statistics"""
        import json
        try:
            with open("chunks.json", 'r') as f:
                chunks = json.load(f)

            num_chunks = len(chunks)
            num_docs = len(set(c['file'] for c in chunks))
            files = {}
            for chunk in chunks:
                files[chunk['file']] = files.get(chunk['file'], 0) + 1

            avg_chunk_len = sum(len(c['text']) for c in chunks) / num_chunks if num_chunks > 0 else 0

            if RICH_AVAILABLE:
                # Create stats table
                table = Table(show_header=False, box=box.SIMPLE, padding=(0, 2))
                table.add_column("Metric", style="cyan")
                table.add_column("Value", style="green")

                table.add_row("Documents", str(num_docs))
                table.add_row("Chunks", str(num_chunks))
                table.add_row("Avg Chunk Size", f"{int(avg_chunk_len)} chars")
                table.add_row("Embedding Model", "all-MiniLM-L6-v2")
                table.add_row("Dimensions", "384")
                table.add_row("Index Type", "FAISS FlatL2")

                self.console.print(Panel(
                    table,
                    title="📊 Index Statistics",
                    border_style="blue",
                    padding=(1, 2)
                ))

                # Top files
                if files:
                    self.console.print("\n[bold]Top Files:[/bold]")
                    sorted_files = sorted(files.items(), key=lambda x: x[1], reverse=True)[:5]
                    for fname, count in sorted_files:
                        self.console.print(f"  • {fname}: [cyan]{count}[/cyan] chunks")
            else:
                print("\n" + "=" * 70)
                print("INDEX STATISTICS")
                print("=" * 70)
                print(f"\nDocuments: {num_docs}")
                print(f"Chunks: {num_chunks}")
                print(f"Avg Chunk Size: {int(avg_chunk_len)} chars")
                print("=" * 70 + "\n")

        except Exception as e:
            self.print(f"[red]Error loading stats: {e}[/red]")

    def generate_answer(self, query: str, context_chunks: List[Dict]) -> str:
        """Generate answer using LLM"""
        context = "\n\n".join([
            f"[Source: {chunk['file']}]\n{chunk['chunk']}"
            for chunk in context_chunks
        ])

        system_prompt = """You are a helpful AI assistant. Answer questions using ONLY the provided context.
Be concise, accurate, and cite sources. If the context lacks information, say so."""

        user_prompt = f"""Context:
{context}

Question: {query}

Answer:"""

        try:
            if self.llm_provider == "openai":
                response = self.llm_client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt}
                    ],
                    temperature=0.7,
                    max_tokens=500
                )
                return response.choices[0].message.content

            elif self.llm_provider == "anthropic":
                response = self.llm_client.messages.create(
                    model=self.model,
                    max_tokens=500,
                    system=system_prompt,
                    messages=[{"role": "user", "content": user_prompt}]
                )
                return response.content[0].text

            elif self.llm_provider == "ollama":
                import requests
                response = requests.post(
                    "http://localhost:11434/api/generate",
                    json={
                        "model": self.model,
                        "prompt": f"{system_prompt}\n\n{user_prompt}",
                        "stream": False,
                        "options": {"temperature": 0.7, "num_predict": 500}
                    },
                    timeout=60
                )
                if response.status_code == 200:
                    return response.json()['response']
                return f"Error: {response.text}"

        except Exception as e:
            return f"Error generating answer: {e}"

    def chat(self, query: str, top_k: int = 5):
        """Process query with enhanced display"""
        start_time = time.time()

        try:
            # Search phase
            if RICH_AVAILABLE:
                with self.console.status(f"[cyan]Searching for: '{query}'...", spinner="dots"):
                    results = self.search_engine.search(query, top_k=top_k)
                    search_time = time.time() - start_time
            else:
                print(f"\n🔍 Searching for: '{query}'...")
                results = self.search_engine.search(query, top_k=top_k)
                search_time = time.time() - start_time

            if not results:
                self.print("[yellow]No relevant results found. Try rephrasing.[/yellow]")
                return

            self.print(f"[green]✓[/green] Found {len(results)} chunks ([dim]{search_time:.2f}s[/dim])")

            # Generation phase
            gen_start = time.time()
            if RICH_AVAILABLE:
                with self.console.status(f"[magenta]Generating answer with {self.model}...", spinner="dots"):
                    answer = self.generate_answer(query, results)
                    gen_time = time.time() - gen_start
            else:
                print(f"🤖 Generating answer...")
                answer = self.generate_answer(query, results)
                gen_time = time.time() - gen_start

            # Display answer
            if RICH_AVAILABLE:
                self.console.print()
                self.console.print(Panel(
                    answer,
                    title="📝 Answer",
                    border_style="green",
                    padding=(1, 2)
                ))
            else:
                print("\n" + "=" * 70)
                print("ANSWER:")
                print("=" * 70)
                print(f"\n{answer}\n")
                print("=" * 70)

            # Display sources
            if self.show_sources:
                if RICH_AVAILABLE:
                    sources_text = ""
                    for i, result in enumerate(results, 1):
                        score = result['score']
                        file = result['file']
                        chunk = result['chunk'][:120] + "..." if len(result['chunk']) > 120 else result['chunk']

                        # Progress bar for score
                        bar_length = int(score * 20)
                        bar = "█" * bar_length + "░" * (20 - bar_length)

                        sources_text += f"[cyan][{i}][/cyan] {file} {bar} [yellow]{score:.1%}[/yellow]\n"
                        sources_text += f"    [dim]{chunk}[/dim]\n\n"

                    self.console.print(Panel(
                        sources_text.strip(),
                        title=f"📚 Sources ({len(results)})",
                        border_style="blue",
                        padding=(1, 2)
                    ))
                else:
                    print("\n📚 SOURCES:")
                    for i, result in enumerate(results, 1):
                        print(f"\n[{i}] {result['file']} ({result['score']:.1%})")
                        chunk = result['chunk'][:120] + "..."
                        print(f"    {chunk}")

            # Timing info
            total_time = time.time() - start_time
            if RICH_AVAILABLE:
                self.console.print(f"\n[dim]⏱  {total_time:.2f}s total (search: {search_time:.2f}s, LLM: {gen_time:.2f}s)[/dim]\n")
            else:
                print(f"\n⏱  {total_time:.2f}s total\n")

        except Exception as e:
            if RICH_AVAILABLE:
                self.console.print(Panel(
                    f"[red]{str(e)}[/red]",
                    title="❌ Error",
                    border_style="red"
                ))
            else:
                print(f"\n❌ Error: {e}\n")

    def clear_screen(self):
        """Clear terminal"""
        os.system('cls' if os.name == 'nt' else 'clear')

    def run(self):
        """Main loop"""
        self.print_welcome()

        while True:
            try:
                if RICH_AVAILABLE:
                    user_input = self.console.input("[bold magenta]You:[/bold magenta] ").strip()
                else:
                    user_input = input("You: ").strip()

                if not user_input:
                    continue

                command = user_input.lower()

                if command in ['quit', 'exit', 'q']:
                    self.print("\n[cyan]👋 Goodbye![/cyan]\n")
                    break

                elif command == 'help':
                    self.print_help()

                elif command == 'stats':
                    self.print_stats()

                elif command == 'clear':
                    self.clear_screen()
                    self.print_welcome()

                elif command == 'sources':
                    self.show_sources = not self.show_sources
                    status = "ON" if self.show_sources else "OFF"
                    self.print(f"\n[green]✓[/green] Source display: [cyan]{status}[/cyan]\n")

                else:
                    self.chat(user_input)

            except KeyboardInterrupt:
                self.print("\n\n[cyan]👋 Goodbye![/cyan]\n")
                break
            except EOFError:
                self.print("\n\n[cyan]👋 Goodbye![/cyan]\n")
                break
            except Exception as e:
                self.print(f"\n[red]❌ Error: {e}[/red]\n")


def main():
    """Entry point"""
    import argparse

    parser = argparse.ArgumentParser(description="Enhanced RAG Chatbot")
    parser.add_argument("--llm", choices=["openai", "anthropic", "ollama"], default="ollama")
    parser.add_argument("--model", help="Specific model")
    args = parser.parse_args()

    if RICH_AVAILABLE:
        console = Console()
        console.print("\n[bold cyan]Initializing Enhanced RAG Chatbot...[/bold cyan]\n")
    else:
        print("\n" + "=" * 70)
        print("  Initializing RAG Chatbot...")
        print("=" * 70)

    chatbot = EnhancedRAGChatbot(llm_provider=args.llm, model=args.model)
    chatbot.run()


if __name__ == "__main__":
    main()

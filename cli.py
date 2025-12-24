"""
CLI Chatbot Interface for Semantic Search
Interactive command-line interface for searching through your documents
"""

import sys
import os
from search_engine import SearchEngine
from typing import Optional


class SearchChatbot:
    def __init__(self):
        """Initialize the chatbot with the search engine"""
        self.search_engine: Optional[SearchEngine] = None
        self.load_search_engine()

    def load_search_engine(self):
        """Load the search engine and handle errors"""
        try:
            if not os.path.exists("index.faiss") or not os.path.exists("chunks.json"):
                print("\n" + "=" * 60)
                print("ERROR: Search index not found!")
                print("=" * 60)
                print("\nPlease run the following command first to build the index:")
                print("  python index_builder.py")
                print("\nThis will process all documents in the /data/ folder.")
                print("=" * 60)
                sys.exit(1)

            print("\nInitializing search engine...")
            self.search_engine = SearchEngine()
            print("Ready!\n")

        except Exception as e:
            print(f"\n❌ Error loading search engine: {e}")
            sys.exit(1)

    def print_welcome(self):
        """Print welcome message"""
        print("\n" + "=" * 60)
        print("  SEMANTIC SEARCH CHATBOT")
        print("=" * 60)
        print("\nWelcome! Ask me anything about your documents.")
        print("I'll search through all indexed files and find relevant information.\n")
        print("Commands:")
        print("  • Type your question to search")
        print("  • 'help' - Show available commands")
        print("  • 'clear' - Clear the screen")
        print("  • 'quit' or 'exit' - Exit the chatbot")
        print("\n" + "=" * 60 + "\n")

    def print_help(self):
        """Print help information"""
        print("\n" + "=" * 60)
        print("HELP - How to use the chatbot")
        print("=" * 60)
        print("\n📖 USAGE:")
        print("  Simply type your question or query and press Enter.")
        print("  The chatbot will search through your indexed documents")
        print("  and show you the most relevant results.")
        print("\n💡 TIPS:")
        print("  • Ask natural language questions")
        print("  • Use descriptive keywords")
        print("  • Try different phrasings if results aren't relevant")
        print("\n🔧 COMMANDS:")
        print("  help   - Show this help message")
        print("  clear  - Clear the terminal screen")
        print("  quit   - Exit the chatbot")
        print("  exit   - Exit the chatbot")
        print("\n📝 EXAMPLES:")
        print("  • What is RAG?")
        print("  • Explain vector databases")
        print("  • How does semantic search work?")
        print("  • Tell me about embeddings")
        print("=" * 60 + "\n")

    def clear_screen(self):
        """Clear the terminal screen"""
        os.system('cls' if os.name == 'nt' else 'clear')

    def format_result(self, result: dict, index: int) -> str:
        """
        Format a single search result for display

        Args:
            result: Search result dictionary
            index: Result number (1-indexed)

        Returns:
            Formatted string for display
        """
        file = result['file']
        chunk = result['chunk']
        score = result['score']

        # Truncate long chunks for display
        max_length = 300
        if len(chunk) > max_length:
            chunk = chunk[:max_length] + "..."

        # Format with colors and structure
        output = f"\n{'─' * 60}\n"
        output += f"📄 Result #{index}\n"
        output += f"{'─' * 60}\n"
        output += f"📁 Source: {file}\n"
        output += f"🎯 Relevance: {score:.2%}\n"
        output += f"{'─' * 60}\n"
        output += f"📝 Content:\n{chunk}\n"

        return output

    def search(self, query: str, top_k: int = 3):
        """
        Perform search and display results

        Args:
            query: User's search query
            top_k: Number of results to show (default: 3)
        """
        try:
            print(f"\n🔍 Searching for: \"{query}\"\n")

            # Perform search
            results = self.search_engine.search(query, top_k=top_k)

            if not results:
                print("❌ No results found. Try rephrasing your query.\n")
                return

            # Display results
            print(f"✅ Found {len(results)} relevant results:\n")
            print("=" * 60)

            for i, result in enumerate(results, 1):
                print(self.format_result(result, i))

            print("=" * 60 + "\n")

        except Exception as e:
            print(f"\n❌ Search error: {e}\n")

    def run(self):
        """Main chatbot loop"""
        self.print_welcome()

        while True:
            try:
                # Get user input
                user_input = input("You: ").strip()

                # Handle empty input
                if not user_input:
                    continue

                # Convert to lowercase for command checking
                command = user_input.lower()

                # Handle commands
                if command in ['quit', 'exit', 'q']:
                    print("\n👋 Goodbye! Thanks for using Semantic Search Chatbot.\n")
                    break

                elif command == 'help':
                    self.print_help()

                elif command == 'clear':
                    self.clear_screen()
                    self.print_welcome()

                elif command.startswith('top'):
                    # Handle "top N" command to change result count
                    try:
                        parts = command.split()
                        if len(parts) == 2 and parts[1].isdigit():
                            top_k = int(parts[1])
                            print(f"\n✓ Will show top {top_k} results for searches.\n")
                        else:
                            print("\n❌ Usage: top <number> (e.g., 'top 5')\n")
                    except:
                        print("\n❌ Usage: top <number> (e.g., 'top 5')\n")

                else:
                    # Perform search
                    self.search(user_input)

            except KeyboardInterrupt:
                print("\n\n👋 Goodbye! Thanks for using Semantic Search Chatbot.\n")
                break

            except EOFError:
                print("\n\n👋 Goodbye! Thanks for using Semantic Search Chatbot.\n")
                break

            except Exception as e:
                print(f"\n❌ Unexpected error: {e}\n")


def main():
    """Entry point for the CLI chatbot"""
    chatbot = SearchChatbot()
    chatbot.run()


if __name__ == "__main__":
    main()

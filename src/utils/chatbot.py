import gradio as gr
import time
import openai
import os
from langchain.vectorstores import Chroma
from typing import List, Tuple
import re
import ast
import html
from utils.load_config import LoadConfig

APPCFG = LoadConfig()
URL = "https://github.com/Farzad-R/LLM-Zero-to-Hundred/tree/master/RAG-GPT"
hyperlink = f"[RAG-GPT user guideline]({URL})"


class ChatBot:
    """
    Class representing a chatbot with document retrieval and response generation capabilities.

    This class provides static methods for responding to user queries, handling feedback, and
    cleaning references from retrieved documents.
    """
    @staticmethod
    def respond(chatbot: List[Tuple[str, str]], message: str, data_type: str = "Preprocessed doc", temperature: float = 0.0) -> Tuple:
        """
        Generate a response to a user query using document retrieval and language model completion.

        Parameters:
            chatbot (List): List representing the chatbot's conversation history.
            message (str): The user's query.
            data_type (str): Type of data used for document retrieval ("Preprocessed doc" or "Upload doc: Process for RAG").
            temperature (float): Temperature parameter for language model completion.

        Returns:
            Tuple: A tuple containing an empty string, the updated chat history, and references from retrieved documents.
        """
        # Load directories from app_config.yml
        persist_directory = APPCFG.persist_directory
        custom_persist_directory = APPCFG.custom_persist_directory

        vectordb = None
        if data_type == "Preprocessed doc":
            if os.path.exists(persist_directory):
                vectordb = Chroma(
                    persist_directory=persist_directory,
                    embedding_function=APPCFG.embedding_model
                )
            else:
                chatbot.append(
                    (message, f"VectorDB does not exist. Please first execute the 'upload_data_manually.py' module. For further information, please visit {hyperlink}.")
                )
                return "", chatbot, None

        elif data_type == "Upload doc: Process for RAG":
            if os.path.exists(custom_persist_directory):
                vectordb = Chroma(
                    persist_directory=custom_persist_directory,
                    embedding_function=APPCFG.embedding_model
                )
            else:
                chatbot.append(
                    (message, f"No file was uploaded. Please first upload your files using the 'upload' button.")
                )
                return "", chatbot, None

        # Perform similarity search with configured `k`
        k = APPCFG.k
        docs = vectordb.similarity_search(message, k=k)
        print(f"Retrieved top {k} documents:")
        for idx, doc in enumerate(docs, start=1):
            print(f"Document {idx}: {doc}")

        # Prepare the retrieved content
        retrieved_content = ChatBot.clean_references(docs)

        # Include the last N Q&A pairs in the chat history (from app_config.yml)
        number_of_q_a_pairs = APPCFG.number_of_q_a_pairs
        chat_history = f"# Chat history:\n{ChatBot.format_chat_history(chatbot, n=number_of_q_a_pairs)}\n\n"

        # Prepare the prompt for the LLM
        llm_system_role = APPCFG.llm_system_role
        question = f"# User question:\n{message}"
        prompt = f"{chat_history}{retrieved_content}{question}"
        print("========================")
        print(prompt)

        # Generate response using OpenAI API
        response = openai.ChatCompletion.create(
            model=APPCFG.llm_engine,
            messages=[
                {"role": "system", "content": llm_system_role},
                {"role": "user", "content": prompt}
            ],
            temperature=temperature,
        )

        # Append the user query and assistant response to the chatbot history
        assistant_response = response["choices"][0]["message"]["content"]
        chatbot.append((message, assistant_response))

        # Return the updated chatbot history and the retrieved content
        return "", chatbot, retrieved_content

    @staticmethod
    def clean_references(documents: List) -> str:
        """
        Clean and format references from retrieved documents.

        Parameters:
            documents (List): List of retrieved Document objects.

        Returns:
            str: A string containing cleaned and formatted references.
        """
        server_url = "http://localhost:8000"
        markdown_documents = ""
        counter = 1

        for doc in documents:
            # Extract the content and metadata from the Document object
            try:
                content = doc.page_content  # Assuming `page_content` contains the text
                metadata = doc.metadata  # Assuming `metadata` contains the metadata dictionary
            except AttributeError:
                print(f"Skipping invalid document format: {doc}")
                continue

            # Decode newlines and other escape sequences
            content = bytes(content, "utf-8").decode("unicode_escape")

            # Replace escaped newlines with actual newlines
            content = re.sub(r'\\n', '\n', content)
            # Remove special tokens
            content = re.sub(r'\s*<EOS>\s*<pad>\s*', ' ', content)
            # Remove any remaining multiple spaces
            content = re.sub(r'\s+', ' ', content).strip()

            # Decode HTML entities
            content = html.unescape(content)

            # Replace incorrect unicode characters with correct ones
            content = content.encode('latin1').decode('utf-8', 'ignore')

            # Remove or replace special characters and mathematical symbols
            content = re.sub(r'â', '-', content)
            content = re.sub(r'â', '∈', content)
            content = re.sub(r'Ã', '×', content)
            content = re.sub(r'ï¬', 'fi', content)
            content = re.sub(r'Â·', '·', content)
            content = re.sub(r'ï¬', 'fl', content)

            # Extract metadata values
            pdf_url = f"{server_url}/{os.path.basename(metadata.get('source', 'unknown'))}"
            page_number = metadata.get('page', 'unknown')

            # Append cleaned content to the markdown string
            markdown_documents += (
                f"**Retrieved content number {counter}:**\n\n"
                f"{content}\n\n"
                f"**Source:** {os.path.basename(metadata.get('source', 'unknown'))} | "
                f"**Page number:** {page_number} | "
                f"[**View PDF**]({pdf_url})\n\n"
            )
            counter += 1

        return markdown_documents

    def format_chat_history(chatbot: List[Tuple[str, str]], n: int) -> str:
        """
        Formats the last n chat history pairs into a string.

        Parameters:
            chatbot (List[Tuple[str, str]]): The chatbot's conversation history as (question, response) tuples.
            n (int): The number of recent Q&A pairs to include.

        Returns:
            str: A formatted string representing the chat history.
        """
        if not chatbot:
            return ""

        history = chatbot[-n:]  # Get the last n Q&A pairs
        history_str = ""
        for i, (question, response) in enumerate(history, start=1):
            history_str += f"Q{i}: {question}\nA{i}: {response}\n\n"
        return history_str.strip()
import json
import json5
import os
from typing import Dict, Iterator, List, Literal, Optional, Tuple, Union
from qwen_agent.llm.schema import Message
from qwen_agent.utils.utils import build_text_completion_prompt
from openai import OpenAI, APIError, APIConnectionError, APITimeoutError
from datetime import datetime
from qwen_agent.agents.fncall_agent import FnCallAgent
from qwen_agent.llm import BaseChatModel
from qwen_agent.llm.schema import ASSISTANT, DEFAULT_SYSTEM_MESSAGE, Message
from qwen_agent.settings import MAX_LLM_CALL_PER_RUN
from qwen_agent.tools import BaseTool
from qwen_agent.utils.utils import format_as_text_message, merge_generate_cfgs
from prompt import SYSTEM_PROMPT, TOOLS, EXTRACTOR_PROMPT
import time
import asyncio
import tiktoken

from tool_file import *
from tool_scholar import *
from tool_python import *
from tool_search import *
from tool_visit import *

MAX_LLM_CALL_PER_RUN = int(os.getenv('MAX_LLM_CALL_PER_RUN', 100))

TOOL_CLASS = [
    FileParser(),
    Scholar(),
    Visit(),
    Search(),
    PythonInterpreter(),
]
TOOL_MAP = {tool.name: tool for tool in TOOL_CLASS}

# Map OpenAI tool names to internal tool names
TOOL_NAME_MAP = {
    "search": "search",
    "visit": "visit",
    "python": "PythonInterpreter",
    "google_scholar": "google_scholar",
    "parse_file": "parse_file",
}

import random
import datetime


def today_date():
    return datetime.date.today().strftime("%Y-%m-%d")


def count_tokens_tiktoken(text: str) -> int:
    """Count tokens using tiktoken (works without local model)"""
    try:
        encoding = tiktoken.get_encoding("cl100k_base")
        return len(encoding.encode(text))
    except:
        # Fallback: rough estimate
        return len(text) // 4


class MultiTurnReactAgent(FnCallAgent):
    def __init__(self,
                 function_list: Optional[List[Union[str, Dict, BaseTool]]] = None,
                 llm: Optional[Union[Dict, BaseChatModel]] = None,
                 **kwargs):

        self.llm_generate_cfg = llm["generate_cfg"]
        self.llm_local_path = llm.get("model", "")
        self.use_openai_tools = os.getenv("USE_OPENAI_TOOLS", "true").lower() == "true"

    def call_server(self, msgs, planning_port, tools=None, max_tries=10):
        """
        Call the LLM server with OpenAI-compatible tool calling.

        Returns:
            tuple: (content, tool_calls) where tool_calls is a list of tool call objects or None
        """
        # Use environment variable for remote LLM endpoint, fallback to local
        openai_api_key = os.getenv("LLM_API_KEY", "EMPTY")
        openai_api_base = os.getenv("LLM_API_BASE", f"http://127.0.0.1:{planning_port}/v1")

        # Override model name if set in environment
        if os.getenv("LLM_MODEL_NAME"):
            self.model = os.getenv("LLM_MODEL_NAME")

        client = OpenAI(
            api_key=openai_api_key,
            base_url=openai_api_base,
            timeout=600.0,
        )

        base_sleep_time = 1
        for attempt in range(max_tries):
            try:
                print(f"--- Attempting to call the service, try {attempt + 1}/{max_tries} ---")

                # Build API call parameters
                api_params = {
                    "model": self.model,
                    "messages": msgs,
                    "temperature": self.llm_generate_cfg.get('temperature', 0.6),
                    "top_p": self.llm_generate_cfg.get('top_p', 0.95),
                    "max_tokens": 10000,
                    "presence_penalty": self.llm_generate_cfg.get('presence_penalty', 1.1)
                }

                # Add tools if provided and OpenAI tools are enabled
                if tools and self.use_openai_tools:
                    api_params["tools"] = tools
                    api_params["tool_choice"] = "auto"

                chat_response = client.chat.completions.create(**api_params)
                message = chat_response.choices[0].message
                content = message.content or ""
                tool_calls = message.tool_calls

                print("--- Service call successful ---")
                return content.strip(), tool_calls

            except (APIError, APIConnectionError, APITimeoutError) as e:
                print(f"Error: Attempt {attempt + 1} failed with an API or network error: {e}")
            except Exception as e:
                print(f"Error: Attempt {attempt + 1} failed with an unexpected error: {e}")

            if attempt < max_tries - 1:
                sleep_time = base_sleep_time * (2 ** attempt) + random.uniform(0, 1)
                sleep_time = min(sleep_time, 30)
                print(f"Retrying in {sleep_time:.2f} seconds...")
                time.sleep(sleep_time)
            else:
                print("Error: All retry attempts have been exhausted. The call has failed.")

        return "vllm server error!!!", None

    def count_tokens(self, messages):
        """Count tokens in messages using tiktoken"""
        total = 0
        for msg in messages:
            if isinstance(msg.get("content"), str):
                total += count_tokens_tiktoken(msg["content"])
            elif isinstance(msg.get("content"), list):
                for item in msg["content"]:
                    if isinstance(item, dict) and "text" in item:
                        total += count_tokens_tiktoken(item["text"])
        return total

    def execute_tool(self, tool_name: str, tool_args: dict, **kwargs) -> str:
        """Execute a tool and return the result"""
        # Map OpenAI tool name to internal tool name
        internal_name = TOOL_NAME_MAP.get(tool_name, tool_name)

        if internal_name == "PythonInterpreter":
            # Handle Python code execution
            code = tool_args.get("code", "")
            if code:
                try:
                    result = TOOL_MAP['PythonInterpreter'].call(code)
                except Exception as e:
                    result = f"[Python Interpreter Error]: {str(e)}"
            else:
                result = "[Python Interpreter Error]: No code provided"
        elif internal_name == "parse_file":
            # Handle file parsing
            params = {"files": tool_args.get("files", [])}
            try:
                raw_result = asyncio.run(TOOL_MAP[internal_name].call(params, file_root_path="./eval_data/file_corpus"))
                result = str(raw_result) if not isinstance(raw_result, str) else raw_result
            except Exception as e:
                result = f"[File Parser Error]: {str(e)}"
        elif internal_name in TOOL_MAP:
            # Handle other tools (search, visit, google_scholar)
            try:
                tool_args["params"] = tool_args
                raw_result = TOOL_MAP[internal_name].call(tool_args, **kwargs)
                result = str(raw_result) if not isinstance(raw_result, str) else raw_result
            except Exception as e:
                result = f"[Tool Error]: {str(e)}"
        else:
            result = f"Error: Tool {tool_name} not found"

        return result

    def _run(self, data: str, model: str, **kwargs) -> List[List[Message]]:
        self.model = model
        try:
            question = data['item']['question']
        except:
            raw_msg = data['item']['messages'][1]["content"]
            question = raw_msg.split("User:")[1].strip() if "User:" in raw_msg else raw_msg

        start_time = time.time()
        planning_port = data['planning_port']
        answer = data['item']['answer']
        self.user_prompt = question

        # Build system prompt with current date
        system_prompt = SYSTEM_PROMPT + str(today_date())
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question}
        ]

        num_llm_calls_available = MAX_LLM_CALL_PER_RUN
        round_num = 0

        while num_llm_calls_available > 0:
            # Check time limit (150 minutes)
            if time.time() - start_time > 150 * 60:
                prediction = 'No answer found after 2h30mins'
                termination = 'timeout'
                return {
                    "question": question,
                    "answer": answer,
                    "messages": messages,
                    "prediction": prediction,
                    "termination": termination
                }

            round_num += 1
            num_llm_calls_available -= 1

            # Call LLM with tools
            content, tool_calls = self.call_server(messages, planning_port, tools=TOOLS)
            print(f'Round {round_num}: content={content[:200] if content else "None"}..., tool_calls={len(tool_calls) if tool_calls else 0}')

            # Build assistant message
            assistant_message = {"role": "assistant", "content": content}

            if tool_calls:
                # Add tool calls to assistant message in OpenAI format
                assistant_message["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments
                        }
                    }
                    for tc in tool_calls
                ]

            messages.append(assistant_message)

            # Process tool calls if any
            if tool_calls:
                for tc in tool_calls:
                    tool_name = tc.function.name
                    try:
                        tool_args = json.loads(tc.function.arguments)
                    except json.JSONDecodeError:
                        try:
                            tool_args = json5.loads(tc.function.arguments)
                        except:
                            tool_args = {}

                    print(f"  Executing tool: {tool_name} with args: {tool_args}")
                    result = self.execute_tool(tool_name, tool_args)

                    # Add tool response in OpenAI format
                    tool_response = {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": result
                    }
                    messages.append(tool_response)
                    print(f"  Tool result length: {len(result)}")

            # Check for final answer in content
            if content and '<answer>' in content and '</answer>' in content:
                prediction = content.split('<answer>')[1].split('</answer>')[0]
                termination = 'answer'
                return {
                    "question": question,
                    "answer": answer,
                    "messages": messages,
                    "prediction": prediction,
                    "termination": termination
                }

            # Check if no tool calls and no answer - might be done or stuck
            if not tool_calls and content:
                # Model didn't call tools and didn't provide answer
                # Give it one more chance to provide an answer
                if '<answer>' not in content:
                    messages.append({
                        "role": "user",
                        "content": "Please provide your final answer based on the research you've done. Enclose your answer in <answer></answer> tags."
                    })
                    continue

            # Check LLM call limit
            if num_llm_calls_available <= 0:
                messages.append({
                    "role": "user",
                    "content": "You have reached the maximum number of tool calls. Please provide your final answer now based on all the information gathered. Enclose your answer in <answer></answer> tags."
                })
                content, _ = self.call_server(messages, planning_port, tools=None)
                messages.append({"role": "assistant", "content": content})

                if '<answer>' in content and '</answer>' in content:
                    prediction = content.split('<answer>')[1].split('</answer>')[0]
                    termination = 'llm_call_limit_reached'
                else:
                    prediction = content
                    termination = 'llm_call_limit_reached_no_answer_format'

                return {
                    "question": question,
                    "answer": answer,
                    "messages": messages,
                    "prediction": prediction,
                    "termination": termination
                }

            # Check token limit
            max_tokens = 60 * 1024  # Adjusted for Llama-3.1-70B (64K context)
            token_count = self.count_tokens(messages)
            print(f"Round: {round_num}, token count: {token_count}")

            if token_count > max_tokens:
                print(f"Token quantity exceeds the limit: {token_count} > {max_tokens}")
                messages.append({
                    "role": "user",
                    "content": "You have reached the maximum context length. Please stop using tools and provide your final answer now based on all information gathered. Enclose your answer in <answer></answer> tags."
                })
                content, _ = self.call_server(messages, planning_port, tools=None)
                messages.append({"role": "assistant", "content": content})

                if '<answer>' in content and '</answer>' in content:
                    prediction = content.split('<answer>')[1].split('</answer>')[0]
                    termination = 'token_limit_reached'
                else:
                    prediction = content
                    termination = 'token_limit_reached_no_answer_format'

                return {
                    "question": question,
                    "answer": answer,
                    "messages": messages,
                    "prediction": prediction,
                    "termination": termination
                }

        # Should not reach here, but just in case
        if messages and messages[-1].get("role") == "assistant":
            last_content = messages[-1].get("content", "")
            if '<answer>' in last_content:
                prediction = last_content.split('<answer>')[1].split('</answer>')[0]
                termination = 'answer'
            else:
                prediction = 'No answer found.'
                termination = 'loop_ended_without_answer'
        else:
            prediction = 'No answer found.'
            termination = 'loop_ended_without_answer'

        return {
            "question": question,
            "answer": answer,
            "messages": messages,
            "prediction": prediction,
            "termination": termination
        }

    # Keep the old method for backward compatibility
    def custom_call_tool(self, tool_name: str, tool_args: dict, **kwargs):
        return self.execute_tool(tool_name, tool_args, **kwargs)

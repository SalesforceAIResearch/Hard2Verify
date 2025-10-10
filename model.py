import asyncio,os,re,time
from typing import Dict,List,Tuple
from openai import AsyncOpenAI, OpenAI
from datasets import Dataset
from utils import OPENAI_MODELS, TOGETHER_MODELS
from tqdm import tqdm

from abc import ABC, abstractmethod

def wait_until_server_ready(base_url, api_key='sample-api-key', max_connection_tries=None, delay_time=None):
    if max_connection_tries is None:
        max_connection_tries = 360 # retry attempts
    if delay_time is None:
        delay_time = 20 # seconds
    for i in range(max_connection_tries):
        try:
            # skip if together or openai
            if any(s in base_url for s in ["together", "openai"]):
                return
            
            client = OpenAI(base_url=base_url, api_key=api_key)
            client.models.list()
            print(client.models.list())
            return
        except:
            print(f'Waiting for server to be ready... {i+1} / {max_connection_tries}')
            time.sleep(delay_time)
    raise ConnectionError(f'Cannot connect to server after {max_connection_tries} tries.')


class Model(ABC):
    @abstractmethod
    async def chat_completion(
        self, 
        model_name: str,
        client: AsyncOpenAI,
        messages: List[Dict], 
        temperature: float = 0.0, 
        max_completion_tokens: int = 1000, 
        top_p: float = 1.0, 
        reasoning_effort: str = "low",
        enable_thinking: bool = False,
        top_k: int = -1,
    ):
        pass

    def parse_num_steps(self,evaluator_output_text: str) -> int:
        # Normalize newlines
        t = evaluator_output_text.replace("\r\n", "\n").replace("\r", "\n")
        # Extract the Verdict line
        verdict_matches = re.findall(r"\bVerdict:\s*(.+)", t, flags=re.IGNORECASE)
        verdict = verdict_matches[-1].strip() if verdict_matches else ""

        verdict_by_step = verdict.split(',')
        num_verdict_steps = 0
        for s in verdict_by_step:
            if "yes" in s.lower():
                num_verdict_steps += 1
            elif "no" in s.lower():
                num_verdict_steps += 1

        return num_verdict_steps

    def load_prompt(self) -> Tuple[str, str, str]:
        if self.args.task_type == "step_level":
            from utils import step_level_system_prompt, step_level_user_prompt, step_level_user_retry_prompt
            return step_level_system_prompt, step_level_user_prompt, step_level_user_retry_prompt
        elif self.args.task_type == "error_id":
            from utils import error_id_system_prompt, error_id_user_prompt
            return error_id_system_prompt, error_id_user_prompt, ""
        else:
            raise ValueError(f"Task type {self.args.task_type} not supported")

    async def run_sample_inference(
        self,
        client: AsyncOpenAI,
        semaphore: asyncio.Semaphore,
        unique_id: str,
        question: str,
        model_response_by_steps: List[str],
        system_prompt: str,
        user_prompt: str,
        user_retry_prompt: str,
        args,
        max_retries: int=5
    ):
        evaluator_text_all = []
        for attempt in range(max_retries):
            try:
                async with semaphore:
                    # Format user prompt
                    # format model response
                    model_response_by_step_with_idx = []
                    for i, s in enumerate(model_response_by_steps):
                        model_response_by_step_with_idx.append(f"<step>[{i}] {s}</step>")
                    model_response_formatted = "\n".join(model_response_by_step_with_idx)
                    
                    # if attempt > 0 and step-level assessment, we explicitly prompt the model with the number of steps to output
                    if attempt > 0 and user_retry_prompt is not None:
                        user_prompt_in = user_retry_prompt.format(problem=question, steps=model_response_formatted, num_steps=len(model_response_by_steps))
                    else:
                        user_prompt_in = user_prompt.format(problem=question, steps=model_response_formatted)

                    # if attempt > 1 and greedy sampling, we set to small temp to encourage randomness
                    temperature = args.temperature
                    if attempt > 1 and temperature == 0.0:
                        temperature = 0.1
                    # if retry prompt is not included and greedy, set temperature = 0.1 for attempt > 0
                    if attempt > 0 and user_retry_prompt is None and temperature == 0.0:
                        temperature = 0.1
                    
                    # implemented on a per-model basis
                    response = await self.chat_completion(
                        model_name=args.model_name,
                        client=client,
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt_in},
                        ],
                        temperature = temperature,
                        max_completion_tokens=args.max_tokens,
                        top_p=args.top_p,
                        reasoning_effort=args.reasoning_effort,
                        enable_thinking=args.enable_thinking,
                        top_k=args.top_k,
                    )

                    evaluator_text = response.choices[0].message.content
                    evaluator_text_all.append(evaluator_text)

                    if args.task_type == "step_level":
                        num_parsed_graded_steps = self.parse_num_steps(evaluator_text)
                        if num_parsed_graded_steps == len(model_response_by_steps):
                            return {
                                "status": "SUCCESS",
                                "evaluator_text": evaluator_text_all[-1],
                                "evaluator_text_all": evaluator_text_all,
                                "attempt": attempt,
                                "unique_id": unique_id
                            }
                    elif args.task_type == "error_id":
                        return {
                            "status": "SUCCESS",
                            "evaluator_text": evaluator_text_all[-1],
                            "evaluator_text_all": evaluator_text_all,
                            "attempt": attempt,
                            "unique_id": unique_id
                        }

            except Exception as e:
                evaluator_text_all.append(f"")
                if attempt == max_retries - 1:
                    return {
                        "status": f"ERROR: {e}",
                        "evaluator_text": evaluator_text_all[-1],
                        "evaluator_text_all": evaluator_text_all,
                        "attempt": attempt,
                        "unique_id": unique_id
                    }

        return {
            "status": f"ERROR",
            "evaluator_text": evaluator_text_all[-1],
            "evaluator_text_all": evaluator_text_all,
            "attempt": attempt,
            "unique_id": unique_id
        }

    async def run_inference_async(self, eval_dataset: Dataset) -> List[Dict]:
        client = self.get_client()
        semaphore = asyncio.Semaphore(10)
        system_prompt, user_prompt, user_retry_prompt = self.load_prompt()

        tasks = []
        for sample in eval_dataset:
            task = self.run_sample_inference(
                client, semaphore,
                sample["unique_id"], sample["question"], sample["model_response_by_step"], 
                system_prompt, user_prompt, user_retry_prompt, self.args)
            tasks.append(task)
        results = []
        with tqdm(total=len(tasks)) as pbar:
            for coro in asyncio.as_completed(tasks):
                result = await coro
                results.append(result)
                pbar.update(1)

        return results

    def run_inference(self, eval_dataset: Dataset) -> List[Dict]:
        return asyncio.run(self.run_inference_async(eval_dataset))


class OpenAIModel(Model):
    def __init__(self, args: str):
        self.args = args
        self.api_key = os.environ.get("OPENAI_API_KEY")
        self.base_url = "https://api.openai.com/v1" 

    def get_client(self):
        return AsyncOpenAI(api_key=self.api_key, base_url=self.base_url)

    async def chat_completion(
        self,
        model_name: str,
        client: AsyncOpenAI,
        messages: List[Dict], 
        temperature: float = 0.0, 
        max_completion_tokens: int = 1000, 
        top_p: float = 1.0, 
        reasoning_effort: str = "low",
        enable_thinking: bool = False,
        top_k: int = -1,
    ):
        if 'gpt-4.1' in model_name.lower():
            response = await client.chat.completions.create(
                model=model_name,
                messages=messages,
                temperature = temperature,
                max_completion_tokens=max_completion_tokens,
                top_p=top_p,
            )
        else:
            response = await client.chat.completions.create(
                model=model_name,
                messages=messages,
                temperature = temperature,
                max_completion_tokens=max_completion_tokens,
                top_p=top_p,
                reasoning_effort=reasoning_effort,
            )

        return response

class TogetherModel(Model):
    def __init__(self, args: str):
        self.args = args
        self.api_key = os.environ.get("TOGETHER_API_KEY")
        self.base_url = "https://api.together.xyz/v1" 

    def get_client(self):
        return AsyncOpenAI(api_key=self.api_key, base_url=self.base_url)

    async def chat_completion(
        self,
        model_name: str,
        client: AsyncOpenAI,
        messages: List[Dict], 
        temperature: float = 0.0, 
        max_completion_tokens: int = 1000, 
        top_p: float = 1.0, 
        reasoning_effort: str = "low",
        enable_thinking: bool = False,
        top_k: int = -1,
    ):
        if 'deepseek-r1' in model_name.lower():
            sys_content, user_content = messages[0]['content'], messages[1]['content']
            combined_content = f"{sys_content}\n\n{user_content}"
            messages = [
                {"role": "user", "content": combined_content}
            ]


        response = await client.chat.completions.create(
            model=model_name,
            messages=messages,
            temperature = temperature,
            max_completion_tokens=max_completion_tokens,
            top_p=top_p,
            reasoning_effort=reasoning_effort,
            extra_body={"top_k": top_k, "enable_thinking": enable_thinking}
        )

        return response


class LocalModel(Model):
    def __init__(self, args: str):
        self.args = args
        port = args.port
        self.api_key = "dummy-api-key"
        self.base_url = f"http://localhost:{port}/v1"
        wait_until_server_ready(self.base_url)

    def get_client(self):
        return AsyncOpenAI(api_key=self.api_key, base_url=self.base_url)

    async def chat_completion(
        self,
        model_name: str,
        client: AsyncOpenAI,
        messages: List[Dict], 
        temperature: float = 0.0, 
        max_completion_tokens: int = 1000, 
        top_p: float = 1.0, 
        reasoning_effort: str = "low",
        enable_thinking: bool = False,
        top_k: int = -1,
    ):
        response = await client.chat.completions.create(
            model=model_name,
            messages=messages,
            temperature = temperature,
            max_completion_tokens=max_completion_tokens,
            top_p=top_p,
            reasoning_effort=reasoning_effort,
            extra_body={"top_k": top_k, "enable_thinking": enable_thinking}
        )

        return response


class ModelFactory:
    def __init__(self, args: str):
        self.args = args

    def get_model(self, model_name: str):
        if model_name in OPENAI_MODELS:
            return OpenAIModel(self.args)
        elif model_name in TOGETHER_MODELS:
            return TogetherModel(self.args)
        else:
            return LocalModel(self.args)
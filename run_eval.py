"""
LOCAL INFERENCE:
If you are locally serving a model, we assume you have hosted the model on localhost, with port specified by --port arg.
You should serve the model before running this script, e.g., via `vllm serve <model_name> --port <port>`
The script will wait up to 2 hours until the server is ready before running inference (set in model.py)

OPENAI/TOGETHER.AI INFERENCE:
This script also supports OpenAI/Together.ai models. Models for each provider are defined in utils.py (OPENAI_MODELS and TOGETHER_MODELS)
If you pass a model in either of these lists, the inference will default to OpenAI/Together.ai API.
Please make sure your OpenAI/Together API keys are set (export OPENAI_API_KEY=<your_key> or export TOGETHER_API_KEY=<your_key>)
"""

import argparse,json,os
from datasets import load_dataset, Dataset
from utils import grade_responses, parse_judgment_output, get_sampling_params, decrypt_sample
from model import ModelFactory


DATASET_PATH="Salesforce/Hard2Verify"
def load_h2v_dataset(path: str, debug: bool = False) -> Dataset:
    dataset = load_dataset(path, split="test")
    if debug:
        dataset = dataset.select(range(10))
    dataset = dataset.map(decrypt_sample)
    return dataset

def run_eval(args):
    # Check if files exist. If so, return unless rerun forced
    output_result_fp = os.path.join(args.output_directory, args.model_name, f"{args.task_type}_results.json")
    os.makedirs(os.path.dirname(output_result_fp), exist_ok=True)
    output_result_detailed_fp = os.path.join(args.output_directory, args.model_name, f"{args.task_type}_detailed.jsonl")
    os.makedirs(os.path.dirname(output_result_detailed_fp), exist_ok=True)

    if args.debug:
        output_result_fp = output_result_fp.replace(".json", ".debug.json")
        output_result_detailed_fp = output_result_detailed_fp.replace(".jsonl", ".debug.jsonl")

    if args.reasoning_effort != "high":
        reasoning_effort = args.reasoning_effort
        output_result_fp = output_result_fp.replace(".json", f".{reasoning_effort}.json")
        output_result_detailed_fp = output_result_detailed_fp.replace(".jsonl", f".{reasoning_effort}.jsonl")

    skip_inference = False
    if (os.path.exists(output_result_fp) or os.path.exists(output_result_detailed_fp)) and not args.force_rerun:
        print(f"Output result files already exist at\n{output_result_fp}\nand\n{output_result_detailed_fp}\nSkipping inference and grading! Use --force_rerun to overwrite")
        skip_inference = True
    

    if not skip_inference:
        if not args.override_default_sampling_params:
            sampling_params = get_sampling_params(args)
            print(f"Overriding user input sampling params with: {sampling_params}")
            print("To force custom sampling params, use --override_default_sampling_params!")
            args.temperature = sampling_params["temperature"]
            args.top_p = sampling_params["top_p"]
            args.top_k = sampling_params["top_k"]
        else:
            print("Using sampling params passed in by user!")
        print("="*30)

        # set up endpoint
        print("Instantiating model! Please make sure your OpenAI/Together API keys are set!\nIf using vLLM/SGLang, please make sure inference servers are launched! Script will wait until server is ready!\n" + "="*30)
        model_factory = ModelFactory(args)
        model = model_factory.get_model(args.model_name)

        print("Loading dataset!\n" + "="*30)
        # Load dataset
        eval_dataset = load_h2v_dataset(DATASET_PATH, debug=args.debug)

        print("Running inference!\n" + "="*30)
        task_results = model.run_inference(eval_dataset)
        print(task_results[0])

        print("Inference completed, checking sample statuses!\n" + "="*30)
        # update eval dataset with results and parsed outputs
        task_results_by_unique_id = {result['unique_id']: result for result in task_results}
        def update_dataset_with_results(example):
            result = task_results_by_unique_id[example['unique_id']]
            if isinstance(result, Exception):
                # Skip or handle differently if needed #TODO
                return example
            example["evaluator_text"] = result["evaluator_text"]
            parsed_eval_output = parse_judgment_output(example["evaluator_text"], task=args.task_type)
            example["parsed_eval_output"] = parsed_eval_output

            example["eval_inference_metadata"] = {
                "evaluator_text_all": result["evaluator_text_all"],
                "attempt": result["attempt"],
                "status": result["status"],
            }

            return example

        eval_dataset = eval_dataset.map(update_dataset_with_results)
        eval_dataset.to_json(output_result_detailed_fp) # save preliminary version
    else:
        eval_dataset = load_dataset('json', data_files=output_result_detailed_fp, split="train")
    

    # grade evaluations
    print("Grading evaluations and saving results!\n" + "="*30)
    eval_graded, eval_dataset = grade_responses(eval_dataset, args) #dict of eval results out
    
    # write detailed eval outputs 
    with open(output_result_fp, "w") as f:
        json.dump(eval_graded, f, indent=4)

    eval_dataset.to_json(output_result_detailed_fp) 

    print("Evaluation completed, scores:\n" + "="*30)
    if args.task_type == "error_id":
        eval_graded = {"error_id": eval_graded}
    for k, v in eval_graded.items():
        print(f"{k}:" + "-"*10)
        for k2, v2 in v.items():
            print(f"{k2}: {v2}")
        print("-"*20)
        
    

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task_type", type=str, choices=["step_level", "error_id"])
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--output_directory", type=str, required=True)
    parser.add_argument("--force_rerun", action="store_true", help="Force rerun evaluation")
    parser.add_argument("--debug", action="store_true", help="Debug mode, only use first 10 samples")
    parser.add_argument("--port", type=int, default=8000, help="Port for local model, default 8000, unused for non-local models")
    
    # sampling params
    parser.add_argument("--override_default_sampling_params", action="store_true", help="Override default sampling params")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature, default 0.0")
    parser.add_argument("--top_p", type=float, default=1.0, help="Sampling top_p, default 1.0")
    parser.add_argument("--max_tokens", type=int, default=32768, help="Sampling max_tokens, default 32768")
    parser.add_argument("--top_k", type=int, default=-1, help="Sampling top_k, default -1")
    parser.add_argument("--reasoning_effort", type=str, default="high", help="Reasoning effort for support models, default high")
    parser.add_argument("--enable_thinking", action="store_true", help="Enable thinking for support models, default False")

    args = parser.parse_args()
    
    run_eval(args)    

if __name__ == "__main__":
    main()

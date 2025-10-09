import os
from datasets import load_dataset
import torch
import json


from pathlib import Path

from transformers import (
    AutoTokenizer,
    AutoConfig,
    LlamaTokenizer,
    LlamaForCausalLM,
    AutoModelForCausalLM,
)
from tqdm import tqdm
import numpy as np
import random
import argparse
# from evaluation.quest_attention import enable_quest_attention_eval
# from evaluation.mistral import enable_tuple_kv_cache_for_mistral
import time

import sys
import os
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

grand_dir = os.path.dirname(parent_dir)
sys.path.append(grand_dir)


import sentkvcompress_ablation.sentkvcompress_attention_2 as B
import sentkvcompress_sparseattn_origin

from llama_kvcahce_storein import enable_tuple_kv_cache_for_llama 
from mistral_kvcache_storein import enable_tuple_kv_cache_for_mistral


def print_green(text: str) -> None:
    GREEN = "\033[32m"
    RESET = "\033[0m"
    print(f"{GREEN}{text}{RESET}")


def parse_args(args=None):
    parser = argparse.ArgumentParser()
    # model
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        choices=[
            "llama2-7b-chat-4k",
            "longchat-v1.5-7b-32k",
            "xgen-7b-8k",
            "internlm-7b-8k",
            "chatglm2-6b",
            "chatglm2-6b-32k",
            "chatglm3-6b-32k",
            "vicuna-v1.5-7b-16k",
            "Mistral-7B-Instruct-v0.3",
            "Mistral-7B-Instruct-v0.2",
            "Meta-Llama-3.1-8B-Instruct",
            
        ],
    )
    # task
    parser.add_argument("--e", action="store_true", help="Evaluate on LongBench-E")
    parser.add_argument("--task", type=str, help="task name", required=True)

    # budget
    parser.add_argument("--token_budget", type=int, default=None)
    parser.add_argument("--token_budget_rate", type=float, default=1.0)

    # method
    parser.add_argument("--method", type=str, choices=["full", "quest", "semantic"], required=True, help="Method to use")
    parser.add_argument("--chunk_size", type=int, default=None)

    # devices
    parser.add_argument("--kvcache_storein", type=str, choices=["cuda", "cpu"], default="cuda", help="Where to store the full kv-cache, cuda or cpu")
    parser.add_argument("--kvcache_calculatein", type=str, choices=["cuda", "cpu"], default="cuda", help="Where to store the full kv-cache, cuda or cpu")
    
    # preload
    parser.add_argument("--preload", action="store_true", help="Whether to preload")
    return parser.parse_args(args)


def build_chat(tokenizer, prompt, model_name):
    if "chatglm3" in model_name:
        prompt = tokenizer.build_chat_input(prompt)
    elif "chatglm" in model_name:
        prompt = tokenizer.build_prompt(prompt)
    elif "longchat" in model_name or "vicuna" in model_name:
        from fastchat.model import get_conversation_template

        conv = get_conversation_template("vicuna")
        conv.append_message(conv.roles[0], prompt)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()
    elif "llama2" in model_name:
        prompt = f"[INST]{prompt}[/INST]"
    elif "xgen" in model_name:
        header = (
            "A chat between a curious human and an artificial intelligence assistant. "
            "The assistant gives helpful, detailed, and polite answers to the human's questions.\n\n"
        )
        prompt = header + f" ### Human: {prompt}\n###"
    elif "internlm" in model_name:
        prompt = f"<|User|>:{prompt}<eoh>\n<|Bot|>:"
    return prompt

def post_process(response, model_name):
    if "xgen" in model_name:
        response = response.strip().replace("Assistant:", "")
    elif "internlm" in model_name:
        response = response.split("<eoa>")[0]
    return response

def load_model_and_tokenizer(args,path, model_name, device):
    if 'llama' in model_name.lower() or 'longchat' in model_name.lower():
        enable_tuple_kv_cache_for_llama(args.kvcache_storein)
    if 'mistral' in model_name.lower():
        enable_tuple_kv_cache_for_mistral(args.kvcache_storein)


    tokenizer = AutoTokenizer.from_pretrained(
        path,
        trust_remote_code=True,
        local_files_only=True    
    )

    model = AutoModelForCausalLM.from_pretrained(
        path,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        local_files_only=True    
    )

    model = model.eval()

    return model, tokenizer

def get_pred(
    args,
    model,
    tokenizer,
    data,
    max_length,
    max_gen,
    prompt_format,
    dataset,
    device,
    model_name,
):
    preds = []

    for json_obj in tqdm(data):

        prompt = prompt_format.format(**json_obj)

        tokenized_prompt = tokenizer(
            prompt, truncation=False, return_tensors="pt"
        ).input_ids[0]
        if "chatglm3" in model_name:
            tokenized_prompt = tokenizer(
                prompt, truncation=False, return_tensors="pt", add_special_tokens=False
            ).input_ids[0]
        if len(tokenized_prompt) > max_length:
            half = int(max_length / 2)
            prompt = tokenizer.decode(
                tokenized_prompt[:half], skip_special_tokens=True
            ) + tokenizer.decode(tokenized_prompt[-half:], skip_special_tokens=True)
        if dataset not in [
            "trec",
            "triviaqa",
            "samsum",
            "lsht",
            "lcc",
            "repobench-p",
        ]:  # chat models are better off without build prompts on these tasks
            prompt = build_chat(tokenizer, prompt, model_name)

        if dataset in ["qasper", "hotpotqa", "2wikimqa"]:
            q_pos = prompt.rfind("Question:")
        elif dataset in ["multifieldqa_en", "gov_report"]:
            q_pos = prompt.rfind("Now,")
        elif dataset in ["triviaqa"]:
            q_pos = prompt.rfind("Answer the question")
        elif dataset in ["narrativeqa"]:
            q_pos = prompt.rfind("Do not provide")
        else:
            q_pos = -1

        q_pos = max(len(prompt) - 100, q_pos)

        if q_pos != None:
            question = prompt[q_pos:]
            prompt = prompt[:q_pos]


        #prompt = prompt*2
        # torch.cuda.synchronize()
        # e2ebegin = time.perf_counter()
        
        if "chatglm3" in model_name:
            # input = prompt.to(device)
            input = prompt.to("cuda")
        else:
            # input = tokenizer(prompt, truncation=False, return_tensors="pt").to(device)
            input = tokenizer(prompt, truncation=False, return_tensors="pt").to("cuda")
            q_input = tokenizer(question, truncation=False, return_tensors="pt").to(
                "cuda"
            )
            q_input.input_ids = q_input.input_ids[:, 1:]

        context_length = input.input_ids.shape[-1] + q_input.input_ids.shape[-1]


        args.token_budget = int(args.token_budget_rate * context_length)
        print_green(f"args.token_budget: {args.token_budget}")

        if args.method=="quest":
            print_green(f"  use quest attention")
            sentkvcompress_sparseattn_origin.set_layer_id(32)

            sentkvcompress_sparseattn_origin.enable_quest_attention_eval(model,args)
        elif args.method=="semantic":
            print_green(f"  use semantic attention")
            B.set_layer_id(32)

            # B._sparse_attention_forward.semantic_input_ids = torch.cat([input.input_ids, q_input.input_ids], dim=1)
            B._sparse_attention_forward.semantic_input_ids = input.input_ids
            B.semantic_heavy_hitter_mask_fast._current_chunks_cache_t=None
            B.enable_quest_attention_eval(model, args)
            
            
        elif args.method=="full":
            print_green(f"  use full attention")
            assert args.token_buget_rate >= 1.0, "use FULL attention时，token_budget_rate should >=1.0"
            args.token_budget = context_length

        
        
        if (
            dataset == "samsum"
        ):  # prevent illegal output on samsum (model endlessly repeat "\nDialogue"), might be a prompting issue
            assert False
            output = model.generate(
                **input,
                max_new_tokens=max_gen,
                num_beams=1,
                do_sample=False,
                temperature=1.0,
                min_length=context_length + 1,
                eos_token_id=[
                    tokenizer.eos_token_id,
                    tokenizer.encode("\n", add_special_tokens=False)[-1],
                ],
            )[0]
        else:
            with torch.no_grad():
                # torch.cuda.synchronize()
                # tb_prefill = time.perf_counter()
                output = model(
                    input_ids=input.input_ids,
                    past_key_values=None,
                    use_cache=True,
                )
                   
                past_key_values_cpu = output.past_key_values
                assert past_key_values_cpu[0][0].device.type==args.kvcache_storein

                for input_id in q_input.input_ids[0]:
                    # torch.cuda.synchronize()
                    # ts = time.perf_counter()


                    output = model(
                        input_ids=input_id.unsqueeze(0).unsqueeze(0),
                        past_key_values=past_key_values_cpu,
                        use_cache=True,
                    )

                    # torch.cuda.synchronize()
                    # te = time.perf_counter()
                    past_key_values_cpu = output.past_key_values
              

                # decode_latency.append(te - ts)
                pred_token_idx = output.logits[:, -1, :].argmax(dim=-1).unsqueeze(0)
                generated_content = [pred_token_idx.item()]
                

                # decode_step=0
                for _ in range(max_gen - 1):
                    # torch.cuda.synchronize()
                    # ts = time.perf_counter()
                    outputs = model(
                        input_ids=pred_token_idx,
                        past_key_values=past_key_values_cpu,
                        use_cache=True,
                    )
                    # torch.cuda.synchronize()
                    # te = time.perf_counter()
                    # decode_latency.append(te - ts)

                    
                    pred_token_idx = (
                        outputs.logits[:, -1, :].argmax(dim=-1).unsqueeze(0)
                    )

                    # if args.method=="semantic":
                    #     B._sparse_attention_forward.semantic_input_ids = torch.cat([B._sparse_attention_forward.semantic_input_ids, pred_token_idx], dim=1)
                    
                    generated_content += [pred_token_idx.item()]
                    past_key_values_cpu = outputs.past_key_values


                    # decode_step+=1
                    if pred_token_idx.item() == tokenizer.eos_token_id:
                        break



        pred = tokenizer.decode(generated_content, skip_special_tokens=True)
        # pred = tokenizer.decode(output[context_length:], skip_special_tokens=True)
        # torch.cuda.synchronize()
        # e2eend=time.perf_counter()

        # e2e_latency.append(e2eend-e2ebegin)

        print(f'Generate content is: {pred} Answer is: {json_obj["answers"]}')
        pred = post_process(pred, model_name)
        preds.append(
            {
                "pred": pred,
                "answers": json_obj["answers"],
                "all_classes": json_obj["all_classes"],
                "length": json_obj["length"],
            }
        )
            
    return preds


def seed_everything(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.cuda.manual_seed_all(seed)


if __name__ == "__main__":
    seed_everything(42)
    args = parse_args()

    model2path = json.load(open("/root/liujun/lidong/recurrence/Quest/evaluation/LongBench/config/model2path.json", "r"))
    model2maxlen = json.load(open("/root/liujun/lidong/recurrence/Quest/evaluation/LongBench/config/model2maxlen.json", "r"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    question_start = None
    question_end = None

    model_name = args.model
    # define your model
    model, tokenizer = load_model_and_tokenizer(
        args,model2path[model_name], model_name, device
    )

    max_length = model2maxlen[model_name]
    if args.e:
        datasets = [
            "qasper",
            "multifieldqa_en",
            "hotpotqa",
            "2wikimqa",
            "gov_report",
            "multi_news",
            "trec",
            "triviaqa",
            "samsum",
            "passage_count",
            "passage_retrieval_en",
            "lcc",
            "repobench-p",
        ]
    else:
        datasets = [args.task]
    # we design specific prompt format and max generation length for each task, feel free to modify them to optimize model output
    dataset2prompt = json.load(open("{your_path}/evaluation/LongBench/config/dataset2prompt.json", "r"))
    dataset2maxlen = json.load(open("{your_path}/evaluation/LongBench/config/dataset2maxlen.json", "r"))
    # predict on each dataset
    if not os.path.exists("pred"):
        os.makedirs("pred")
    if not os.path.exists("pred_e"):
        os.makedirs("pred_e")
    for dataset in datasets:
        if args.e:
            data = load_dataset("THUDM/LongBench", f"{dataset}_e", split="test")
            if not os.path.exists(f"pred_e/{model_name}"):
                os.makedirs(f"pred_e/{model_name}")
            out_path = f"pred_e/{model_name}/{dataset}.jsonl"
            if args.quest:
                semantic_suffix = "-semantic" if getattr(args, 'semantic_paging', False) else ""
                #chunk_suffix = f"-chunk{getattr(args, 'chunk_size', 16)}" if getattr(args, 'semantic_paging', False) else ""
                chunk_suffix = f"-chunk{getattr(args, 'chunk_size', 16)}"

                out_path = f"pred_e/{model_name}/{dataset}-{args.token_budget}{semantic_suffix}{chunk_suffix}.jsonl"
            else:
                out_path = f"pred_e/{model_name}/{dataset}-full.jsonl"
        else:
            # data = load_dataset("THUDM/LongBench", dataset, split="test")

            data = load_dataset( 
                "json",
                data_files=f"{your_path}/.cache/huggingface/hub/datasets--THUDM--LongBench/snapshots/5e628be450b7e67fb7ae6e201bd6d8f7056f7672/data/{dataset}.jsonl", 
                split="train"  
            )

            if question_start == None:
                question_start =0
            if question_end==None:
                question_end = len(data)
              
            # out_path = f"pred/{model_name}/{dataset}-{args.token_budget_rate}_{args.method}_{args.chunk_size}_start{question_start}_end{question_end}_0.3_0.7_store{args.kvcache_storein}_calculate{args.kvcache_calculatein}.jsonl"
            out_path = (
                f"pred/{model_name}/{dataset}-"
                f"{args.token_budget_rate}_{args.method}_"
                f"{'preload_' if args.preload else ''}"
                f"chunksize{args.chunk_size}_start{question_start}_end{question_end}"
                f"shortINPUTID_sink_local_ablation2"
                f"_0.3_0.7_store{args.kvcache_storein}_calculate{args.kvcache_calculatein}.jsonl"
            )

            dir_path = os.path.dirname(out_path)
            if not os.path.exists(dir_path):
                os.makedirs(dir_path)

        print_green(f"output path is: {out_path}")
        prompt_format = dataset2prompt[dataset]
        max_gen = dataset2maxlen[dataset]

        data = data.select(range(question_start, question_end))

        preds = get_pred(
            args,
            model,
            tokenizer,
            data,
            max_length,
            max_gen,
            prompt_format,
            dataset,
            device,
            model_name,
        )

        # exit(0)
        with open(out_path, "w", encoding="utf-8") as f:
            for pred in preds:
                json.dump(pred, f, ensure_ascii=False)
                f.write("\n")


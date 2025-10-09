import os
from datasets import load_dataset
import torch
import json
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

import json
import numpy as np
from pathlib import Path

import sys
import os
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)


import sentkvcompress_sparseattn_speed_gpucpu_sink_local
import sentkvcompress_sparseattn_origin

from transformers import MistralConfig,LlamaConfig

from evaluation.llama_kvcahce_storein_test_peakgpu import enable_tuple_kv_cache_for_llama 
from evaluation.mistral_kvcache_storein import enable_tuple_kv_cache_for_mistral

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
    parser.add_argument("--random_num", type=int,default=2)
    parser.add_argument("--bsz", type=int,default=1)
    parser.add_argument("--prefill_length", type=int,required=True)
    parser.add_argument("--decode_length", type=int,required=True)

    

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


def load_model_and_tokenizer(args,path, model_name, device):
    if 'llama' in model_name.lower() or 'longchat' in model_name.lower():
        enable_tuple_kv_cache_for_llama(args.kvcache_storein)
    if 'mistral' in model_name.lower():
        enable_tuple_kv_cache_for_mistral(args.kvcache_storein)

    if args.prefill_length + args.decode_length>130000 :

        config = LlamaConfig.from_pretrained(path)
        config.max_position_embeddings = 130000  
        config.max_sequence_length = 130000  
        
        tokenizer = AutoTokenizer.from_pretrained(
            path,
            trust_remote_code=True,
            local_files_only=True    
        )

        model = AutoModelForCausalLM.from_pretrained(
            path,
            trust_remote_code=True,
            config=config,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            local_files_only=True   
        )

    else:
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

def get_pred_measure_speed(
    args,
    model,
    tokenizer,
    prefill_length,
    decode_length,
    max_length, 
    device,
    model_name,
):
    

    data = load_dataset( 
                "json",
                data_files=f"{your_path}/.cache/huggingface/hub/datasets--THUDM--LongBench/snapshots/5e628be450b7e67fb7ae6e201bd6d8f7056f7672/data/triviaqa.jsonl", 
                split="train"  
            )
    json_obj = data[0]
    prompt_format = "You are given a story, which can be either a novel or a movie script, and a question. Answer the question asconcisely as you can, using a single phrase if possible. Do not provide any explanation.\n\nStory: {context}\n\nNow, answer the question based on the story asconcisely as you can, using a single phrase if possible. Do not provide any explanation.\n\nQuestion: {input}\n\nAnswer:"
    prompt = prompt_format.format(**json_obj)

    print_green("warm up running...")

    bsz=args.bsz
    out_path = (
                f"pred/{model_name}/"
                f"time_{args.method}_"
                f"{'preload_' if args.preload else ''}"
                f"sink_local_bsz{bsz}_"
                f"realtext.json"
            )
    json_path = Path(out_path)

    print_green(f"jsonpath{out_path}")


    for index in tqdm(range(args.random_num)): 
        
        decode_latency=[]
        prefill_latency=[]
        e2e_latency=[]
        method_latency=[]

        torch.cuda.synchronize()
        e2e_timebegin = time.perf_counter()

        input_ids = tokenizer(
            prompt,
            truncation=False,
            return_tensors="pt"
        ).input_ids.to("cuda") 

        print_green(input_ids.shape)

        while input_ids.shape[-1] < prefill_length:
            input_ids = torch.cat([input_ids,input_ids],dim=-1)

        half = int(prefill_length / 2)
        input_ids = torch.cat([input_ids[:,:half], input_ids[:,-half:]],dim=-1)  

        input_ids = input_ids.repeat(bsz,1)
        
        print_green(input_ids.shape)

        context_length = input_ids.shape[-1]
        args.token_budget = int(args.token_budget_rate * context_length)
        print_green(f"args.token_budget: {args.token_budget}")

        if args.method=="quest":
            print_green(f"  use quest attention")
            sentkvcompress_sparseattn_origin.set_layer_id(32)

            sentkvcompress_sparseattn_origin.enable_quest_attention_eval(model,args)
        elif args.method=="semantic":
            print_green(f"  use semantic attention")
            quest_attention_se_only_sparseattn_fast_gpucpu_sink_local_fast.set_layer_id(32)

            quest_attention_se_only_sparseattn_fast_gpucpu_sink_local_fast._sparse_attention_forward.semantic_input_ids = input_ids # 传入的是2D tensor
            quest_attention_se_only_sparseattn_fast_gpucpu_sink_local_fast.semantic_heavy_hitter_mask_fast._current_chunks_cache_t=None
            quest_attention_se_only_sparseattn_fast_gpucpu_sink_local_fast.enable_quest_attention_eval(model, args)
              
        elif args.method=="full":
            print_green(f"  use full attention")
            assert args.token_budget_rate >= 1.0, "use FULL attention时，token_budget_rate should >= 1.0"
            args.token_budget = context_length
        

        with torch.no_grad():

            output = model(
                input_ids=input_ids,
                past_key_values=None,
                use_cache=True,
            )

            past_key_values_cpu = output.past_key_values

            pred_token_idx = output.logits[:, -1, :].argmax(dim=-1).unsqueeze(-1)

            torch.cuda.synchronize()
            te_prefill = time.perf_counter()

            prefill_latency.append(te_prefill-e2e_timebegin)
            
            for _ in range(decode_length):
                torch.cuda.synchronize()
                tb_decode = time.perf_counter()

                outputs = model(
                    input_ids=pred_token_idx,
                    past_key_values=past_key_values_cpu,
                    use_cache=True,
                )

                past_key_values_cpu = outputs.past_key_values
                pred_token_idx = outputs.logits[:, -1, :].argmax(dim=-1).unsqueeze(-1)

                torch.cuda.synchronize()
                te_decode = time.perf_counter()
                decode_latency.append(te_decode - tb_decode) 
          

        torch.cuda.synchronize()
        e2e_timeend = time.perf_counter()

        e2e_latency.append(e2e_timeend-e2e_timebegin)

        if json_path.exists():
            with json_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
        else:
            data = {}

        key = f"prefill_length:{prefill_length}decode_length:{decode_length}"

        
        def mean(my_list):
            if len(my_list) <= 5:
                sorted_list = sorted(my_list)
                filtered_list = sorted_list[:-1]  
            else:
                sorted_list = sorted(my_list)  
                lower_percentile = np.percentile(sorted_list, 10)  
                upper_percentile = np.percentile(sorted_list, 65)  
                filtered_list = [x for x in sorted_list if lower_percentile <= x <= upper_percentile]

            return np.mean(filtered_list)

        if key not in data:
            value = {
                "e2e": e2e_latency,
                "prefill": prefill_latency,
                "decode": decode_latency,
            }

            data[key] = value

            with json_path.open("w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        else:
            oldvalue=data[key]
            oldvalue["e2e"]+=e2e_latency
            oldvalue["prefill"]+=prefill_latency
            oldvalue["decode"]+=decode_latency

            oldvalue["avg"]=[ mean(oldvalue["e2e"]) , mean(oldvalue["prefill"]) , mean(oldvalue["decode"])]

            data[key]=oldvalue

            with json_path.open("w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)

            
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

    model2path = json.load(open("config/model2path.json", "r"))
    model2maxlen = json.load(open("config/model2maxlen.json", "r"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_name = args.model
    # define your model
    model, tokenizer = load_model_and_tokenizer(
        args,model2path[model_name], model_name, device
    )
    max_length = model2maxlen[model_name]


    get_pred_measure_speed(
        args,
        model,
        tokenizer,
        args.prefill_length,
        args.decode_length,
        max_length,
        device,
        model_name,
    )

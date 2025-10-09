from transformers import AutoTokenizer
from datasets import load_dataset
import json
import torch
from tqdm import tqdm

from collections import defaultdict

# path = "/root/liujun/Mistral-7B-Instruct-v0.2/"
path="{your_path}/deepseek_r1_distill_llama8B/"
tokenizer = AutoTokenizer.from_pretrained(
        path,
        trust_remote_code=True,
        local_files_only=True   
    )



device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

datasets=["hotpotqa","2wikimqa","gov_report","multi_news","triviaqa","narrativeqa","qasper"]

dataset2prompt = json.load(open("{your_path}/LongBench/config/dataset2prompt.json", "r"))

dic = defaultdict(int)   

for dataset in datasets:
    data = load_dataset( 
                    "json",
                    data_files=f"/{your_path}/huggingface/hub/datasets--THUDM--LongBench/snapshots/5e628be450b7e67fb7ae6e201bd6d8f7056f7672/data/{dataset}.jsonl", 
                    split="train"  
                )

    



    prompt_format = dataset2prompt[dataset]
    

    data = data.select(range(0, 50))

    for json_obj in data:

        prompt = prompt_format.format(**json_obj)
        # truncate to fit max_length (we suggest truncate in the middle, since the left and right side may contain crucial instructions)
        tokenized_prompt = tokenizer(
            prompt, truncation=False, return_tensors="pt"
        ).input_ids[0]
        for i in range(len(tokenized_prompt)):
            dic[int(tokenized_prompt[i])]+=1
        

d_sorted = dict(sorted(dic.items()))   
for k, v in d_sorted.items():
    print(k,tokenizer.decode([k], skip_special_tokens=False) ,v)

print("\n\n\n\n\n\n----------------"*10)

d_sorted = dict(sorted(dic.items(), key=lambda item: item[1], reverse=True)) 

for k, v in d_sorted.items():
    print(k,tokenizer.decode([k], skip_special_tokens=False) ,v)



char_list=['.',
           '?','!',
           '\n',
           ':',';',
           ',',
           '(',')','[',']',"'",'"']
weight_list=[1.0,
          0.9,0.9,
          0.8,
          0.7,0.7,
          0.6,
          0.5,0.5,0.5,0.5,0.5,0.5]

print(char_list)
print(weight_list)
assert len(char_list)==len(weight_list),f"len{len(char_list)}len{len(weight_list)}"
def check_string(s: str) -> bool:
    return all(char in char_list for char in s)


def get_max_weight(s: str) -> float:

    max_weight = -float('inf')
    

    for char in s:
        if char in char_list:
 
            idx = char_list.index(char)

            max_weight = max(max_weight, weight_list[idx])
        else:
 
            raise ValueError("-1")
    
    return max_weight

ans={}
id2char={}
for k, v in d_sorted.items():
    if v<100:
        continue

    char=tokenizer.decode([k], skip_special_tokens=False)
    if check_string(char)==False :
        continue

    
    weight=get_max_weight(char)
    ans[k]=weight
    id2char[k]=char

print(ans)
print(id2char)

ans_key = '{' + ', '.join(map(str, ans.keys())) + '}'

print(ans_key)

cd evaluation/LongBench/ablation

# model="Meta-Llama-3.1-8B-Instruct"
# model="longchat-v1.5-7b-32k"
model="Mistral-7B-Instruct-v0.2"


for task in "2wikimqa" "qasper" #  "hotpotqa"  "gov_report" "multi_news" 
do

    for token_budget_rate in 0.1
    do
        CUDA_VISIBLE_DEVICES=2 python pred_gpucpu_shortinputids_sink_local_ablation1.py --model $model --task $task --chunk_size 14 --method "semantic" --token_budget_rate $token_budget_rate 
        CUDA_VISIBLE_DEVICES=2 python -u eval_ablation.py --model $model
    done
done

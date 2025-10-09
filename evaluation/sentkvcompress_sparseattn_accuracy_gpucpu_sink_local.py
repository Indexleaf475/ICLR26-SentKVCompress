# GPU version for only fetch important kv 
#
import math
import numpy as np
from typing import Optional, Tuple, Union

import torch
from torch import nn
import torch.utils.checkpoint
import torch.nn.functional as F
from torch.cuda.amp import autocast
import time
import types

from transformers.models.llama.modeling_llama import (
    LlamaAttention,
    apply_rotary_pos_emb,
    repeat_kv,
)

from transformers.cache_utils import DynamicCache

from transformers.models.mistral.modeling_mistral import MistralAttention

model_name="mistral"
if model_name == "longchat":
    SEMANTIC_BOUNDARY_TOKENS = {
        29889,  #  .
        29973,  #  ?
        29991,  #  !
        29892,  #  ,
        2056,   #  ;
        584,    #  :
        13,     #  \n
        539,    #  "
        29915,  #  '
        29898,  #  (
        29897,  #  )
        518,    #  [
        518,    #  ]
    }

    SEMANTIC_BOUNDARY_WEIGHTS = {
        29889: 1.0,  # .
        29973: 0.9,  # ?
        29991: 0.9,  # !  
        13: 0.8,     # \n
        29892: 0.6,  # ,
        2056: 0.7,   # ;
        584: 0.7,    # :
    }
elif model_name=="mistral":
    SEMANTIC_BOUNDARY_TOKENS = {
        28723,  # 28723 . 136455
        611,    # 611 ." 3073
        609,    # 609 ). 2899
        2586,   # 2586 ". 1320
        842,    # 842 . 1062
        1101,   # 1101 ... 969
        3850,   # 3850 ... 474

        28804,  # 28804 ? 7093
        1110,   # 1110 ?" 808

        28808,  # 28808 ! 2944
        2781,    # 2781 !" 474

        28725,  # 28725 , 151287
        557,    # 557 ), 3945
        862,    # 862 ," 2041
        1200,   # 1200 , 1493
        548,    # 548 ", 1203

        28745,   # 28745 ; 8673
        344,      # 344 ); 243
        2753,     # 2753 ; 74

        28747,  # 28747 : 14130
        6210,   # 6210 :: 239
        12813,  # 12813 .: 213
        714,    # 714 : 186

        13,     #  \n <0x0A>

        28739,    # 28739 " 7375
        345,      # 345 " 10616
        611,      # 611 ." 3073
        862,      # 862 ," 2041
        2586,     # 2586 ". 1320
        548,      # 548 ", 1203
        1110,     # 1110 ?" 808
        2781,     # 2781 !" 474
        4734,     # 4734 (" 181
        1243,     # 1243 ") 166

        28742,  # 28742 ' 26372
        464,    # 464 ' 1480
        1815,   # 1815 .' 173

        28732,  # 28732 ( 1655
        325,    # 325 ( 21989

        28731,  # 28731 ) 14509
        1143,   # 1143 ) 277

        28792,    #  [
        733,      #  [
        
        28793,    #  ]
        1181,     #  ]
    }

    SEMANTIC_BOUNDARY_WEIGHTS = {
        28723:1.0,  # 28723 . 136455
        611:1.0,   # 611 ." 3073
        609:1.0,  # 609 ). 2899
        2586:1.0,  # 2586 ". 1320
        842:1.0,  # 842 . 1062
        1101:1.0,  # 1101 ... 969
        3850:1.0,  # 3850 ... 474


        28804:0.9,  # 28804 ? 7093
        1110:0.9,   # 1110 ?" 808

        28808: 0.9,  # 28808 ! 2944
        2781: 0.9,    # 2781 !" 474 

        13: 0.8,     # \n

        28725:0.6,  # 28725 , 151287
        557:0.6,    # 557 ), 3945
        862:0.6,    # 862 ," 2041
        1200:0.6,   # 1200 , 1493
        548:0.6,    # 548 ", 1203

        28745: 0.7,   # 28745 ; 8673
        344: 0.7,    # 344 ); 243
        2753: 0.7,    # 2753 ; 74
        
        28747: 0.7,  # 28747 : 14130
        6210: 0.7,    # 6210 :: 239
        12813: 0.7,  # 12813 .: 213
        714: 0.7,    # 714 : 186
    }

@torch.no_grad()
def _window_boundary_mask_tokens(win_tokens: torch.Tensor, device: torch.device) -> torch.Tensor:
    """
    Same as：for token_id in SEMANTIC_BOUNDARY_TOKENS: mask |= (win_tokens == token_id)
    win_tokens: [W] = input_ids[0, s:e]
    Return: [W] bool
    """
    if not SEMANTIC_BOUNDARY_TOKENS:
        return torch.zeros_like(win_tokens, dtype=torch.bool)
    boundary_ids = torch.tensor(sorted(set(SEMANTIC_BOUNDARY_TOKENS)), dtype=torch.long, device=device)
    return torch.isin(win_tokens, boundary_ids)

@torch.no_grad()
def _semantic_weight_for_tokens(boundary_tokens: torch.Tensor, device: torch.device) -> torch.Tensor:
    """
    boundary_tokens: [K] ∈ 语义边界集合的 token ids
    Return: [K] float32 权重（默认 0.5）
    """
    if boundary_tokens.numel() == 0:
        return torch.empty((0,), dtype=torch.float32, device=device)
    w = torch.full((boundary_tokens.numel(),), 0.5, dtype=torch.float32, device=device)
    if SEMANTIC_BOUNDARY_WEIGHTS:
        keys = torch.tensor(list(SEMANTIC_BOUNDARY_WEIGHTS.keys()), dtype=torch.long, device=device)
        vals = torch.tensor(list(SEMANTIC_BOUNDARY_WEIGHTS.values()), dtype=torch.float32, device=device)
        for i in range(keys.numel()):
            w = torch.where(boundary_tokens == keys[i], vals[i], w)
    return w

@torch.no_grad()
def create_semantic_chunks_t(seq_length: int,
                           base_chunk_size: int = 12,
                           input_ids: Optional[torch.Tensor] = None,
                           calculate_device: Optional[torch.device] = None,
                           max_deviation: int = 8
                           ) -> torch.Tensor:
    """
    [Rewrite] retrun [N,2] LongTensor
    """
    device = calculate_device
    

    
    est = int(seq_length // max(1, base_chunk_size-max_deviation-1)) + 4
    buf = torch.empty((est, 2), dtype=torch.long, device=device)
    n   = 0
    cur = 0


    while cur < seq_length:
        if n>est:
            raise RuntimeError(f"create_semantic_chunks: n={n} > est={est}, seq_length={seq_length}, base_chunk_size={base_chunk_size}, max_deviation={max_deviation}")
        ideal_end = min(cur + base_chunk_size, seq_length)
        if ideal_end >= seq_length:
            buf[n, 0], buf[n, 1] = cur, seq_length; n += 1
            break

        s = max(ideal_end - max_deviation, cur + 1)
        e = min(ideal_end + max_deviation, seq_length)
        if s >= e:
            buf[n, 0], buf[n, 1] = cur, ideal_end; n += 1
            cur = ideal_end
            continue

        win_tokens = input_ids[0, s:e]                               # [W]
        mask = _window_boundary_mask_tokens(win_tokens, device)      # [W] bool

        if not mask.any():
            buf[n, 0], buf[n, 1] = cur, ideal_end; n += 1
            cur = ideal_end
            continue

        idx_rel = mask.nonzero(as_tuple=True)[0]                     # [K] 
        cand    = s + idx_rel + 1                                    # [K] 
        sem     = _semantic_weight_for_tokens(win_tokens[idx_rel], device)  # [K]

        dist  = 1.0 - (cand - ideal_end).abs().to(torch.float32) / float(max_deviation)
        score = 0.3 * dist + 0.7 * sem
        best  = cand[score.argmax()]                                

        buf[n, 0], buf[n, 1] = cur, best; n += 1
        cur = int(best.item())

        if n == buf.size(0):  
            new = torch.empty((buf.size(0) * 2, 2), dtype=torch.long, device=device)
            new[:n] = buf; buf = new

    semantic_heavy_hitter_mask_fast._current_chunks_cache_t=buf[:n]  
    return buf[:n]

@torch.no_grad()
def update_semantic_chunks_t(seq_length: int,
                           base_chunk_size: int = 12,
                           input_ids: Optional[torch.Tensor] = None, 
                           calculate_device: Optional[torch.device] = None,
                           max_deviation: int = 8
                           ) -> torch.Tensor:

    device = calculate_device

    chunks_prev = semantic_heavy_hitter_mask_fast._current_chunks_cache_t

    if not isinstance(chunks_prev, torch.Tensor):
        chunks_prev = torch.as_tensor(chunks_prev, dtype=torch.long, device=device)
    else:
        chunks_prev = chunks_prev.to(device)

    assert chunks_prev.ndim == 2 and chunks_prev.size(1) == 2, "cached chunks must be [N,2]"
    start_pos, end_pos = int(chunks_prev[-1, 0].item()), int(chunks_prev[-1, 1].item())
    assert end_pos + 1 == seq_length, f"semantic_chunks' last end_pos+1={end_pos+1} should be same as seq_length={seq_length}"

    K = min(5, chunks_prev.size(0))
    chunks = chunks_prev[:-K] if K > 0 else chunks_prev
    cur = int(chunks[-1, 1].item()) if chunks.numel() > 0 else 0

    added = []
    while cur < seq_length:
        ideal_end = min(cur + base_chunk_size, seq_length)
        if ideal_end >= seq_length:
            added.append((cur, seq_length)); break

        s = max(cur + base_chunk_size - max_deviation, cur + 1)
        e = min(ideal_end + max_deviation, seq_length)
        if s >= e:
            added.append((cur, ideal_end)); cur = ideal_end
            continue

        win_tokens = input_ids[0, s:e]
        mask = _window_boundary_mask_tokens(win_tokens, device)
        if not mask.any():
            added.append((cur, ideal_end)); cur = ideal_end
            continue

        idx_rel = mask.nonzero(as_tuple=True)[0]
        cand    = s + idx_rel + 1
        sem     = _semantic_weight_for_tokens(win_tokens[idx_rel], device)

        dist  = 1.0 - (cand - ideal_end).abs().to(torch.float32) / float(max_deviation)
        score = 0.3 * dist + 0.7 * sem
        best  = int(cand[score.argmax()].item())

        added.append((cur, best)); cur = best

    new_chunks_num=len(added)
    assert chunks_prev[-K][0] == added[0][0] and chunks_prev[-1,1]+1 == added[-1][1], f
    
    if added:
        added_t = torch.tensor(added, dtype=torch.long, device=device)
        chunks  = torch.cat([chunks, added_t], dim=0)


    semantic_heavy_hitter_mask_fast._current_chunks_cache_t=chunks  
    semantic_heavy_hitter_mask_fast._new_chunks_num=new_chunks_num  
    semantic_heavy_hitter_mask_fast._old_chunks_num=K  
    return chunks


@torch.no_grad()
def semantic_heavy_hitter_mask_fast(
    semantic_chunks_t,
    attn_weights_shape,            # [B, H, Q, S]
    device,
    token_budget: int,
    compressed_semantic_attention: torch.Tensor = None,  # [B, H, Q, N= #chunks ]
):
    assert semantic_chunks_t is not None, "semantic_chunks should not be None"
    B, H, Q, S = attn_weights_shape
    
    
    starts_t, ends_t = semantic_chunks_t.unbind(dim=1)  

    chunk_imptc_values = compressed_semantic_attention
    diff = torch.zeros((B, H, Q, S + 1), device=device, dtype=chunk_imptc_values.dtype)
    starts_t = starts_t.view(1, 1, 1, -1).expand(B, H, -1, -1)
    ends_t = ends_t.view(1, 1, 1, -1).expand(B, H, -1, -1)
    assert starts_t.shape[-1] == chunk_imptc_values.shape[-1]

    diff.scatter_add_(-1, starts_t, chunk_imptc_values)
    diff.scatter_add_(-1, ends_t,  -chunk_imptc_values) # [1, 32, 1, 13602]

 
    # mask = diff.cumsum(-1)[..., :S] > 0       # [B,H,Q,S]，bool
    token_imptc_values = diff.cumsum(-1)[..., :S] # [B, H, Q, S], fp

    assert token_imptc_values.shape[-1] >= token_budget
    # _, topk_token_idxs = token_imptc_values.topk(k = int(token_budget), dim = -1) # [B,H,Q,token_budget] 

    sik =min(token_budget,16)

    fixed_token_idxs = torch.arange(sik).expand(B, H, Q, sik).to(device)

    _, topk_token_idxs_from_remaining = token_imptc_values[:,:,:,16:].topk(k=int(token_budget-sik), dim=-1)
    # 
    topk_token_idxs_from_remaining+=sik

    topk_token_idxs = torch.cat([fixed_token_idxs, topk_token_idxs_from_remaining], dim=-1)

    return topk_token_idxs

def _sparse_attention_forward(
    self,
    hidden_states: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_value: Optional[Tuple[torch.Tensor]] = None,
    output_attentions: bool = False,
    use_cache: bool = False,
    **kwargs,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
    bsz, q_len, _ = hidden_states.size()

    if q_len > 1 or self.layer_id < 2:

        return self.flash_forward(
            hidden_states,
            attention_mask,
            position_ids,
            past_key_value,
            output_attentions,
            use_cache,
            **kwargs,
        )
    query_states = (
        self.q_proj(hidden_states)
        .view(bsz, q_len, self.num_heads, self.head_dim)
        .transpose(1, 2)
    )
    key_states = (
        self.k_proj(hidden_states)
        .view(bsz, q_len, self.num_key_value_heads, self.head_dim)
        .transpose(1, 2)
    )
    value_states = (
        self.v_proj(hidden_states)
        .view(bsz, q_len, self.num_key_value_heads, self.head_dim)
        .transpose(1, 2)
    )
    
    # New cache format
    if isinstance(past_key_value, DynamicCache):
        kv_seq_len = past_key_value.get_seq_length()
    # Legacy cache format
    else:
        kv_seq_len = key_states.shape[-2]
        if past_key_value is not None:
            assert isinstance(past_key_value, tuple)
            kv_seq_len += past_key_value[0].shape[-2]
    
    cos, sin = self.rotary_emb(value_states, position_ids.to(value_states.device))

    query_states, key_states = apply_rotary_pos_emb(
        query_states, key_states, cos, sin, position_ids
    )

    store_device=torch.device(_sparse_attention_forward.kvcache_storein) 
    calculate_device=torch.device(_sparse_attention_forward.kvcache_calculatein) 

    query_states=query_states.to(calculate_device) # [bsz, num_heads, 1, head_dim]

    # New cache format
    if isinstance(past_key_value, DynamicCache):
        if use_cache:
            assert past_key_value.device == store_device ,(f"past kv should in {store_device.type}上")
            key_states, value_states = past_key_value.update(key_states, value_states, layer_idx=self.layer_idx)
    # Legacy cache format
    else:
        if past_key_value is not None:
            assert store_device.type in past_key_value[0].device.type and store_device.type in past_key_value[1].device.type,(f"past kv should in {store_device.type}上") # "cuda" in "cuda:0"
            
            key_states_store = key_states.to(store_device)
            value_states_store = value_states.to(store_device)

            key_states_store = torch.cat([past_key_value[0], key_states_store], dim=2) # [bsz,head,seq_len]
            value_states_store = torch.cat([past_key_value[1], value_states_store], dim=2)

        past_key_value = (key_states_store, value_states_store) if use_cache else None # update past_kv_cache in cpu
    
    key_states_store = repeat_kv(key_states_store, self.num_key_value_groups)
    value_states_store = repeat_kv(value_states_store, self.num_key_value_groups)
   


    bsz,num_kv_heads,seq_length,head_dim = key_states_store.shape

    semantic_input_ids = _sparse_attention_forward.semantic_input_ids 

    prompt_len=semantic_input_ids.shape[-1] # [1,input_ids]


    if self.layer_id>2:
        semantic_chunks_t = semantic_heavy_hitter_mask_fast._current_chunks_cache_t
    else :
        if semantic_heavy_hitter_mask_fast._current_chunks_cache_t==None:
            semantic_chunks_t = create_semantic_chunks_t(prompt_len, self.chunk_size, semantic_input_ids, calculate_device)
        elif semantic_heavy_hitter_mask_fast._current_chunks_cache_t[-1][-1]==prompt_len:
            semantic_chunks_t = semantic_heavy_hitter_mask_fast._current_chunks_cache_t 
        else:
            raise ValueError("layer_id=2 will not be reuse")

    assert  semantic_chunks_t[-1][-1]==prompt_len, f"last chunk's end={semantic_chunks_t[-1][1]} should same as prompt_lenh={prompt_len}"

    key_states_local=key_states_store[:, :, prompt_len:, :].to(calculate_device)
    value_states_local=value_states_store[:, :, prompt_len:, :].to(calculate_device)

    if self.__maxmin_key==None:
        print(f"layer {self.layer_id} 的 __maxmin_key==None")
        # max_key: [B=1, H=32, S=13000+, D=128]
        
        key_states_prompt = key_states_store[ :, :, :prompt_len, :].to(calculate_device) # [bsz, num_kv_head,seq_length,head_dim]
        # value_states = repeat_kv(value_states_store.to(calculate_device), self.num_key_value_groups)
        
        Bsz, Head_query, Seq_len, Dim_head = key_states_prompt.shape
        num_chunks = semantic_chunks_t.shape[0]

        starts=semantic_chunks_t[:, 0]  # [N] long
        ends=semantic_chunks_t[:, 1]    # [N] long

        pos    = torch.arange(Seq_len, device=calculate_device)            # [S]
        seg_ids_t = torch.bucketize(pos, ends, right=True)           # [S] long

        seg_ids_ = seg_ids_t.view(1, 1, Seq_len, 1).expand(Bsz, Head_query, Seq_len, Dim_head)  # [B,H,S,D]
        
        out = torch.empty((Bsz, Head_query, num_chunks, 2, Dim_head),
                device=calculate_device, dtype=key_states_prompt.dtype)
  
        out[..., 0, :].fill_(torch.finfo(key_states_prompt.dtype).min)

        out[..., 1, :].fill_(torch.finfo(key_states_prompt.dtype).max)

        out[..., 0, :].scatter_reduce_(dim=2, index=seg_ids_, src=key_states_prompt,
                                    reduce='amax', include_self=False)
 
        out[..., 1, :].scatter_reduce_(dim=2, index=seg_ids_, src=key_states_prompt,
                                    reduce='amin', include_self=False)

        indices = torch.empty(query_states.shape, dtype=torch.long, device=calculate_device)
        indices.copy_(query_states < 0)    
        indices = indices.unsqueeze(2).expand(-1,-1,num_chunks,-1,-1) # [B,H,num_chunks, 1,128]

        self.__maxmin_key=out 

        atten_weight_for_selection = torch.matmul(
            query_states.float(), # [bsz, num_heads, 1, 128]
            out.float().gather(3,indices).squeeze(3).transpose(2, 3), # [bsz, num_heads, 128, num_semantic_chunks]
        ) # [bsz, num_heads, 1, num_semantic_chunks]
    else:
        print(f"layer {self.layer_id}  __maxmin_key!=None")
        out = self.__maxmin_key

        num_chunks = semantic_chunks_t.shape[0]
        indices = torch.empty(query_states.shape, dtype=torch.long, device=calculate_device)
        indices.copy_(query_states < 0)    
        indices = indices.unsqueeze(2).expand(-1,-1,num_chunks,-1,-1) # [B,H,num_chunks, 1,128]

        atten_weight_for_selection = torch.matmul(
            query_states.float(), # [bsz, num_heads, 1, 128]
            out.float().gather(3,indices).squeeze(3).transpose(2, 3), 
        ) # [bsz, num_heads, 1, num_semantic_chunks]
        
    token_budget = min(prompt_len, self.token_budget)
    topk_token_budget = int(token_budget)
    # print("topk_token_budget",topk_token_budget) # topk_token_budget 1314
    if token_budget > 0:
        # topk_token_idxs: [B, H, q_len=1, token_budget]--> [B, H, token_budget]
        topk_token_idxs = semantic_heavy_hitter_mask_fast(
            semantic_chunks_t,
            (bsz, self.num_heads, q_len, prompt_len),
            calculate_device,
            topk_token_budget,
            atten_weight_for_selection,
        ).permute(0, 1, 3, 2).view(bsz, self.num_heads, -1)
    else:
        raise ValueError("token budget = 0")

    topk_token_idxs_store = (topk_token_idxs).to(store_device) # [bsz, num_head, topk_token_budget]

    assert topk_token_idxs_store.shape == (bsz, self.num_heads, topk_token_budget), f"topk_token_idxs_store.shape={topk_token_idxs_store.shape}, should be {(bsz, self.num_heads, topk_token_budget)}"
    
    if _sparse_attention_forward.preload == False or self._last_topk_token_idxs is None:
        
        def choose_topk_tokens_optimized(tensor, topk_token_idxs):
            # tensor shape is [B, H, S, D], topk_token_idxs shape is [B, H, topk_token_budget]
            B, H, S, D = tensor.shape
            # Expand `topk_token_idxs` to match the shape of `tensor` and directly index the elements.
            topk_token_idxs_expanded = topk_token_idxs.unsqueeze(-1).expand(-1, -1, -1, D)  # [B, H, topk_token_budget, D]
            
            selected_tokens = torch.gather(tensor, dim=2, index=topk_token_idxs_expanded)  # [B, H, topk_token_budget, D]
            
            return selected_tokens

        selected_key_states = choose_topk_tokens_optimized(key_states_store, topk_token_idxs_store).to(calculate_device)   
        selected_value_states = choose_topk_tokens_optimized(value_states_store, topk_token_idxs_store).to(calculate_device)

        if _sparse_attention_forward.preload == True:
            self._last_topk_token_idxs=topk_token_idxs
            self._last_selected_key_states=selected_key_states
            self._last_selected_value_states=selected_value_states
    
    else:
        assert store_device.type=="cpu", "store device is cpu"

        
        @torch.no_grad()
        def refresh_gather_from_cached_cpu_bank_optimized2(
            bank_cpu_K: torch.Tensor,   # [1, H, T, D] CPU
            bank_cpu_V: torch.Tensor,   # [1, H, T, D] CPU
            A_idx: torch.Tensor,      # [1, H, K] GPU，
            data_A_K: torch.Tensor,     # [1, H, K, D] GPU
            data_A_V: torch.Tensor,     # [1, H, K, D] GPU
            B_idx: torch.Tensor,      # [1, H, K] GPU
            store_dev
        ):
            """
            Return：
                dataB: [1, H, K, D] 
            """
            assert bank_cpu_K.shape[0] == 1 and A_idx.shape[0] == 1 and data_A_K.shape[0] == 1

            bank_K = bank_cpu_K[0]  # [H, T, D] on CPU
            bank_V = bank_cpu_V[0]  # [H, T, D] on CPU
            Aidx = A_idx[0]     # [H, K] on GPU
            Bidx = B_idx[0]     # [H, K] on GPU
            dataA_K = data_A_K[0]   # [H, K, D] on GPU
            dataA_V = data_A_V[0]   # [H, K, D] on GPU

            H, K = Aidx.shape
            D = bank_K.shape[-1]
    

            A_sorted, perm_sorted2orig = torch.sort(Aidx, dim=-1)

            in_A = torch.stack([torch.isin(Bidx[i], Aidx[i]) for i in range(H)])

            # True number
            true_counts = in_A.sum(dim=1)  # [H] 
            min_true_count = true_counts.min()


            for i in range(H):
                true_indices = in_A[i].nonzero(as_tuple=True)[0]
                in_A[i] = in_A[i].scatter(0, true_indices[min_true_count:], False)

            out_A = ~in_A # [H,K]

            old_idx= Bidx[in_A].view(H,min_true_count)   
            new_idx= Bidx[out_A].view(H,-1) 
            new_idx_store=new_idx.to(store_dev) 

            old_idx_positions_in_A = torch.stack([ perm_sorted2orig[i][torch.searchsorted(A_sorted[i], old_idx[i], right=False)] for i in range(H)]) 
            old_data_K=torch.gather(dataA_K,1,old_idx_positions_in_A.unsqueeze(-1).expand(-1,-1,D))
            old_data_V=torch.gather(dataA_V,1,old_idx_positions_in_A.unsqueeze(-1).expand(-1,-1,D))

            new_data_K=torch.gather(bank_K,1,new_idx_store.unsqueeze(-1).expand(-1,-1,D)).to("cuda")
            new_data_V=torch.gather(bank_V,1,new_idx_store.unsqueeze(-1).expand(-1,-1,D)).to("cuda")

            data_K=torch.cat([old_data_K,new_data_K],dim=1).unsqueeze(0)
            data_V=torch.cat([old_data_V,new_data_V],dim=1).unsqueeze(0)

            idx=torch.cat([old_idx,new_idx],dim=1).unsqueeze(0)

            return data_K,data_V,idx


            
        selected_key_states,selected_value_states,topk_token_idxs =refresh_gather_from_cached_cpu_bank_optimized2(
            key_states_store,
            value_states_store,
            self._last_topk_token_idxs,
            self._last_selected_key_states,
            self._last_selected_value_states,
            topk_token_idxs,
            store_device
        )

        self._last_topk_token_idxs=topk_token_idxs
        self._last_selected_key_states=selected_key_states
        self._last_selected_value_states=selected_value_states

        

    selected_key_states=torch.cat([selected_key_states,key_states_local],dim=2)
    selected_value_states=torch.cat([selected_value_states,value_states_local],dim=2)


    scale_factor = 1 / math.sqrt(self.head_dim)
    attn_weights = (
        query_states 
            @ selected_key_states.transpose(-1, -2)
            * scale_factor
    )
    # upcast attention to fp32
    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)

    attn_output = attn_weights @ selected_value_states


    if attn_output.size() != (bsz, self.num_heads, q_len, self.head_dim):
        raise ValueError(
            f"`attn_output` should be of size {(bsz, self.num_heads, q_len, self.head_dim)}, but is"
            f" {attn_output.size()}"
        )

    attn_output = attn_output.transpose(1, 2)
    attn_output = attn_output.reshape(bsz, q_len, self.hidden_size)

    attn_output = self.o_proj(attn_output)

    if not output_attentions:
        attn_weights = None

    return attn_output, attn_weights, past_key_value

layer_id=0
def set_layer_id(value):
    global layer_id
    layer_id = value

def enable_quest_attention_eval(model, args):

    _sparse_attention_forward.kvcache_storein = args.kvcache_storein  
    _sparse_attention_forward.kvcache_calculatein = args.kvcache_calculatein

    _sparse_attention_forward.preload = args.preload


    for name, module in reversed(model._modules.items()):
        if len(list(module.children())) > 0:
            enable_quest_attention_eval(module, args)

        if isinstance(module, (LlamaAttention, MistralAttention)):

            global layer_id
            layer_id -= 1
            module.layer_id = layer_id

            module.token_budget = args.token_budget
            module.chunk_size = args.chunk_size
            
            module.__maxmin_key = None

            module._last_topk_token_idxs = None
            module._last_selected_key_states = None
            module._last_selected_value_states = None

            if not hasattr(module, "_quest_forward_patched"):
                # print(f"[patching] patching {name}, layer_id={layer_id}")
                module.flash_forward = module.forward 
                
                module.forward = types.MethodType(
                    _sparse_attention_forward,
                    module,
                )

                module._quest_forward_patched = True


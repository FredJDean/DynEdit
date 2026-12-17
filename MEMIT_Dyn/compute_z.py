from typing import Dict, List, Tuple
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from .MEMIT_Dyn_hparams import MEMITDynHyperParams
from util import nethook

def compute_z(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    data: Dict,
    layer: int,
    hparams: MEMITDynHyperParams,
) -> Tuple[List[int], List[torch.Tensor]]:
    """
    Idea: 
    1. [保留] 熵驱动动态步长 (Efficiency)。
    2. [新增] 未来感知 Loss (Future-Aware Loss) - 借鉴自 Reference Code，解决长序列漂移问题。
    3. [新增] 权重分层机制 (Hierarchical Weighting)。
    """
    
    # --- 1. 模型参数获取 ---
    lm_w, ln_f = (
        nethook.get_parameter(model, f"{hparams.lm_head_module}.weight").T,
        nethook.get_module(model, hparams.ln_f_module),
    )
    try:
        lm_b = nethook.get_parameter(model, f"{hparams.lm_head_module}.bias")
    except LookupError:
        lm_b = next(model.parameters()).new_zeros(model.config.vocab_size)

    # --- 2. 数据处理 ---
    target_ids = tok(data["answer"], return_tensors="pt").to("cuda")["input_ids"][0]
    if target_ids[0] == tok.bos_token_id or target_ids[0] == tok.unk_token_id:
        target_ids = target_ids[1:]
    
    input_tok = tok(
        [data["question"]], 
        return_tensors="pt",
        padding=True,
    ).to("cuda")
    
    question_len = input_tok['input_ids'].shape[1]
    
    # --- 3. 预计算熵图 ---
    print("Pre-computing entropy map & Future-Aware constraints...")
    full_input = torch.cat([input_tok['input_ids'], target_ids.unsqueeze(0)], dim=1)
    
    with torch.no_grad():
        outputs = model(full_input)
        logits = outputs.logits[0, question_len-1:-1, :]
        probs = F.softmax(logits, dim=-1)
        entropy_map = -torch.sum(probs * torch.log(probs + 1e-10), dim=-1)
        
        # 归一化熵作为 Focus 权重 (1.5 ~ 3.5)
        # 稍微提高一点权重，因为现在 Loss 包含更长的序列，重点需要突出
        normalized_entropy = (entropy_map - entropy_map.min()) / (entropy_map.max() - entropy_map.min() + 1e-6)
        if "Qwen" in hparams.model_name:
            focus_weights = 1 + (normalized_entropy * 0.5)
        elif "Llama" in hparams.model_name:
            focus_weights = 1.5 + (normalized_entropy * 2.0)
        else:
            raise NotImplementedError
    
    print(f"Entropy Range: {entropy_map.min():.4f} - {entropy_map.max():.4f}")

    # --- 4. 变量初始化 ---
    cur_input_ids = input_tok['input_ids']
    all_delta = []
    all_targets = []
    all_idxs = [] 
    
    start = 0
    if len(target_ids) == 0:
        return [], []

    # --- 5. 优化循环 ---
    while start < len(target_ids):
        # [Step A] 动态步长计算 (保留你的逻辑)
        # 这里的 end 仅用于决定步长和“Focus Zone”，不限制 Loss 计算范围
        window_end = min(start + hparams.window_size, len(target_ids))
        
        current_entropy_zone = entropy_map[start:window_end]
        avg_entropy = current_entropy_zone.mean().item()
        entropy_threshold = entropy_map.mean().item()
        
        if avg_entropy > entropy_threshold:
            if "Llama" in hparams.model_name:
                stride = max(1, hparams.window_size // 4) # 困难区域，小步快跑
            elif "Qwen" in hparams.model_name:
                stride = max(1, hparams.window_size // 3)
            stride_type = "Dense"
        else:
            stride = max(1, hparams.window_size - hparams.overlap)
            stride_type = "Normal"

        # [Step B] 构建输入与目标 (关键修改点: Future-Aware)
        
        # 1. Input Construction: 保持 "Prefix + Context"
        # Context 包含直到 start 的所有 token
        prefix_ids = torch.cat([input_tok['input_ids'], target_ids[:start].unsqueeze(0)], dim=1)
        
        # 2. Target Construction: 包含从 start 开始的 **剩余所有** Token
        # Reference Code 的精髓：Optimization Horizon = Remaining Sequence
        future_target_ids = target_ids[start:] 
        
        # 将 future targets 拼接到 input 后面，作为 context 用于计算 logits
        # 注意：我们要优化的其实是 prefix_ids 最后一个 token 的隐状态，
        # 让它能预测 future_target_ids[0]，并且其产生的隐状态能继续预测 future_target_ids[1:]
        input_ids = torch.cat([prefix_ids, future_target_ids[:-1].unsqueeze(0)], dim=1)
        
        ex_len = input_ids.shape[1]
        
        # 3. Rewriting Labels (Labels 全覆盖)
        rewriting_targets = torch.tensor(-100, device="cuda").repeat(1, ex_len)
        
        # 设置 labels：从当前 start 位置一直到句子结束
        # 对应 input_ids 中的位置是 [ex_len - len(future_target_ids) : ex_len]
        if "Qwen" in hparams.model_name:
            prefix_len = prefix_ids.shape[1]
            lookup_idxs = [prefix_len - 1]
            target_start_idx = prefix_len - 1
            rewriting_targets[0, prefix_len - 1: ex_len] = future_target_ids
        elif "Llama" in hparams.model_name:
            target_start_idx = ex_len - len(future_target_ids)
            rewriting_targets[0, target_start_idx : ex_len] = future_target_ids

        
        # 4. 权重分层构建 (Hierarchical Weights)
        # 我们需要一个与 future_target_ids 等长的权重向量
        # Focus Zone (当前窗口): 使用高熵权重
        # Safety Zone (未来后缀): 使用基础权重 (1.0)，保证不崩坏即可
        
        full_seq_weights = torch.ones(len(future_target_ids), device="cuda")
        
        # 提取 Focus Zone 的长度
        focus_len = min(hparams.window_size, len(future_target_ids))
        
        # 填充 Focus Zone 的权重 (从预计算的 map 中取)
        full_seq_weights[:focus_len] = focus_weights[start : start + focus_len]
        
        # Safety Zone (focus_len 之后的部分) 保持默认值 1.0 (或者更低 0.5 作为正则项)
        if "Qwen" in hparams.model_name:
            full_seq_weights[focus_len:] = torch.linspace(0.5, 0.1, steps=len(future_target_ids)-focus_len, device="cuda")
        # elif "Llama" in hparams.model_name:
        #     full_seq_weights[focus_len:] = 1.0

        # [Step C] 确定编辑点
        # 编辑点位于 Prefix 的末尾，即 target 开始前的一个位置
        base_edit_idx = target_start_idx
        lookup_idxs = [base_edit_idx]
        
        loss_layer = max(hparams.v_loss_layer, layer)
        
        # --- 6. 梯度优化 (与原版保持一致，只是 Loss 变了) ---
        if hasattr(model.config, 'n_embd'):
            hidden_size = model.config.n_embd
        else:
            hidden_size = model.config.hidden_size
            
        delta = torch.zeros((hidden_size,), requires_grad=True, device="cuda")
        target_init = None

        def edit_output_fn(cur_out, cur_layer):
            nonlocal target_init
            if cur_layer == hparams.layer_module_tmp.format(layer):
                if target_init is None:
                    target_init = cur_out[0][0, lookup_idxs[0]].detach().clone()
                
                # Replay Previous Edits
                for prev_edit_pos, prev_delta in all_delta:
                    if "Llama" in hparams.model_name: 
                        prev_edit_pos += question_len
                    if prev_edit_pos < cur_out[0].shape[1]:
                        cur_out[0][0, prev_edit_pos, :] += prev_delta

                # Apply Current Delta
                for idx in lookup_idxs:
                    cur_out[0][0, idx, :] += delta
            return cur_out

        opt = torch.optim.Adam([delta], lr=hparams.v_lr)
        nethook.set_requires_grad(False, model)

        for it in range(hparams.v_num_grad_steps):
            opt.zero_grad()
            
            with nethook.TraceDict(
                module=model,
                layers=[
                    hparams.layer_module_tmp.format(loss_layer),
                    hparams.layer_module_tmp.format(layer),
                ],
                retain_input=False,
                retain_output=True,
                edit_output=edit_output_fn,
            ) as tr:
                _ = model(input_ids).logits

            output = tr[hparams.layer_module_tmp.format(loss_layer)].output[0]
            if output.shape[1] != rewriting_targets.shape[1]:
                output = torch.transpose(output, 0, 1)
            
            log_probs = torch.log_softmax(
                ln_f(output) @ lm_w.to(output.device) + lm_b.to(output.device), 
                dim=2
            )

            loss_dist = torch.gather(
                log_probs,
                2,
                torch.where(rewriting_targets != -100, rewriting_targets, 0).unsqueeze(2).to(log_probs.device),
            ).squeeze(2)
            
            # --- Loss Calculation (Integrate Weights) ---
            # 提取 target 部分的 log_probs
            nll = -loss_dist[0, target_start_idx:]
            
            # 确保长度一致 (安全检查)
            valid_len = min(nll.shape[0], full_seq_weights.shape[0])
            nll = nll[:valid_len]
            weights = full_seq_weights[:valid_len].to(nll.device)
            
            # 加权 Loss
            # weighted_nll = (nll * weights).mean() # 这里分母是所有 tokens，包含了 future
            if "Qwen" in hparams.model_name:
                weighted_nll = (nll * weights).sum() / (weights.sum() + 1e-6)
                weight_decay = hparams.v_weight_decay * (torch.norm(delta) / torch.norm(target_init) ** 2)
            elif "Llama" in hparams.model_name:
                weighted_nll = (nll * weights).mean()
                weight_decay = hparams.v_weight_decay * (delta.norm() / (target_init.norm() + 1e-6))
            
            total_loss = weighted_nll + weight_decay.to(weighted_nll.device)
            
            if total_loss < 1e-2 or it == hparams.v_num_grad_steps - 1:
                break
                
            total_loss.backward()
            opt.step()
            
            max_norm = hparams.clamp_norm_factor * target_init.norm()
            if delta.norm() > max_norm:
                with torch.no_grad():
                    delta[...] = delta * max_norm / delta.norm()

        # --- 7. 保存与更新 ---
        target_final = target_init + delta
        if "Qwen" in hparams.model_name:
            all_delta.append((lookup_idxs[0], delta.clone()))
        elif "Llama" in hparams.model_name:  
            all_delta.append((start, delta.clone()))
        all_targets.append(target_final)
        all_idxs.append(lookup_idxs[0])
        
        print(f"Chunk [{start}:{start+hparams.window_size}] | {stride_type} Stride: {stride} | Future Horizon: {len(future_target_ids)} tokens | Loss: {total_loss.item():.4f}")
        
        start += stride

    return all_idxs, all_targets
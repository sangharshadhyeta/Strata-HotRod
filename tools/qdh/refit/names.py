import torch, re, collections
from transformers.models.qwen4_exp import configuration_qwen4_exp as C, modeling_qwen4_exp as M
import inspect
# the sizes from the engine's file
cfg = C.Qwen4ExpTextConfig(vocab_size=248320, hidden_size=2048, num_hidden_layers=40, num_attention_heads=16, num_key_value_heads=2, head_dim=256,
    num_experts=256, num_experts_per_tok=8, moe_intermediate_size=512, shared_expert_intermediate_size=512, hc_count=4, hc_lowrank=256,
    rms_norm_eps=1e-6, rope_parameters={'rope_type':'default','rope_theta':1e7,'partial_rotary_factor':0.25,'mrope_section':[11,11,10],'mrope_interleaved':True},
    linear_conv_kernel_dim=4, linear_key_head_dim=128, linear_value_head_dim=128, linear_num_key_heads=16, linear_num_value_heads=32,
    ple_layer_ids=[2], ple_embed_dim=128, eos_token_id=248044, ple_conv_kernel_size=4, indexer_n_heads=4, indexer_kv_heads=1, indexer_head_dim=128, indexer_budget=2048,
    indexer_compress_ratio=4, layer_types=['full_attention' if i%4==3 else 'linear_attention' for i in range(40)], ngram_vocab_size_base=10000000)
with torch.device('meta'):
    for i in (1, 3):
        L = M.Qwen4ExpTextDecoderLayer(cfg, i)
        print('== layer', i)
        for n,p in L.state_dict().items(): print(f'   {n:44s} {list(p.shape)}')
    print('GatedResidual forward:'); print(inspect.getsource(M.Qwen4ExpTextGatedResidual))
    print(inspect.getsource(M.Qwen4ExpTextDecoderLayer.forward))

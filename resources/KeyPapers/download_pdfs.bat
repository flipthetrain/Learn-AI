@echo off
REM Download key AI/ML papers as PDFs.
REM Run from the KeyPapers directory:  download_pdfs.bat
REM Requires: curl (built into Windows 10 1803+)

cd /d "%~dp0"

echo === Foundational Papers ===
call :download "https://arxiv.org/pdf/1301.3781"  "Efficient_Estimation_of_Word_Representations_in_Vector_Space_2013.pdf"
call :download "https://arxiv.org/pdf/1706.03762" "Attention_Is_All_You_Need_2017.pdf"
call :download "https://arxiv.org/pdf/1810.04805" "BERT_2018.pdf"
call :download "https://arxiv.org/pdf/1901.02860" "Transformer-XL_2019.pdf"
call :download "https://arxiv.org/pdf/2003.10555" "ELECTRA_2020.pdf"
call :download "https://arxiv.org/pdf/2005.14165" "GPT3_Language_Models_are_Few_Shot_Learners_2020.pdf"
call :download "https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf" "Improving_Language_Understanding_by_Generative_Pre-Training_2018.pdf"
call :download "https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf" "Language_Models_are_Unsupervised_Multitask_Learners_2019.pdf"
call :download "https://arxiv.org/pdf/1910.10683" "Exploring_the_Limits_of_Transfer_Learning_with_a_Unified_Text-to-Text_Transformer_2020.pdf"

echo.
echo === Key Methods ===
call :download "https://arxiv.org/pdf/2106.09685" "LoRA_Low-Rank_Adaptation_of_Large_Language_Models_2021.pdf"
call :download "https://arxiv.org/pdf/2203.02155" "Training_language_models_to_follow_instructions_with_human_feedback_2022.pdf"
call :download "https://arxiv.org/pdf/2205.14135" "FlashAttention_Fast_and_Memory-Efficient_Exact_Attention_2022.pdf"
call :download "https://arxiv.org/pdf/2201.11903" "Chain-of-Thought_Prompting_Elicits_Reasoning_in_Large_Language_Models_2022.pdf"

echo.
echo === Surveys and Overviews ===
call :download "https://arxiv.org/pdf/2212.11279" "Annotated_History_of_Modern_AI_2022.pdf"
call :download "https://arxiv.org/pdf/2307.06435" "Comprehensive_Overview_of_LLMs_2023.pdf"
call :download "https://arxiv.org/pdf/2310.19736" "Evaluating_LLMs_2023.pdf"
call :download "https://arxiv.org/pdf/2312.03863" "Efficient_LLMs_2023.pdf"
call :download "https://arxiv.org/pdf/2303.18223" "Survey_of_LLMs_2023.pdf"
call :download "https://arxiv.org/pdf/2311.04329" "Formal_Aspects_of_Language_Modeling_2023.pdf"
call :download "https://www.jmlr.org/papers/volume3/bengio03a/bengio03a.pdf" "A_Neural_Probabilistic_Language_Model_2003.pdf"

echo.
echo === New Papers (2023-2024) ===
call :download "https://arxiv.org/pdf/2303.08774" "GPT-4_Technical_Report_2023.pdf"
call :download "https://arxiv.org/pdf/2307.09288" "LLaMA_2_2023.pdf"
call :download "https://arxiv.org/pdf/2401.04088" "Mixtral_of_Experts_2024.pdf"
call :download "https://arxiv.org/pdf/2005.11401" "RAG_Retrieval-Augmented_Generation_2020.pdf"
call :download "https://arxiv.org/pdf/2212.08073" "Constitutional_AI_Harmlessness_from_AI_Feedback_2022.pdf"
call :download "https://arxiv.org/pdf/2305.18290" "DPO_Direct_Preference_Optimization_2023.pdf"
call :download "https://arxiv.org/pdf/2305.14314" "QLoRA_Efficient_Finetuning_of_Quantized_LLMs_2023.pdf"
call :download "https://arxiv.org/pdf/2312.00752" "Mamba_Linear-Time_Sequence_Modeling_2023.pdf"

echo.
echo === Deep Learning Foundations ===
call :download "https://arxiv.org/pdf/1409.3215" "Sequence_to_Sequence_Learning_with_Neural_Networks_2014.pdf"
call :download "https://arxiv.org/pdf/1409.0473" "Neural_Machine_Translation_by_Jointly_Learning_to_Align_and_Translate_2014.pdf"
call :download "https://arxiv.org/pdf/1412.6980" "Adam_A_Method_for_Stochastic_Optimization_2014.pdf"
call :download "https://arxiv.org/pdf/1512.03385" "ResNet_Deep_Residual_Learning_for_Image_Recognition_2015.pdf"
call :download "https://arxiv.org/pdf/2010.11929" "ViT_An_Image_is_Worth_16x16_Words_2020.pdf"
call :download "https://arxiv.org/pdf/2104.09864" "RoFormer_Rotary_Position_Embedding_2021.pdf"

echo.
echo === Scaling Laws ===
call :download "https://arxiv.org/pdf/2001.08361" "Scaling_Laws_for_Neural_Language_Models_2020.pdf"
call :download "https://arxiv.org/pdf/2203.15556" "Chinchilla_Training_Compute-Optimal_LLMs_2022.pdf"

echo.
echo === Prompting, Reasoning and Agents ===
call :download "https://arxiv.org/pdf/2203.11171" "Self-Consistency_Improves_Chain_of_Thought_Reasoning_2022.pdf"
call :download "https://arxiv.org/pdf/2210.03629" "ReAct_Synergizing_Reasoning_and_Acting_2022.pdf"
call :download "https://arxiv.org/pdf/2302.04761" "Toolformer_2023.pdf"
call :download "https://arxiv.org/pdf/2305.10601" "Tree_of_Thoughts_2023.pdf"
call :download "https://arxiv.org/pdf/2305.20050" "Lets_Verify_Step_by_Step_2023.pdf"

echo.
echo === Multimodal and Image Generation ===
call :download "https://arxiv.org/pdf/2006.11239" "DDPM_Denoising_Diffusion_Probabilistic_Models_2020.pdf"
call :download "https://arxiv.org/pdf/2112.10752" "Latent_Diffusion_Models_2021.pdf"
call :download "https://arxiv.org/pdf/2103.00020" "CLIP_Learning_Transferable_Visual_Models_2021.pdf"
call :download "https://arxiv.org/pdf/2304.08485" "LLaVA_Visual_Instruction_Tuning_2023.pdf"

echo.
echo === Inference and Long Context ===
call :download "https://arxiv.org/pdf/2211.17192" "Speculative_Decoding_2022.pdf"
call :download "https://arxiv.org/pdf/2309.06180" "vLLM_PagedAttention_2023.pdf"
call :download "https://arxiv.org/pdf/2307.03172" "Lost_in_the_Middle_2023.pdf"

echo.
echo === Open Models (2024-2025) ===
call :download "https://arxiv.org/pdf/2407.21783" "Llama_3_Herd_of_Models_2024.pdf"
call :download "https://arxiv.org/pdf/2412.19437" "DeepSeek-V3_Technical_Report_2024.pdf"
call :download "https://arxiv.org/pdf/2501.00656" "OLMo_2_2025.pdf"
call :download "https://arxiv.org/pdf/2505.09388" "Qwen3_Technical_Report_2025.pdf"

echo.
echo === Reasoning Models and Test-Time Compute (2024-2025) ===
call :download "https://arxiv.org/pdf/2402.03300" "DeepSeekMath_GRPO_2024.pdf"
call :download "https://arxiv.org/pdf/2408.03314" "Scaling_Test-Time_Compute_2024.pdf"
call :download "https://arxiv.org/pdf/2501.12948" "DeepSeek-R1_2025.pdf"
call :download "https://arxiv.org/pdf/2504.13837" "Does_RL_Really_Incentivize_Reasoning_2025.pdf"

echo.
echo === Evaluation, Agents and Safety ===
call :download "https://arxiv.org/pdf/2310.06770" "SWE-bench_2023.pdf"
call :download "https://arxiv.org/pdf/2406.12045" "Tau-bench_Tool-Agent-User_Interaction_2024.pdf"
call :download "https://arxiv.org/pdf/2503.14499" "METR_Measuring_AI_Ability_to_Complete_Long_Tasks_2025.pdf"
call :download "https://arxiv.org/pdf/2401.05566" "Sleeper_Agents_2024.pdf"
echo.
echo All downloads complete.
goto :eof

:download
if exist "%~2" (
    echo   [skip] %~2 already exists
) else (
    echo   [download] %~2
    curl -L --retry 3 -o "%~2" "%~1"
)
goto :eof

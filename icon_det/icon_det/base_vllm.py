import time
import os
import json    
from PIL import Image

os.environ.setdefault(
    "VLLM_PLUGINS", "lora_filesystem_resolver,lora_hf_hub_resolver"
)

from vllm import LLM, SamplingParams
from vllm.sampling_params import StructuredOutputsParams
from transformers import AutoProcessor, AutoTokenizer
try:
    from qwen_vl_utils import process_vision_info
    HAS_QWEN_UTILS = True
except ImportError:
    HAS_QWEN_UTILS = False
from pydantic import BaseModel, Field
from typing_extensions import Literal


class LogoItem(BaseModel):
    position: Literal[
        "top_left", "top_right", "bottom_left", "bottom_right", "other"
    ] = Field(description="台标中心点所在的角落或象限")
    horizontal_ratio: float = Field(
        ge=0.0,
        le=1.0,
        description="台标最外侧像素到最近画面左/右边缘的距离占整幅画面宽度的比例",
    )
    horizontal_ratio_percent: str = Field(description="横向占比的百分比字符串")


class LogoDetection(BaseModel):
    logos: list[LogoItem] = Field(
        description="画面中检测到的所有台标，没有台标时返回空列表"
    )
class QwenModel:
    def __init__(self, model_path,device_list):
        # 1. 自动检测是否为多模态模型 (通过检查 config 或尝试加载 processor)
        self.is_vlm = self._check_is_vlm(model_path)
        
        # 2. 初始化 vLLM
        # 对于 VLM，建议开启 trust_remote_code=True
        self.model = LLM(
            model=model_path,
            max_model_len=12000,
            gpu_memory_utilization=0.8,
            disable_custom_all_reduce=True,
            # tensor_parallel_size=len(device_list),
            enable_prefix_caching=False,
            trust_remote_code=True, 
        )

        # 3. 根据模型类型加载处理器
        if self.is_vlm:
            self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        else:
            self.processor = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        # 3. 配置结构化输出参数
        structured_outputs_params = StructuredOutputsParams(
            json=LogoDetection.model_json_schema()
        )
        self.sampling_params = SamplingParams(
            max_tokens=1536,
            temperature=0.1,  # 降低随机性，让模型打分更严谨
            top_p=0.8,
            seed=3407,
            structured_outputs=structured_outputs_params,
        )

    def _check_is_vlm(self, model_path):
        """简单判断模型是否支持视觉"""
        from transformers import AutoConfig
        config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
        # 检查常见的视觉特征字段
        vlm_indicators = ["vision_config", "visual", "model_type"]
        if hasattr(config, "model_type") and "vl" in config.model_type.lower():
            return True
        for indicator in vlm_indicators:
            if hasattr(config, indicator):
                return True
        return False

    def inference(self, messages):
        # 使用 processor 处理模板
        text = self.processor.apply_chat_template(
            messages, 
            tokenize=False, 
            add_generation_prompt=True,
            enable_thinking=False 

        )

        image_inputs, video_inputs ,video_kwargs = process_vision_info(messages,return_video_kwargs=True,return_video_metadata=True)
        # 组装 vLLM 需要的 multi_modal_data 字典
        mm_data = {}
        if image_inputs is not None:
            mm_data["image"] = image_inputs
        if video_inputs is not None:
            mm_data["video"] = video_inputs
        # 严格构建 llm_inputs
        llm_inputs = {
            "prompt": text,
            "multi_modal_data": mm_data
        }
        
        outputs = self.model.generate([llm_inputs], sampling_params=self.sampling_params)
        return outputs[0].outputs[0].text

    def inference_logos(self, messages):
        text = self.inference(messages)
        return LogoDetection.model_validate_json(text).model_dump()


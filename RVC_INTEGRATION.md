# RVC 모델 통합 가이드

이 파일은 실제 RVC (Retrieval-based Voice Conversion) 모델을 통합하는 방법을 설명합니다.

## RVC 프로젝트 통합

### 1. RVC-WebUI 클론

```bash
git clone https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI.git
cd Retrieval-based-Voice-Conversion-WebUI
```

### 2. 필요한 모델 다운로드

RVC에 필요한 사전 학습된 모델들을 다운로드:

- **Hubert 모델**: `hubert_base.pt`
- **RVC 사전학습 모델**: v1/v2 모델 파일들
- **RMVPE 음정 추출 모델** (선택사항)

### 3. voice_model.py 수정 예시

```python
import sys
sys.path.append('./Retrieval-based-Voice-Conversion-WebUI')

from infer.modules.vc.modules import VC
from configs.config import Config

class VoiceCloner:
    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        self.config = Config()
        self.vc = VC(self.config)
        
    def train_model(self, training_dir: str, model_name: str, user_id: str):
        # RVC 학습 파이프라인 호출
        # 1. 오디오 전처리
        # 2. Feature 추출
        # 3. 모델 학습
        # 4. Index 파일 생성
        pass
    
    def convert_voice(self, source_audio: str, output_path: str, 
                     model_name: str, user_id: str):
        # RVC 추론 파이프라인 호출
        self.vc.get_vc(model_path)
        audio_output = self.vc.vc_single(
            sid=0,
            input_audio_path=source_audio,
            f0_up_key=0,
            f0_file=None,
            f0_method="rmvpe",
            file_index="",
            index_rate=0.75,
            filter_radius=3,
            resample_sr=0,
            rms_mix_rate=0.25,
            protect=0.33
        )
        # 결과 저장
        pass
```

## So-VITS-SVC 통합

### 1. So-VITS-SVC 클론

```bash
git clone https://github.com/svc-develop-team/so-vits-svc.git
cd so-vits-svc
```

### 2. 통합 예시

```python
from inference.infer_tool import Svc

class VoiceCloner:
    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        self.svc_model = None
    
    def load_model(self, model_path: str, config_path: str):
        self.svc_model = Svc(
            net_g_path=model_path,
            config_path=config_path
        )
    
    def convert_voice(self, source_audio: str, output_path: str):
        if self.svc_model is None:
            raise ValueError("Model not loaded")
        
        # 음성 변환 실행
        audio = self.svc_model.infer(
            input_path=source_audio,
            speaker="speaker_name",
            transpose=0,
            auto_predict_f0=True,
            cluster_infer_ratio=0,
            noise_scale=0.4
        )
        
        # 결과 저장
        import soundfile as sf
        sf.write(output_path, audio, 44100)
```

## Gradio 인터페이스 사용

RVC-WebUI의 Gradio 인터페이스를 직접 임베드할 수도 있습니다:

```python
import gradio as gr
from rvc_infer import get_vc, vc_single

with gr.Blocks() as app:
    with gr.Row():
        with gr.Column():
            audio_input = gr.Audio(label="Input Audio")
            model_select = gr.Dropdown(label="Select Model")
            convert_btn = gr.Button("Convert")
        
        with gr.Column():
            audio_output = gr.Audio(label="Output Audio")
    
    convert_btn.click(
        fn=vc_single,
        inputs=[audio_input, model_select],
        outputs=audio_output
    )

app.launch()
```

## 추가 리소스

- [RVC 공식 문서](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI/wiki)
- [So-VITS-SVC 가이드](https://github.com/svc-develop-team/so-vits-svc/blob/4.0/README.md)
- [Hugging Face RVC Models](https://huggingface.co/models?search=rvc)

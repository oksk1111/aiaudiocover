# AI Audio Cover - 음성 클로닝 웹앱

음성 녹음으로 AI 커버를 제작하는 웹 애플리케이션입니다. 실제 음성 특성(피치, 포먼트)을 추출하여 **남성↔여성 변환**을 포함한 고품질 음성 변환을 제공합니다.

## ✨ 주요 기능

- 🎤 **자동 음성 분석**: Praat + WORLD Vocoder로 F0 및 스펙트럼 추출
- 🔄 **스마트 변환**: 소스↔타겟 자동 피치 매칭
- 🎭 **성별 전환**: 포먼트 시프트로 남성↔여성 변환 지원
- 📏 **자동 증대**: 짧은 녹음(1분) → 자동으로 10분 반복
- 🎵 **다중 포맷**: WAV, MP3, M4A, FLAC, AAC 지원
- 🔊 **전처리**: 자동 정규화, 리샘플링, 무음 제거

## � 빠른 시작

### 필수 요구사항
- Python 3.8+
- FFmpeg

### 설치 및 실행

```powershell
# 1. 가상 환경 생성
python -m venv venv
.\venv\Scripts\Activate.ps1

# 2. 패키지 설치
pip install -r requirements.txt

# 3. FFmpeg 설치 (Windows)
winget install --id=Gyan.FFmpeg -e

# 4. 서버 실행
python app.py
```

브라우저에서 **http://localhost:5000** 접속

## 📖 사용 방법

### 1️⃣ 음성 학습
1. 사용자 ID와 모델 이름 입력
2. 음성 파일 업로드 (최소 1개, 권장 3~10개)
3. "모델 학습 시작" 클릭

### 2️⃣ AI 커버 생성
1. 학습한 모델 선택
2. 변환할 소스 음원 업로드
3. "AI 커버 생성" 클릭
4. 결과 다운로드

## 💡 품질 최적화 팁

### 학습 데이터
- ✅ 노이즈 없는 깨끗한 음성
- ✅ 다양한 발음/억양 포함
- ✅ 총 10~30분 분량 권장
- ❌ 배경음악/잡음 많은 파일

### 고급 파라미터 (코드 수정)
```python
convert_voice(
    pitch_shift=None,        # None=자동, ±semitones
    formant_shift=0.0,       # 성별 전환: -0.2~+0.2
    index_rate=0.75          # 변환 강도: 0.0~1.0
)
```

## �️ 기술 스택

- **Backend**: Flask, PyTorch
- **Audio**: librosa, Praat/Parselmouth, WORLD Vocoder, FFmpeg
- **Frontend**: HTML5, JavaScript

## ⚠️ 제한사항

- RVC의 간소화 버전 (신호 처리 기반)
- GPU 권장 (CPU는 느림)
- 더 높은 품질: [RVC WebUI](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI) 사용 권장

## 🐛 트러블슈팅

| 문제 | 해결 방법 |
|------|----------|
| M4A 업로드 안됨 | FFmpeg 설치 확인: `ffmpeg -version` |
| NumPy 에러 | `pip install "numpy<2"` |
| 변환 품질 낮음 | 학습 데이터 추가 (3개 이상), index_rate 조정 |

## 📄 라이센스

교육 및 연구 목적으로 제공됩니다.

---

**Made with ❤️ by oksk1111**

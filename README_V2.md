# AI Audio Cover - 실전 음성 클로닝 웹앱 (Enhanced RVC-inspired)

음성 녹음 파일을 학습하여 **실제로** AI 커버를 제작하는 웹 애플리케이션입니다. 개선된 피치/포먼트 변환과 음성 특성 추출로 **남성↔여성 변환**을 포함한 고품질 음성 변환이 가능합니다.

## 🎯 주요 개선사항 (v2)

### ✅ 해결된 문제
- ❌ **이전**: 단순 피치 시프트만으로 원본과 거의 차이 없음
- ✅ **현재**: 실제 음성 특성(F0, 스펙트럼) 추출 및 적용

### 🚀 새로운 기능
1. **자동 오디오 증대**: 1분짜리 녹음 → 자동으로 10분으로 반복/증대
2. **전처리 파이프라인**: 
   - FFmpeg 자동 변환 (M4A/AAC/MP3 → WAV)
   - 48kHz Mono 리샘플링
   - 라우드니스 정규화
   - 무음 제거
3. **실제 음성 변환**:
   - Praat/Parselmouth로 정확한 F0 추정
   - WORLD Vocoder로 스펙트럼 엔벨롭 추출
   - 자동 피치 매칭 (소스 F0 → 타겟 F0)
   - 포먼트 시프트 (성별 전환 지원)
4. **성별 전환 최적화**:
   - 남성 → 여성: 자동 피치 업, 포먼트 조정
   - 여성 → 남성: 자동 피치 다운, 포먼트 조정

## 📊 음성 변환 품질 비교

| 항목 | 이전 (v1) | 현재 (v2) |
|------|----------|----------|
| **피치 변환** | 랜덤 시프트 | 소스↔타겟 자동 매칭 |
| **음색 변환** | ❌ 없음 | ✅ F0 + 스펙트럼 기반 |
| **성별 전환** | ❌ 불가능 | ✅ 포먼트 시프트 |
| **짧은 음원** | ❌ 에러/품질 저하 | ✅ 자동 10분 증대 |
| **전처리** | ❌ 없음 | ✅ 정규화/리샘플 |

## 🔧 필수 구성요소

- Python 3.8+
- FFmpeg (자동 설치 지원)
- GPU 권장 (CPU도 가능하지만 느림)
- 10분 이상의 학습 데이터 (1분만 있어도 자동 증대)

## 🚀 빠른 시작

### 1. 설치

```powershell
# 가상 환경 생성 및 활성화
python -m venv venv
.\venv\Scripts\Activate.ps1

# 패키지 설치
pip install -r requirements.txt

# FFmpeg 설치 (Windows)
winget install --id=Gyan.FFmpeg -e
```

### 2. 서버 실행

```powershell
python app.py
```

브라우저에서 접속: **http://localhost:5000**

## 🎤 사용 방법

### Step 1: 음성 학습
1. **사용자 ID** 입력 (예: `user123`)
2. **모델 이름** 입력 (예: `my_voice`)
3. **음성 파일** 업로드:
   - 최소 1개 (자동으로 10분까지 반복 증대)
   - 권장: 3~10개, 각 1~5분
   - 지원 형식: WAV, MP3, M4A, FLAC 등
4. **파일 업로드** 클릭
5. **모델 학습 시작** 클릭

**자동 처리 과정**:
```
원본 파일 (M4A 1분)
    ↓ FFmpeg 변환
WAV 48kHz Mono
    ↓ 라우드니스 정규화
정규화된 WAV
    ↓ 자동 반복 (10분)
학습용 데이터 (WAV 10분)
    ↓ F0/스펙트럼 추출
음성 특성 모델
```

### Step 2: AI 커버 생성
1. **사용자 ID** 입력 (학습 시와 동일)
2. **내 모델 불러오기** 클릭
3. 모델 선택
4. **소스 음원** 업로드 (변환할 음성/노래)
5. **소스 음원 업로드** 클릭
6. **AI 커버 생성** 클릭

**변환 과정**:
```
소스 음원 (여성 보컬)
    ↓ F0 추정
소스 피치 분석
    ↓ 자동 피치 매칭
타겟 피치 적용 (남성으로)
    ↓ 포먼트 시프트 (선택)
성별 특성 조정
    ↓ 스펙트럼 블렌딩
최종 변환 음성
```

## ⚙️ 고급 설정 (향후 UI 추가 예정)

현재 코드에서 조정 가능한 파라미터:

```python
# voice_model.py의 convert_voice 함수
converted = voice_cloner.convert_voice(
    source_audio="input.wav",
    output_path="output.wav",
    model_name="my_model",
    user_id="user123",
    pitch_shift=None,        # None=자동, 또는 수동(semitones)
    formant_shift=0.0,       # -0.2~+0.2 (성별 전환)
    index_rate=0.75          # 0.0~1.0 (타겟 특성 강도)
)
```

**파라미터 가이드**:
- `pitch_shift`: 
  - `None`: 소스→타겟 평균 F0 기반 자동 계산 (권장)
  - 수동: 양수(높게), 음수(낮게), 예: +5.0, -7.0
- `formant_shift`:
  - 여성→남성: `-0.1` ~ `-0.2`
  - 남성→여성: `+0.1` ~ `+0.2`
  - 과도하면 로봇틱해짐
- `index_rate`:
  - `1.0`: 타겟 특성 100% (강함)
  - `0.5`: 원본 50% + 타겟 50% (자연스러움)
  - `0.0`: 원본만 (변환 없음)

## 📈 품질 최적화 팁

### 1. 학습 데이터 품질
✅ **좋은 예**:
- 클린한 음성 (노이즈 최소)
- 다양한 발음/억양
- 일정한 볼륨
- 총 10~30분

❌ **나쁜 예**:
- 배경 음악/잡음 많음
- 울림/리버브 과다
- 볼륨 들쑥날쑥
- 5분 미만 (자동 증대되지만 품질 저하)

### 2. 소스 음원 처리
- **반주 제거**: UVR (Ultimate Vocal Remover) 사용 권장
- **노이즈 제거**: Audacity 등으로 전처리
- **볼륨 정규화**: 앱에서 자동 처리되지만 미리 하면 더 좋음

### 3. 성별 전환 시
- F0 범위 차이 큼 → 자동 피치 시프트 적용됨
- `formant_shift` 조정으로 자연스러움 개선
- `index_rate` 낮추면(0.5~0.7) 아티팩트 감소

## 🎯 다음 개선 계획

- [ ] UI에 고급 파라미터 노출 (pitch_shift, formant_shift, index_rate)
- [ ] 실시간 학습 진행률 표시 (SSE/WebSocket)
- [ ] 배치 변환 (여러 파일 한번에)
- [ ] 보컬 분리 통합 (UVR)
- [ ] 실제 RVC WebUI 통합 (더 높은 품질)
- [ ] GPU 가속 최적화

## 🔬 기술 스택

- **Backend**: Flask, PyTorch
- **Audio Processing**: 
  - librosa (오디오 I/O, 피치 시프트)
  - Praat/Parselmouth (F0 추정)
  - WORLD Vocoder (스펙트럼 분석)
  - FFmpeg (형식 변환)
- **Frontend**: HTML5, JavaScript, CSS3

## 📝 알려진 제한사항

1. **현재 구현**은 RVC의 간소화 버전입니다
   - 실제 RVC: Hubert 인코더 + 신경망 학습
   - 현재: 피치/스펙트럼 기반 신호 처리
2. **품질**: 실용적이지만 최첨단 RVC/So-VITS-SVC보다는 낮음
3. **속도**: CPU에서 느릴 수 있음 (GPU 권장)

### 더 높은 품질을 원한다면?
- **RVC WebUI** 직접 사용: https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI
- **So-VITS-SVC**: https://github.com/svc-develop-team/so-vits-svc
- 이 리포를 위 프로젝트와 통합 가능 (PR 환영)

## 🐛 트러블슈팅

### M4A 파일이 업로드되지 않음
- FFmpeg 설치 확인: `ffmpeg -version`
- 서버 재시작

### "Failed to process audio samples" 에러
- 파일이 손상되었을 가능성 → 다른 파일 시도
- FFmpeg 로그 확인 (터미널)

### 변환 결과가 원본과 비슷함
- ✅ v2로 업데이트되었는지 확인: 터미널에 "Extracting voice characteristics" 로그 확인
- 학습 데이터가 충분한지 확인 (최소 1분 × 1개, 권장 5분 × 3개)
- `index_rate` 높이기 (0.75 → 1.0)

### NumPy 버전 에러
```powershell
pip install "numpy<2"
```

## 📄 라이센스

교육 및 연구 목적. 상업적 사용 시 관련 오픈소스 라이센스 확인 필요.

## 🙏 감사의 말

- RVC Project
- So-VITS-SVC Team
- Praat/Parselmouth
- WORLD Vocoder

---

**Made with ❤️ for Real Voice Conversion**

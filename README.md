# AI Audio Cover - 음성 클로닝 웹앱

음성 녹음 파일을 학습하여 AI 커버를 제작하는 웹 애플리케이션입니다. RVC(Retrieval-based Voice Conversion) 기반의 음성 클로닝 기술을 활용합니다.

## 주요 기능

- 🎤 **음성 학습**: 사용자의 음성 녹음 파일을 업로드하여 개인화된 음성 모델 생성
- 🎵 **AI 커버 생성**: 학습된 음성 모델을 사용하여 원본 음원을 사용자의 목소리로 변환
- 💾 **모델 관리**: 여러 개의 음성 모델 저장 및 관리
- 🌐 **웹 인터페이스**: 간단하고 직관적인 단일 페이지 웹 UI

## 프로젝트 구조

```
aiaudiocover/
├── app.py                 # Flask 메인 애플리케이션
├── voice_model.py         # 음성 클로닝 모델 핸들러
├── requirements.txt       # Python 패키지 의존성
├── templates/
│   └── index.html        # 웹 UI 인터페이스
├── static/               # 정적 파일 (CSS, JS, 이미지)
├── uploads/              # 업로드된 음성 파일 저장
├── outputs/              # 변환된 오디오 파일 저장
└── models/               # 학습된 모델 저장
```

## 설치 방법

### 1. Python 환경 설정

Python 3.8 이상이 필요합니다.

```powershell
# 가상 환경 생성
python -m venv venv

# 가상 환경 활성화 (Windows PowerShell)
.\venv\Scripts\Activate.ps1

# 가상 환경 활성화 (Windows CMD)
.\venv\Scripts\activate.bat
```

### 2. 패키지 설치

```powershell
# 필요한 패키지 설치
pip install -r requirements.txt
```

**주요 패키지:**
- Flask: 웹 프레임워크
- PyTorch: 딥러닝 프레임워크
- librosa: 오디오 처리
- soundfile: 오디오 파일 I/O
- numpy, scipy: 과학 계산

### 3. GPU 사용 (선택사항)

NVIDIA GPU를 사용하는 경우 더 빠른 처리가 가능합니다:

```powershell
# CUDA 지원 PyTorch 설치 (CUDA 11.8 기준)
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu118
```

## 실행 방법

### 1. 서버 시작

```powershell
# Flask 앱 실행
python app.py
```

서버가 시작되면 다음과 같은 메시지가 표시됩니다:
```
 * Running on http://0.0.0.0:5000
```

### 2. 웹 브라우저 접속

브라우저에서 다음 주소로 접속:
```
http://localhost:5000
```

## 사용 방법

### 1️⃣ 음성 학습하기

1. **사용자 ID 입력**: 고유한 사용자 ID를 입력합니다 (예: user123)
2. **모델 이름 입력**: 생성할 모델의 이름을 입력합니다 (예: my_voice_model)
3. **음성 파일 업로드**: 최소 3개 이상의 음성 녹음 파일을 선택합니다
   - 지원 형식: WAV, MP3, FLAC, OGG, M4A, AAC
   - 권장: 10~30초 길이의 깨끗한 음성 녹음
4. **파일 업로드** 버튼 클릭
5. **모델 학습 시작** 버튼 클릭하여 학습 시작

### 2️⃣ AI 커버 만들기

1. **사용자 ID 입력**: 학습할 때 사용한 동일한 ID 입력
2. **모델 불러오기**: "내 모델 불러오기" 버튼을 클릭하여 학습된 모델 목록 확인
3. **모델 선택**: 사용할 모델을 클릭하여 선택
4. **소스 음원 업로드**: AI 커버를 만들 원본 음원 파일 업로드
5. **소스 음원 업로드** 버튼 클릭
6. **AI 커버 생성** 버튼 클릭
7. 변환 완료 후 **다운로드** 링크를 통해 결과 파일 저장

## API 엔드포인트

### POST `/upload_training_data`
음성 학습 데이터 업로드
- 파라미터: `files` (multiple), `user_id`
- 반환: 업로드된 파일 목록

### POST `/train_model`
음성 모델 학습
- 파라미터: `user_id`, `model_name`
- 반환: 학습 결과 및 상태

### POST `/upload_source_audio`
변환할 소스 음원 업로드
- 파라미터: `file`, `user_id`
- 반환: 업로드 상태

### POST `/convert_voice`
음성 변환 실행
- 파라미터: `user_id`, `source_filename`, `model_name`
- 반환: 변환된 파일 정보

### GET `/download/<user_id>/<filename>`
변환된 오디오 파일 다운로드

### GET `/list_models/<user_id>`
사용자의 학습된 모델 목록 조회

## 기술 스택

- **Backend**: Flask (Python)
- **Frontend**: HTML5, CSS3, JavaScript
- **AI/ML**: PyTorch, librosa, soundfile
- **오디오 처리**: librosa, scipy, numpy
- **음성 클로닝**: RVC (Retrieval-based Voice Conversion) 기반

## 향후 개선 사항

현재 구현은 기본적인 프레임워크를 제공합니다. 실제 프로덕션 환경에서는 다음 개선이 필요합니다:

### 1. 실제 RVC 모델 통합
현재 코드는 음성 변환의 시뮬레이션입니다. 실제 RVC 구현을 위해서는:
- [RVC-Project](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI) 통합
- [So-VITS-SVC](https://github.com/svc-develop-team/so-vits-svc) 모델 적용

### 2. 학습 파이프라인 최적화
- GPU 가속 활용
- 배치 처리 구현
- 학습 진행률 실시간 표시

### 3. 음질 개선
- 노이즈 제거 전처리
- 오디오 정규화
- 샘플레이트 최적화

### 4. 보안 강화
- 사용자 인증 시스템
- 파일 업로드 검증
- Rate limiting

### 5. 확장성
- 데이터베이스 연동 (PostgreSQL, MongoDB)
- 클라우드 스토리지 통합
- 비동기 작업 큐 (Celery)

## 라이센스

이 프로젝트는 교육 및 연구 목적으로 제공됩니다. 상업적 사용 시 관련 오픈소스 라이센스를 확인하세요.

## 참고 자료

- [RVC Project GitHub](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI)
- [So-VITS-SVC GitHub](https://github.com/svc-develop-team/so-vits-svc)
- [Kapwing AI Voice Cloning](https://www.kapwing.com)
- [SoriSori AI](https://sorisori.ai)

## 문제 해결

### 패키지 설치 오류
```powershell
# pip 업그레이드
python -m pip install --upgrade pip

# 개별 패키지 설치 시도
pip install flask torch librosa soundfile
```

### 포트 충돌
기본 포트(5000)가 사용 중인 경우 `app.py`에서 포트 변경:
```python
app.run(debug=True, host='0.0.0.0', port=8080)
```

### GPU 인식 안됨
```python
import torch
print(torch.cuda.is_available())  # True면 GPU 사용 가능
```

## 기여

버그 리포트, 기능 제안, Pull Request를 환영합니다!

---

**Made with ❤️ for AI Audio Cover Generation**

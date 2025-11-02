# 빠른 시작 가이드

## 5분 안에 실행하기

### 1. 프로젝트 디렉토리로 이동
```powershell
cd c:\Users\oksk1\workspace\aiaudiocover
```

### 2. 가상 환경 생성 및 활성화
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 3. 패키지 설치
```powershell
pip install -r requirements.txt
```

### 4. 서버 실행
```powershell
python app.py
```

### 5. 브라우저에서 접속
```
http://localhost:5000
```

## 테스트 시나리오

### 시나리오 1: 음성 모델 학습

1. 브라우저에서 `http://localhost:5000` 접속
2. 사용자 ID: `test_user` 입력
3. 모델 이름: `my_first_model` 입력
4. 3개 이상의 음성 파일 선택 (WAV 또는 MP3)
5. "파일 업로드" 클릭
6. "모델 학습 시작" 클릭
7. 학습 완료 메시지 확인

### 시나리오 2: AI 커버 생성

1. 오른쪽 패널에서 사용자 ID: `test_user` 입력
2. "내 모델 불러오기" 클릭
3. `my_first_model` 선택
4. 변환할 소스 음원 파일 선택
5. "소스 음원 업로드" 클릭
6. "AI 커버 생성" 클릭
7. 변환 완료 후 다운로드

## 필요한 음성 파일 준비

### 학습용 음성 파일 권장사항:
- **개수**: 최소 3개, 권장 10개 이상
- **길이**: 각 10~30초
- **내용**: 다양한 문장, 감정 표현
- **품질**: 
  - 깨끗한 녹음 (노이즈 최소화)
  - 단일 화자만
  - 배경음악 없음
  - 16kHz 이상 샘플레이트

### 테스트용 샘플 생성:
Windows에서 음성 녹음기 사용:
1. Windows 음성 녹음기 열기
2. 10초 정도 말하기
3. WAV 또는 MP3로 저장
4. 3개 이상 반복

## 문제 해결

### 포트 5000이 이미 사용 중
`app.py` 마지막 줄 수정:
```python
app.run(debug=True, host='0.0.0.0', port=8080)
```

### 패키지 설치 오류
```powershell
python -m pip install --upgrade pip
pip install flask torch numpy librosa soundfile scipy
```

### 가상환경 활성화 오류 (PowerShell)
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

## 다음 단계

- `RVC_INTEGRATION.md` 파일을 읽고 실제 RVC 모델 통합
- 더 많은 학습 데이터로 모델 품질 향상
- GPU를 사용하여 처리 속도 향상

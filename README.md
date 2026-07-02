# Smart Translator — Transformer + GRU Seq2Seq 번역기

한국어 ↔ 영어 번역기 프로젝트입니다.  
**Transformer 인코더** (SelfAttention + TransformerBlock)와 **GRU 디코더**를 결합한 Seq2Seq 모델을 사용합니다.

---

## 모델 구조

```
[한국어 입력]
      ↓
Transformer 인코더
  - Embedding + Positional Embedding
  - SelfAttention (Multi-Head)
  - TransformerBlock × depth
      ↓
GRU 디코더
  - Embedding
  - GRU
  - Linear (출력층)
      ↓
[영어 출력]
```

| 구성 요소 | 설명 |
|---|---|
| `SelfAttention` | Multi-Head Self-Attentio |
| `TransformerBlock` | Self-Attention + Residual + LayerNorm + FFNN |
| `Encoder` | Transformer 기반 인코더 → GRU hidden 형태로 변환 |
| `Decoder` | GRU 기반 디코더, 한 글자씩 번역 생성 |
| `Seq2SeqTranslator` | Encoder + Decoder를 하나로 묶은 전체 모델 |

---

## 프로젝트 구조

```
smart_translator_transformer_project/
│
├── app/
│   ├── __init__.py
│   └── streamlit_app.py        # Streamlit 웹 인터페이스
│
├── data/
│   └── translation_pairs.csv   # 한국어-영어 번역 학습 데이터
│
├── src/
│   ├── __init__.py
│   ├── config.py               # 하이퍼파라미터 및 경로 설정
│   ├── data_utils.py           # 데이터 로딩, 사전 생성, Dataset
│   ├── model.py                # Transformer 인코더 + GRU 디코더 모델
│   ├── predict.py              # 학습된 모델로 번역 수행
│   └── train.py                # 모델 학습 및 저장
│
├── .gitignore
└── requirements.txt
```

---

## 설치 및 실행

### 1. 패키지 설치

```bash
pip install -r requirements.txt
```

### 2. 모델 학습

```bash
python -m src.train
```

학습이 완료되면 `models/` 폴더에 모델 파일이 저장됩니다.

### 3. Streamlit 앱 실행

```bash
streamlit run app/streamlit_app.py
```

---

## 데이터 형식

`data/translation_pairs.csv`는 아래와 같은 형식이어야 합니다.

| kor | eng |
|---|---|
| 안녕하세요 | hello |
| 감사합니다 | thank you |
| 사랑해요 | i love you |

---

## 하이퍼파라미터

`src/config.py`에서 설정할 수 있습니다.

| 파라미터 | 설명 |
|---|---|
| `EMBED_SIZE` | 임베딩 벡터 차원 수 |
| `HIDDEN_SIZE` | GRU 은닉 상태 크기 |
| `EPOCHS` | 학습 반복 횟수 |
| `BATCH_SIZE` | 미니배치 크기 |
| `LEARNING_RATE` | Adam 학습률 |

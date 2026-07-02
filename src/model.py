import torch
import torch.nn as nn
from src.config import PAD_TOKEN
import numpy as np
import torch.nn.functional as F

# SelfAttention 클래스는 PyTorch의 모든 신경망 모듈이 상속하는 nn.Module을 상속합니다.
class SelfAttention(nn.Module):
    # __init__ 메서드는 SelfAttention 계층에서 사용할 선형 변환 계층들을 초기화합니다.
    def __init__(self, d: int, heads: int = 8):
        # 부모 클래스인 nn.Module의 초기화 기능을 실행합니다.
        super().__init__()

        # d는 한 토큰을 표현하는 임베딩 벡터의 차원 수입니다.
        self.d = d

        # heads는 Multi-Head Attention에서 병렬로 사용할 attention head의 개수입니다.
        self.h = heads

        # 입력 벡터를 Query 벡터로 변환하는 선형 계층입니다.
        # 출력 차원을 d * heads로 만들어 head별 Query를 한 번에 계산합니다.
        self.WQ = nn.Linear(d, d * heads, bias=False)

        # 입력 벡터를 Key 벡터로 변환하는 선형 계층입니다.
        # Key는 Query와 내적되어 토큰 간 관련도 점수를 계산하는 데 사용됩니다.
        self.WK = nn.Linear(d, d * heads, bias=False)

        # 입력 벡터를 Value 벡터로 변환하는 선형 계층입니다.
        # Value는 attention 가중치가 곱해져 최종 문맥 벡터를 만드는 데 사용됩니다.
        self.WV = nn.Linear(d, d * heads, bias=False)

        # 여러 head에서 나온 결과를 다시 하나의 d차원 벡터로 합치는 선형 계층입니다.
        self.unifyheads = nn.Linear(heads * d, d)

    # forward 메서드는 입력 텐서 x를 받아 Self-Attention 결과를 반환합니다.
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x의 크기는 (배치 크기, 문장 길이, 임베딩 차원)입니다.
        b, l, d = x.size()

        # 현재 attention head 개수를 지역 변수 h에 저장하여 코드 가독성을 높입니다.
        h = self.h

        # 입력 x를 Query로 변환한 뒤 (b, l, h, d) 형태로 바꿉니다.
        # transpose(1, 2)는 문장 길이 축과 head 축을 바꾸어 head별 계산을 쉽게 만듭니다.
        # contiguous()는 transpose 후 메모리 배치를 연속적으로 만들어 view가 안전하게 동작하도록 합니다.
        # 최종적으로 (b*h, l, d) 형태로 만들어 각 head를 독립 배치처럼 계산합니다.
        queries = self.WQ(x).view(b, l, h, d).transpose(1, 2).contiguous().view(b * h, l, d)

        # 입력 x를 Key로 변환하고 Query와 동일한 방식으로 (b*h, l, d) 형태로 정리합니다.
        keys = self.WK(x).view(b, l, h, d).transpose(1, 2).contiguous().view(b * h, l, d)

        # 입력 x를 Value로 변환하고 Query와 동일한 방식으로 (b*h, l, d) 형태로 정리합니다.
        values = self.WV(x).view(b, l, h, d).transpose(1, 2).contiguous().view(b * h, l, d)

        # Query와 Key의 전치 행렬을 배치 행렬곱으로 계산하여 토큰 간 관련도 점수를 구합니다.
        # np.sqrt(d)로 나누어 점수 크기를 안정화하고 softmax가 한쪽으로 과도하게 쏠리는 문제를 줄입니다.
        attention_scores = torch.bmm(queries, keys.transpose(1, 2)) / np.sqrt(d)

        # 마지막 차원 기준으로 softmax를 적용하여 각 토큰이 다른 토큰을 얼마나 참고할지 확률 형태로 만듭니다.
        attention_weights = F.softmax(attention_scores, dim=-1)

        # attention 가중치를 Value에 곱하여 문맥 정보가 반영된 토큰 표현을 계산합니다.
        out = torch.bmm(attention_weights, values).view(b, h, l, d)

        # head 축과 문장 길이 축을 다시 원래 순서에 가깝게 바꿉니다.
        # 이후 모든 head의 결과를 이어 붙여 (b, l, h*d) 형태로 만듭니다.
        out = out.transpose(1, 2).contiguous().view(b, l, h * d)

        # 이어 붙인 multi-head 결과를 선형 계층에 통과시켜 다시 d차원 표현으로 통합합니다.
        return self.unifyheads(out)

# TransformerBlock 클래스는 하나의 Transformer 인코더 블록을 구현합니다.
class TransformerBlock(nn.Module):
    # __init__ 메서드는 Self-Attention, LayerNorm, FFNN 계층을 초기화합니다.
    def __init__(self, d: int, heads: int = 8, n_mlp: int = 4):
        # 부모 클래스인 nn.Module의 초기화 기능을 실행합니다.
        super().__init__()

        # SelfAttention 모듈을 생성하여 입력 토큰 간 문맥 관계를 계산하도록 합니다.
        self.attention = SelfAttention(d, heads=heads)

        # 첫 번째 LayerNorm은 attention 결과와 원래 입력을 더한 뒤 분포를 안정화합니다.
        self.norm1 = nn.LayerNorm(d)

        # 두 번째 LayerNorm은 FFNN 결과와 이전 입력을 더한 뒤 분포를 안정화합니다.
        self.norm2 = nn.LayerNorm(d)

        # Feed Forward Neural Network는 각 토큰 위치마다 독립적으로 적용되는 작은 완전연결 신경망입니다.
        self.ff = nn.Sequential(
            # 첫 번째 선형 계층은 d차원 표현을 n_mlp*d차원으로 확장하여 더 풍부한 특징을 학습합니다.
            nn.Linear(d, n_mlp * d),

            # ReLU 활성화 함수는 비선형성을 추가하여 복잡한 패턴을 학습하게 합니다.
            nn.ReLU(),

            # 두 번째 선형 계층은 확장된 특징을 다시 d차원으로 축소하여 블록 출력 크기를 입력과 맞춥니다.
            nn.Linear(n_mlp * d, d),
        )

    # forward 메서드는 입력 x를 Transformer Block에 통과시킵니다.
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Self-Attention을 적용하여 각 토큰이 문장 안의 다른 토큰을 참고한 표현을 만듭니다.
        x_prime = self.attention(x)

        # Residual Connection으로 attention 결과와 원래 입력을 더하고 LayerNorm을 적용합니다.
        x = self.norm1(x_prime + x)

        # Feed Forward Neural Network를 적용하여 토큰별 표현을 추가로 변환합니다.
        x_prime = self.ff(x)

        # FFNN 결과와 입력을 다시 더한 뒤 LayerNorm을 적용하여 최종 블록 출력을 반환합니다.
        return self.norm2(x_prime + x)


class Encoder(nn.Module):
    '''
    입력 문장을 읽어서 문장 전체 의미를 은닉상태로 압축하는 인코더입니다.
    '''
    def __init__(self, vocab_size, embed_size, hidden_size, max_seq_len=128, heads=4, depth=2):
        # 부모 클래스 (nn.Module)의 초기화 기능을 실햄함 (부모 생성자 실행)
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size, padding_idx=0)
        # 위치 임베딩 (Transformer는 순서 정보가 없으므로 필요)
        self.pos_embedding = nn.Embedding(max_seq_len, embed_size)
        self.transformer_blocks = nn.Sequential(
            *[TransformerBlock(d=embed_size, heads=heads) for _ in range(depth)]
        )
        # Transformer 출력 → GRU hidden 형태로 변환 (1, batch, hidden_size)
        self.fc = nn.Linear(embed_size, hidden_size)

    def forward(self, source_idx):
        b, l = source_idx.size()
        # 단어 임베딩 + 위치 임베딩
        pos = torch.arange(l, device=source_idx.device)
        x = self.embedding(source_idx) + self.pos_embedding(pos).unsqueeze(0).expand(b, l, -1)
        # Transformer Block 통과
        x = self.transformer_blocks(x)
        # 마지막 토큰의 출력을 문장 벡터로 사용
        sentence_vector = x[:, -1, :]  # (batch, embed_size)
        hidden = self.fc(sentence_vector)  # (batch, hidden_size)
        hidden = hidden.unsqueeze(0)  # (1, batch, hidden_size) ← GRU가 기대하는 형태
        return hidden
    # clsss Encoder -----------------------------------------------------------------------

class Decoder(nn.Module):
    """인코더 은닉 상태를 기반으로 번역 문장을 한글자씩 생성하는 디코더입니다."""
    def __init__(self, vocab_size, embed_size, hidden_size):
        # 반드시 첫줄에 부모 생성자 호출함
        super().__init__()
        # 출력 언어의 문자 인덱스를 벡터로 바꾸기 위한 임베딩 계층
        self.embedding = nn.Embedding(vocab_size, embed_size, padding_idx=0)
        # 이전 글자와 이전 은닉 상태를 이용해 다음 은닉 상태를 계산하는 GRU 계층
        self.gru = nn.GRU(embed_size, hidden_size, batch_first=True)
        # GRU 출력 벡터를 전체 문자 사전 크기의 점수(logits)로 변환하는 선형 계층
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, decoder_input_idx, hidden):
        # 디코더 입력 글자 인덱스를 임베딩 벡터로 변환함
        embedded = self.embedding(decoder_input_idx)
        # 인코더에서 전달받은 hidden을 초기 상태로 사용해서 출력 시퀀스를 계산함
        outputs, hidden = self.gru(embedded, hidden)
        # 각 시점의 GRU 출력 벡터를 문자열 점수(logits)로 변환함
        logits = self.fc(outputs)
        # 학습에는 logits가 필요하고, 다음 단계 추론에는 hidden이 필요함
        return logits, hidden
# clsss Dencoder -----------------------------------------------------------------------

class Seq2SeqTranslator(nn.Module):
    """인코더와 디코더를 하나로 묶는 전체 번역 모델입니다."""
    def __init__(self, vocab_size, embed_size, hidden_size):
        super().__init__()
        # 입력 문장을 의미 벡터로 압축하는 인코더를 생성함
        self.encoder = Encoder(vocab_size, embed_size, hidden_size)
        # 의미 벡터로부터 번역 문장을 생성하는 디코더를 생성함
        self.decoder = Decoder(vocab_size, embed_size, hidden_size)

    def forward(self, source_idx, decoder_input_idx):
        # 인코더가 입력 문장을 읽고 마지막 은닉 상태를 반환함
        hidden = self.encoder(source_idx)
        # 디코더가 정답 문장의 이전 글자들을 입력받아서 다음 글자 점수를 예측함
        logits, _ = self.decoder(decoder_input_idx, hidden)
        # 문자별 점수 텐서를 반환함
        return logits


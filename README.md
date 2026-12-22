# Motion Micro

**한국어만 지원하는 3D 전신 모션 생성 모델.** 과거 64프레임의 자세와 발화·감정·활동량을 받아 다음 256프레임(30fps, 약 8.5초)을 생성합니다. 모델은 46만 파라미터, 가중치는 1.85MB입니다.

## 아키텍처

![Motion Micro의 모션 뱅크 검색, 잔차 TCN, 동작 복원 구조](architecture.svg)

활동량이 비슷한 동작 조각을 **모션 뱅크**에서 찾아 몸의 방향과 다리 길이에 맞춥니다. **8블록 양방향 팽창 잔차 TCN**이 두 보정 헤드에서 키프레임과 중간 세부값을 예측합니다. 디코더가 3차 스플라인으로 프레임을 복원하고, 다리 길이와 발 움직임 제약을 적용합니다.

## 사용법

```sh
git clone https://github.com/judjjd19-cmyk/motion-micro-ko.git
cd motion-micro-ko
python -m pip install -r requirements.txt
```

### 한국어 발화 제어 태그

[`make_control_block`](code/infer.py)은 **4프레임당 43차원 벡터 하나**를 만듭니다. 과거 64프레임과 미래 256프레임을 합해 배치당 80개가 필요합니다.

| 인자 | 값과 의미 |
|---|---|
| `own`, `partner` | 각각 본인·상대의 발화 상태: `0` 말하지 않음, `1` 발화 중, `2` 미관측 |
| `own_text` | 본인의 한국어 발화 텍스트. 발화 중일 때 글자 수·한글 음절 수·구두점 등의 정보를 사용하며 문장 의미를 인코딩하지 않습니다. |
| `own_emotion` | `neutral`, `happy`, `sad`, `angry`, `surprise`, `disgust`, `fear`, `unknown`. 본인이 말하지 않을 때는 `neutral`입니다. |
| `own_elapsed`, `partner_elapsed` | 각 발화가 시작된 뒤 경과 시간(초). 발화 중일 때 0~5초로 제한됩니다. |

### 추론 예제

`input.npz`에 `prefix` (1×64×54), `a` (1×66, 기준 자세), `o` (1×21×3, 관절 오프셋), `fut_act` (1×4×7)를 준비합니다. `fut_act`는 미래 **64프레임 구간마다** 왼발·오른발·골반·상체·왼무릎·오른무릎의 로그 운동 에너지와 저속 발 비율을 담습니다.

```python
import sys

import numpy as np

sys.path.insert(0, "code")
from infer import Activity256Generator, make_control_block

model = Activity256Generator(
    "final_model/model.pt", "final_model/motion_bank.npz", device="cpu"
)

# 예시: 과거 16블록은 대기, 미래 64블록은 본인 발화
c = np.stack([
    make_control_block(own=0, partner=0) if t < 16 else
    make_control_block(
        own=1, partner=0, own_text="안녕하세요.",
        own_emotion="happy", own_elapsed=(t - 16) * 4 / 30,
    )
    for t in range(80)
])[None, ...]

with np.load("input.npz", allow_pickle=False) as data:
    motion, foot_plan = model.generate(
        data["prefix"], data["a"], data["o"], c, data["fut_act"]
    )

np.savez_compressed("motion.npz", motion=motion, foot_plan=foot_plan)
```

출력은 `motion` (1×256×54 자세)과 `foot_plan` (1×256 발 움직임 상태)입니다.

## 실제 실행 예시

**입력:** 합성 중립 자세 64프레임 · `안녕하세요! 오늘 만나서 반갑습니다.` · 본인 발화 · `happy`
**출력:** `motion (1, 256, 54)` · `foot_plan (1, 256)`. 아래는 실제 출력에서 뽑은 프레임입니다.

![입력 준비 자세와 실제 CPU 추론 결과의 3D 관절 투영](examples/motion-output.svg)

[실제 입력 배열 다운로드](examples/input.npz)

```sh
python examples/run_demo.py
```

**CPU 측정:** Intel Core i7-2600 (3.40GHz), PyTorch CPU, 1스레드, 배치 1.

| 가중치·뱅크 로딩¹ | 첫 256프레임 | 반복 추론 중앙값 (15회) | 로딩 후 / 최대 RAM² |
|---:|---:|---:|---:|
| 0.259초 | 0.319초 | 0.122초 | 283 / 288 MiB |

¹ Python과 라이브러리 import 제외. ² 전체 프로세스 작업 집합. 8.53초 길이의 동작을 한 번에 생성하는 속도이며, 스트리밍 지연을 측정한 값은 아닙니다.

## 데이터 출처

이 모델의 학습에는 과학기술정보통신부와 한국지능정보사회진흥원(NIA)의 지원으로 구축된 AI-Hub [음성 및 모션 합성 데이터(539)](https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=539)도 사용했습니다.

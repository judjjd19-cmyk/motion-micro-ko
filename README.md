# Motion Micro

**한국어 대화용 3D 전신 모션 생성 모델.** 64프레임의 자세와 발화·감정·활동량을 입력하면, 30fps로 다음 256프레임(약 8.5초)을 생성합니다. 모델은 46만 파라미터, 가중치는 1.85MB입니다.

## 사용법

```sh
git clone https://github.com/judjjd19-cmyk/motion-micro-ko.git
cd motion-micro-ko
python -m pip install -r requirements.txt
```

아래 예시는 준비한 입력 `input.npz`에서 동작을 생성합니다. 필요한 배열은 `prefix` (N×64×54), `a` (N×66), `o` (N×21×3), `c` (N×80×43), `fut_act` (N×4×7)입니다. 한국어 발화 제어 벡터는 [`make_control_block`](code/infer.py)으로 만들 수 있습니다.

```python
import sys

import numpy as np

sys.path.insert(0, "code")
from infer import Activity256Generator

model = Activity256Generator(
    "final_model/model.pt", "final_model/motion_bank.npz", device="cpu"
)
with np.load("input.npz", allow_pickle=False) as data:
    motion, foot_plan = model.generate(
        *(data[key] for key in ("prefix", "a", "o", "c", "fut_act"))
    )

np.savez_compressed("motion.npz", motion=motion, foot_plan=foot_plan)
```

`motion`은 `(N, 256, 54)` 자세 시퀀스, `foot_plan`은 `(N, 256)` 발 움직임 상태입니다.

## 데이터 출처

이 모델의 학습에는 과학기술정보통신부와 한국지능정보사회진흥원(NIA)의 지원으로 구축된 AI-Hub [음성 및 모션 합성 데이터(539)](https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=539)도 사용했습니다.

# Motion Micro

**한국어만 지원하는 3D 전신 모션 생성 모델.** 과거 64프레임의 자세와 발화·감정·활동량을 받아 다음 256프레임(30fps, 약 8.5초)을 생성합니다. 학습 가중치(약 46만 파라미터)와 동작 생성에 필요한 내부 메모리·골격 정보가 **`final_model/model.pt` 하나(약 41MB)**에 들어 있습니다.

[감정 태그](#감정-태그) · [실제 실행 예시](#실제-실행-예시)

## 아키텍처

![단일 체크포인트의 내부 모션 메모리, 잔차 TCN, 동작 복원 구조](architecture.svg)

1. **기본 동작:** 앞으로 만들 256프레임을 64프레임씩 네 구간으로 나눕니다. 구간마다 입력 활동량(7차원)이 가장 가까운 내부 동작을 고르고, 현재 몸의 방향과 다리 길이에 맞춰 이어 붙입니다.
2. **동작 보정:** 8블록 양방향 팽창 잔차 TCN이 기본 동작과 한국어 발화·감정 제어를 받아 키프레임과 중간 세부값을 보정합니다.
3. **프레임 복원:** 디코더가 3차 스플라인과 세부값으로 256프레임을 복원하고, 다리 길이와 좌우 발 상태 제약을 적용합니다.

추론용 모델 파일은 `model.pt` 하나입니다. 별도 모션뱅크 파일이나 교체 옵션은 없습니다.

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
| `own_elapsed`, `partner_elapsed` | 각 발화가 시작된 뒤 경과 시간(초). 발화 중일 때 0~5초로 제한됩니다. |

### 감정 태그

`own_emotion`: **`neutral` · `happy` · `sad` · `angry` · `surprise` · `disgust` · `fear` · `unknown`**.

코드에서는 `normal`도 `neutral`로 처리합니다. 내 발화가 없으면 `neutral`을 사용합니다. 학습 데이터와 같은 순서로 벡터의 `c[11:19]`에 원-핫으로 들어갑니다. 예를 들어 `neutral → c[11]`, `happy → c[12]`, `sad → c[13]`입니다.

### 추론 예제

[실제 예제 입력](examples/input.npz)을 그대로 쓰거나, 같은 형식의 입력을 준비합니다. 키는 `prefix` (1×64×54), `a` (1×66), `o` (1×21×3), `c` (1×80×43), `fut_act` (1×4×7)입니다. `fut_act`는 미래 64프레임 구간별 여섯 관절 그룹의 로그 운동 에너지와 저속 발 비율입니다.

```python
import sys

import numpy as np

sys.path.insert(0, "code")
from infer import Activity256Generator

model = Activity256Generator("final_model/model.pt", device="cpu")
with np.load("examples/input.npz", allow_pickle=False) as data:
    motion, foot_plan = model.generate(
        *(data[key] for key in ("prefix", "a", "o", "c", "fut_act"))
    )

np.savez_compressed("motion.npz", motion=motion, foot_plan=foot_plan)
```

출력 `.npz`에는 `motion` (`float64`, 1×256×54 관절 자세 계수)과 `foot_plan` (`int64`, 1×256 좌우 발 상태 코드)이 들어갑니다. 오른쪽 동작 예시의 4번째 프레임(`motion[0, 3, :6]`)은 `[-0.018666, -0.037508, -0.000843, -0.116871, 0.887759, 0.060307]`, 같은 프레임의 `foot_plan[0, 3]`은 `0`입니다.

## 실제 실행 예시

![같은 발화와 시작 자세에서 기본·높은 활동량의 실제 출력 비교](examples/activity-motion.gif)

**동작 크기 비교:** 같은 문장·감정·시작 자세에서 활동량만 높였습니다. 손목의 최대 이동은 리그 키 기준 **17.6% → 34.0%**였습니다. 그림은 두 실제 출력에 같은 축척을 사용합니다.


**입력:** 중립 자세 64프레임 + 아래 한국어 발화·감정 태그 조합. **출력:** 실제 생성된 256프레임 3D 자세.

| 생성 구간 | 실제 입력 문장 | `(own, partner)` | `own_emotion` |
|---|---|---|---|
| 0–2.67초 | 오늘은 조금 속상했어요. | `(1, 0)` | `sad` |
| 2.67–4.80초 | 상대 발화. 본인 텍스트 없음 | `(0, 1)` | `neutral` |
| 4.80–8.53초 | 그래도 만나서 정말 반가워요! | `(1, 0)` | `happy` |

그림의 초 표시는 **생성된 동작 안에서 프레임을 뽑은 시점**입니다. 모델 실행 시간은 아래 CPU 측정 표에 따로 있습니다.

같은 태그 조합을 만들어 다시 실행하려면 `python examples/run_demo.py`.

[같은 문장·자세에서 감정만 바꾼 비교](examples/emotion-comparison.svg)에서는 손목 위치의 RMS 차이가 `neutral` 대비 `happy` 0.073%, `sad` 0.083%였습니다(합성 리그 높이 기준). 이 예제에서 감정별 동작 차이는 작았습니다.

**CPU 측정:** Intel Core i7-2600 (3.40GHz), PyTorch CPU, 1스레드, 배치 1.

| 통합 전 모델 로딩¹ | 첫 256프레임 | 반복 추론 중앙값 (15회) | 로딩 후 / 최대 RAM² |
|---:|---:|---:|---:|
| 0.240초 | 0.120초 | 0.111초 | 282 / 287 MiB |

¹ 통합 전 동일 가중치·모션 메모리의 측정 기록이며 Python과 라이브러리 import는 제외했습니다. ² 전체 프로세스 작업 집합. 8.53초 길이의 동작을 한 번에 생성하는 속도이며, 스트리밍 지연을 측정한 값은 아닙니다.

## 데이터 출처

이 모델의 학습에는 과학기술정보통신부와 한국지능정보사회진흥원(NIA)의 지원으로 구축된 AI-Hub [음성 및 모션 합성 데이터(539)](https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=539)도 사용했습니다.

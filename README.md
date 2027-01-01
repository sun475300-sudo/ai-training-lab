# AI Training Lab: AI가 배우는 모습을 보는 연습실

**한국어** | [English](README.en.md)

처음에는 아무것도 모르는 가상 캐릭터들이 **피아노, 한글 타자, 2048 퍼즐을 연습하며 실력이 느는 과정을 보여 주는 프로그램**입니다. 미리 만든 영상이 아니라 내 컴퓨터에서 실제로 학습하고 채점한 결과를 그립니다.

![연습실 화면. 캐릭터 16개가 피아노 문제를 풀고 오른쪽 그래프에 정답률이 오르는 모습](docs/images/practice.png)

위 화면은 캐릭터 16개가 피아노 문제 512,000개를 연습한 뒤입니다. 처음 보는 문제의 정답률이 0%에서 86%로 올랐습니다.

## 어떻게 배우나요?

![AI가 배우는 과정](docs/images/how-it-works-ko.svg)

이 과정을 많이 반복한 묶음을 **세대**라고 부릅니다. 캐릭터마다 따로 배우므로 실력도 조금씩 다릅니다.

## 무엇을 연습하나요?

![왼쪽부터 피아노, 타자, 2048 과제](docs/images/tasks.png)

| 과제 | 하는 일 |
|---|---|
| 피아노 | 악보 그림을 보고 맞는 건반을 누릅니다. 소리는 나지 않습니다. |
| 타자 | 한글 글자 그림을 보고 글쇠를 차례대로 누릅니다. |
| 2048 | 같은 숫자를 합쳐 점수를 올리는 퍼즐을 풉니다. |

건반과 글쇠의 초록색은 정답, 빨간 X는 틀린 것, 빈 동그라미는 놓친 정답입니다.

배우는 방식도 고를 수 있습니다.

| 방식 | 쉽게 말하면 |
|---|---|
| 무작위 | 배우지 않고 아무거나 고릅니다. 비교하는 기준입니다. |
| 지도학습 | 답을 낸 뒤 선생님이 정답을 모두 알려 줍니다. 2048은 정해진 답이 없어 쓸 수 없습니다. |
| 강화학습 | 맞았는지, 몇 점을 얻었는지만 듣고 스스로 찾아갑니다. |

## 시작하기 (Windows)

1. [Python 3.13](https://www.python.org/downloads/windows/)을 설치합니다(3.11, 3.12도 됩니다). 설치 화면에 `py` 실행기(launcher) 항목이 있으면 함께 설치하세요.
2. 이 페이지 위쪽의 초록색 **Code** 버튼을 누르고 **Download ZIP**을 골라 받은 뒤 압축을 풉니다.
3. 폴더 안의 `run.bat`을 더블클릭합니다. 처음에는 필요한 프로그램을 내려받으므로 몇 분 걸릴 수 있습니다.
4. 창이 열리면 과제와 방식을 고르고 **새로 시작**을 누릅니다.

| 키 | 동작 |
|---|---|
| Space | 일시정지, 다시 시작 |
| S | 저장 |
| Tab | 연습실과 결과 화면 바꾸기 |

세대가 끝날 때, 일시정지할 때, 창을 닫을 때 자동으로 저장합니다. 다음에 열면 이어서 학습할 수 있습니다.

## Linux에서 CPU로 실행하기

저장소 루트에서 Python 3.12로 가상환경을 만듭니다. 이미 의존성을 설치했다면 이 단계는 건너뛰세요.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install 'torch==2.8.0+cpu' --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
```

데스크톱에서는 `.venv/bin/python main.py gui`로 창을 엽니다. 화면이 없는 서버에서는 다음 명령으로 한글 타자 학습 방식을 비교할 수 있습니다.

```bash
.venv/bin/python main.py compare --game typing --characters 4 --gens 40 --seeds 3
```

각 방식으로 40세대씩 3회 학습합니다. 비교 그래프는 `results/compare.html`에서 열 수 있습니다. 학습을 다른 컴퓨터에서 이어가려면 앱을 닫고 `results/`와 `checkpoints/`를 함께 복사하세요.

## Offis에서 학습 기록 보기

한 세대를 기록할 때마다 `results/lab-status.json`에 최근 실행 요약을 씁니다. [Offis](../offis)의 **업무 대시보드 → 업무 → AI Training Lab 기록**은 이 파일만 읽어 실행 목록을 보여 줍니다. Offis는 학습을 시작하거나 바꾸지 않습니다.

```bash
.venv/bin/python main.py status
.venv/bin/python main.py status --offis http://127.0.0.1:3000
```

첫 명령은 지금 상태 파일 내용을, `--offis`를 붙이면 Offis 로컬 서버의 공개 설정 상태까지 함께 출력합니다. 외부 주소는 거부합니다. Offis 쪽 설정은 Offis README의 ‘AI Training Lab 기록 보기’를 참고하세요.

## 결과 보기

![결과 화면. 실행별 비교, 정답률 그래프, 실패 유형, 세대별 기록](docs/images/results.png)

**결과** 화면에서 이전 학습과 비교하고, 자주 틀린 유형을 보고, CSV 파일로 저장할 수 있습니다.

## 더 해 보기

| 하고 싶은 일 | 방법 |
|---|---|
| NVIDIA 그래픽카드(GPU)로 학습 | `run.bat`을 한 번 실행한 뒤 `gpu_setup.bat`을 더블클릭합니다. 수 GB를 내려받습니다. |
| Python 없이 실행되는 프로그램 만들기 | `run.bat`을 한 번 실행한 뒤 `build.bat`을 더블클릭합니다. `dist\AI-Training-Lab` 폴더에 생깁니다. |
| 학습 방식 비교 | 명령 프롬프트에서 `run.bat compare --game typing` |
| CPU와 GPU 속도 비교 | `run.bat bench --game 2048` |
| 저장된 AI 다시 채점 | `run.bat evaluate --run 3` (3은 실행 번호) |

자세한 사용법과 숫자의 뜻은 [사용 설명서](docs/사용설명서.md)에 있습니다.

## PC와 클라우드 학습 기록 합치기

학습 창을 닫고 Windows에서 `transfer.bat`을 실행하세요. **1**은 ZIP 가져오기, **2**는 ZIP 내보내기, **3**은 실행 번호로 이어하기입니다. 가져올 때 번호 변경을 확인하고 `YES`를 입력하면 기존 기록을 백업한 뒤 병합합니다. 본인이 만든 신뢰할 수 있는 ZIP만 사용하세요. [상세 절차와 복구 방법](docs/학습기록-병합.md)

## 측정한 성적

캐릭터 64개를 오래 학습한 결과입니다(3번 평균. 피아노와 타자 3,000세대, 2048 1,000세대). 조건과 원본 기록은 [PR 1](https://github.com/sun475300-sudo/ai-training-lab/pull/1)에 있습니다.

| 과제 | 무작위 | 지도학습 | 강화학습 |
|---|---|---|---|
| 피아노 정답률 | 0.0% | 98.4% | 97.9% |
| 타자 정답률 | 0.0% | 91.6% | 83.4% |
| 2048 평균 점수 | 1,114점 | 쓸 수 없음 | 18,648점 |

## 아직 확인하지 못한 것

- Windows에서 창을 직접 보며 버튼을 누르는 시험. 위 화면은 Linux에서 같은 프로그램을 실행해 찍었습니다.
- Python이나 NVIDIA 그래픽카드가 없는 다른 컴퓨터에서의 실행
- `run.bat`과 `gpu_setup.bat`을 더블클릭하는 설치 과정

## 폴더 안내

| 위치 | 내용 |
|---|---|
| [`main.py`](main.py) | 프로그램 시작 |
| [`app/`](app/) | 화면 |
| [`games/`](games/) | 세 과제의 문제, 규칙, 채점 |
| [`learning/`](learning/) | AI 학습, 저장, 비교 |
| [`data/`](data/) | 타자 과제의 글자 그림 |
| [`tests/`](tests/) | 자동 시험 |
| [`docs/`](docs/) | 사용 설명서와 그림 |
| `results/`, `checkpoints/` | 학습 기록과 저장본. 실행하면 생기며 GitHub에는 올라가지 않습니다. |

## 개발하는 사람을 위한 확인 방법

`run.bat`을 한 번 실행한 뒤 입력합니다.

```powershell
.\.venv\Scripts\python -m pytest
```

Linux에서 화면 없이 전체 테스트를 실행하려면 다음 명령을 사용하세요.

```bash
SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy .venv/bin/python -m pytest -q
```

`test_cuda_path_never_mixes_devices`는 GPU 없이도 가상 CUDA 텐서로 학습·평가·저장 과정의 장치 배치를 검사합니다. 실제 GPU의 연산 결과와 속도는 CUDA 환경에서 별도로 확인해야 합니다.

## 라이선스

[MIT](LICENSE). 타자 과제의 글자 그림은 나눔고딕으로 만들었습니다. 출처는 [data/README.md](data/README.md)에 있습니다.

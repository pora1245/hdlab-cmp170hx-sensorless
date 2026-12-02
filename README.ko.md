# NVIDIA CMP 170HX (GA100) `Xid 62` / `PMU halted` — 속도 저하 없는 센서리스 운용

[English](README.md) | **한국어**

> **VFI unlock**(`gpu-unlock`, 퓨즈/“Goldilocks” 전압 글리치 개조) 이후 **CMP 170HX (GA100)** 카드에서 생기는
> **NVIDIA Xid 62 (`PMU halted`)** 와 **`RmInitAdapter failed (0x62:0x40:2130)`** 의 근본 원인, 현장 수리법,
> 그리고 실제 운영에서 검증한 우회책을 정리한 저장소다. 원인은 죽었거나 열화된 **`INA3221`** 전력 모니터
> 버스(**PMU I2C port 2 = `I2CC`, 주소 `0x40`**)다. 우회책은 이런 카드를 최고 속도 그대로 계속 쓰게 해 준다:
> **VBIOS “Candidate K” RAM 오버라이드**(**`SW Power Cap 210 MHz`** 잠금 해제) + 호스트 쪽
> **v3.1 보정형 다중 센서 sensorless power governor**(센서 없는 카드의 전력을 대신 추정해 클럭을 제어하는 프로그램).

| 운영 결과 (CMP 170HX 4장, TP4 LLM 서빙, 그중 1장 센서리스) | |
|---|---|
| 검증된 무중단 가동 | **6시간 이상, 거버너 틱 452,994회 (50 ms), Xid 0회** |
| 순정 4 × 300 W 대비 서빙 속도 | **TP4 속도 저하 0.0 %** |
| 센서리스 카드가 상한 **1,470 MHz** 를 연 상태로 돈 비율 | 전체 틱의 **98.5 %** |
| 센서리스 카드 최고 온도 | **코어 61 °C / HBM 66 °C** |
| 추정기 정확도 (교차 검증, 부하 구간 샘플) | 카드당 **MAE 8–10 W** |
| v3.1을 실제 전력계와 비교 (진짜 바이패스로 부팅한 카드의 `INA3221` 을 `/dev/i2c` 로 직접 읽음) | **300 W 상한에서 MAE 2.6 W, 정상 부하 전체 6.2 W, R² 0.92; 정상 포화 구간 틱 중 300 W 초과 0 %** |

여기 있는 모든 것은 클린룸(원본 코드를 보지 않고 새로 작성)으로 만든 **Apache-2.0** 코드이며, 순수 Python 3
표준 라이브러리(+ NVML / BAR0 접근용 `ctypes`)만 쓴다.
**NVIDIA 펌웨어는 배포하지 않는다**: VBIOS 오버라이드는 *여러분 자신의* 카드 덤프에서 생성한다.

> [!CAUTION]
> “Candidate K” VBIOS 오버라이드는 **카드 자체의 전력 측정과 대부분의 전력 제한 정책을 꺼 버린다**. 이 상태로
> 부팅한 카드는 가짜 값 `1.55 W` 를 보고하며, 스스로는 300 W를 훨씬 넘게 끌어 쓸 수 있다.
> **거버너가 돌지 않는 상태로는 절대 부팅하지 말고**, 모든 GPU 작업보다 거버너가 먼저 뜨도록 순서를 잡아라.
> 먼저 [위험성 및 주의사항](#4-risks-caveats-and-mandatory-safety-rules)을 읽어라. 사용에 따른 책임은 본인에게 있다.

---

## 목차

1. [문제와 하드웨어 원인 (`Xid 62` 심층 분석)](#1-the-problem-xid-62-deep-dive-and-hardware-root-cause)
2. [경과 및 시행착오](#2-investigation-timeline-and-eliminated-hypotheses)
3. [센서 없는 운용 시스템의 동작 원리](#3-how-the-sensorless-system-works)
4. [위험성 및 주의사항 (필수 안전 규칙)](#4-risks-caveats-and-mandatory-safety-rules)
5. [사용 방법 (단계별)](#5-step-by-step-usage-guide)
6. [저장소 구조와 테스트](#6-repository-layout-and-tests)

더 깊은 자료: [docs/vbios-power-tables.md](docs/vbios-power-tables.md) (VBIOS `BIT 'P'` 테이블, 오버라이드 형식,
시도한 모든 후보) · [docs/governor-v3.md](docs/governor-v3.md) (추정기, 제어 법칙, 보정, 로그) ·
[docs/reliability-scorecard.ko.md](docs/reliability-scorecard.ko.md) (실제 전력계로 잰 정확도와 300 W 초과 위험;
[English](docs/reliability-scorecard.md)).

---

<a id="1-the-problem-xid-62-deep-dive-and-hardware-root-cause"></a>

## 1. 문제와 하드웨어 원인 (`Xid 62` 심층 분석)

### 1.1 증상과 고장 연쇄

VFI unlock 이후 멀쩡히 돌던 카드가 갑자기 떨어져 나간다. 유휴 상태일 때도, 유휴↔부하 전환 중에도, LLM 디코딩
도중에도 일어난다. 그 뒤로는 **부팅할 때마다 실패한다**:

```text
NVRM: Xid (PCI:0000:e1:00): 62, pid=..., 00021459 00020f55 0001d33e 0001ce62 00001ce8 0001dab6 00000011
NVRM: Xid (PCI:0000:e1:00): 154, GPU recovery action changed from 0x0 (None) to 0x2 (PF FLR)
...                         (next boot)
NVRM: GPU 0000:e1:00.0: PMU has halted
NVRM: RmInitAdapter failed! (0x62:0x40:2130)
$ nvidia-smi -r -i 0000:e1:00.0   ->   "Resetting GPU ... is not supported"
```

1. **`Xid 62`** — PMU(GPU 안의 전원 관리용 falcon 마이크로컨트롤러)가 멈춘다. 16진수 7개 워드는 멈춘 시점의
   PC(프로그램 카운터, 실행 중이던 명령 위치)와 그 뒤를 잇는 `TRACEPC` 링(최근 실행 위치 기록)이다
   ([`diag/pmu_trace.py`](diag/pmu_trace.py)로 확인).
2. **`Xid 154`** — 드라이버가 PF FLR(function-level reset, PCIe 기능 단위 리셋)을 요청한다. 효과는 없다.
3. 다음 드라이버 로드 때 **`RmInitAdapter failed (0x62:0x40:2130)`** — `0x62` 는 초기화 중에 PMU가 다시
   멈췄다는 뜻이다. 웜 리부트, `nvidia-smi -r`(이 보드에서는 지원 안 됨), 심지어 30–90초 동안 AC 전원을 완전히
   끊는 콜드 사이클로도 되살아나지 않는다.

관찰된 `Xid 62` 시그니처 (모두 뒤이어 `RmInitAdapter failed (0x62:0x40:2130)` 발생):

| 형태 | 워드 | 관찰 |
|---|---|---|
| 런타임 정지 | `00021459 00020f55 0001d33e 0001ce62 00001ce8 0001dab6 00000011` | 서로 다른 카드 3장 |
| 런타임 정지 (변형) | `00021459 00021441 00020f55 0001d33e 0001ce62 00001ce8 00000011` | TP4 서빙 중 |
| 부팅 실패 B | `000165cc 00016609 0001d803 0001daf3 0000014d 00005bc7 00000011` | 부팅 시 카드 2장 |
| 부팅 실패 C | `00021459 00020f55 0001720f 000170ac 00016524 00016609 00000011` | 부팅 시 |

### 1.2 결정적 증거: I2C port 2에서 `0x40` 의 NACK

멈춘 PMU와 PMGR I2C 컨트롤러를 BAR0(GPU 레지스터를 직접 들여다보는 PCIe 메모리 창)로 **읽기 전용**으로 읽어 보니
([`diag/i2creg.py`](diag/i2creg.py)), 고장 난 카드마다 같은 그림이 나왔다:

| | PMU `CPUCTL` | I2C port 2 제어 | port 2 주소 | 의미 |
|---|---|---|---|---|
| 고장 카드 | `0x50` (**정지**) | **`0x200000b0`** (bit 29만) | **`0x40`** | PMU가 **INA3221** 에 말을 걸었고 **NACK**(I2C에서 상대가 응답하지 않음)를 받음 |
| 정상 카드 | `0x40`/`0x60` (동작 중) | `0x000000b0` 유휴 / `0xe00000b0` 사용 중 | `0x3040` | 정상 읽기 |

정상 카드에서는 약 4,300개 샘플 중 `0x200000b0` 이 한 번도 나오지 않았다. port 0, 1, 3은 정상 카드와 고장 카드가
똑같았다. 고장 카드를 센서 바이패스(초기화가 되도록 센서를 건너뛰게 하는 설정)로 부팅한 뒤 호스트에서 port 2를
스캔했다 ([`diag/i2cscan.py`](diag/i2cscan.py), [`diag/i2cprobe.py`](diag/i2cprobe.py)):

| 카드 | port 2 응답 장치 (`0x23 0x24 0x25 0x26 0x40`) | INA3221 |
|---|---|---|
| 정상 | 5개 모두, 매번 | TI `0x5449` / die `0x3220`, 3채널 모두 12.16–12.19 V |
| SLOT1 카드 (세척 전) | 주소는 ACK하지만 **데이터가 `0xFF`** (SDA가 High에 붙어 있음); 가끔은 `0x25` 만 응답 | 20회 중 0회 성공 |
| SLOT3, SLOT4 카드 | **아무것도 응답 안 함** — VRM 컨트롤러 `0x25` 조차 무응답 | — |

즉 **칩 하나가 죽은 것이 아니다**: **버스 경로 전체**가 망가져 있다. INA3221 자체는 보드 반대쪽 끝, 12 V 입력
옆에 있는데 멀쩡했다 (세척 후 다시 정상 응답했다).

### 1.3 하드웨어 원인: `I2CC` 위의 VFI 탭

```text
                      CMP 170HX board (simplified)                       12 V input
   GA100 PMU ── I2C port 2 (1.8 V side) ──┐                               │
                                          │                               │
                                   ┌──────┴──────┐  I2CC_3V3_SDA/SCL      │ shunts
                                   │    Q808     │ ════════╦══════════════╪════════╗
                                   │ dual N-MOSFET│        ║              │        ║
                                   │ level shifter│        ║        ┌─────┴────┐   ║
                                   │  1.8 V↔3.3 V │        ║        │ INA3221  │   ║
                                   └─────────────┘        ║        │  @0x40   │   ║
                                        ▲                 ║        │ 3-ch pwr │   ║
              VFI unlock: Pico wires ───┘ soldered        ║        └──────────┘   ║
              to the I2CC SDA/SCL vias right next to Q808 ║                       ║
              (+ GND, PEX_RST_BUF*)                ┌──────┴──────┐        weak pull-ups
                                                   │  MP2888B    │        (~mA budget)
                                                   │ NVVDD VRM   │
                                                   │   @0x25     │  (+ 0x23 0x24 0x26)
                                                   └─────────────┘
```

* VFI(voltage fault injection, 전압을 순간적으로 흔들어 보안 검사를 넘기는 기법) unlock은 Raspberry Pi Pico를
  **`Q808` 옆의 `I2CC_3V3_SDA/SCL` 비아**(기판 층을 잇는 작은 구멍)에 납땜한다. `Q808` 은 PMU의 1.8 V I2C를
  3.3 V 보드 버스로 레벨 변환하는 듀얼 N-MOSFET이다. Pico는 `I2CC` 를 통해 **MP2888B NVVDD VRM(`0x25`)**
  (코어 전압을 만드는 전원 컨트롤러)에 명령을 보내 `PEX_RST` 해제 순간에 코어 전압을 글리치시킨다.
* 같은 버스(PMU **I2C port 2**)에 **INA3221(`0x40`)** 도 달려 있다. 12 V 입력 레일을 재는 3채널 모니터다.
  PMU는 이 칩을 쉬지 않고 읽는다. 초기화 때 이 칩이 *반드시* 응답해야 하며, 응답이 없으면 PMU 펌웨어가 멈춘다
  → `Xid 62`.
* I2C는 약한 풀업을 쓰는 오픈 드레인(장치가 선을 Low로 끌어내리기만 하는 방식) 버스다. SDA/SCL에 수 µA–mA의
  **누설 전류**만 있어도 슬레이브가 선을 Low로 끌어내리지 못하거나(NACK), 데이터가 High에 붙어 버린다(`0xFF`).

### 1.4 왜 며칠 뒤에 고장 나는가, 왜 세척으로 세 장 중 두 장이 고쳐졌는가

* **남은 납땜 플럭스(납땜 보조제 잔여물)는 흡습성이 있다.** 습기를 천천히 빨아들이고, SDA/SCL과 3.3 V, GND
  사이의 DC 바이어스 때문에 탭 지점에서 **전기화학적 마이그레이션**(습기와 전압 때문에 금속 이온이 이동해 누설
  경로가 자라는 현상)이 일어나 누설 경로가 점점 커진다. 그래서 개조 후 며칠 잘 돌다가 고장이 난다. 보통은
  유휴↔부하 전환 때, 즉 온도가 변하는 가운데 PMU가 I2C 시퀀스를 돌릴 때 터진다.
* **탭 주변을 이소프로필 알코올로 표면 세척하자 SLOT3, SLOT4 카드는 완전히 고쳐졌다** (각각 한 번씩 고장 났고,
  그 뒤 재발 없음, 센서 복귀, 300 W, 바이패스 제거).
* **SLOT1 카드는 재발했다 — 1차 세척 6일 뒤, 2차 세척 약 12시간 뒤.** 이 카드는 “ACK는 하는데 데이터가 `0xFF`”
  패턴을 보인 유일한 카드이기도 하다. 가장 유력한 원인은 **`Q808` 아래에 갇힌 플럭스**(표면 닦기로는 닿지 않음)
  그리고/또는 열 사이클에 따라 열렸다 닫혔다 하는 **납땜 크랙 / 패드 들뜸 / 비아 크랙**이다. 물리적 해결책은
  **탭 납땜부 열풍 리플로우, 초음파 플럭스 제거, 또는 `Q808` 교체**이며, 그 뒤 재검증해야 한다.
* **수리 합격 기준:** port 2에서 다섯 장치가 매 스캔마다 모두 응답하고, INA3221이 `0x5449` / `0x3220` 과
  세 채널 모두 약 12 V를 돌려주며, 콜드 전원 사이클 + 웜 리부트를 반복해도 `Xid 62` 가 나오지 않을 것.

---

<a id="2-investigation-timeline-and-eliminated-hypotheses"></a>

## 2. 경과 및 시행착오

### 2.1 경과 (CMP 170HX 4장, 80 GiB, PCIe Gen4 x16, 300 W, 오픈 드라이버 + `gpu-unlock`)

| 시점 | 카드 | 일어난 일 | 결과 |
|---|---|---|---|
| Day 0 | SLOT1 | `Xid 62 → 154` 세 번 (벤치 시작, 벤치 후, 유휴) | 매 부팅: `RmInitAdapter failed (0x62:0x40:2130)` |
| Day 0 밤 | SLOT1 | 드라이버 3종, unlock 끄기, I2C 감속, 콜드 전원 사이클, 슬롯 교체 | 모두 실패 — **고장이 카드를 따라다님** |
| Day 0–1 | SLOT1 | 센서 바이패스로 부팅, 버스 스캔 | 주소 ACK, 데이터 `0xFF`, INA3221 20회 중 0회 |
| Day 1 | SLOT1 | **1차 표면 세척** | 호스트에서 I2C 읽기 다시 정상; 재부팅 7회 중 5회는 바이패스 없이 부팅; 300 W에서 I2C 읽기 3,120회, 실패 0회 |
| Day 2–3 | SLOT4 | 서빙 중 3회 정지, 이후 영구 고장 | port 2 NACK `0x40`; 바이패스 스캔: **응답 장치 0개** |
| Day 3 | SLOT4 | **세척** | 수리됨, 재발 없음 |
| Day 3 | SLOT3 | 디코딩 중 `Xid 62 → 154 → 45` | 같은 시그니처, 응답 장치 0개 |
| Day 3 | SLOT3 | 바이패스 + Candidate K + v2 follower로 센서리스 운용, 4장 모두 200 W (~5시간) | **Xid 0회, 서빙 유지** |
| Day 3 | SLOT3 | **세척** | 수리됨, 바이패스 제거, 300 W 복귀 |
| Day 7 | SLOT1 | 운영 중 `Xid 62 → 154` (1차 세척 약 6일 뒤) | 다시 port 2 NACK `0x40` |
| Day 8 | SLOT1 | **2차 세척** | 부팅되지만 TP4 서빙 **약 12시간 뒤 `Xid 62`** |
| Day 9 | SLOT1 | 추가 조치 후에도 계속 고장 | → **v3 거버너로 센서리스 운영 전환** |

### 2.2 시험해서 배제한 것들

| 가설 / 시험 | 결과 |
|---|---|
| PCIe 슬롯 / 라이저 (슬롯 교체) | 고장이 **카드를 따라다님** |
| 웜 리부트, 30–90초 AC 콜드 전원 사이클 | 여전히 `RmInitAdapter failed` |
| 드라이버: 순정 독점 드라이버, 오픈 모듈 포크, unlock 모듈 비활성화 | 똑같은 `Xid 62` 시그니처 → 드라이버와 무관한 PMU 펌웨어 경로 |
| `gpu-unlock` HBM PLL 거버너 / P8 유휴 상태 (유휴↔부하 전환 가설) | 둘 다 꺼도 `Xid 62`; 최대 부하와 부팅 때도 고장 → 기각 |
| I2C port 2 속도 `400 → 60 kHz` (VBIOS의 CCB 속도 코드 오버라이드) | 여전히 `Xid 62` |
| 전력 / 열 / PCIe 신호 무결성 | 25–36 W 유휴, 27–30 °C에서 Xid 발생; AER/LnkSta 깨끗함 |
| InfoROM 손상 | `Xid 63/64` 없음 → 가능성 낮음 |
| INA3221 칩 고장 | 세척 후 정상 응답 → 칩이 아니라 **버스** 문제 |

### 2.3 센서 바이패스만으로는: 부팅은 되지만 `SW Power Cap` 이 카드를 210 MHz에 묶는다

첫 우회책은 고전적인 **센서 바이패스**였고, VBIOS RAM 오버라이드 두 개로 구현했다:
`PWR_DEVICE[1]`(INA3221)의 class를 `0x01 → 0x00` 으로, 전력 **채널 4–6**(이 칩의 세 레일)의 class를
`sensor → estimated` 로 바꾼다. PMU가 더 이상 INA3221과 통신하지 않으니 카드는 초기화된다: `Xid 0`, 80 GiB,
Gen4. 하지만 `nvidia-smi` 는 **`1.55 W`** 를 보여 주고, 부하가 걸리자마자 **`SW Power Cap`(스로틀 사유 `0x4`)이
SM 클럭을 `210 MHz` 에 고정시킨다** (4장 부하에서 샘플의 92 %). 이제 “estimated”가 된 레일을 여전히 참조하던
정책들이 오작동한 것이다.

### 2.4 VBIOS 역분석: Candidate K

VBIOS `92.00.6D.00.0A` 의 `BIT 'P'` v2 테이블을 파싱해 보니
([`tools/parse_vbios_power_tables.py`](tools/parse_vbios_power_tables.py)), 채널 20개 위에 전력 정책
행 20개(각 67 B)가 있었다:

| 행 | 정책 | 채널 | 제한값 | Candidate K |
|---|---|---|---|---|
| 2 | **TGP** (total graphics power, 보드 전체 전력) | ch0 = 4+5+6+10 (보드 합계) | 100 / 250 / **300 W** | **유지** (끌 수 없음) |
| 3, 4, 5 | 레일 전력 | ch4 66 W, ch5 / ch6 175 W | | **비활성화** |
| 8, 9 | 8핀 커넥터 전류 | ch16 / ch17 | 18.4 A | **비활성화** |
| 13 | **NVVDD 전류** | ch19 (VRM 텔레메트리) | **270 A** | **유지** |
| 0, 1, 15 | 매우 높은 상한 | ch1 / ch12 | 5001 W / 1001 W | 유지 |

실제 하드웨어에서 배운 규칙 (하나 배울 때마다 재부팅 한 번):

* **romOverride 항목 형식:** `92 00 6D 00 0A` (VBIOS 버전) + 3바이트 이미지 오프셋 (LE) + 2바이트 길이 (BE) + 데이터.
  확장 이미지(`0x26000..0x41a00`)는 합이 256으로 나눠 0이 되어야 하며, 마지막 바이트로 맞춘다.
* **데이터가 75바이트를 넘는 항목은 아무 말 없이 무시된다.** 1,006 B짜리 “전부 끄기” 패치 하나는 로드된 것처럼
  보였지만 아무것도 바뀌지 않았다 (후보 C, D, G). 행을 나눠야 한다: 인접한 67 B 행 두 개는 68 B 항목 하나에
  들어가지만 세 번째는 안 된다 → `J1` = 행 3–4, `J2` = 행 5, `J3` = 행 8–9.
* **TGP(행 2)를 끄면 초기화가 깨진다:** `GSP_INIT` 이 `0x40` 으로 실패한다 (후보 E, P6).
* 행 0/1/15/13을 나머지와 함께 끄는 것(항목 10–11개)도 초기화에 실패했다 (후보 J, J').
* NVVDD 행 13만 끄는 것은 아무 변화가 없었다 (후보 A).
* **Candidate K = 바이패스 + 행 3–5 + 행 8–9 끄기, P8 항목 없음, 항목 7개: `SW Power Cap` 사라짐.** 똑같은
  4장 부하에서 샘플 1,474개 중 1,471개가 스로틀 사유 0이었고, 이 카드의 클럭이 정상 카드들을 그대로 따라갔다
  (차이 중앙값 0 MHz). TGP, NVVDD 270 A, 열 관련 정책은 그대로 살아 있다.

[`tools/build_vbios_overrides.py`](tools/build_vbios_overrides.py)는 덤프에서 정확히 이 파일들을 다시 만들어
내며, 하드웨어에서 시험한 오버라이드 파일 10개를 모두 바이트 단위로 똑같이 재현함을 확인했다 (SHA-256은
[`tests/test_vbios_override_builder.py`](tests/test_vbios_override_builder.py)에 있음).

### 2.5 v1/v2 follower에서 v3 보정형 거버너로

Candidate K는 클럭 잠금을 없애 주지만, 이제 카드는 **눈이 먼** 상태다: 자기 전력 제한이 작동할 수 없다.
텐서 병렬(TP4, 모델을 4장에 쪼개 동시에 계산하는 방식) 추론에서는 네 장이 같은 순간에 같은 커널을 실행하므로,
정상 카드들의 실시간 센서 값으로 눈먼 카드를 대신할 수 있다.

| | v1 / v2 “follower” | **v3 보정형 다중 센서 거버너** |
|---|---|---|
| 추정 | `1.22 × max(peer power)` | 카드별 물리 모델: 정적 전력 (유휴 + 누설·T + P0 단차) + 각 leader의 동적 전력 × `peer_scale` × `(f_self / f_leader)^γ`, 모든 leader에 대해 가중 평균 |
| 전력 제한 | 4장 모두 **200 W** 로 강제 | 정상 카드는 **300 W** 유지; 눈먼 카드는 보정된 `TARGET_W` (272 W; v3.1에서는 280.7 W)로 제한 |
| 유휴 | 클럭 900 MHz 고정 | 추정치가 목표 아래면 언제나 **상한 1,470 MHz 개방** (부스트 지연 0 ms) |
| leader 유휴, follower 작업 중 | 감지 못함 | 0.15초 뒤 **solo 모드**: 클럭별 최악 경우를 가정한 보수적 한계 |
| 열 | 절대 온도만 | 동료 카드 대비 **슬롯 상대** 온도 (보정된 기준값, 예: `0.0 °C` 차이에서 경고) + 절대 온도 단계 |
| 오차 | 65–75 W 과대 추정 | **MAE 8–10 W** (교차 검증) |
| 서빙 비용 | **TP4 속도 15–20 % 저하** | 순정 300 W 대비 **0.0 %**, 6시간 이상 / 틱 452,994회, `Xid 0` |

#### v3.1: 실제 전력계로 잰 결과

정상 카드를 Candidate K로 부팅하면 고장 난 카드와 똑같이 보인다. NVML은 1.55 W를 보이고, PMU 브레이크도 꺼진다. 하지만 그 카드의 `I2CC` 버스는 멀쩡하다. 그래서 `/dev/i2c` 로 `INA3221` 을 직접 읽어 실제 보드 전력을 잴 수 있다. 정상 카드 3장(110·108·128 SM)을 한 장씩 이렇게 부팅해, 센서리스 추정치를 진짜 정답과 비교했다. 그 결과 다음 네 가지를 바꿨다.

* **고부하 보정**(heavy-load boost).
  - 문제: 모든 카드가 300 W 상한에 걸리면 클럭은 SM 수와 V-F 등급(칩마다 다른 전압-주파수 특성)에 따라 정해진다. `(f 비율)^γ` 항은 이 클럭 차이를 전력 차이로 잘못 읽어, 밀집 GEMM에서 128-SM 카드를 −33 W 낮게 추정했다.
  - 해결: 쌍마다 `heavy_boost`(SM 수 비율에 가깝다)를 둔다. leader가 상한에 걸려 클럭이 약 1300 MHz 아래로 내려갔을 때만 적용된다.
  - 결과: 300 W 정상 GEMM 오차가 −3 … +1 W가 됐다. 서빙 구간은 변하지 않았다.
* **다이 온도 solo 트리거**(`SOLO_DT_C=3`).
  - 문제: NVML 사용률은 solo 부하를 약 0.4초 늦게 보여 준다. 반면 다이 온도는 0.1초 만에 +5 °C 오른다.
  - 결과: solo 감지가 +0.5초에서 +0.19초로 빨라졌다. 108-SM 카드의 순간 최대 전력이 361 W에서 290 W로 줄었다.
* **`--i2c-ground-truth`.** 읽기 전용 `INA3221` 감사다 (`W = 1.0221 · Σ V_bus·V_shunt/5 mΩ − 0.62 W`, 오차 1.6–2.8 W로 검증). 로그용일 뿐 제어에는 절대 쓰지 않으며, 운영 환경에서는 꺼 둔다.
* **바이패스 부팅 보정**(`calibrate_card_profiles.py --i2c-ground-truth --bypassed-card`).
  - 측정하는 동안 `INA3221` 기반 가드가 빠진 PMU 브레이크를 대신한다.
  - 전환 구간과 solo 구간은 맞춤에서 뺀다.
  - 보정 전(blind) 모델도 카드별 보정 결과와 0.5–1.5 W밖에 차이 나지 않았다. 128-SM 쌍둥이에서 정한 126-SM 센서리스 카드 목표는 272 W에서 **280.7 W** 로 올라갔다.

| 카드 (진짜 바이패스, `INA3221` 정답) | MAE 보정 전 → 후 | 상한에서 정상 고부하 (MAE / 편향) | 권장 목표 |
|---|---|---|---|
| 110 SM | 7.1 → 6.6 W | 1.8 / +1.2 W | 279.3 W |
| 108 SM | 7.2 → 6.9 W | 2.0 / −1.6 W | 283.2 W |
| 128 SM | 7.7 → 6.5 W | 3.9 / +3.5 W | 283.7 W |
| 126 SM 센서리스 (128 SM의 쌍둥이) | — | — | **280.7 W** |

구간별 전체 수치, 300 W를 넘을 확률, 운용 지침은 [docs/reliability-scorecard.ko.md](docs/reliability-scorecard.ko.md) 에 있다.

---

<a id="3-how-the-sensorless-system-works"></a>

## 3. 센서 없는 운용 시스템의 동작 원리

```mermaid
flowchart LR
    subgraph GPUs["4 x CMP 170HX, TP4 lockstep"]
        L1["leader card<br/>live INA3221"]
        L2["leader card<br/>live INA3221"]
        L3["leader card<br/>live INA3221"]
        F["sensorless card<br/>Candidate K VBIOS<br/>reads 1.55 W dummy"]
    end
    L1 & L2 & L3 -- "NVML every 50 ms: P, f, T, util" --> G
    F -- "NVML: f, T, HBM T, util" --> G
    P["card_profiles.json<br/>per-card calibration"] --> G
    G["cmp_sensorless_governor.py<br/>estimate -> EMA 0.35 s -> control law"] -- "nvmlDeviceSetGpuLockedClocks(210, ceiling)" --> F
    G -- "fault > 5 s" --> K["KILL_CMD<br/>stop inference containers"]
    S["systemd: Type=notify, WatchdogSec=5,<br/>ExecStopPost --failsafe"] --- G
```

거버너는 50 ms마다 다음을 한다:

1. **추정**: 정상 leader *b* 각각으로부터 눈먼 카드의 전력을 추정한다:
   `P_static = p8_idle_w + leak_w_per_c·T + p0_idle_delta_w·[f > 420 MHz]`,
   `dyn_b = max(0, P_b − P_static(b)) · peer_scale[b] · heavy_boost[b]^w_b · (f_self / f_b)^γ` (γ ≈ 1.7).
   `w_b` 는 leader *b* 가 전력 상한에 걸려 약 1300 MHz 아래로 내려갔을 때만 1이 된다 (v3.1 고부하 게이트).
   `est = P_static + Σ w_b·dyn_b / Σ w_b`. 모든 leader가 유휴인데 follower만 바쁘면 (**solo 모드**: 사용률 기준으로는 0.15초 뒤, 다이 온도가 ≥ 3 °C 뛰면 즉시) `max(est, P_static + solo_dyn_w_at_ref · (f / 1095 MHz)²)` 를 쓴다.
2. **제어**: EMA(지수 이동 평균, 최근 값에 더 큰 비중을 두는 평활화) 0.35초; `TARGET_W` 아래면
   → **상한 1,470 MHz 개방**; 위면 → 모델상 목표에 맞는 클럭을 계산해 즉시 내린다 (원시 추정치 > 목표 + 60 W,
   또는 solo 모드면 같은 틱에 바로 반응). 올릴 때는 틱당 ≤ 120 MHz씩 올리고, 1,470 MHz에서도 목표보다 25 W 아래에
   머문다고 모델이 예측할 때만 1,470으로 바로 복귀한다. 클럭 잠금 쓰기는 값이 바뀔 때나 5초마다만 한다.
3. **열 단계**: (1) 50 °C 이상에서 슬롯 상대 경고가 5초 지속 → 초당 30 MHz씩 감속; (2) 코어 ≥ 76 °C 또는
   HBM ≥ 82 °C 또는 상대 + 2 °C → 즉시 초당 90 MHz씩 감속; (3) **페일세이프**(이상 시 안전한 쪽으로 강제 전환)
   ≥ 85 °C / HBM ≥ 90 °C, leader 전력 제한이 305 W 넘게 올라감, 오래된 샘플, NVML 오류, leader 상실 → 클럭
   ≤ 600 MHz (다시 올리지 않음), 5초 뒤 `KILL_CMD`.
4. **자기 감사**: follower 자신의 센서가 살아 있으면 (재부팅 전 시험이나 수리된 카드), `actual_w` 와 `err_w = est_ema − actual_w` 를 *로그로만* 남긴다. 제어에는 절대 쓰지 않는다. `--i2c-ground-truth` 를 켜면 (v3.1, 기본은 꺼짐), `I2CC` 버스가 살아 있는 바이패스 follower는 대신 자기 `INA3221` 값으로 감사한다.

세부 사항, 파라미터, 로그 형식: [docs/governor-v3.md](docs/governor-v3.md). 측정된 정확도: [docs/reliability-scorecard.ko.md](docs/reliability-scorecard.ko.md).

---

<a id="4-risks-caveats-and-mandatory-safety-rules"></a>

## 4. 위험성 및 주의사항 (필수 안전 규칙)

> [!WARNING]
> **규칙 1 — 거버너가 켜져 있지 않은 상태로 Candidate K(`J1..J3`)를 부팅하지 마라.** Candidate K에서는:
> * `nvidia-smi` / NVML이 **가짜 값 ~`1.55 W`** 를 보고한다; `power.limit` 은 표시되지만 **적용되지 않는다**.
> * **TGP(행 2)는 여전히 “켜져” 있지만 눈이 멀었다**: 채널 0은 이제 *추정값*이 된 레일들의 합이라서 실제 보드
>   전력을 더 이상 제한하지 못한다.
> * 레일 전력 정책과 커넥터 전류 정책은 **꺼져** 있다.
> * 남는 것은 **NVVDD 전류(270 A)** 와 VRM 자체의 과전류 보호뿐이다. 이것들은 단락 / 고장 상황에 맞춘
>   **코어 레일의 전기적 비상 차단 장치**이지 **300 W 연속 보드 전력(TDP) 제한이 아니다**. HBM이나 12 V
>   입력은 보지 못하며, 보드가 열 설계점과 커넥터 설계점을 훌쩍 넘어 돌아가도 그냥 둔다.
> * 열 셧다운과 열 감속은 여전히 작동한다. 이것은 최후의 방어선이지 전력 제한이 아니다.

1. **거버너를 먼저 설치·활성화하고, 그다음 오버라이드, 그다음 재부팅** (§5 참고). 모든 GPU 작업이 거버너 뒤에
   뜨도록 순서를 잡아라 (`systemd/inference-after-governor.conf`). `KILL_CMD` 는 항상 설정해 둬라.
2. **Ampere에서 GPU 사용률 %는 전력이 아니다.** `utilization.gpu` 는 “커널이 돌고 있었다”는 뜻일 뿐이다: 실측
   **사용률 61 % = 321 W** (밀집 텐서 코어 GEMM) 대 **사용률 83 % = 139 W** (가벼운 메모리 대역폭 위주 커널).
   GA100에는 NVML GPM 지표가 없어서 (`Not Supported`) SM별 활동 카운터도 없다. 그래서 거버너는 lockstep으로
   **leader 전력**을 따라가고, **solo 모드**(눈먼 카드는 바쁘고 leader는 유휴)에서는 **클럭별 최악 경우**(밀집
   GEMM 한계)를 가정한다 — 가벼운 solo 커널은 조금 과하게 감속될 수 있는데, 의도된 동작이다.
3. **고정된 온도→전력 공식은 섀시 팬 곡선 아래에서 틀린다.** 우리 섀시에서 한 카드는 어떤 때는
   **62 °C에서 200 W**, 다른 때는 **57 °C에서 255 W** 였다: 팬 컨트롤러가 전체 부하에 맞춰 팬을 올렸기 때문에
   전력이 더 큰데 온도가 *더 낮게* 나온 것이다. 그래서 거버너는 절대 온도로 전력을 추론하지 않는다. 대신 눈먼
   카드를 **같은 순간, 같은 섀시의 동료 카드들과** 비교한다 (슬롯마다 보정한 상대 차이, 예: 동료 두 장 평균보다
   `0.0 °C` 높으면 경고).
4. **TP4 lockstep 가정.** 추정기는 모든 카드가 같은 모델을 텐서 병렬로 돌릴 때 정확하다. 눈먼 카드에서 독립
   작업을 돌리면 보수적인 solo 한계로 넘어간다. leader의 전력 제한을 `LEADER_MAX_LIMIT_W` 보다 높이지 마라
   (일부러 페일세이프가 걸리게 해 두었다).
5. **프로필은 물리 카드마다 다르다.** 예제 프로필은 한 서버에서 나온 것이다. 여러분 카드로 다시 맞추고 보정하라
   (`fit_historical_profiles.py`, `calibrate_card_profiles.py`). 눈먼 카드의 목표값은 SM 수가 비슷한 정상
   **쌍둥이** 카드에 여유분을 더해 정한다.
   - v3.1, 쌍둥이를 진짜 바이패스 상태에서 잼: 128-SM 쌍둥이 여유 16.3 W → **280.7 W**.
   - v3: 29.5 W → 272.0 W.
6. **근본 결함은 계속 진행된다.** 세척하지 않은 부식성 플럭스는 계속 이동하며 근처 배선을 공격할 수 있다 (예: 탭
   옆의 `PEX_RST_BUF*` — PCIe 리셋 고장이 나면 카드가 버스에서 아예 사라진다). 센서리스 운용은 **물리적 수리
   전까지의 임시 다리**로 여기고, 해당 부위를 주기적으로 점검하라.
7. **세척이 검증되기 전에는 컨포멀 코팅(기판 보호용 절연 코팅)을 하지 마라.** 남은 플럭스 위에 코팅하면 습기와
   이온성 잔여물이 버스에 갇혀 누설이 더 심해질 수 있다. 초음파 세척 → 충분히 건조 → 검증 (§1.4의 수리 합격
   기준) → 꼭 필요하면 *그다음에* 코팅하라.
8. **섀시 팬 제어가 `power.draw` 에 의존하면 안 된다.** 눈먼 카드는 ~1.55 W를 보고하므로, 전력 기준으로 도는 팬
   컨트롤러는 카드가 유휴라고 착각한다. 팬은 **코어 / HBM 온도와 사용률**(또는 정상 카드들의 전력)로 제어하라.
9. **보증 / 적법성.** 이 카드들은 개조된 하드웨어다. VBIOS RAM 오버라이드는 휘발성이지만 (드라이버를 로드할 때마다
   적용되고, 아무것도 플래시에 쓰지 않음) 모든 제조사 사양 밖에서 운용하는 것이다.
10. **바이패스 부팅 보정(v3.1)은 정상 카드를 똑같이 눈먼 상태로 만든다.**
    - 보정 스크립트의 `INA3221` 가드(`--guard-w`)나 거버너 중 하나가 돌고 있을 때만 부하를 걸어라. 둘을 동시에 돌리지는 마라.
    - 거버너 시험에는 안전장치로 `I2C_FAILSAFE_W`(예: 330 W)를 걸어라.
    - `--i2c-ground-truth` 는 `I2CC` 버스가 멀쩡한 카드에만 써라. 센서가 죽은 카드에는 **절대** 쓰지 마라. 운영 환경은 `I2C_GROUND_TRUTH=0` 을 유지한다.
    - 끝나면 `--reset-clocks` 를 실행하고, 운영에 복귀하기 전에 운영용 `modprobe.d` 파일을 되돌려 놓아라.

---

<a id="5-step-by-step-usage-guide"></a>

## 5. 사용 방법 (단계별)

요구 사항: Linux, `NVreg_RegistryBinaryFilePerDevice` 로 장치별 `romOverride` 항목을 받는 NVIDIA 오픈 커널
모듈 빌드 (`gpu-unlock` 환경이 이미 쓰는 방식), Python ≥ 3.8, root 권한.
PyTorch는 선택 사항인 부하 생성기에만 필요하다 (호스트 또는 컨테이너).

```bash
git clone https://github.com/pora1245/hdlab-cmp170hx-sensorless.git && cd hdlab-cmp170hx-sensorless
python3 -m unittest discover -s tests && python3 governor/cmp_sensorless_governor.py --self-test
```

### ① `Xid 62` 진단

```bash
journalctl -k -b -1 | grep -E "Xid|RmInitAdapter"            # when did it halt, which signature
sudo python3 diag/i2creg.py 0000:e1:00.0 0000:81:00.0         # failing card + a healthy one for comparison
#   verdict: XID62-INA3221: PMU halted after an I2C NACK from the INA3221 (port 2, addr 0x40) -> sensor-bus fault
sudo python3 diag/pmu_trace.py 0000:e1:00.0                   # halted PMU's TRACEPC vs. the logged Xid words
```

선택 사항, 카드가 초기화될 수 있게 된 뒤 (④ 이후, 또는 거버너를 켠 진단용 부팅에서):

```bash
sudo modprobe i2c-dev
sudo python3 diag/i2cscan.py --bus e1 --repeat 5    # healthy: ['0x23','0x24','0x25','0x26','0x40'] every pass
sudo python3 diag/i2cprobe.py --bus e1 --repeat 20  # healthy: mfr=0x5449 die=0x3220 bus_V≈12.17 V, 20/20
```

“아무것도 응답 안 함” 또는 “ACK는 하는데 `0xFFFF`” = 탭 부위의 버스 고장 (§1.3) → 물리적 수리를 계획하고,
그동안은 아래 단계를 계속 진행한다.

### ② VBIOS 오버라이드와 `modprobe.d` 파일 생성

```bash
sudo python3 tools/prom_dump.py 0000:e1:00.0 ./dump      # BAR0 is readable even after RmInitAdapter failed
sudo python3 tools/prom_dump.py 0000:81:00.0 ./dump      # a healthy card, to prove the files can be shared
python3 tools/parse_vbios_power_tables.py --summary ./dump/prom-0000:e1:00.0.bin
python3 tools/build_vbios_overrides.py --prom ./dump/prom-0000:e1:00.0.bin \
    --compare-prom ./dump/prom-0000:81:00.0.bin \
    --sensorless 0000:e1:00.0 --healthy 0000:81:00.0,0000:a1:00.0,0000:c1:00.0 --out ./overrides
```

출력: `overrides/healthy/{ecc,p8,chk-p8}`, `overrides/candidate-k/{ecc,e1-pwrdev,e1-pwrch,J1,J2,J3,K-chk}`,
`overrides/99-cmp170hx-sensorless.conf`, `SHA256SUMS`, `manifest.json`. 빌더는 모르는 VBIOS 버전, 이미 패치된
덤프, 75 B를 넘는 항목을 거부하고, 모든 묶음의 체크섬을 검사한다. 펌웨어 파일은 지금 미리 배치해 둔다
(`modprobe.d` 파일이 없으면 아무 영향 없음):

```bash
sudo install -d /lib/firmware/nvidia/cmp170hx-sensorless
sudo cp -r overrides/healthy overrides/candidate-k /lib/firmware/nvidia/cmp170hx-sensorless/
```

> [!IMPORTANT]
> `NVreg_RegistryBinaryFilePerDevice` 정의는 하나만 적용된다. `gpu-unlock` 오버라이드 서비스가 자기 것을
> 생성한다면 (예: `/run/modprobe.d/` 아래) 그것을 꺼라: 생성된 파일에 이미 정상 카드용 표준 `ecc` / `p8` /
> `chk-p8` 항목이 들어 있다.

### ③ 재부팅 *전에* 정상 GPU로 실시간 검증

정상 카드를 **가상 follower**로 쓴다: 실제 센서는 살아 있어서 정답 값(`actual_w`, `err_w`)이 되고, 거버너는
눈먼 카드를 다룰 때와 똑같이 이 카드를 제어한다.

```bash
# 3a. profiles: offline fit from recorded telemetry (optional), then 50 ms live calibration on healthy cards
python3 governor/fit_historical_profiles.py --data-dir ./telemetry --card-meta cards.json --out card_profiles.json
cp governor/card_profiles.example.json card_profiles.json     # or start from the example and calibrate:
sudo python3 governor/calibrate_card_profiles.py --profiles card_profiles.json \
    --cards 0000:81:00.0,0000:a1:00.0,0000:c1:00.0 --twin 0000:81:00.0=0000:e1:00.0 --duration 75 \
    --load-cmd "python3 governor/multilevel_load.py --start-in 5 --mode sync --gpus 0000:81:00.0,0000:a1:00.0,0000:c1:00.0" \
    --trace-out /tmp/cal.jsonl            # add --no-write for a trial run; writes a timestamped backup

# 3b. dry run (logs only, no clock writes) with load running
sudo FOLLOWER=0000:81:00.0 LEADERS=0000:a1:00.0,0000:c1:00.0 PROFILES_PATH=$PWD/card_profiles.json \
    python3 governor/cmp_sensorless_governor.py --dry-run --trace-file /tmp/dry.jsonl
# 3c. active control incl. a 5 s solo burst on the virtual follower, then release its clocks
sudo FOLLOWER=0000:81:00.0 LEADERS=0000:a1:00.0,0000:c1:00.0 PROFILES_PATH=$PWD/card_profiles.json \
    python3 governor/cmp_sensorless_governor.py --trace-file /tmp/active.jsonl &
python3 governor/multilevel_load.py --start-in 5 --mode both --solo-bdf 0000:81:00.0 \
    --gpus 0000:81:00.0,0000:a1:00.0,0000:c1:00.0
sudo kill %1; sudo FOLLOWER=0000:81:00.0 python3 governor/cmp_sensorless_governor.py --reset-clocks
python3 - <<'EOF'      # quick verdict: estimate error and true power under control
import json; r=[json.loads(l) for l in open("/tmp/active.jsonl")]; a=[x for x in r if x["actual_w"]]
print("ticks", len(r), "err mean %.1f W" % (sum(x["err_w"] for x in a)/len(a)), "max actual %.0f W" % max(x["actual_w"] for x in a))
EOF
```

우리가 쓴 합격 기준: 유휴 오차 < 1 W, 잘못된 열 감속 없음, 페일세이프 없음, solo 버스트가 약 0.75초 안에
억제됨, 제한 상태의 안정 전력 ≈ 목표값. (정상 카드를 가상 follower로 쓸 때는 그 카드의 PMU도 여전히 300 W를
강제한다.)

### ④ 거버너 설치, 추론보다 먼저 뜨게 순서 지정, 그다음 Candidate K 켜기

```bash
sudo install -d /opt/cmp-sensorless-governor
sudo install -m 0755 governor/cmp_sensorless_governor.py governor/calibrate_card_profiles.py /opt/cmp-sensorless-governor/
sudo install -m 0644 card_profiles.json /opt/cmp-sensorless-governor/
sudo install -m 0644 systemd/cmp-sensorless-governor.default /etc/default/cmp-sensorless-governor   # edit FOLLOWER/LEADERS/KILL_CMD
sudo install -m 0644 systemd/cmp-sensorless-governor.service /etc/systemd/system/
sudo install -D -m 0644 systemd/inference-after-governor.conf /etc/systemd/system/<your-inference>.service.d/after-governor.conf
sudo systemctl daemon-reload && sudo systemctl enable cmp-sensorless-governor.service
# only now: hand the overrides to the driver at the next boot
sudo install -m 0644 overrides/99-cmp170hx-sensorless.conf /etc/modprobe.d/
sudo update-initramfs -u            # if the nvidia module is loaded from the initramfs (Debian/Ubuntu)
sudo reboot
```

재부팅 후:

```bash
journalctl -k -b | grep -cE "Xid|RmInitAdapter failed"                  # expect 0
nvidia-smi --query-gpu=pci.bus_id,power.draw,clocks.sm,clocks_event_reasons.active --format=csv
#   the sensorless card shows ~1.55 W; no SW Power Cap (0x4) under load
systemctl status cmp-sensorless-governor; journalctl -u cmp-sensorless-governor -f
#   {"ev": "tick", "target_w": 280.7, "est_w": ..., "ceiling": 1470, "mode": "open", "faults": 0, ...}
```

되돌리기: `/etc/modprobe.d/99-cmp170hx-sensorless.conf` 삭제, `update-initramfs -u`, 재부팅 (수리 전까지 카드는
다시 `Xid 62` 상태로 돌아간다). 오버라이드가 사라질 때까지는 거버너를 켜 둬라.

### ⑤ 선택 (v3.1): Candidate-K 바이패스 부팅으로 정답 보정

추정기를 실제 전력계와 비교하는 절차다. 정상 카드 X를 한 번씩 Candidate K로 부팅하면, X도 고장 난 카드처럼 눈이 먼다. 하지만 X의 `I2CC` 버스는 멀쩡하므로 Linux가 `INA3221` 을 직접 읽을 수 있다. 센서리스 카드는 이 과정 내내 Candidate K로 두고 쉬게 한다.

```bash
# per healthy card X (one reboot each): X and the sensorless card get candidate-k, the others stay healthy
python3 tools/build_vbios_overrides.py --prom ./dump/prom-0000:e1:00.0.bin --out ./overrides-bypass-X \
    --sensorless 0000:e1:00.0,0000:X1:00.0 --healthy <the other healthy BDFs>
sudo install -m 0644 overrides-bypass-X/99-cmp170hx-sensorless.conf /etc/modprobe.d/ && sudo update-initramfs -u && sudo reboot
# stop inference first; after the reboot X reads 1.55 W in nvidia-smi. Run from the repo root:
P=/opt/cmp-sensorless-governor/card_profiles.json; G=governor
sudo python3 $G/calibrate_card_profiles.py --profiles $P --upgrade-v31                     # once: add v3.1 keys
sudo FOLLOWER=0000:X1:00.0 PROFILES_PATH=$P python3 $G/cmp_sensorless_governor.py --i2c-probe   # ID 0x5449, ~40-50 W idle
# (a) calibrate: X from its INA3221 with the 295 W INA3221 guard as its brake; leaders from NVML
sudo python3 $G/calibrate_card_profiles.py --profiles $P --i2c-ground-truth --bypassed-card 0000:X1:00.0 \
    --duration 90 --trace-out /tmp/cal-X.jsonl --load-cmd "python3 $G/multilevel_load.py --start-in 5 --mode sync --gpus <X + leaders>"
#     for the healthy twin of the sensorless card add: --twin 0000:81:00.0=0000:e1:00.0
# (b) closed loop: governor on X (INA3221 audit only) with synced heavy load + a 5 s solo burst on X
sudo FOLLOWER=0000:X1:00.0 LEADERS=auto EXPECT_LEADERS=2 PROFILES_PATH=$P I2C_FAILSAFE_W=330 \
    python3 $G/cmp_sensorless_governor.py --i2c-ground-truth --trace-file /tmp/gov-X.jsonl &
python3 $G/multilevel_load.py --start-in 5 --mode both --solo-bdf 0000:X1:00.0 --gpus <X + leaders> | tee /tmp/load-X.out
sudo kill %1; sudo FOLLOWER=0000:X1:00.0 python3 $G/cmp_sensorless_governor.py --reset-clocks
python3 $G/calibrate_card_profiles.py --summarize-gov-trace /tmp/gov-X.jsonl --phases /tmp/load-X.out --target-w <target>
```

모든 카드를 마치면 운영용 `99-cmp170hx-sensorless.conf` (고장 난 카드만 candidate-k)를 다시 설치하고, `update-initramfs -u` 후 재부팅한다. 참고 결과: §2.5와 [docs/reliability-scorecard.ko.md](docs/reliability-scorecard.ko.md).

### ⑥ 물리적 수리 후: 카드 재보정

1. 수리한 카드를 `candidate-k` 에서 `healthy` 묶음으로 바꾸고 (그 카드를 `--healthy` 에 넣어 ②를 다시 실행), 재부팅한다.
2. 검증: `diag/i2cscan.py` (매 회 응답 장치 5/5), `diag/i2cprobe.py` (유효 읽기 20/20), 콜드·웜 부팅을 여러 번
   해도 `Xid` 없음.
3. 이제 살아난 센서로 프로필을 갱신한다:
   `sudo python3 /opt/cmp-sensorless-governor/calibrate_card_profiles.py --profiles /opt/cmp-sensorless-governor/card_profiles.json --cards 0000:e1:00.0 --load-cmd "..."`
   (`--mode sync` 부하만 써라 — solo 구간은 과도 상태라 피팅을 오염시킨다).
4. 센서리스 카드가 하나도 남지 않으면 `systemctl disable --now cmp-sensorless-governor` 로 끄고 추론 서비스의
   drop-in 설정도 지운다. 프로필은 남겨 둬라: 버스가 다시 고장 나도 재부팅 한 번이면 센서리스 운용으로 돌아갈 수 있다.

---

<a id="6-repository-layout-and-tests"></a>

## 6. 저장소 구조와 테스트

```text
governor/  cmp_sensorless_governor.py   v3.1 governor (stdlib + ctypes NVML), --self-test, --i2c-ground-truth, --i2c-probe
           calibrate_card_profiles.py   50 ms live calibration, bypass-boot INA3221 mode + guard, twin rule, --upgrade-v31
           fit_historical_profiles.py   offline profile fitter (leave-one-dataset-out CV) from CSV/JSONL telemetry
           multilevel_load.py           synchronized multi-phase (+ solo) PyTorch load for calibration/validation
           card_profiles.example.json   example 4-card v3.1 profile, bypass-boot calibrated (re-fit for your hardware!)
diag/      i2creg.py  pmu_trace.py  i2cscan.py  i2cprobe.py        Xid 62 triage (BAR0 read-only / i2c-dev)
tools/     prom_dump.py  parse_vbios_power_tables.py  build_vbios_overrides.py
systemd/   cmp-sensorless-governor.service  cmp-sensorless-governor.default  inference-after-governor.conf
tests/     test_closed_loop_sim.py (fake-NVML closed loop)  test_v31_features.py (INA3221 reader, heavy boost,
           solo trigger, bypass calibration, i2c guard)  test_vbios_override_builder.py
docs/      vbios-power-tables.md  governor-v3.md  reliability-scorecard.md  reliability-scorecard.ko.md
```

```bash
python3 -m unittest discover -s tests -v          # ~1 min (closed-loop scenarios run in real time)
python3 governor/cmp_sensorless_governor.py --self-test
CMP_PROM_DUMP=./dump/prom-0000:e1:00.0.bin python3 -m unittest tests.test_vbios_override_builder -v
#   ^ optional: proves your 92.00.6D.00.0A dump reproduces the hardware-verified override files bit-for-bit
```

전체 테스트는 약 1분 걸린다 (폐루프 시나리오가 실제 시간으로 돌기 때문). 마지막 명령은 선택 사항으로, 여러분의
`92.00.6D.00.0A` 덤프가 하드웨어에서 검증된 오버라이드 파일을 비트 단위로 똑같이 재현하는지 증명한다.

## 라이선스 및 면책

Apache License 2.0 — [LICENSE](LICENSE) 참고. NVIDIA와 제휴하거나 NVIDIA의 보증을 받은 프로젝트가 아니다.
“NVIDIA”, “CMP”, “GA100”은 NVIDIA Corporation의 상표다. GPU 펌웨어 동작을 바꾸고 하드웨어를 전력 설계 범위 밖에서
돌리면 손상될 수 있다. 저작자는 어떠한 책임도 지지 않는다.

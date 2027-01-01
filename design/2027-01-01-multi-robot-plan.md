# 다중 로봇 경로/속도 최적화 구현 계획

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 목적지가 지정된 로봇 여러 대의 경로, 통과 순서, 속도를 충돌 없이 함께 정하는 Python 플래너를 만든다.

**Architecture:** `coordination.py`는 경로와 시간만 다루고 흐름장을 모른다. `multi.py`는 기존 `PanelPlanner`로 후보를 만들고 순서를 탐색하며 `coordination.py`로 시간을 계산하고 검증한다. 비교 기준과 평가는 별도 파일이다.

**Tech Stack:** Python 3.10 이상, numpy, scipy (HiGHS `linprog`), matplotlib, pytest

**Spec:** `design/2027-01-01-multi-robot-design.md`

## Global Constraints

- 새 의존성을 추가하지 않는다.
- `ds = 0.1`, `D = 2 * radius + margin`, `D_check = D + ds`, `margin = 0.1`, `k = 6`
- 탐색 한도는 노드 2000개 또는 60초다.
- `w_smooth = 0.05`, `w_curv = 0.2`, 속도 최적화 최대 10회, 개선 0.1% 미만이면 종료, 순서 여유 허용치 `1e-6` s
- 실패 이유는 `invalid_input`, `no_path`, `no_schedule`, `budget`만 쓴다.
- `gmap`은 이미 로봇 반지름만큼 팽창된 지도다. 다시 팽창하지 않는다.
- 첫 버전의 모든 로봇은 반지름과 `Limits`가 같다.
- 코드, 주석, 사용자 문서는 영문이다. 기존 파일처럼 점은 복소수 `x + iy`로 쓴다.
- 모든 작업은 `python3 -m pytest -q` 전체 통과 상태에서 커밋한다.

## Review Focus

1. 출발지와 목적지가 같은 로봇: 제자리에 서 있고 다른 로봇이 피한다 (작업 4).
2. 출발지가 다른 로봇의 경로 위에 있는 로봇: 막고 있는 로봇이 먼저 떠난다 (작업 5).
3. 벽으로 막힌 목적지: 예외 대신 `no_path`와 해당 로봇 번호를 반환한다 (작업 4).
4. 로봇 0대 또는 1대: 정상 결과를 반환한다 (작업 5).
5. 한 칸보다 짧은 이동: 0으로 나누거나 한계를 어기지 않는다 (작업 2).

## 파일

| 파일 | 작업 |
|---|---|
| `conformal_nav/homotopy_map.py` | 1 수정 |
| `conformal_nav/coordination.py` | 2, 3, 6 생성과 확장 |
| `conformal_nav/multi.py` | 4, 5, 7 생성과 확장 |
| `conformal_nav/multi_baselines.py` | 8 생성 |
| `examples/multi_robot.py`, `docs/multi-robot.md` | 9 생성 |
| `README.md`, `mkdocs.yml` | 9 수정 |

---

### Task 1: 장애물이 없는 지도의 호모토피 결함 수정

**Files:** Modify `conformal_nav/homotopy_map.py`, Test `tests/test_homotopy_map.py`

**Interfaces:** Produces: 독립 장애물이 없을 때 `HomotopyMap.representatives(A, B, k)`가 `[((), path, length)]`를 반환한다.

- [ ] **Step 1: 실패하는 테스트 작성**

```python
def test_map_without_holes_has_one_class():
    gm = room(holes=())
    reps = HomotopyMap(gm, 1 + 2j).representatives(1 + 2j, 9 + 2j)
    assert len(reps) == 1 and reps[0][0] == ()
    p = PanelPlanner(gmap=gm, homotopy="map")
    cands, _, _ = p.plan(1 + 2j, 9 + 2j)
    assert cands[0].ok and abs(cands[0].length - 8) < 0.05
```

- [ ] **Step 2: 실패 확인.** `python3 -m pytest tests/test_homotopy_map.py -q`에서 `ValueError`
- [ ] **Step 3: 수정.** `n == 0`이면 `vec = np.zeros((1, 0), int)`를 사용한다. 뒤의 코드는 `n == 0`을 이미 처리한다.
- [ ] **Step 4: 같은 명령으로 통과 확인**
- [ ] **Step 5: 커밋** `homotopy map: support maps without holes`

### Task 2: 궤적, 단독 속도 프로파일, 최종 검증

**Files:** Create `conformal_nav/coordination.py`, `tests/test_coordination.py`

**Interfaces:** Produces:

```python
@dataclass
class Track:
    points: np.ndarray   # M+1 complex nodes, equal arc length
    ds: float            # actual cell length, <= requested ds
    u_min: np.ndarray    # M, 1 / speed limit; ends include the start/stop bounds
    u_solo: np.ndarray   # M, fastest slowness under the discrete limits
    @property
    def times(self) -> np.ndarray      # M+1 node times of u_solo, times[0] == 0

@dataclass
class Trajectory:
    path: np.ndarray     # complex nodes
    t: np.ndarray        # node times, t[0] is the start delay
    v_limit: np.ndarray  # one per cell
    def at(self, t) -> complex         # clamps to first / last node

@dataclass
class Violation:
    kind: str            # "distance" | "map" | "speed" | "acceleration"
    robots: tuple
    time: float
    value: float

def make_track(path, clearance, lim: Limits, ds=0.1) -> Track
def verify(trajs, D, lim: Limits, gmap=None, tol=1e-6) -> list[Violation]
```

- [ ] **Step 1: 실패하는 테스트 작성**

```python
LIM = Limits()
open_space = lambda z: np.full(len(z), 10.0)
def traj(a, b, t0, t1): return Trajectory(np.array([a, b], complex), np.array([t0, t1], float), np.array([1.0]))

def test_solo_track_obeys_limits():
    tr = make_track(np.array([0j, 10 + 0j]), open_space, LIM)
    assert len(tr.u_solo) == 100 and np.all(tr.u_solo >= tr.u_min - 1e-9)
    assert verify([Trajectory(tr.points, tr.times, 1 / tr.u_min)], 0.4, LIM) == []
    assert 11.6 < tr.times[-1] < 13.0

def test_short_and_zero_length_tracks():
    tr = make_track(np.array([0j, 0.03 + 0j]), open_space, LIM)
    assert np.isfinite(tr.times[-1]) and tr.times[-1] > 0
    still = make_track(np.array([1j, 1j]), open_space, LIM)
    assert np.all(still.times == 0) and np.all(still.points == 1j)

def test_verify_finds_collision_between_nodes():
    # both pass the origin at t = 5; nodes are far apart
    bad = verify([traj(-5, 5, 0, 10), traj(-5j, 5j, 0, 10)], 0.4, LIM)
    hit = [v for v in bad if v.kind == "distance"]
    assert hit and hit[0].robots == (0, 1) and abs(hit[0].time - 5) < 1e-6 and hit[0].value < 1e-9

def test_verify_counts_waiting_and_parked_robots():
    parked = traj(0, 0, 0, 0)
    assert any(v.kind == "distance" for v in verify([parked, traj(-5, 5, 20, 30)], 0.4, LIM))
```

추가 단언: 점유 칸을 지나는 경로는 `map`, 칸 속도 2 m/s는 `speed`, 이웃 칸 속도가 0.2에서 1.0 m/s로 뛰면 `acceleration` 위반을 반환한다.

- [ ] **Step 2: 실패 확인.** `python3 -m pytest tests/test_coordination.py -q`에서 import 오류
- [ ] **Step 3: 구현**
  - 속도 한계는 기존 `curvature`와 `profile_from`의 여유/곡률 식으로 노드에서 구하고, 칸에는 양 끝 노드 중 낮은 값을 쓴다.
  - 단독 프로파일은 스펙 5.4의 이산 가속/제동 조건으로 전진 후 후진 계산한다. 삼차식은 이분법으로 푼다.
  - 칸이 하나뿐인 이동은 시작과 정지를 한 칸에서 하므로 `u_min = (1 / a_acc + 1 / a_brake) ** 0.5 * sqrt(2 / ds)`를 하한으로 쓴다.
  - 길이 0인 경로는 길이 0, 시간 0인 칸 하나로 만든다.
  - `verify`의 거리 검사는 두 로봇의 노드 시각을 합친 구간마다 상대 위치 직선의 최소값을 구한다. 출발 전과 도착 후의 정지도 포함한다.
- [ ] **Step 4: 통과 확인**
- [ ] **Step 5: 커밋** `coordination: tracks, discrete speed limits and exact verification`

### Task 3: 충돌 구간과 출발 지연

**Files:** Modify `conformal_nav/coordination.py`, `tests/test_coordination.py`

**Interfaces:** Consumes: `Track`. Produces:

```python
@dataclass(frozen=True)
class Precedence:        # T[second][cell_second] >= T[first][cell_first + 1]
    first: int
    cell_first: int
    second: int
    cell_second: int

@dataclass
class Conflict:
    i: int
    j: int
    i_first: tuple[Precedence, ...] | None   # None: this order is impossible
    j_first: tuple[Precedence, ...] | None
    cells: np.ndarray    # (n, 2) cell pairs

def find_conflicts(ti: Track, tj: Track, D_check: float, i=0, j=1) -> list[Conflict]
def start_delays(times: list[np.ndarray], precs) -> np.ndarray | None   # None: positive cycle
def holds(precs, T: list[np.ndarray], tol=1e-9) -> bool
```

- [ ] **Step 1: 실패하는 테스트 작성** (`line(a, b)`는 `make_track(np.array([a, b]), open_space, LIM)`)

```python
def test_crossing_is_one_conflict_and_delay_is_safe():
    a, b = line(-5, 5), line(-5j, 5j)
    c, = find_conflicts(a, b, 0.5)
    d = start_delays([a.times, b.times], c.i_first)
    assert d[0] == 0 and 0 < d[1] < 3
    tr = [Trajectory(x.points, x.times + e, 1 / x.u_min) for x, e in zip((a, b), d)]
    assert verify(tr, 0.4, LIM) == []

def test_following_does_not_wait_for_the_whole_lane():
    a, b = line(0, 10), line(-1, 9)
    c, = find_conflicts(a, b, 0.5)
    assert c.j_first is None                 # a's start blocks b
    assert start_delays([a.times, b.times], c.i_first)[1] < 2

def test_parked_goal_must_be_passed_first():
    a, b = line(0, 5), line(5 - 5j, 5 + 5j)  # a parks on b's path
    c, = find_conflicts(a, b, 0.5)
    assert c.i_first is None and c.j_first is not None

def test_disjoint_paths_and_positive_cycle():
    assert find_conflicts(line(0, 5), line(3j, 5 + 3j), 0.5) == []
    t = line(0, 10).times
    assert start_delays([t, t], [Precedence(1, 19, 0, 10), Precedence(0, 89, 1, 80)]) is None
```

추가 단언: 같은 직선에서 마주 오는 `line(0, 5)`, `line(5, 0)`은 두 순서가 모두 `None`이다.

- [ ] **Step 2: 실패 확인**
- [ ] **Step 3: 구현.** 칸 중심 거리로 행렬을 만들고 `ndimage.label(..., structure=np.ones((3, 3)))`로 묶는다. 순서 제거는 스펙 5.2를 따른다. 지연은 Bellman-Ford로 구하고 `len(times)`회 뒤에도 커지면 `None`이다.
- [ ] **Step 4: 통과 확인**
- [ ] **Step 5: 커밋** `coordination: conflict regions, passing orders and start delays`

### Task 4: 입력 검사와 로봇별 후보

**Files:** Create `conformal_nav/multi.py`, `tests/test_multi.py`

**Interfaces:** Consumes: `make_track`, `PanelPlanner`, `PanelSystem`. Produces:

```python
@dataclass
class PathOption:
    path: np.ndarray
    track: Track
    word: tuple
    gammas: np.ndarray
    theta: float
    bend: float          # sum of squared turning angles, as in PanelPlanner._evaluate
    time: float          # track.times[-1]

@dataclass
class FleetPlan:
    ok: bool
    robots: list[Trajectory]
    reason: str | None = None
    blocking: tuple = ()
    options: list = field(default_factory=list)   # chosen PathOption per robot
    precedences: tuple = ()
    stats: dict = field(default_factory=dict)

class MultiRobotPlanner:
    def __init__(self, gmap, radius=0.15, margin=0.1, limits=None, k=6, ds=0.1,
                 speed_opt=True, joint=False, w_smooth=0.05, w_curv=0.2,
                 max_nodes=2000, time_limit=60.0)
    def options(self, A, B) -> list[PathOption]   # fastest first, [] when unreachable
    def plan(self, tasks) -> FleetPlan
```

- [ ] **Step 1: 실패하는 테스트 작성.** `open_room(W=12, H=8)`은 0.15 m 팽창한 빈 방, `hall(width)`는 x=3..9에 해당 폭의 복도가 있는 팽창 지도다.

```python
def test_options_are_distinct_and_bounded():
    opts = MultiRobotPlanner(open_room()).options(1 + 4j, 11 + 4j)
    assert 3 <= len(opts) <= 6
    assert opts[0].time == min(o.time for o in opts)
    assert all(o.time <= 1.5 * opts[0].time for o in opts)
    mids = [o.path[np.argmin(abs(o.path.real - 6))].imag for o in opts]
    assert min(mids) < 3.8 and max(mids) > 4.2

def test_stationary_robot_has_one_option():
    o, = MultiRobotPlanner(open_room()).options(3 + 3j, 3 + 3j)
    assert o.time == 0 and np.all(o.path == 3 + 3j)

def test_bad_inputs_are_reported():
    p = MultiRobotPlanner(open_room())
    assert p.plan([(2 + 2j, 9 + 2j), (2.1 + 2j, 9 + 5j)]).reason == "invalid_input"
    assert p.plan([(0j, 9 + 2j)]).reason == "invalid_input"
    r = MultiRobotPlanner(split_room()).plan([(1 + 4j, 2 + 6j), (2 + 2j, 10 + 4j)])
    assert r.reason == "no_path" and r.blocking == (1,)
```

`split_room`은 x=6에 끝까지 이어진 벽이 있는 방이다. 추가 단언: S1 지도에서 후보의 서로 다른 `word`는 2개 이상이다.

- [ ] **Step 2: 실패 확인**
- [ ] **Step 3: 구현.** 스펙 5.1을 따른다. `PanelSystem`은 자유 공간 성분 번호로 저장해 공유한다. `plan`은 이 작업에서 입력 검사와 후보 생성까지만 하고, 그다음은 작업 5에서 채운다. 겹친 쌍은 `blocking=(i, j)`, 막힌 점은 `(i,)`로 알린다.
- [ ] **Step 4: 통과 확인**
- [ ] **Step 5: 커밋** `multi: input checks and candidate paths per robot`

### Task 5: 경로와 통과 순서 탐색

**Files:** Modify `conformal_nav/multi.py`, `tests/test_multi.py`

**Interfaces:** Consumes: 작업 2, 3, 4의 모든 타입. Produces: 완성된 `MultiRobotPlanner.plan`, 작업 7이 쓰는 `_search(options, fixed=None) -> FleetPlan`. `fixed`는 `{robot: option index}`이며 해당 로봇의 후보를 바꾸지 않는다.

- [ ] **Step 1: 실패하는 테스트 작성**

```python
def check(p, plan, tasks):
    assert plan.ok, plan.reason
    assert verify(plan.robots, 2 * p.radius + p.margin, p.limits, p.gmap) == []
    for r, (a, b) in zip(plan.robots, tasks):
        assert abs(r.at(0) - a) < 1e-9 and abs(r.at(1e9) - b) < 1e-9

@pytest.mark.parametrize("tasks", [
    [],
    [(1 + 4j, 11 + 4j)],
    [(1 + 4j, 11 + 4j), (6 + 1j, 6 + 7j)],                  # crossing
    [(1 + 4j, 11 + 4j), (11 + 4j, 1 + 4j)],                 # swap
    [(1 + 4j, 11 + 4j), (4 + 4j, 4 + 7j)],                  # start on another path
    [(1 + 4j, 11 + 4j), (6 + 4j, 6 + 4j)],                  # parked robot
])
def test_open_room(tasks):
    p = MultiRobotPlanner(open_room())
    check(p, p.plan(tasks), tasks)

def test_halls_are_solved_and_dead_end_lane_fails_safely():
    tasks = [(1 + 4j, 11 + 4j), (11 + 4j, 1 + 4j)]
    for w in (1.6, 0.7):                     # pass inside; wait in the room at the end
        p = MultiRobotPlanner(hall(w)); check(p, p.plan(tasks), tasks)
    r = MultiRobotPlanner(lane(0.7)).plan(tasks)
    assert not r.ok and r.reason == "no_schedule" and r.blocking == (0, 1) and r.robots == []

def test_same_input_same_plan():
    tasks = [(1 + 4j, 11 + 4j), (11 + 4j, 1 + 4j), (6 + 1j, 6 + 7j)]
    a, b = (MultiRobotPlanner(open_room()).plan(tasks) for _ in range(2))
    assert all(np.array_equal(x.t, y.t) for x, y in zip(a.robots, b.robots))
```

추가 단언: `max_nodes=1`인 맞교환은 `budget`을 반환한다.

- [ ] **Step 2: 실패 확인**
- [ ] **Step 3: 구현**
  - 노드 키는 `(후보 번호 튜플, frozenset((i, j, 구간 번호, 먼저 가는 로봇)))`이다.
  - 충돌 구간은 `(i, 후보 i, j, 후보 j)`로 캐시한다.
  - 정하지 않은 구간은 현재 시간에서 어느 한 순서가 성립하면 충돌이 아니다. 완료할 때 그 순서를 `precedences`에 명시한다.
  - 가장 이른 충돌은 구간에 두 로봇이 모두 있게 되는 첫 시각으로 고른다. 두 순서가 모두 불가능한 쌍은 시각 0으로 보고 후보 변경만 분기한다.
  - 우선순위는 `(도착 시간 합 + 충돌 벌점, 생성 번호)`다 (스펙 5.3). 벌점이 없으면 8대 이상에서 한도 안에 해를 찾지 못했다.
  - 양의 순환이 있는 노드는 이 작업에서는 버린다.
  - `blocking`은 가장 많이 분기된 로봇 쌍이며, 같으면 번호가 작은 쌍이다.
  - 반환 전 `verify` 위반이 있으면 그 노드를 버리고 `stats["rejected"]`를 늘린다.
- [ ] **Step 4: 전체 테스트 통과 확인**
- [ ] **Step 5: 커밋** `multi: search over paths and passing orders`

### Task 6: 속도 최적화

**Files:** Modify `conformal_nav/coordination.py`, `conformal_nav/multi.py`, 두 테스트 파일

**Interfaces:** Consumes: `Track`, `Precedence`. Produces:

```python
@dataclass
class Schedule:
    times: list[np.ndarray]   # node times, start delay included
    objective: float          # arrival sum + w_smooth * sum(|second difference of u|)

def schedule_objective(tracks, times, w_smooth=0.05) -> float
def optimise_speed(tracks, precs, lim: Limits, w_smooth=0.05, iters=10) -> Schedule | None
```

- [ ] **Step 1: 실패하는 테스트 작성**

```python
def test_speed_solves_what_start_delays_cannot():
    tr = [line(0, 10), line(3j, 10 + 3j)]
    precs = [Precedence(1, 19, 0, 10), Precedence(0, 89, 1, 80)]
    assert start_delays([t.times for t in tr], precs) is None
    s = optimise_speed(tr, precs, LIM)
    assert holds(precs, s.times, 1e-5)
    assert sum(t[-1] for t in s.times) < 28.5
    assert verify([Trajectory(t.points, x, 1 / t.u_min) for t, x in zip(tr, s.times)], 0.4, LIM) == []

def test_objective_is_not_worse_than_start_delays():
    a, b = line(-5, 5), line(-5j, 5j)
    precs = find_conflicts(a, b, 0.5)[0].i_first
    d = start_delays([a.times, b.times], precs)
    base = schedule_objective([a, b], [a.times + d[0], b.times + d[1]])
    assert optimise_speed([a, b], precs, LIM).objective <= base + 1e-6

def test_impossible_precedence_cycle_returns_none():
    tr = [line(0, 10), line(3j, 10 + 3j)]
    assert optimise_speed(tr, [Precedence(0, 99, 1, 0), Precedence(1, 99, 0, 0)], LIM) is None
```

`test_multi.py`에는 `speed_opt=True`의 목적값이 `False`보다 크지 않고 두 결과 모두 `check`를 통과한다는 맞교환 테스트를 추가한다.

- [ ] **Step 2: 실패 확인**
- [ ] **Step 3: 구현**
  - 스펙 5.4의 반복 선형 계획을 `scipy.sparse` 행렬과 `linprog(method="highs")`로 푼다.
  - 순서 조건으로 연결된 로봇 묶음마다 따로 푼다. 순서 조건이 없는 로봇도 한 묶음이다.
  - 출발 지연만으로 가능한 해가 있으면 그보다 나쁜 결과를 반환하지 않는다.
  - `multi.py`에서는 양의 순환이 있는 노드와 완료된 해에만 호출한다. 마무리 결과가 `verify`를 통과하지 못하면 출발 지연 해를 유지한다.
- [ ] **Step 4: 전체 테스트 통과 확인**
- [ ] **Step 5: 커밋** `coordination: speed optimisation by sequential linear programs`

### Task 7: 경로와 속도의 동시 개선

**Files:** Modify `conformal_nav/multi.py`, `tests/test_multi.py`

**Interfaces:** Consumes: `_search(options, fixed)`, `optimise_speed`. Produces: `joint=True` 동작, `stats["objective"]`, `stats["objective_before_joint"]`. 목적값은 `Schedule.objective + w_curv * sum(option.bend)`다.

- [ ] **Step 1: 실패하는 테스트 작성**

```python
def test_joint_refinement_never_makes_the_plan_worse():
    tasks = [(1 + 4j, 11 + 4j), (11 + 4j, 1 + 4j), (6 + 1j, 6 + 7j)]
    p = MultiRobotPlanner(open_room(), joint=True)
    plan = p.plan(tasks); check(p, plan, tasks)
    assert plan.stats["objective"] <= plan.stats["objective_before_joint"] + 1e-9
```

추가 단언: S1 지도의 맞교환에서 개선 전후 `word`와 0이 아닌 순환값의 부호가 같다.

- [ ] **Step 2: 실패 확인**
- [ ] **Step 3: 구현.** 스펙 5.5를 따른다. 변형 8개는 `default_rng(0)`으로 만들고 순환값 크기에 `exp(N(0, 0.3))`을 곱하며 출발각에 `N(0, 0.2)`를 더한다. `time_limit`은 탐색과 동시 개선을 합친 한도이며, 지나면 지금까지의 최선을 반환한다.
- [ ] **Step 4: 전체 테스트 통과 확인**
- [ ] **Step 5: 커밋** `multi: joint refinement of paths and speeds`

### Task 8: 비교 기준

**Files:** Create `conformal_nav/multi_baselines.py`, `tests/test_multi_baselines.py`

**Interfaces:** Consumes: `FleetPlan`, `Trajectory`, `verify`, `MultiRobotPlanner.options`. Produces:

```python
def independent(planner: MultiRobotPlanner, tasks) -> FleetPlan   # fastest option each, no delay
def prioritized(planner: MultiRobotPlanner, tasks) -> FleetPlan   # input order, earlier robots fixed
def cbs(gmap, tasks, D, v_max=1.0, max_nodes=5000, time_limit=60.0) -> FleetPlan
def orca(gmap, tasks, D, v_max=1.0, dt=0.1, horizon=3.0, t_max=120.0) -> FleetPlan
```

- [ ] **Step 1: 실패하는 테스트 작성.** 빈 방의 직교 교차에서 다음을 확인한다.
  - `independent`의 결과에는 `verify`의 `distance` 위반이 있다.
  - `prioritized`, `cbs`, `orca`는 `ok`이고 `distance`와 `map` 위반이 없다.
  - `cbs`는 2대 맞교환도 푼다.
  - `cbs(max_nodes=1)`의 맞교환은 `budget`을 반환한다.
- [ ] **Step 2: 실패 확인**
- [ ] **Step 3: 구현**
  - `prioritized`: 로봇마다 모든 후보에 대해 앞선 로봇 뒤로 가는 최소 출발 지연을 구해 가장 이른 도착을 고른다. 없으면 `no_schedule`이다.
  - `cbs`: 격자 간격은 `sqrt(2) * D`다. 이 값이면 직각으로 따라 움직이는 로봇도 `D` 이상 떨어진다. 비용은 도착 시간 합이며 정점과 간선 충돌로 분기한다. 출발지와 목적지는 가장 가까운 격자점으로 옮기고 최대 이동 거리를 `stats["snap"]`에 기록한다. 두 로봇이 같은 점에 배정되면 `invalid_input`이다.
  - `orca`: 로봇 간 상호 반평면과 지도 거리장의 기울기로 만든 벽 반평면을 쓴다. 2차원 선형 계획으로 선호 속도에 가장 가까운 속도를 고르고, 해가 없으면 최대 위반이 가장 작은 속도를 쓴다. 선호 속도는 `reference.shortest_path`의 다음 경유점을 향한다. `t_max` 안에 도착하지 못하면 `no_schedule`이다.
  - CBS와 ORCA에는 `distance`, `map`, `speed` 검증만 적용한다. 두 방식은 가속도 한계를 모델링하지 않는다.
- [ ] **Step 4: 전체 테스트 통과 확인**
- [ ] **Step 5: 커밋** `multi-robot baselines: prioritised planning, CBS and ORCA`

### Task 9: 평가와 사용자 문서

**Files:** Create `examples/multi_robot.py`, `docs/multi-robot.md`, `docs/img/multi_robot.png`, `docs/img/multi_robot.gif`. Modify `README.md`, `mkdocs.yml`, `docs/related-work.md`, `tests/test_multi.py`

**Interfaces:** Consumes: 작업 5부터 8까지의 공개 함수. Produces: `python3 -m examples.multi_robot [--quick] [--only C1,C2]`, 결과는 `out/multi/summary.csv`, `summary.md`, 그림과 GIF.

- [ ] **Step 1: 실패하는 테스트 작성.** `examples.multi_robot.scenario(name, n, seed) -> (gmap, tasks)`에 대해 C1(8대), C2, C3(12대), C4(20대, 시드 0), C5가 유효한 출발지와 목적지를 만들고, 같은 시드는 같은 작업을 만든다고 단언한다.
- [ ] **Step 2: 실패 확인**
- [ ] **Step 3: 구현.** 스펙 7절의 모든 로봇 수와 시드, 비교 대상 7개, 지표를 계산한다. 지도는 `conformal_nav`와 `examples`의 기존 지도를 재사용하고 그림은 `examples/style.py`를 따른다. 실패는 표에서 빼지 않고 이유를 적는다.
- [ ] **Step 4: 빠른 평가.** `python3 -m examples.multi_robot --quick`이 오류 없이 끝나고 제안 방식의 위반이 0건인지 확인한다.
- [ ] **Step 5: 전체 평가.** `python3 -m examples.multi_robot`을 실행해 스펙 7절의 완료 기준과 하나씩 대조한다. 미달 항목은 원인을 조사하고, 남으면 수치 그대로 문서의 `Limits`에 쓴다.
- [ ] **Step 6: 문서 작성.** `docs/multi-robot.md`에 사용법, 동작, 결과표, 한계를 쓰고 README 기능표와 `mkdocs.yml`의 Usage에 추가한다. `related-work.md`에 CBS, ORCA, coordination space 문헌을 추가하며 서지 정보는 출처로 확인한다.
- [ ] **Step 7: 검증.** `python3 -m pytest -q`와 `mkdocs build --strict`가 통과한다.
- [ ] **Step 8: 커밋** `multi-robot: evaluation, figures and documentation`

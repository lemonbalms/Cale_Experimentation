# WSP 하네스 가속 제안 검토

2026년 12월 29일 · [Cale의 하네스 적용 범위](../../WSP.md) · [연구 목표](RESEARCH_PLAN.md)

이 문서는 공개된 코드와 실행 기록을 이용한 재계산이다. 두 저장소의 훈련과 생성은 다시 실행하지 않았다. Cale에서 확인한 반복 가능성과 외부 프로젝트의 속도 추정은 따로 평가한다.

## 398배를 다시 계산한 결과

[이식 보고서 1~2절](https://github.com/metamorphysics/mmp_sgs_uwlab/blob/1402d608/docs/port_report.md#L20-L63)의 실제 업데이트 수로 계산했다. [실행 스크립트](https://github.com/metamorphysics/mmp_sgs_uwlab/blob/1402d608/tools/recipe.sh)에서 첫 단계의 상한은 5,000회다. 보고된 실행은 3,000회에서 멈췄다.

| 계산 | 값 |
|---|---:|
| 1~4단계의 표본 수 | 16,384 × 8 × 5,250 = 688,128,000 |
| 5단계의 표본 수 | 65,536 × 8 × 400 = 209,715,200 |
| 이식판 전체 처리량 | 897,843,200 ÷ 1,122초 ≈ 초당 800,217개 |
| 원본 처리량 추산 | 168억 ÷ 446,400초 ≈ 초당 37,634개 |
| 소요 시간 비율 | 처리량 21.26배 × 표본 수 18.71배 ≈ 397.86배 |

원본 124시간은 공개 곡선에서 읽은 값이다. 장비, 훈련 절차, 시연 및 시작 상태가 다르다. 평균 행동의 성공률은 93.0%에서 90.6%로 2.4%p 낮다. 평가 에피소드에 대한 오차와 훈련 시드 간 변동은 서로 다른 양이다. 3.1~3.8배는 별개 실행에서 유도한 비율로, 장비만 바꾼 통제 실험으로 해석하기 어렵다. [단계별 측정](https://github.com/metamorphysics/mmp_sgs_uwlab/blob/1402d608/docs/metamorphysics_acceleration.md#L12-L35)은 서로 다른 조건의 최고 배수를 곱할 수 없다는 지적을 뒷받침한다.

## 수정이 필요한 근거

### 개입 개수와 모델 호출 수

[9B 설정](https://github.com/jpacifico/wsp-harness/blob/be98196f/configs/qwen35_9b_self_recursive_hard.toml#L46)에는 32개 층이 있다. [패치 코드](https://github.com/jpacifico/wsp-harness/blob/be98196f/harness/_patch.py#L93-L142)는 임베딩 1곳, 어텐션 32곳, MLP 32곳을 각각 교체한다. **65개는 개입 조건의 수**다. 원본과 참조를 한 번씩 계산하고 같은 원본의 복사본 여러 개를 배치로 묶는다. 유효한 문항의 원본 길이가 L이면 디코더 호출 수는 다음과 같다.

```text
동시 처리 수 = max(1, min(65, floor(16384 / L)))
호출 수 = 2 + ceil(65 / 동시 처리 수)
```

| 원본 토큰 수 | 동시 처리 수 | 현재 디코더 호출 수 |
|---:|---:|---:|
| 512 | 32 | 5 |
| 2,048 | 8 | 11 |
| 4,096 | 4 | 19 |
| 8,192 | 2 | 35 |

전체 길이에 해당하는 복사본 65개에 앞부분 계산이 중복되는 것은 맞다. 캐시가 있어도 마지막 토큰의 65개 개입과 앞 문맥 읽기 비용이 남는다. 원본과 참조의 길이도 다를 수 있다. 이 코드의 [패치 연산은 FP32](https://github.com/jpacifico/wsp-harness/blob/be98196f/harness/_patch.py#L21-L31)다. BF16 생성 및 가중치 원복의 정확도 문제와 구분한다.

[9B 세션 보고서](https://github.com/jpacifico/wsp-harness/blob/be98196f/docs/results/2026-12-19-qwen35-9b-self-editing-report.md#L107-L115)에서 확인되는 것은 140분 중 32개 답변에 대한 패치 작업 46분이다. 처리 완료가 13개였는지는 해당 표에서 확인되지 않는다. [작업자의 기록](https://github.com/jpacifico/wsp-harness/blob/be98196f/harness/wsp.py#L1281-L1292)에서 요청 건수와 처리·제외 건수가 다를 수 있어 결과 JSON의 `summary.cases`와 `skipped`가 필요하다. 나머지 94분이 그대로라면 패치가 10배 빨라져도 세션은 98.6분, 약 **1.42배**다. 패치 비용을 완전히 없앤 이론상 상한도 **1.49배**다. 이 한 세션에만 해당한다.

### 확인된 기록과 추정

- CPU 복사는 계측 대상이다. [추적 코드](https://github.com/jpacifico/wsp-harness/blob/be98196f/harness/_trace.py#L34-L78)에서 복사 시점은 알 수 있다. GPU 연산이 끝날 때까지 기다린 시간과 복사 자체의 시간을 분리해야 한다.
- p50의 후보 19개 선별을 `footprint`의 성공 사례로 연결하면 안 된다. [12월 3일 기록](https://github.com/jpacifico/wsp-harness/blob/be98196f/docs/results/2026-12-03-budget-series.md#L124-L174)은 `--with-edit` 비교를 명시한다. [도구 제작 기록](https://github.com/jpacifico/wsp-harness/blob/be98196f/docs/design/selectivity-tools.md#L3-L5)에서 `footprint`의 제작일은 12월 5일이다. 이 도구는 변화 범위를 측정하며 정답률 향상을 보장하지 않는다.
- 8~11분은 [p50 초반의 기록](https://github.com/jpacifico/wsp-harness/blob/be98196f/docs/results/2026-12-03-budget-series.md#L120-L126)이다. 후보 수, 생성 길이, 기준 응답 재사용이 다르다. 12회에 일괄 적용한 추산의 상단 132분은 세션 전체 121분을 넘는다. 타 세션의 에이전트 대기 시간도 이 값으로 역산하기 어렵다.
- [동일 가중치 1.4%p 차이](https://github.com/jpacifico/wsp-harness/blob/be98196f/docs/results/2026-11-28-qwen35-math-calibration.md#L254)는 한 쌍의 관찰이다. 이를 모든 조건의 허용 오차로 쓰면 안 된다. 속도는 반복 시간으로, 출력 동등성은 같은 문항에서의 점수·선택 변화로 검증한다.

## Cale에서 확인할 사항

[실행기](match_gpu.py)에서 기준 출력, 개입, 대조, 복원을 같은 배치로 확인한다. 앞부분 상태를 고정하거나 마지막 전문가의 다른 위치 입력을 고정했을 때도 별도로 판정한다. [독립 문항에서의 결과](CARRY.md)는 이런 민감도 확인과 경로 검증을 구분한다. 재사용으로 얻은 시간 절감은 아직 측정하지 않았다.

[이식한 WSP 코드](wsp_harness.py)에는 편집 제약과 예산, 쌍별 비교가 있다. 연구 산출물은 별도로 Git에서 관리한다. [계획과 공개 이력](RESEARCH_PLAN.md)을 참조한다.

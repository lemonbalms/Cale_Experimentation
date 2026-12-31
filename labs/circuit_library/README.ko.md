# 회로 도서관 실험

[816~820번 새 문항 재현](experiments/cale/PIVOT_ROUTEATOM.md) · [전문가 교체](experiments/cale/PIVOT_ROUTEATOM_IDENTITY.md) · [재현 절차](REPRODUCE.md#locked-predictions-and-individual-expert-substitutions). 미리 고정한 2차 식은 한국어 A 오답 35건을 모두 찾았지만 동점 두 건도 A로 예측했다. 38층에서 2·3번 헤드의 출력 투영 열을 함께 차단하면 34건이 복구됐다. 이 중 6건은 어느 한쪽만 차단해서는 복구되지 않았다. 한국어 원본에서는 정답 손실이 없었고 영어에서는 3건을 잃었다.

[806~810번 입구 상태](experiments/cale/PIVOT_ENTRYSPLIT.md) · [811~815번 전문가와 출력 투영](experiments/cale/PIVOT_ROUTESPLIT.md) · [재현 절차](REPRODUCE.md#inherited-positions-and-expert-routing). 단독 1위 변화 86건 중 두 직접 경로의 양방향 공통 일치는 38건이었다. 36층 입구에서 63번 상태를 더하면 74건으로 늘었고 62번을 더하면 30건이었다. 별도 실험에서 38층 MLP 입력을 혼합한 직후 2차 식으로 합산하자 한국어 두 문구의 A 오답 25건과 10건을 오탐과 누락 없이 재현했다. 실제 2·3번 헤드의 출력 투영 열을 차단하면 24건과 10건이 정답으로 돌아왔다.

[796~800번 경로 교환](experiments/cale/PIVOT_WRITEBRIDGE.md) · [801~805번 합산 위치](experiments/cale/PIVOT_READSTAGE.md) · [재현 절차](REPRODUCE.md#complete-suffix-cuts-and-stagewise-recombination). 61번의 키·값과 62번 값을 함께 옮기면 각각을 단독으로 옮길 때보다 점수 오차가 줄었다. 단독 1위 변화 78건 중 양방향에서 동시에 재현한 것은 36건이다. 별도 실험에서 38층 마지막 위치의 2·3번 헤드를 함께 끊으면 실험으로 유발한 한국어 A 오답 26건과 4건이 모두 정답으로 돌아왔다. 이 쌍의 평균 변화만 빼면 각각 15건과 3건이 돌아왔다.

[786~790번 필터](experiments/cale/PIVOT_LAGFLOW.md) · [791~795번 고정 방향](experiments/cale/PIVOT_READBASIS.md) · [재현 절차](REPRODUCE.md#filter-input-exchange-and-fixed-read-directions). 한 칸 전 입력을 통해 62번 키·값을 바꾸자 전체 1위 변화 75건 중 정방향 53건과 역방향 59건이 재현됐다. 별도 시험에서 과거 64문항으로 정한 1KiB의 평균 변화가 한국어 지시문 두 종류의 점수에 미친 효과는 재현됐으나, 평균을 빼서 복구한 오답은 각각 5/9건과 1/8건이었다.

[781~785번 헤드 쌍](experiments/cale/PIVOT_READPAIR.md) · [문턱 분석](experiments/cale/PIVOT_READPAIR_BOUNDARY.md) · [재현 절차](REPRODUCE.md#paired-reads-and-matched-margins). 한국어에서 38층 2·3번 헤드의 마지막 출력을 끊자 유발한 A 오답 11건이 모두 사라졌다. 두 잔차 경로에 이 쌍의 변화만 더하면 6건이 재현됐다. 두 헤드의 독립적인 충분성은 확인되지 않았다.

[771~775번 필터 계수](experiments/cale/PIVOT_LAGTAP.md) · [776~780번 마지막 위치](experiments/cale/PIVOT_READSPLIT.md) · [재현 절차](REPRODUCE.md#filter-taps-and-final-reads). 두 층의 한 칸 전 계수 24KiB를 복원해 원래의 1위 변화 94건을 모두 재현했다. 62번만 차단하면 기존 정답도 크게 줄었다. 별도 한국어 시험에서 38층 헤드 0~7의 마지막 위치를 끊자 A 오답이 12건에서 2건으로 줄었다. 점수 변화의 과반을 담당한다는 검정은 통과하지 못했다.

[757~760번 A 오답](experiments/cale/PIVOT_ALPHASHIFT.md) · [761~765번 두 위치의 쓰기](experiments/cale/PIVOT_SCANWRITES.md) · [766~770번 헤드와 가중치](experiments/cale/PIVOT_LETTERGATE.md) · [재현 절차](REPRODUCE.md#a-errors-and-recurrent-writes). 두 위치의 키·값을 옮겨 1위 변화 123건 중 101건을 재현했다. 같은 크기로 회전한 대조는 9건이었다. 별도 시험에서 한국어 A 오답은 두 번째 독립 표본의 3/192세트에서 발생해 영어와의 차이가 사전 기준을 넘지 못했다. 38층을 거친 경로로 점수 변화는 복원했지만 같은 오답을 정확히 복원한 부분 조합은 없었다.

[745~748번 역할 토큰](experiments/cale/PIVOT_RELAYS.md) · [749~752번 누적 상태](experiments/cale/PIVOT_SCANWAYS.md) · [753~756번 독립 재현](experiments/cale/PIVOT_PORTAGE.md) · [재현 절차](REPRODUCE.md#role-tokens-and-scan-history). 34층 60번에서 평균 변화의 작용을 재현했다. 저장한 방향은 이전 점수 기록을 정확히 복원했지만 한국어 576개 중 15개에서 새 오답을 만들었다. 별도 줄바꿈 실험에서는 세 층의 누적 상태만 전달했을 때 R이 0.819~0.950이었다.

[738~744번 실험](experiments/cale/PIVOT_INITIALS.md) · [조건별 집계](experiments/cale/PIVOT_INITIALS_TABLES.md) · [재현 절차](REPRODUCE.md#swapping-an-instruction-and-reusing-a-direction). 지시문에서 `uppercase`를 `capital`로 바꾸면 새 문항과 과거 문항에서 목록 밖 U 오류 61건이 사라졌고 56건이 정답이 됐다. 정답이 U인 117건은 모두 유지됐다. 34층 59·60번 상태 교체는 이 문맥에서 U−C 변화를 상당 부분 재현했다. 두 줄바꿈에서 뽑은 고정 평균 방향은 다른 문맥에서 재사용 기준을 통과하지 못했다.

[732~737번 실험](experiments/cale/PIVOT_LAST_READS.md) · [조건별 집계](experiments/cale/PIVOT_LAST_READS_TABLES.md) · [재현 절차](REPRODUCE.md#routing-the-last-query-across-six-layers). 마지막 위치가 두 번째 줄바꿈을 직접 읽으면 점수 차이의 복원 지수는 0.897~0.974였다. 두 위치를 함께 읽는 최소 조합은 36·38층과 34·35·38층이다. 38층만 택하면 8개 중 1개 조건만 통과했다.

[726~731번 실험](experiments/cale/PIVOT_SLUICE.md) · [조건별 집계](experiments/cale/PIVOT_SLUICE_TABLES.md) · [재현 절차](REPRODUCE.md#isolating-a-single-assistant-token-read). 첫 줄바꿈의 키와 값을 함께 옮겨 35층 7번 헤드의 벡터 오차를 99.92~99.95% 줄였다. 이 헤드만으로는 13쌍의 정오 역전을 재현하지 못했다. 나머지 경로와 합쳐 13쌍 모두에서 두 답이 일치했다.

[720~725번 실험](experiments/cale/PIVOT_FUNNEL.md) · [정오 집계](experiments/cale/PIVOT_FUNNEL_TABLES.md) · [재현 절차](REPRODUCE.md#matched-attention-transfers-and-additive-replay). 35층 `assistant` 위치의 7번 헤드 출력은 두 문맥에서 점수 차이를 옮겼다. 단독 전달은 역전 8쌍 중 0쌍을 재현했다. 전체 헤드와 나머지 경로를 35층에서 합쳐 다시 실행하면 8쌍 모두 양쪽 1위가 일치했다. 독립 세트는 6개였다.

[713~719번 실험](experiments/cale/PIVOT_CROSSROADS.md) · [재현 절차](REPRODUCE.md#head-complements-and-parameter-dependence). 두 줄바꿈을 바꿔 역전된 11쌍은 38층 마지막 어텐션 출력을 원본에 고정하면 모두 사라졌다. MLP 출력을 고정하면 11쌍 모두 유지됐다. 35층 두 경로의 점수 변화를 더하면 1위가 정확히 맞바뀐 10쌍 중 8쌍에서 두 후보의 순서가 일치했다. 전체 어휘 순위와 가중치의 역할에는 한계가 남는다.

[710~712번 실험](experiments/cale/PIVOT_TRANSIT.md) · [재현 절차](REPRODUCE.md#two-serial-cuts-at-layers-35-and-38). 새 192세트에서 35층 헤드 0~7번의 마지막 토큰 앞 다섯 위치에서 38층 마지막 상태로 이어지는 개입이 네 조건 모두에서 글자 간 점수 차이를 옮겼다. 34층 두 줄바꿈 교체로 정오가 서로 뒤바뀐 16쌍 중 이 경로만으로 역전을 재현한 쌍은 없었다. 이웃 기호 대조를 넘은 조건은 1/4였다.

[706~709번 실험](experiments/cale/PIVOT_NEIGHBOR.md) · [재현 절차](REPRODUCE.md#paired-decisions-and-inward-competitors). 34층에서 두 줄바꿈의 상태를 바꾼 뒤 35층 0~7번 헤드의 전체 위치와 38층 마지막 토큰에서 각각 점수 이동을 차단·복원했다. 두 문맥의 점수 기준은 통과했다. 실제 정오가 함께 뒤집힌 쌍은 4/66이었고, 21곳 모두 정오의 통계 기준에 미달했다.

[702~705번 실험](experiments/cale/PIVOT_WAYPOINT.md) · [재현 절차](REPRODUCE.md#paired-residual-transfers-through-head-seven). 새 192세트에서 24층 두 줄바꿈의 상태를 옮겼다. 35층 7번 헤드에서 두 위치의 키·값을 고정하면 양끝 구별 효과가 작아졌고 그 둘만 전달하면 다시 나타났다. 16조건에서 재현됐지만 원래 2위 대비 기준은 0/16이었다. 사후 분석에서 34층 교체 후 두 표현의 정오가 서로 뒤바뀐 비율은 전체 모델 20/65, 7번 경로만으로는 0/65였다.

[698~701번 실험](experiments/cale/PIVOT_DICTION.md) · [재현 절차](REPRODUCE.md#reciprocal-single-token-transfers). 35층 7번 헤드의 두 줄바꿈에서 키와 값을 함께 교체·복원하자 `list`와 `sequence`에 따른 위치별 기여 차이의 부호가 뒤집혔다가 돌아왔다. 반대편 글자와 비교하면 16/16, 배치를 나누면 30/32다. 원래 2위와의 비교는 원본부터 0/16이었다.

[694~697번 실험](experiments/cale/PIVOT_PHRASING.md) · [재현 절차](REPRODUCE.md#reciprocal-wording-interventions). `list` 한 단어를 `sequence`로 바꾸자 35층 7번 헤드에서 더 크게 기여한 줄바꿈이 58번에서 61번으로 바뀌었다. 이 방향의 변화는 첫 글자와 끝 글자 질문 모두 8/8로 재현됐다. Q·K·V를 교체해 잃은 단독 정답 67건 중 원본의 질문·배치 결합 성분 D만 되돌리면 59건, 두 줄바꿈의 V를 되돌리면 44건이 돌아왔다. 52건은 틀린 뒤에도 정답 글자가 반대편 글자보다 앞섰다.

[688~693번 실험](experiments/cale/PIVOT_GRAFT.md) · [재현 절차](REPRODUCE.md#cross-list-letter-transfer). Qwen4의 35층 7번 헤드에서 질문과 양끝 배치가 함께 만드는 신호를 분리했다. 가운데 글자가 다른 목록에서 신호를 가져오자 반전으로 잃은 단독 정답 12개가 모두 돌아왔다. 같은 크기의 배치 대조까지 포함하면 두 패널 각각 13/16에서 통과했다. 원문에 없던 글자 쌍의 점수도 양쪽 16/16에서 움직였지만 그 글자가 새로 단독 1위가 된 것은 3,072건 중 1건이었다.

[673~687번 실험](experiments/cale/PIVOT_CONCORD.md) · [직접 개입](experiments/cale/PIVOT_PARITY.md) · [재현 절차](REPRODUCE.md#paired-head-interventions). 독립 목록에서 35층 7번 헤드의 네 입력을 대조하자 양끝이 다른 두 패널에서 각각 384/384로 두 글자를 복원했다. 그 성분을 뒤집어 단독 1위를 잃은 정답 9개 중 8개가 다른 문구의 신호로 돌아왔다. 반대쪽 끝 글자가 단독 1위를 차지한 경우는 없었다. 배치 대조를 포함한 전체 판정은 각각 14/16과 15/16이었다.

[664~672번 실험](experiments/cale/PIVOT_NEWLINE.md) · [가중치 검사](experiments/cale/PIVOT_ALPHABET.md) · [재현 절차](REPRODUCE.md#joint-newline-interventions). 새 목록 192개에서 35층 7번 헤드의 61번 위치만 복원해도 두 줄바꿈을 함께 복원한 것과 같은 12개 정답이 돌아왔다. 대문자 판별 방향을 제거하면 질문 교체에 따른 결합 효과는 평균 93~95% 감소했지만 원래 질문의 정답과 경쟁 글자 간 평균 점수 차이는 양끝이 다른 두 패널에서 각각 1% 미만 줄었다. 사전 기준은 두 패널 모두 일부 조건에서 실패했다.

[658~663번 실험](experiments/cale/PIVOT_LITTORAL.md) · [재현 절차](REPRODUCE.md#nested-token-interventions). 첫 글자와 끝 글자를 구분할 때 35층 7번 헤드의 키와 값 34곳은 양쪽 모두 16/16에서 효과가 재현됐다. 응답 경계 8곳은 12/16과 15/16이었다. 후보로 찾은 두 줄바꿈은 664~669번에서 함께 검증했다.

[653~657번 실험](experiments/cale/PIVOT_STRAIT.md) · [재현 절차](REPRODUCE.md#token-level-key-and-value-replay). 35층 7번 헤드에서 키에 따라 질의와 값의 결합 효과가 뒤집혔다. 양끝이 다른 두 패널에서 각각 16/16, 같은 패널에서 0/16이었다. 양끝 글자 위치는 이식과 복원 기준을 통과하지 못했다.

[648~652번 실험](experiments/cale/PIVOT_FJORD.md) · [재현 절차](REPRODUCE.md#four-factor-attention-replay). 35층 7번 헤드 안의 네 요소를 모두 바꾸면 정답 우위가 평균 1.931로짓 줄었다. 전체는 16/16, 질의 벡터와 값은 각각 14/16에서 대조를 넘었다. 키를 바꿨을 때 두 요소의 결합 효과가 뒤집히는 현상은 다음 검증을 위한 가설이다.

[643~647번 실험](experiments/cale/PIVOT_ESTUARY.md) · [재현 절차](REPRODUCE.md#centered-head-transfer). 35층 7번 헤드에서 가운데 네 글자를 바꿔도 양끝 순서가 같으면 이식 효과가 +1.939로짓, 뒤집으면 −1.965로짓이었다. 순서에 따른 효과가 두 패널 각각 16/16에서 재현됐다. 갈래 사이 회전까지 넘은 조건은 6/16과 4/16이었다.

[638~642번 실험](experiments/cale/PIVOT_TRIBUTARY.md) · [재현 절차](REPRODUCE.md#layer-35-head-groups-and-projection-weights). 별도 목록에서 선정한 35층 7번 헤드의 신호를 교환하자 기존 문구에서 정답과 경쟁 글자의 점수 차가 평균 1.949로짓 줄었다. 이식과 되돌림은 16/16조건에서 경쟁군을 넘었다. 해당 가중치가 필수라는 기준은 0/16이었다.

[632~637번 실험](experiments/cale/PIVOT_CROSSFLOW.md) · [재현 절차](REPRODUCE.md#value-gain-and-head-transport). 35층의 출력 벡터와 네 배율을 분리했다. B가 한쪽에만 있을 때 벡터만 교환하면 평균 −1.690로짓, 배율만 교환하면 −0.019로짓이었다. 벡터 우세는 28/32조건, 여섯 대조 전수 초과는 2/32조건이었다.

[628~631번 실험](experiments/cale/PIVOT_CHICORY.md) · [재현 절차](REPRODUCE.md#isolating-a-layer-36-mediator). 35층 어텐션 교환 뒤 36~39층을 다시 계산하자 한쪽 끝에만 B가 있는 조건에서 평균 점수 차가 1.771로짓 줄었다. 36층 22번 헤드만 복원해도 1.754로짓 감소가 남았다. 이 헤드를 경유한다는 가설은 두 계산 모두 0/16조건으로 보류했다.

[625~627번 실험](experiments/cale/PIVOT_SENNA.md) · [재현 절차](REPRODUCE.md#early-writer-interventions). 73개 항 중 선정한 35층 어텐션을 교환하면 B가 한쪽에만 있는 독립 8조건에서 점수 차가 평균 0.216로짓 줄었다. 정답은 762/768로 같았다. 36층 22번 헤드의 이전 미달 조건은 새 두 묶음에서 통과했다. 두 연산의 직접 연결은 미확인이다.

[621~624번 실험](experiments/cale/PIVOT_ROOIBOS.md) · [재현 절차](REPRODUCE.md#layer-36-head-and-carry-tests). 한쪽 끝에만 B가 있을 때 35층 출력이 36층 교환 효과의 약 70%를 설명했다. 최종 1·4번은 37층 교환으로 잃은 정답 63건 중 61건을 회복했다. 36층 22번 헤드의 가중치 대조는 통과했지만 최종 1·4번 단독 전달은 31/32였다.

[617~620번 실험](experiments/cale/PIVOT_TULSI.md) · [재현 절차](REPRODUCE.md#serial-carry-and-weight-restoration). 한쪽 끝에만 B가 있는 목록에서 36층 출력이 38층 잔차의 한 방향과 최종 1·4번을 통해 양끝 점수 차이에 영향을 줬다. 37층 가중치 세 집합은 공통 출처 기준에 미달했다. 1·4번을 복원해 20건 모두 회복했으나 두 번째 묶음에서 상실이 9건에 그쳐 재현 판정은 보류했다.

[613~616번 신호의 출처와 두 갈래 복원](experiments/cale/PIVOT_HYSSOP.md) · [재현 절차](REPRODUCE.md#joint-products-and-original-operands). 한쪽 끝에 B가 있는 목록에서 1·4번 복원은 잃었던 정답 47건 중 41건, 2·3번 복원은 2건을 회복했다. 37층에서 넘어온 성분은 별도 개입에서 38층 잔차 직접 효과의 절반을 넘었다.

[609~612번 최종 출력과 2위 후보](experiments/cale/PIVOT_LOVAGE.md) · [재현 절차](REPRODUCE.md#frozen-runner-and-final-mixer). 38층 잔차 변화가 최종 혼합기의 1번과 4번 갈래를 통해 양끝 글자의 점수 차이를 줄였다. 한쪽에만 B가 있는 목록에서 잃은 정답 44건은 원래 B가 2로짓 이내로 앞선 경우였다. 동점을 제외하면 33건 중 31건에서 원래 2위가 이겼다.

[605~608번 마지막 네 항 비교](experiments/cale/PIVOT_CLARY.md) · [재현 절차](REPRODUCE.md#four-residual-writes). 한쪽 끝에만 B가 있는 목록에서 140번 곱을 고정하고 잔차의 한 방향을 바꾸면 정답과 반대쪽 글자의 격차가 평균 2.392 로짓 줄었다. 38층 잔차를 직접 전달하는 항만 복원하자 1.797 로짓 돌아왔다. 16개 조건에서 모두 대조를 통과했다.

[601~604번 전체 경로 재계산](experiments/cale/PIVOT_MACE.md) · [재현 절차](REPRODUCE.md#live-residual-test). 양끝 중 한 곳만 B인 목록에서 140번 up 단독은 정답 쪽 격차를 평균 1.091 로짓 키웠고 다른 경로만 바꾸면 2.405 로짓 줄었다. 전체 변화는 평균 −1.895였고 16개 조건 중 12개에서 대조군을 넘었다.

[597~600번 잔차 방향 검증](experiments/cale/PIVOT_CRESS.md) · [재현 절차](REPRODUCE.md#residual-direction). 양끝 중 하나만 B인 경우 한 방향이 140번 up을 통한 후보 격차 변화의 99.2%를 전달했다. 그 방향을 제외하면 97.0%가 사라졌다. 4,608개 입력 전체에서 정답 개선은 확인하지 못했다.

[593~596번 실제 질문 교환과 140번의 역할](experiments/cale/PIVOT_CASSIA.md) · [재현 절차](REPRODUCE.md#native-up-transfer). 첫째와 마지막을 묻는 조건에서 38층 잔차를 39층 140번 up으로 전달하거나 차단하자 두 후보의 점수 차이가 바뀌었다. up만 교환해 86개가 새로 맞았지만 64개는 원본 기준에 미달한 조건이었다. 정답률 향상은 검정에서 확인되지 않았다.

[589~592번 한 행 판독기의 전이](experiments/cale/PIVOT_CARAWAY.md) · [재현 절차](REPRODUCE.md#shared-reader-transfer). 39층 140번 up 한 행과 이전 자료에서 정한 기준값으로 새 입력 4,608개 중 4,587개의 정답이 B인지 구별했다. B를 물은 세 위치의 점수 효과는 두 지시문에서 모두 재현되지 않았다. 정답률 개선은 확인되지 않았다.

[585~588번 두 채널의 반응과 B 판독](experiments/cale/PIVOT_CHERVIL.md) · [재현 절차](REPRODUCE.md#shared-channel-responses). 39층 140번 채널에서 뽑은 8,360바이트 판독기가 새 입력 3,072개에서 정답이 B인지 구별했다. 두 채널이 함께 바꾸는 B 점수의 방향은 3,042개가 맞았고 사전 기준에 미달했다.

[581~584번 경로와 두 채널 곱셈](experiments/cale/PIVOT_CAPER.md) · [재현 절차](REPRODUCE.md#shared-context-paths). D를 묻는 두 위치에서 38층 잔차가 네 좌표 변화를 주로 전달했다. 같은 두 신호가 B 점수를 바꾸는 방향은 39층 두 채널의 게이트와 입력값을 함께 바꿨을 때 뒤집혔다. 정답률 개선은 확인되지 않았다.

[577~580번 신호의 방향과 재사용](experiments/cale/PIVOT_DILL.md) · [재현 절차](REPRODUCE.md#shared-direction-library). D를 물은 BD·DB에서 길이가 같아도 방향을 바꾸면 B 점수 변화가 반전됐다. 이전 문항에서 추출한 네 숫자씩 두 신호를 독립 어댑터로 재적용했다. 받는 문맥에 따라 부호가 달라지며 단독 정답 판정은 바뀌지 않았다.

[573~576번 네 입력 방향의 역할](experiments/cale/PIVOT_ANISE.md) · [재현 절차](REPRODUCE.md#shared-input-coordinates). D가 답일 때 39층의 네 입력 방향만 옮겨 공유 전문가 경로의 B 점수 하락 중 86.7~94.7%를 재현했다. 받는 쪽을 고정하고 반대 질문의 신호를 옮기면 BD·DB에서는 평균 부호도 바뀌었다. 정답률 개선은 확인되지 않았다.

[569~572번 두 채널과 질문 위치](experiments/cale/PIVOT_SUMAC.md) · [재현 절차](REPRODUCE.md#shared-channel-roles). D가 답이면 첫 글자와 끝 글자 모두에서 223번과 140번이 B 점수를 낮췄다. 140번은 B가 정답일 때도 B 점수를 낮췄다. 4,608개 입력에서 두 열을 지워도 단독 정답 판정은 바뀌지 않았다.

[565~568번 두 출력 채널의 이식과 복원](experiments/cale/PIVOT_FENNEL.md) · [재현 절차](REPRODUCE.md#shared-channel-replay). D가 답일 때 39층 223번과 140번을 함께 옮기면 공유 전문가 경로가 만든 B 점수 하락의 96.8~101.2%를 재현했다. 두 출력 열만 복원해 9,216개 상태에서 원래 어휘 점수를 회복했다. 삭제해도 정답은 유지됐다.

[561~564번 공유 전문가 출력과 게이트](experiments/cale/PIVOT_CUMIN.md) · [재현 절차](REPRODUCE.md#shared-expert-crossings). D가 답일 때 38층 5번 헤드의 B·D 방향을 복구하면 39층 공유 전문가의 출력 변화만으로 D의 점수 우위가 0.264~0.324 커졌다. B의 점수가 더 크게 내려갔다. 단일 채널의 필요성은 미확인이다.

[557~560번 두 헤드의 점수 효과](experiments/cale/PIVOT_CLOVE.md) · [재현 절차](REPRODUCE.md#conditional-head-paths). B·D 마지막 글자에서 38층 5번 헤드의 한 방향은 이득을 주고 나머지는 일부 상쇄했다. 39층 MLP를 고정해도 상쇄가 남았다. 36층 22번 제거 후 0·2번 신호의 투영량은 7.67~8.99% 줄었으나 정답은 유지됐다.

[553~556번 가중치 개입](experiments/cale/PIVOT_MINT.md) · [재현 절차](REPRODUCE.md#head-weight-interventions). 38층 5번 헤드에서 B·D 방향을 제거하자 마지막 글자의 점수 차이가 0.99~1.61 줄었다. 전체를 지운 뒤 그 방향만 되살리면 1.01~1.64 늘었다. 방향을 제거해도 같은 765/768개에서 정답이 단독 1위였다.

[549~552번 38층 반응과 앞쪽 세 지점](experiments/cale/PIVOT_BASIL.md) · [재현 절차](REPRODUCE.md#matched-path-controls). 대조 크기가 352개 조건에서 모두 맞았다. 38층을 고정해도 앞쪽 세 곳의 점수 효과는 남았다. 다섯 곳을 바꾼 짝 신호를 옮기자 A 단독 1위가 23/192에서 123/192로 늘었다. 짝 신호를 옮기지 않고 뒷층을 다시 계산하면 0/192였다.

[545~548번 서로 다른 두 신호의 작동 경로](experiments/cale/PIVOT_THYME.md) · [재현 절차](REPRODUCE.md#live-paired-writes). 36층과 38층 어텐션이 서로 다른 신호를 통해 점수 차이를 바꿨다. 39층 MLP의 출력을 바꾸자 어려웠던 C → A 조건에서 A 단독 1위가 31/192에서 165/192로 늘었다. 여러 곳을 함께 바꾼 비교는 대조 크기 불일치로 보류했다.

[541~544번 문구 차이가 전달되는 경로](experiments/cale/PIVOT_SORREL.md) · [재현 절차](REPRODUCE.md#crossed-wording-sources). C → A에서 질문은 그대로 두고 두 신호의 출처만 바꾸면 A 단독 1위가 34/192에서 122/192로 늘었다. 두 신호의 출처가 각각 점수 차이를 바꿨다. 원래 문맥의 직접 영향은 마지막까지 재현되지 않았다. 0·2번 고유 출력 방향을 지우면 원본 1위도 873건 바뀌었다.

[537~540번 끝 글자 선택과 3번 갈래](experiments/cale/PIVOT_WALNUT.md) · [재현 절차](REPRODUCE.md#conditional-residual-exchanges). 0·2번의 한 방향에 3번을 더하자 C → A의 네 조합 일치가 7/768에서 462/768로 증가했다. 점수 효과는 추가와 제거에서 재현됐다. report / Answer에서는 두 집단 모두 A 단독 선택이 15/96에 머물렀다. 3번의 예측 출력 방향을 제거하자 원본의 1위도 한 번 바뀌었다.

[533~536번 잔차의 한 방향과 출력 가중치](experiments/cale/PIVOT_PECAN.md) · [재현 절차](REPRODUCE.md#residual-transfer-and-output-rows). 0·2·3번을 교체하면 마지막 글자 질문 3,072개 중 2,812개에서 네 조합 모두 잔차 출처를 따랐다. 미리 정한 한 방향을 빼면 0개였다. 그 방향만 옮겨 양방향으로 재현된 쌍은 B/D였다. 출력 행에서 대응하는 성분을 제거하면 원본 831개의 1위도 바뀌었다.

[529~532번 잔차 경로와 실제 글자 선택](experiments/cale/PIVOT_QUINCE.md) · [재현 절차](REPRODUCE.md#native-decision-paths). 끝이 다른 두 목록 사이에서 39층 잔차와 MLP 출력을 함께 옮기면 마지막 글자 3,072개를 모두 틀렸다. 잔차만 복원하면 3,000개, MLP만 복원하면 41개가 정답이었다. 경계 입력 44개는 별도 판정을 보류했다.

[525~528번 갈래별 내적과 실제 선택](experiments/cale/PIVOT_COCOA.md) · [재현 절차](REPRODUCE.md#within-stream-alignment). 39층 129번의 문맥 효과 일부를 3번 갈래의 내적 항까지 추적했다. 해당 항을 제외해도 마지막 질문의 1위 토큰은 같았다. 6KiB 투영 벡터로 전체 점수 변화의 예측 기준을 통과했다. 모든 중간 계산까지 통과한 형식은 없었다.

[521~524번 네 갈래와 쓰기 전 예측](experiments/cale/PIVOT_GUAVA.md) · [재현 절차](REPRODUCE.md#four-inverse-rms-paths). C로 끝나는 같은 목록에서 39층 129번의 값을 고정해도 3번 갈래의 정규화 효과는 질문에 따라 달라졌다. 갈래 도입과 제거 모두 8/8이었다. 변경 전 투영값을 FP64로 보관한 전체 변화 예측은 64개 조건과 96개 조건 차이 모두에서 두 집단의 기준을 통과했다.

[517~520번 같은 값을 두 문맥에 넣은 결과](experiments/cale/PIVOT_PEACH.md) · [재현 절차](REPRODUCE.md#mixer-paths). 39층 129번에 마지막 글자 질문의 값을 넣었다. C로 끝나는 목록에서 마지막 글자를 묻는 문맥은 첫 글자 문맥보다 최종 혼합기의 직접 정규화를 통해 C−A 변화를 더 줄였다. 원래 출력 열과 어휘 방향을 뺀 열에서 각각 8/8이었다. 전체 효과의 문맥 차이는 재현 기준에 미달했다.

[513~516번 어휘 출력의 반올림](experiments/cale/PIVOT_MANGO.md) · [재현 절차](REPRODUCE.md#readout-precision). 39층 116번의 어휘 방향을 제거하고 최종 혼합 배율을 고정했을 때 어휘 출력만 FP64로 계산하자 상대 오차가 22.55~31.31%에서 2.49~3.55%로 줄었다. 원래 출력은 글자별 반올림을 반영해 11.52~19.92%로 예측했다. 같은 예측법이 129번에서는 기준에 미달했다.

[509~512번 혼합기의 판독 방향](experiments/cale/PIVOT_KIWI.md) · [재현 절차](REPRODUCE.md#readout-transport). 39층 116번의 출력에서 D−B 방향만 빼면 끝 글자를 구분하는 반응이 약 47% 남았다. 학습된 정규화 가중치를 반영한 방향을 빼면 반응이 작아지고 평균 부호가 바뀌었다. B와 D 각각 여덟 조건에서 두 개입의 차이가 재현됐다. 문항별 예측의 상대 오차는 22.46~29.30%로 사전 기준 20%를 넘었다.

[505~508번 값 복원과 출력 방향](experiments/cale/PIVOT_PEAR.md) · [재현 절차](REPRODUCE.md#bounded-channel-replay). 채널 값을 복원하면 129번과 116번 모두 정답 쪽으로 점수를 옮겼다. 곡률 또는 교차곱만 빼면 각각 C와 D 쪽으로 기울었다. 출력 열의 글자 방향을 지운 뒤에도 116번에서 B와 D를 구별하는 신호가 남았다.

[501~504번 채널별 결합 항](experiments/cale/PIVOT_LIME.md) · [재현 절차](REPRODUCE.md#two-origin-deletions). 39층 129번에서 SiLU 곡률 항을 빼면 정답이 A일 때도 C 쪽으로, 116번에서 교차곱을 빼면 B일 때도 D 쪽으로 점수가 움직였다. 두 경우 모두 원본의 C 또는 D 정답 여유도 커져 해당 항이 정답에 필수라는 해석은 보류했다.

[497~500번 잔차 경로 결합](experiments/cale/PIVOT_PLUM.md) · [재현 절차](REPRODUCE.md#four-stream-factorial). 39층의 네 경로를 16가지 조합으로 교환하고 11개 계산 단계에서 값을 대체했다. C의 일곱 채널은 공유 전문가의 SiLU 직후, A의 494번과 D의 일곱 채널은 곱 직후의 교체에서 큰 점수 변화가 재현됐다. 원래 최고 오답을 고정하면 동시 효과와 단독 합의 차이는 A의 494번과 C의 일곱 채널 모두 8개 조건 중 7개만 통과했다.

[493~496번 모듈 재장착](experiments/cale/PIVOT_OLIVE.md) · [재현 절차](REPRODUCE.md#restoring-two-shared-modules). A·C와 B·D 모듈을 원래 위치에 각각 복원하면 6,144개 입력 모두에서 전체 어휘 점수가 일치했다. 별도로 투영해 더하면 1위는 유지됐지만 완전 일치는 0개였다. 두 모듈이 글자 점수에 기여한 범위와 네 잔차 경로의 영향을 구분했다.

[489~492번 공유 채널 8개](experiments/cale/PIVOT_TEAK.md) · [재현 절차](REPRODUCE.md#shared-product-and-column-exchanges). 39층에서 공유 채널 8개를 되돌리면 A와 C의 정답 여유가 증가했다. B와 D로의 전이는 확인되지 않았다. 별도 프로세스에서 8개 채널을 원래 열 위치에 놓자 1,536개 입력의 공유 출력 기여를 모두 재현했다. 입력 벡터는 원본 모델이 계산했다.

[485~488번 전문가와 출력 가중치](experiments/cale/PIVOT_PALM.md) · [재현 절차](REPRODUCE.md#expert-contributions-and-output-weights). 새 목록 192개에서 공유 전문가의 출력이 39층 MLP가 보탠 정답 여유의 약 70%(A)와 97%(C)를 설명했다. 선택 전문가 8개의 출력 가중치에서 A·C 성분을 지우자 전달량은 줄었지만 도착점의 정답 수 감소까지는 재현되지 않았다. 첫 글자 질문은 개입 오차로 판정을 보류했다.

[481~484번 독립 검증](experiments/cale/PIVOT_YEW.md) · [재현 절차](REPRODUCE.md#held-out-additive-readout). 새 목록 288개에서 39층 최종 합과 MLP에 한 방향의 신호를 함께 전달하면 A와 C의 정답 수와 점수 변화가 세 집단 모두에서 재현됐다. 두 경로를 함께 바꿔야 돌아온 정답 1,125회 중 1,109회는 각 경로의 점수 변화를 더해도 1위가 됐다. 고정 크기 36에서는 C만 정답 수 기준을 넘었다.

[477~480번 한 방향과 두 경로](experiments/cale/PIVOT_PINE.md) · [재현 절차](REPRODUCE.md#reciprocal-residual-interventions). 기존 두 집단에서 실제로 끝 글자를 바꾼 뒤 한 방향만 39층의 최종 합과 MLP에 되돌렸다. C 348/379회와 360/381회, A 216/366회와 212/377회가 돌아왔다. 양방향 정답 수와 점수 변화가 네 표현에서 대조를 넘었다. 이 좌표를 구하려면 두 입력 상태가 모두 필요하다.

[473~476번 곱의 시작값과 정답 복원](experiments/cale/PIVOT_FIR.md) · [재현 절차](REPRODUCE.md#pre-product-crossings-and-live-repairs). 82번의 곱 변화는 시작값에 따라 부호가 바뀌었다. 39층으로 들어오는 잔차 전체를 최종 합과 MLP 양쪽에서 복원하자 새 두 집단의 끝 질문에서 잃은 83회와 87회를 모두 되찾았다. 정답 여유 개선은 대조를 넘었다. 정답 수 개선은 네 표현을 모두 통과하지 못했다. 이전 문항 재실행에서는 1회가 복구되지 않았다.

[469~472번 질문 간 교차 실험](experiments/cale/PIVOT_BEECH.md) · [재현 절차](REPRODUCE.md#matched-changes-across-question-cues). +36 변위에서 39층 공유 전문가의 58·82번 곱 변화량을 다른 질문으로 옮겼다. 고정한 C 행 편집에 대한 반응의 부호는 변화량을 제공한 질문을 따랐다. 새 96개씩 두 집단에서 제공한 질문의 효과는 +0.773과 +0.780로짓이었다. 원래 모델의 실제 정답 복구는 두 집단에서 일관되지 않았다.

[465~468번 공유 전문가의 두 곱](experiments/cale/PIVOT_JUNIPER.md) · [로컬 재현 절차](REPRODUCE.md#product-channels-and-paired-transpositions). 96개 배경에서 512개 곱을 검사하고 새 96개에서 확인했다. +36 교란에서 39층 58·82번을 함께 옮기면 C 행 편집의 추가 하락은 처음 질문 +0.486, 끝 질문 −0.295로짓이었다. 두 곱은 함께 옮겼을 때 양쪽의 삽입·제거와 대조 검사를 통과했다. A·C 쌍 교환에서는 끝 질문만 재현됐다.

[461~464번 직접 잔차와 어텐션 분리](experiments/cale/PIVOT_LARCH.md) · [경로와 배율 교차 화면](experiments/cale/pivot-larch.html). 처음 글자 질문에서 +36 교란 후 C 행 편집의 추가 하락은 직접 잔차만 열면 1.285, 어텐션만 열면 0.088, 둘 다 열면 1.400로짓이었다. 39층 MLP 출력값의 기여가 배율보다 컸다. 원래 맞힌 4,569회 중 전체 편집에서 3회를 잃었다. 세 건에서 모두 직전 글자가 경쟁자였다는 관찰은 새 표본에서 확인해야 한다.

[457~460번 정답 복구와 다른 질문에서의 C 하락](experiments/cale/PIVOT_ALDER.md) · [다섯 신호 교차 화면](experiments/cale/pivot-alder.html). 새 배경 960개에서 A로 바뀐 오답 774회 중 0·3번 경로는 584회, 1·2번은 0회를 복구했다. 39층 재계산으로 되찾은 657회 중 보호 편집 뒤 242회, 두 직교 대조에서는 각각 640회가 유지됐다. 주 검정 20개가 모두 통과했다. 96개 경로 실험에서는 처음 질문에 +36 교란을 가하면 404번을 고정해도 39층 MLP 출력을 통해 C 점수가 낮아졌다.

[453~456번 실험](experiments/cale/PIVOT_OAK.md) · [문항별 비교](experiments/cale/pivot-oak.html). 새 문항에서 원래 맞힌 4,590회를 유지하며 C 출력 행을 편집했다. 일반 C 끝 교환에서 404번의 C−A 반응이 +1.700에서 +0.306로짓으로 줄었다. 0·3번만 열면 88회 중 60회가 C로 돌아왔고 1·2번은 0회였다. 점수 우세는 네 문구, 복구 횟수 우세는 한 문구에서 검정을 통과했다. 고정량 교란에서는 404번 값을 고정해도 처음 질문의 C 점수가 내려갔다.

[449~452번 실험](experiments/cale/PIVOT_ASPEN.md) · [글자와 경로 비교](experiments/cale/pivot-aspen.html). 새 96개 배경에서 C 끝 목록에 A 신호를 옮기고 404번의 반응을 허용하면 C 점수가 1.782로짓, A가 0.151로짓 올랐다. 39층의 추가 신호를 고정한 사후 비교에서 0·3번만 함께 열면 A로 바뀐 68회 중 50회가 C로 돌아왔다. 1·2번은 0회였다. C 출력 행의 해당 성분을 빼면 원래 정답도 204/373회만 유지돼 독립적인 분리 판정은 보류했다.

[445~448번 실험](experiments/cale/PIVOT_MAPLE.md) · [부호·경로·점수 비교](experiments/cale/pivot-maple.html). 새 96개 배경에서 404번의 부호로 끝 글자 A·C를 767/768회 읽었다. 부호 반전 후에도 원래 맞힌 762회는 모두 정답이었다. 신호 교환 뒤 404번 값을 음수 쪽으로 바꾸면 끝이 A든 C든 C의 상대 점수가 올랐다. 직접 잔차만 복원하면 A로 바뀐 83회 중 62회가 C로 돌아왔다. A와 C 각각의 점수에 미친 효과는 다음 검증 대상이다.

[440~444번 실험](experiments/cale/PIVOT_WILLOW.md) · [부호와 네 경로 비교](experiments/cale/pivot-willow.html). 새 96개 배경에서 38층 공유 전문가 404번의 상향 투영 부호로 끝 글자 A·C를 765/768회 읽었다. 사후 추적에서 원래 C를 맞힌 뒤 신호 교환으로 부호가 바뀐 376회 중 329회는 여전히 C였다. 공유 벡터 고정으로 A가 된 100회 중 404번의 반응만 되돌리면 74회가 C로 돌아왔다. 두 입력 행과 39층의 두 기여를 나눴다. 부호만의 인과 효과는 미확인이다.

[공유 전문가 404번과 출력 열 (436~439번)](experiments/cale/PIVOT_HAZEL.md) · [조작별 비교](experiments/cale/pivot-hazel.html). 이전 문항에서 512개 채널을 각각 검사한 뒤 새 배경 96개로 확인했다. 목록별 교환 후 39층을 재계산할 때 공유 벡터를 고정해 C가 A로 바뀐 119건 중 404번의 새 값만 넣어 82건을 복원했다. B/D 시작에서는 67/91건, B·D 목록의 D 복원은 0/361건이었다. 점수와 1위 답의 변화는 구분했다.

[433~435번 결과](experiments/cale/PIVOT_GROVE.md) · [네 요소의 조합 비교](experiments/cale/pivot-grove.html) · [재현 절차](REPRODUCE.md#crossed-mlp38-components)

일반 A·C 목록에서 한 방향을 교환하고 39층을 다시 계산할 때, 38층 공유 전문가만 고정하면 C가 A로 102회 바뀌었다. 고정을 풀자 87회가 C로 돌아왔다. C 점수의 상대적 회복은 네 문구 모두에서 대조를 통과했고, 실제 전환 억제는 세 문구에서 통과했다.

[430~432번 결과](experiments/cale/PIVOT_ELM.md) · [세 연산 비교](experiments/cale/pivot-elm.html) · [재현 절차](REPRODUCE.md#matched-contexts-and-directional-path-effects)

39층을 재계산하고 38층 MLP 기여를 고정했을 때, E∼Z로 시작하는 목록에서 C가 A로 150회 바뀌었다. 고정을 풀자 그중 134회가 C로 돌아왔다. 거리를 고정한 개입은 첫 글자 질문의 A·C 점수에도 영향을 줬다. 새 B·D 문항에서 이전 출력 편집은 뒤층 재계산에서 576/581회, 고정에서 602/602회 바뀐 답을 복원했다.

[426~429번 결과](experiments/cale/PIVOT_FLINT.md) · [정답·점수·간섭 비교](experiments/cale/pivot-flint.html) · [재현 절차](REPRODUCE.md#per-item-protection-and-joint-readout)

새 B·D 목록에서 출력 두 행을 고정된 방향으로 편집해 원래 정답 764회를 모두 지키고 768회 중 744회는 원래 점수 차이도 1로짓 이내로 유지했다. 38층 신호 교환으로 바뀐 답을 뒤층 재계산에서 572/576회, 뒤층 기여 고정에서 576/576회 되돌렸다. J·E와 A·C는 모든 조건을 통과하지 못했고 세 쌍을 함께 편집했을 때 일부 답도 달라졌다.

[423~425번 결과](experiments/cale/PIVOT_LYRA.md) · [위치와 이동 거리 비교](experiments/cale/pivot-lyra.html) · [재현 절차](REPRODUCE.md#protected-readout-and-matched-positions)

한쪽만 바꾼 목록에서 38층의 신호를 교환할 때 끝 질문은 557회, 처음 질문은 116회 답이 바뀌었다. 끝 질문의 이동 거리를 두 위치에 적용하면 557회와 550회였다. 끝 질문에서 고정된 B·D 출력 행 편집으로 원래 정답 759회를 지키면서 557회 전환을 전부 되돌렸다. 원래 점수 차이까지 1로짓 이내로 지킨 문항은 768회 중 280회였다.

[421~422번 결과](experiments/cale/PIVOT_PARALLAX.md) · [문항별 신호와 점수](experiments/cale/pivot-parallax.html) · [재현 절차](REPRODUCE.md#position-crossover-and-anchored-readout)

짝지은 목록에서 38층의 같은 방향을 바꾸자 끝 글자 질문은 768회 중 574회, 첫 글자 질문은 138회가 정답에서 상대 글자로 바뀌었다. 끝 글자 D가 두 경로에서 모두 바뀐 183회 중 출력 성분 제거로 20회만 회복됐다. 편집이 원래 두 점수에 준 변화를 문항별로 빼자 183회가 모두 회복됐다. 이 분석에는 문항별 원점수가 필요하다.

[418~420번 결과](experiments/cale/PIVOT_RIBBON.md) · [개입·복원 화면](experiments/cale/pivot-ribbon.html) · [재현 절차](REPRODUCE.md#restricted-residual-and-vocabulary-readout)

38층의 0·2번 잔차 갈래에서 한 방향만 바꾸면 새 B·D 문항 768회 중 562회가 정답에서 상대 글자로 바뀌었다. 전체 교환에서 이 방향만 복원하면 전환이 0회였다. 예측한 B·D 출력 가중치 성분을 지우면 점수 반응은 8개 조건 모두에서 줄었다. 전환 감소와 정답 회복이 함께 확인된 조건은 B가 정답인 4개였다.

[414~417번 결과](experiments/cale/PIVOT_STRAND.md) · [전환·복원 화면](experiments/cale/pivot-strand.html) · [재현 절차](REPRODUCE.md#residual-streams-and-downstream-clamps)

새 B·D 문항에서 38층 잔차 0번과 2번을 함께 교환하면 768회 중 654회가 정답에서 상대 글자로 바뀌었다. 단독 교환은 각각 1회와 0회였다. 앞선 목록으로 정한 방향 하나를 옮기면 660회가 전환됐다. 전체 교환에서 이 방향만 되돌리면 전환은 0회였다. J·E와 A·C에서 한 방향의 효과는 일부 조건에 한정됐다.

[410~413번 결과](experiments/cale/PIVOT_STENCIL.md) · [조건별 결과 화면](experiments/cale/pivot-stencil.html) · [재현 절차](REPRODUCE.md#convolution-edges-and-recipient-backgrounds)

38층 마지막 위치에서 어텐션 출력을 그대로 두고 잔차만 짝 문항과 바꿨다. B·D 끝 글자 정답은 764/768회에서 56/768회로 줄었다. 첫 글자 정답은 768/768회로 유지됐다. 사후 집계에서 짝 문항의 끝 글자를 고른 횟수는 잔차 교환 698회, 두 직각 대조 각각 0회였다. 합성곱 후 네 위치와 게이트는 5번 헤드의 점수 효과를 여덟 조건에서 상대 기준 안에 재현했다. 잔차의 어떤 성분이 답을 바꾸는지는 남은 질문이다.

[407~409번](experiments/cale/PIVOT_ARROW.md) · [개입 결과 보기](experiments/cale/pivot-arrow.html) · [재현](REPRODUCE.md#scalar-interchange-and-recipient-context)

새 목록 두 세트에서 38층 5번 헤드의 한 방향만 교환해 B·D 전체 헤드 교환 효과의 97.9~102.8%를 재현했다. ±0.05 이내 동등성이나 정답 수 변화는 입증하지 못했다. 게이트를 고정했을 때 61번 위치의 값은 B·D 여덟 조건에서 모두 기여했다. 한 위치만으로 값 전체 효과의 상대 보존 기준을 충족한 경우는 없었다. 별도로 세 글자 쌍과 네 문구에서 헤드 신호에 따른 점수 변화가 나머지 문맥에 의존함을 확인했다.

[403~406번 실험](experiments/cale/PIVOT_HINGE.md) · [문구별 점수와 정답 수](experiments/cale/pivot-hinge.html) · [재현 절차](REPRODUCE.md#graded-lengths-and-learned-weights)

38층 5번 헤드의 J−B와 J−D 신호로 B−D 방향을 예측했다. 406번의 B·D 여덟 조건에서 이 방향을 읽는 가중치를 제거한 효과가 두 직각 대조와 J·E, A·C의 감소량을 넘었다. 이 방향만 남겼을 때 상대 보존 기준은 모두 통과했지만 ±0.05점 이내 동등성은 하나도 입증되지 않았다. 가중치에서 회전한 대조는 실제 출력에서 허용 오차를 넘어 판정을 보류했다. 406번의 B·D 문항에서는 이 헤드의 출력 가중치를 통째로 지워도 원래대로 768회 모두 맞혔다.

[401~402번 실험](experiments/cale/PIVOT_TWIN.md) · [64가지 조합 비교](experiments/cale/pivot-twin.html) · [재현 절차](REPRODUCE.md#six-wording-paths-and-independent-pairs)

두 문구에서 5번 헤드를 짝 목록과 바꿀 때 잃는 글자 간 점수를 비교했다. 192쌍씩 두 실험에서 문구에 따른 차이에 38층 5번 헤드의 값이 가장 크게 기여했다. 독립 문항의 여덟 비교에서 차이 신호의 길이를 옮긴 효과가 방향을 옮긴 효과보다 컸다. 길이만으로 차이 전체의 효과를 재현한다는 검정은 통과하지 못했다. 문구 사이에서 헤드를 옮겨 얻은 단독 정답과 잃은 단독 정답은 각 3회였다.

[399~400번 실험](experiments/cale/PIVOT_LEXEME.md) · [단어와 신호 교체 비교](experiments/cale/pivot-lexeme.html) · [재현 절차](REPRODUCE.md#two-instruction-tokens-and-a-live-rerun)

두 영어 단어를 각각 바꿔 38층 배율 차이의 원인을 추적했다. 새 목록에서 입력 첫 묶음의 한 방향만 옮겨도 그 묶음 전체가 미치는 평균 배율 효과를 ±0.03 안에서 재현했다. 이후 층을 다시 실행하자 J로 끝나는 마지막 글자 문항 768회에서 단독 정답 여부가 바뀐 사례는 없었다.

[397~398번 실험](experiments/cale/PIVOT_VALVE.md) · [교체 실험 화면](experiments/cale/pivot-valve.html) · [재현 절차](REPRODUCE.md#signal-direction-and-learned-injection)

새 192쌍에서 두 신호의 변화 길이를 맞추자 방향 교체에 따른 평균 효과 차이는 ±0.05점 안에 있었다. 별도 192쌍에서 38층 주입 행렬의 두 행을 교환하면 같은 위치에서 읽은 평균 효과의 순위가 뒤집혔다. 대조를 포함한 전체 경로 검정은 `report` 문구에서만 통과했다. 단독 정답률 변화는 두 실험 모두 입증하지 못했다.

[395~396번](experiments/cale/PIVOT_MIXER.md)에서 잔차 값이 정답 점수 변화의 대부분을 전달했다. 별도의 새 192쌍에서 원래 위치끼리 비교하면 네 번째 묶음의 효과가 가장 컸다. 같은 네 번째 위치에 두 번째 묶음의 변화를 넣으면 16개 조건에서 모두 더 크게 작용했다. 단독 정답 변화는 미확인이다. [세 요소 비교](experiments/cale/pivot-mixer.html) · [교차표](experiments/cale/pivot-crossbar.html) · [재현 절차](REPRODUCE.md#direct-residual-and-final-mixer)

[393~394번](experiments/cale/PIVOT_BYPASS.md)에서 241번 곱을 고정하고 네 출력을 따로 교환했다. 새 192쌍에서 38층 어텐션만 이식했을 때 마지막 J의 정답 여유가 0.664~1.117 줄었고 복원하면 0.673~1.273 늘었다. 단독 정답 검정은 통과하지 못했다. [네 출력 비교](experiments/cale/pivot-bypass.html) · [재현 절차](REPRODUCE.md#attention-write-and-two-product-clamps)

**[두 값이 가까워져도 곱은 멀어진 이유](experiments/cale/PIVOT_BILINEAR.md)**　새 192쌍에서 두 표현으로 마지막을 요청하면 두 값이 상대 쪽으로 가면서도 실제 곱은 363/384회 반대로 갔다. 첫 글자 요청에서는 0/384회였다. 원래 게이트가 상향 투영의 변화를 키웠다. 241번 곱만 이식하면 J 점수가 오르고 5번 헤드 전체를 바꾸면 내려갔다. 첫 대조가 각도 기준을 넘었고 안정적인 정답 복원은 확인되지 않았다. [문항별 그림](experiments/cale/pivot-bilinear.html) · [재현 절차](REPRODUCE.md#product-arithmetic-and-independent-prompts)

**[5번 헤드와 두 입력의 반대 효과](experiments/cale/PIVOT_PRISM.md)**　32개 헤드를 비교해 241번의 두 입력 모두에서 5번을 골랐다. 새 192쌍의 기본 지시에서 게이트만 복원하면 J의 점수가 올랐고 두 입력을 함께 복원하면 내려갔다. 5번 교환만으로 단독 정답 여부는 바뀌지 않았다. 다른 표현의 기본 성능이 미달해 전체 재현은 보류했다. [헤드 비교](experiments/cale/pivot-prism.html) · [재현 절차](REPRODUCE.md#head-selection-and-fresh-six-item-lists)

**[38층 어텐션에서 39층 게이트까지](experiments/cale/PIVOT_FERRY.md)**　잔차에 더한 80개 출력에서 38층 어텐션을 골랐다. 새 문항 144쌍에서 39층 241번 게이트만 복원하니 잃었던 J 정답 15개 중 5개가 돌아왔다. 최초 대조가 방향 기준에 실패했다. 같은 문항의 직각 대조 두 개로 점수 경로를 확인했고, 단독 정답의 복원 기준은 통과하지 못했다. [80개 출력 지도](experiments/cale/pivot-port.html) · [34층 비교](experiments/cale/pivot-ferry.html) · [재현](REPRODUCE.md#from-attention-to-the-final-gate)

**[241번 입력과 J의 점수](experiments/cale/PIVOT_QUILL.md)**　새 J·K 목록 192쌍에서 39층의 한 열을 지웠다. 마지막 글자를 묻는 두 표현 모두 J의 정답 여유가 K보다 더 줄었다. 게이트와 상향 투영 값을 따로 교환하면 여유가 반대 방향으로 움직였다. 단독 정답 손실은 재현 기준을 충족하지 못했다. 복원 시 1,152회 모두 원래 상태와 점수가 일치했다. [문항 비교](experiments/cale/pivot-duet.html) · [512개 열](experiments/cale/pivot-quill.html) · [J와 K 검산](REPRODUCE.md#a-prospective-test-of-channel-241) · [가중치 검산](REPRODUCE.md#layer-39-columns-and-restored-coordinates)

**[글자를 읽는 세 좌표](experiments/cale/PIVOT_ATLAS.md)**　네 후보 중 끝 글자를 39층 공유 출력에서 1,536개 모두 읽었다. 세 좌표를 지우면 단독 정답 두 개를 잃었다. 다른 글자의 세 좌표로 바꾼 4,608회 중 그 글자가 단독 1위가 된 경우는 없었다. 별도 방향 주입 시험은 대조군 오차로 판정을 보류했다. 이전 배치 효과는 다른 문항의 전문가별 배정 건수만으로 재현됐다. [배치와 주입](experiments/cale/pivot-atlas.html) · [좌표 교환](experiments/cale/pivot-plane.html) · [주입 검산](REPRODUCE.md#expert-counts-and-transfer-to-new-prompts) · [제거 검산](REPRODUCE.md#unedited-answers-and-three-coordinates)

**[같은 문항과 배치 효과](experiments/cale/PIVOT_RESCUE.md)**　함께 계산하는 문항만 바꿔도 오답 62개 중 48개가 정답이 됐다. 선택 전문가 출력을 복원하자 기록된 점수도 모두 돌아왔다. 별도의 두 묶음에서는 39층 공유 벡터가 섞은 글자의 점수를 높였다. 실제 오답 복원은 독립 표본에서 재현되지 않았다. [문항 비교](experiments/cale/pivot-rescue.html) · [재현 방법](REPRODUCE.md#matched-stems-and-native-errors)

**[전문가 층 안의 경로](experiments/cale/PIVOT_EXPERTS.md)**　다섯 글자 목록에서 공유 전문가의 벡터가 반응하면 섞은 글자의 상대 점수가 0.105와 0.107 올랐다. 전체 증폭은 모든 구간에서 나타나야 한다는 기준을 넘지 못했다. ABCD 구간의 약세는 재현됐고 원래 오답 한 건이 정답으로 바뀌었다. [문항 비교](experiments/cale/pivot-experts.html) · [재현 방법](REPRODUCE.md#which-part-of-the-expert-block)

**[경쟁 글자의 신호가 전달되는 경로](experiments/cale/PIVOT_CARRY.md)**　34층 18·19번 헤드에 경쟁 글자 신호를 섞었다. 후속 출력 11개를 고정해도 상대 점수 변화가 88.8%와 89.1% 남았다. 모든 조건에서 원래 글자가 768/768회 1위였다. [문항 비교](experiments/cale/pivot-rival.html) · [재현 방법](REPRODUCE.md#which-rival-and-which-path)

**[두 헤드의 제거와 교환](experiments/cale/PIVOT_SPLIT.md)**　새 목록에서 두 헤드의 신호를 교환하면 짝 글자의 상대 점수가 올랐다. [두 신호의 평균](experiments/cale/PIVOT_MIDPOINT.md)과 [네 후보의 비교](experiments/cale/PIVOT_QUARTET.md)로 정답 우위의 변화와 어떤 글자가 유리해졌는지를 구분했다. [문항 비교](experiments/cale/pivot-split.html) · [재현 방법](REPRODUCE.md#layer-34-block-removal-and-natural-exchange)

**[34층의 상태 읽기와 네 헤드](experiments/cale/PIVOT_CONDUIT.md)**　네 헤드로 개입에 따른 점수 변화 대부분이 전달됐다. 평상시 해당 출력 열을 제거해도 마지막 글자는 384/384회 정답이었다. [문항 비교](experiments/cale/pivot-conduit.html) · [재현 방법](REPRODUCE.md#layer-34-heads-and-projection-columns)

**[신호 강도와 34층의 전달 시점](experiments/cale/PIVOT_STRIDE.md)**　다섯 층의 신호를 바꾼 상태에서 34층의 즉시 전달이 상대 점수에 영향을 줬다. 여섯 층의 강한 조작은 마지막 글자 답을 359/384회 짝으로 바꾸고 첫 글자 정답을 97/384회 잃었다. [문항 비교](experiments/cale/pivot-stride.html) · [재현 방법](REPRODUCE.md#dose-and-downstream-reads)

**[34층에서 읽는 글자와 바꿔 쓰는 조건](experiments/cale/PIVOT_AXIS.md)**　34층에서 두 후보를 384/384 구별했다. 새 문항에서 34층 단독 전환은 0/384, 여섯 층 합동 전환은 96/384였다. T→B는 0/48이었다. [문항 비교](experiments/cale/pivot-axis.html) · [재현 방법](REPRODUCE.md#calibrated-components-and-layer-34)

**[선택한 글자가 다른 목록으로 전달되는가](experiments/cale/PIVOT_ORDER.md)**　제공 목록의 양끝을 바꾸면 전달된 글자도 바뀌었다. 마지막 글자를 제공할 때 두 수신 지시에서 재현됐다. [문항별 비교](experiments/cale/pivot-order.html) · [재현 방법](REPRODUCE.md#order-and-disjoint-letter-transfer)

**[한 칸 뒤의 상태가 답을 바꾸는 조건](experiments/cale/PIVOT_SPLICE.md)**　한국어 두 문장에서 처음 글자에서 마지막 글자로 전환하는 효과가 두 전달 방식 모두에서 재현됐다. 같은 자리까지 함께 바꿨을 때의 상쇄는 한 문장에서만 확인됐다. 영어와 파이썬은 원본 정확도 기준에 미달했다. [312~317번 비교](experiments/cale/pivot-splice.html) · [재실행](REPRODUCE.md#single-temporal-edges-and-propagation)

**[어느 위치의 변화가 답을 바꾸는가](experiments/cale/PIVOT_STATE.md)**　반대 지시의 V 변화가 한 칸 뒤 상태에 미친 영향만 전달하면 양방향에서 대조보다 정답이 줄고 반대 글자가 늘었다. 마지막 읽기의 국소 변화는 48개 조건 모두 상대 RMS 오차 7.6% 이내에서 예측했다. [306~309번 비교](experiments/cale/pivot-state.html) · [306~311번 재실행](REPRODUCE.md#state-writes-and-filter-coefficients)

**[값 벡터가 선택에 영향을 주는 경로](experiments/cale/PIVOT_VALUE.md)**　오른쪽에서 왼쪽으로 전환을 유도했을 때 선형 어텐션 여섯 층의 앞 상태 갱신이 기여했다. 신호를 한 칸 앞에 옮겨도 전환이 나타났다. 가중치의 두 후보 방향을 각각 제거한 손실은 대조를 넘어 재현되지 않았다. [문항별 보기](experiments/cale/pivot-value.html) · [재현](REPRODUCE.md#value-routing-and-projection-edits)

**[마지막 토큰이 방향을 읽는 위치와 연산](experiments/cale/PIVOT_ROUTE.md)**　6개 표본에서 오른쪽→왼쪽 전환에 32~39층이 끝에서 세 번째 위치를 읽는 경로가 기여했다. 선형 어텐션과 값 벡터의 효과는 별도 표본에서 재현됐다. 두 효과의 교집합과 원본에서의 필수성은 미확인이다. [문항별 비교](experiments/cale/pivot-route.html) · [재현](REPRODUCE.md#sender-identity-and-late-readers)

**[마지막 토큰이 방향을 읽는 경로](experiments/cale/PIVOT_READS.md)**　두 줄바꿈 위치를 바꾼 뒤 마지막 토큰이 28층부터 앞 위치를 다시 읽게 하면 오른쪽에서 왼쪽으로의 전환 효과가 재현됐다. 27층까지 마지막 위치에 도착한 변화만 남기면 기준에 미달했다. [문항별 차단과 복원 비교](experiments/cale/pivot-reads.html) · [재현](REPRODUCE.md#final-token-reads-and-repairs)

**[두 경계에서 읽은 방향 정보](experiments/cale/PIVOT_SLOTS.md)**　앞에서 방향을 바꾼 조건에서 24층 3번 헤드의 `assistant` 뒤 자리가 오른쪽에서 왼쪽으로의 전환에 기여했다. 원본에서 제거한 손상은 대조를 통과하지 못했다. 구분 문자를 바꾸자 원본부터 기준에 미달하는 서식이 나왔다. [문항별 비교](experiments/cale/pivot-slots.html) · [재현](REPRODUCE.md#two-boundaries-and-delimiter-order)

**[두 경로와 방향 신호](experiments/cale/PIVOT_BRANCHES.md)**　앞에서 방향을 교환했을 때 24층 3번 헤드의 두 줄바꿈 위치가 오른쪽 선택을 왼쪽으로 바꾸는 데 기여했다. 두 문장에서 재현됐지만 가중치 406열만 제거한 효과는 대조를 넘지 못했다. [재현 절차](REPRODUCE.md#overlapping-routes-and-a-fixed-signal)

**[방향이 바뀌는 시점과 헤드](experiments/cale/PIVOT_TIMING.md)**　한국어 네 글자 목록에서 오른쪽 선택을 왼쪽으로 바꿀 때, 앞에서 전달된 신호가 있는 조건에서 16개 헤드를 통한 효과가 재현됐다. 반대 방향과 모든 문항에 같은 규칙을 적용할 수는 없었다. [재현 방법](REPRODUCE.md#timing-and-single-head-tests)

**[방향 정보가 도착하는 위치](experiments/cale/PIVOT_FACTOR.md)**　새 192개 목록에서 27층까지 방향 정보가 전달되는 현상을 재현했다. 목록 뒤 일곱 위치의 우위는 두 번째 표본의 왼쪽→오른쪽에서 기준을 통과하지 못했다. [재현 방법](REPRODUCE.md#receiver-factorial)

**[방향 신호와 읽기 경로](experiments/cale/PIVOT_PATH.md)**　새 목록에서 15층의 방향을 바꾼 효과가 27층 뒤까지 남았다. 방향값을 지정했을 때 한 표본의 공동 성공률 하한은 48.96%로 기준에 미달했다. [문항별 결과](experiments/cale/pivot.html) · [검증 방법](REPRODUCE.md#directional-reads-and-a-scalar-intervention)

**[목록의 왼쪽과 오른쪽을 고르는 신호](experiments/cale/PIVOT.md)**　15층에서 첫 글자 앞 여덟 위치를 교환하자 한국어 목록 두 표본에서 선택이 양방향으로 바뀌었다. 16~19층의 어텐션 출력만 전달하는 조건은 실패했다. 같은 목록을 다시 검사한 27층 결과는 탐색이다. [가중치 교환](experiments/cale/CROSSING.md) · [후보 네 개와 열 과목 검사](experiments/cale/SHELF.md)

**[글자 신호를 읽는 위치](experiments/cale/LOCUS.md)**　독립 표본 두 개에서 첫째 괄호의 값만 교체하자 공동 성공이 89→1개, 85→3개로 줄었다. 이 위치만 원복해서는 원래 선호가 완전히 돌아오지 않았다. 가중치 교환 시험은 기존 문항에서 따로 수행했다. [문항별 그림](experiments/cale/locus.html) · [재현](REPRODUCE.md#causal-tests-of-value-weights-and-positions).

**[첫 괄호의 읽기 경로와 값 투영 가중치](experiments/cale/KEYPATH.md)**　새 표본 두 개에서 31층 키를 마지막으로 되돌리자 원래 글자를 고른 문항이 78개에서 89개와 88개로 늘었다. 가중치 시험은 기존 문항을 재사용했다. [문항별 그림](experiments/cale/keypath.html) · [재현](REPRODUCE.md#conditional-routes-and-the-contribution-of-keys).

**[첫 괄호의 글자를 옮기는 세 층과 어텐션의 값](experiments/cale/TRIO.md)**　새 표본에서 네 가지 전달·복원 조건을 동시에 만족한 문항은 85/96개와 78/96개다. 25층과의 선택 수 비교와 값 단독 보존 기준은 통과하지 못했다. 헤드 분석은 보류했고 후속 비교는 같은 문항을 재사용했다. [문항별 그림](experiments/cale/trio.html) · [재현](REPRODUCE.md#three-layers-and-projected-values).

**[27층과 31층의 공동 작동](experiments/cale/DUET.md)**　두 층만 열자 새 글자를 고른 문항이 두 표본에서 각각 85/96개였다. 함께 막아도 37개와 32개가 남았다. 두 층이 서로 대신한다는 사전 기준은 통과하지 못했다. 키·값과 추가 차단은 기존 문항을 재사용한 탐색이다. [문항별 그림](experiments/cale/duet.html) · [재현](REPRODUCE.md#joint-crossings-and-attention-projections).

**[첫 괄호의 잔차와 이후 위치로의 전달](experiments/cale/LIMB.md)**　두 글자 상태를 교환한 뒤 24층의 첫 괄호에서 입력 잔차만 바꾸면 새 글자를 92/96개와 94/96개가 골랐다. 같은 문항에서 전환·전달·차단을 모두 만족한 수는 77개와 82개다. 첫째 보기가 정답인 고정 문형에서 확인했다. [32개 조합과 문항별 점수](experiments/cale/limb.html) · [재현](REPRODUCE.md#five-factors-and-later-attention)

**[첫 글자 변화량의 재사용과 합성](experiments/cale/ATLAS.md)**　두 글자 위치를 교환한 뒤 첫 괄호에 고정 벡터를 더하자 독립 표본 93/96개가 새 답을 골랐다. A 기준 벡터로 합성하면 해당 부분집합에서 48/48개였다. 차단과 유지까지 모두 맞은 경우는 각 84/96개와 40/48개였다. 둘째 보기에서는 효과가 달랐다. [문항별 비교](experiments/cale/atlas.html) · [재현](REPRODUCE.md#frozen-first-letter-vectors)

**[다른 질문에서 가져온 글자 정보](experiments/cale/BANK.md)**　두 글자 위치를 바꾼 뒤 제공 문장의 첫 괄호에서 측정한 변화를 더했다. 제공 문장의 정답과 첫 글자는 서로 반대였다. 독립 표본 96쌍에서 더하면 90개, 빼면 1개가 새 답을 선택했다. 차단과 유지까지 네 조건을 모두 만족한 경우는 88개다. [문항별 비교](experiments/cale/bank.html) · [재현](REPRODUCE.md#fixed-expert-grid-and-cross-list-transfer)

**[첫째 닫는 괄호의 경로](experiments/cale/HINGE.md)**　앞 두 글자가 오름차순이고 첫째 보기가 정답인 독립 표본 96개에서 23층 글자만 옮기면 단독 실행 4개, 첫째 괄호까지 옮기면 92개가 새 답을 골랐다. 24층 차단·유지까지 모두 맞은 문항은 단독 86개, 전문가 분리 89개다. 둘째 보기는 다르게 작동했다. [문항별 비교](experiments/cale/hinge.html) · [재현](REPRODUCE.md#single-recipient-bracket-tests)

**[같은 질문의 답이 바뀌는 이유](experiments/cale/DRIFT.md)**　함께 계산하는 일곱 문장을 바꿨다. 다른 문장 대신 각 전문가에 같은 수의 0행을 채우면 기존 목록 768회 모두에서 상대편의 40개 층과 최종 점수가 재현됐다. 0층 출력만 옮겨 네 점수를 재현한 경우는 없었다. [문항별 보기](experiments/cale/drift.html) · [새 목록 192개의 검산](experiments/cale/loads-audit.json) · [재현 방법](REPRODUCE.md#routing-count-replay)

**[어느 쪽 괄호의 상태가 영향을 줬는가](experiments/cale/SPACING.md)**　215번의 첫 보기 오름차순 192쌍에서 글자 두 곳만 옮기면 2쌍이 새 답을 골랐다. 첫째 닫는 괄호를 더하면 187쌍, 둘째 닫는 괄호를 더하면 3쌍이었다. 24층에서 두 괄호를 함께 검증한 경로는 원문에서 통과했고 95토큰 네 조건 평균에서는 통과하지 못했다. [문항과 반례](experiments/cale/single.html) · [재현](REPRODUCE.md#matched-token-boundaries)

**[글자 바로 뒤의 상태가 답을 바꾸는가](experiments/cale/SPAN.md)**　211번 첫 보기 AB 384쌍에서 글자만 옮기면 21쌍, 닫는 괄호도 옮기면 311쌍이 B였다. 글자에 괄호·공백을 더했을 때 A에서 B로 바뀐 288쌍 중 280쌍은 24층 차단과 유지에서 모두 예측이 맞았다. 둘째 보기에서는 다른 위치의 영향이 컸다. [문항별 보기](experiments/cale/span.html) · [재현 방법](REPRODUCE.md#token-positions-after-the-labels)

**[질문과 글자를 교차한 결과](experiments/cale/RECOMBINE.md)**　209번의 3,072건 중 2,296건에서 새 글자를 원래 질문에 적용했고, 4건은 출처의 답을 골랐다. 첫 번째 보기의 방향 편향은 재현됐다. 두 부분이 함께 필요하다는 별도 검정은 하한이 90%에 미달했다. [문항별 비교](experiments/cale/recombine.html)와 [숫자 위치 분리](experiments/cale/split-context.html)에서 반례를 확인할 수 있다.

**[가중치에서 답까지](experiments/cale/LEXICAL.md)**　209번에서 일반 토큰 표를 교환하면 3,053/3,072건이 새 글자를 골랐다. 23층 두 위치의 차단과 유지가 동시에 맞은 경우는 예상대로 바뀐 3,037건 중 1,516건이었다. 앞쪽과 뒤쪽의 차이가 컸고, 별도 검정의 선택 패턴은 방향 대조를 넘지 못했다.

**[24층에서 선택을 전달한 값](experiments/cale/WRITE24.md)**　207번 3,072건 중 2,257건에서 어텐션과 전문가 출력의 네 조합 모두 선택이 입력 잔차를 따랐다. 양 끝 조건만 보면 놓치는 반례도 26건이었다. [여덟 조합 비교](experiments/cale/write24.html) · [재현](REPRODUCE.md#layer-24-additions)

**[206·207번 결과](experiments/cale/MATCH.md)** 207번의 원본 정답 3,046건 중 2,318건이 23층 두 글자 이식으로 바뀌었고 그중 2,314건이 24층 차단으로 돌아왔다. 정답을 유지하는 대조에서도 1,849건이 바뀌어 완성된 답을 저장한다는 해석은 보류한다. [문항별 보기](experiments/cale/match.html)

[WSP 가속 근거 검토](experiments/cale/WSP_REVIEW.md) · [미로의 편집·복원 검증](experiments/cale/LOOPED_WSP.md) · [Git 버전 확인](REPRODUCE.md#git-provenance)

**[선택이 바뀌는 위치와 전달 경로](experiments/cale/RESEARCH_PLAN.md)** 205번에서 후보 글자 두 곳을 복구하자 뒤바뀐 240쌍 중 218쌍이 원래 선택으로 돌아왔다. 후보 배치를 유지하면 효과가 작아진다. [검산 방법](REPRODUCE.md#paired-choices) · [206·207번 사전 계획](experiments/cale/match_plan.py)

**[질문과 글자를 교차하는 실험](REPRODUCE.md#question-crossover)** 208·209번은 원래 답이 A이고 출처의 답이 D일 때, 원래 질문에 새 글자를 적용한 B를 고르는지 확인한다. 206번 관찰 후 207번 계산 중에 정한 예측이다. [설계](experiments/cale/recombine_plan.py) · [판정 코드](experiments/cale/recombine_report.py) [208·209번 원본](experiments/cale/recombine-native.json)은 각각 3,048/3,072건과 3,056/3,072건을 맞혀 두 묶음 모두 개입 전 기준을 넘었다.

[English](README.md) · [실험별 결과와 한계](RESULTS.md) · [GPU 재현 방법](REPRODUCE.md)

**연습 문제를 바꾸면 모델이 잘 푸는 과목도 달라질까?** Qwen4-35B-A3B에 계산과 수도 문제를 각각 5개씩 풀게 하고, 그때 활성화된 전문가 내부 채널을 골랐다. 학습을 추가로 진행하지 않았다. 시험에는 별도 문제를 과목당 20개씩 썼다.

| 끈 채널 | 남길 채널을 고른 기준 | 계산 | 수도 | 내용 합계 | 엄격 합계 |
|---|---|---:|---:|---:|---:|
| 0% | 원본 | 20 | 20 | 40 | 39 |
| 65% | 계산 A | 18 | 2 | 20 | 10 |
| 65% | 수도 A | 0 | 19 | 19 | 19 |
| 65% | 혼합 | 20 | 18 | 38 | 35 |
| 55% | 혼합 | 20 | 20 | 40 | 32 |

전문가마다 남긴 채널 수를 고정하면 내부에서 무작위로 골라도 과목별 차이가 반복됐다. 65% 계산 A에서 수도 16문항은 답변이 끝나지 않았다. 그중 10문항은 선택지를 섞어도 두 차례 모두 맞혔다. 자유응답 실패만으로 해당 지식을 잊었다고 볼 수 없다.

55% 혼합에서 엄격 채점으로 놓친 8개는 숫자에 굵은 글씨 표시가 붙은 답이었다. 생성 토큰은 원본보다 약 84% 늘었다. 채널을 가린 실험만으로는 모델 파일 크기나 처리 속도의 개선을 판단할 수 없다.

## 다섯 번째 실험 · 실제 가중치 압축

55% 혼합 마스크로 선택한 채널 2,359,296개만 저장해 다시 불러왔다. 전문가 가중치는 인덱스 포함 60.00GiB에서 27.01GiB로 줄었다. 38.15GiB 조회 테이블 등 나머지 텐서를 포함한 전체 용량은 105.84GiB에서 72.85GiB로 31.17% 줄었다.

| 압축본 계산 방식 | 내용 정답 | 엄격 정답 | 기존과 동일한 최종 문장 | 두 묶음 소요 시간 |
|---|---:|---:|---:|---:|
| 기존 순서 유지 | 40/40 | 32/40 | 40/40 | 149.49초 |
| 남긴 채널 직접 계산 | 40/40 | 32/40 | 8/40 | 84.85초 |

같은 GPU 3장에서 차례로 한 번씩 측정했다. 직접 계산은 엄격 채점에서 맞힌 두 문제가 바뀌었고 생성 길이도 달랐다. 조회 테이블은 CPU에 뒀다. 이 측정만으로 일반적인 속도 개선이나 소비자용 GPU에서의 실행 가능성을 단정할 수 없다.

[압축과 실행 방법](PACKED.md) · [검산 통계](evidence/physical-audit.json)

## 직접 검산하기

[16단계 재현 실험](REPLICATION.md)에서는 새 1,000문항에서 무작위 회로 30개가 평균 66.11%, 원본이 73.7%를 기록했다. 이전 시험에서 74.5%였던 시드 702도 이번에는 69.0%였다.

[9~15단계 결과](LIBRARY.md)에서는 영어 4지선다 1,000문항으로 공통 회로, 질문별 전환, 혼합 정밀도, 이식과 독립 실행을 점검했다. 원본은 747개, 최종 독립 실행본은 710개를 맞혔다. 원본 대비 2%p 이내로 성능을 유지한다는 기준은 통과하지 못했다. 새 마스크 18개와 문항별 선택을 공개했다.

[5~8단계 결과](WSP.md)에는 가중치 편집과 생성 설정 비교, 숫자 정렬 회로 추출, 세 마스크 자동 조합과 별도 검증 결과가 있다.

Python 3.12에서 저장소 루트 기준으로 실행한다.

```sh
cd labs/circuit_library
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m experiments.cale.verify_public
python -m experiments.cale.wsp_library evidence
python -m experiments.cale.lab_verify evidence
python -m experiments.cale.replication_report evidence
python -m pytest -q tests
```

[문항별 성적](evidence/cross-items.csv) 3,160행과 [마스크 78개](evidence/qwen4-cross-masks.zip)를 CPU에서 검산한다. 7,000회는 40문항을 여러 조건과 보기 순서로 반복한 횟수다. [검증 통계](evidence/cross-audit.json)에 원본 실험의 해시와 채점 집계가 들어 있다. 모델 가중치는 별도로 받아야 한다.

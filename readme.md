# Spiceworks IT 데이터 분석 및 티켓 자동 분류 시스템 구축

## 1. 프로젝트 개요 및 목적

### 1.1 프로젝트 배경

IT 헬프데스크 또는 internal infra 팀에 매일 다양한 기술 지원 요청(티켓)이 접수된다. 이러한 티켓을 적절한 담당자에게 신속하게 배정하는 것은 업무 효율성에 직접적인 영향을 미친다. 그러나 현재 많은 조직에서는 해당 팀 전체에 알림이 가거나, 수동으로 티켓을 확인하고 배정하는 방식으로 운영되고 있다.

- **분류 지연**: 수동 검토로 인한 초기 대응 시간 증가
- **오배정**: 담당자 전문 분야와 맞지 않는 티켓 배정


### 1.2 프로젝트 목적

본 프로젝트는 **자연어 처리(NLP) 기반 IT 티켓 자동 분류 시스템**을 구축하여, IT 운영의 효율성을 높이는 것을 목표로 한다.

**핵심 목표:**
1. **카테고리 자동 분류**: DeBERTa 모델을 활용하여 IT 티켓을 7개 주요 카테고리(Network, Programming-Development, Security, Storage-SAN, Virtualization, Hardware-Infrastructure, Software-Applications)로 자동 분류
2. **태그 예측**: Multi-Label Classification으로 기술 태그를 자동 추천하여 세부 기술 영역 파악
3. **티켓 라우팅 시스템**: 분류 결과를 기반으로 적합한 담당자에게 자동 배정하는 파이프라인 구축

### 1.3 프로젝트 주요 내용

| 단계 | 내용 | 산출물 |
|:---|:---|:---|
| **1. 데이터 수집** | Spiceworks Community 크롤링 | 약 6.5만건 IT 헬프데스크 게시글 |
| **2. 데이터 전처리** | 중복 제거, 교차 카테고리 정리 | 정제된 학습 데이터셋 |
| **3. 탐색적 데이터 분석** | 카테고리별 특성, 태그 분포 분석 | EDA 시각화 자료 |
| **4. 카테고리 분류 모델** | DeBERTa Fine-tuning (5-Class) | 87.44% Accuracy |
| **5. 태그 분류 모델** | DeBERTa Multi-Label (84 Tags) | 61.19% F1 Micro |
| **6. 티켓 라우팅 시스템** | 2단계 파이프라인 + 규칙 기반 라우터 | 담당자 자동 배정 시스템 |

### 1.4 기술 스택

- **언어**: Python 3.x
- **크롤링**: Selenium
- **데이터 분석**: Pandas, NumPy
- **시각화**: Matplotlib, Seaborn, WordCloud
- **모델링**: Hugging Face Transformers, PyTorch
- **사전학습 모델**: `microsoft/deberta-v3-base`

---

## 2. 데이터 크롤링

### 2.1 수집 방법
Spiceworks Community의 IT 관련 게시글을 **Selenium**을 활용하여 수집했다.

- **대상 사이트**: [Spiceworks Community](https://community.spiceworks.com/)
- **수집 카테고리**: Hardware-Infrastructure, Network, Programming-Development, Security, Software-Applications, Storage-SAN, Virtualization (총 7개)
- **수집량**: 약 **6.7만 건** (카테고리당 약 10,000건 목표)

**수집 프로세스**:
1. **Step 1**: 게시글 목록 페이지에서 URL 수집 (무한 스크롤 처리)
2. **Step 2**: 각 게시글 상세 페이지 방문하여 본문/태그/조회수/해결여부 등 추출
3. 링크 하나씩 시간을 두고 방문하여 추출했기 때문에 총 3일정도 소요 되었다.

### 2.2 수집된 Raw 데이터 예시

| Date_Created | Views | Replies | Category | Title | Tags | Issue | Solution |
|--------------|-------|---------|----------|-------|------|-------|----------|
| Nov 27, 2025 | 1.9k | 37 | Hardware-Infrastructure | Mini PC recommendation for 24/7 bots | general-hardware, question, server-hardware | My bots have to run 24/7... | Unsolved |
| Nov 26, 2025 | 486 | 4 | Hardware-Infrastructure | DNS issues with smart tv | dns, samsung-products, general-networking | I've got a 2019 Samsung Q60r... | Unsolved |

### 2.3 핵심 크롤링 코드

```python
# Step 1: URL 수집 (무한 스크롤)
while total_collected_count < target_count:
    rows = driver.find_elements(By.CSS_SELECTOR, "tr.topic-list-item")
    for row in rows:
        link_elem = row.find_element(By.CSS_SELECTOR, "a.title")
        url = link_elem.get_attribute("href")
        if url not in seen_urls:
            seen_urls.add(url)
    driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")

# Step 2: 상세 페이지 데이터 추출
driver.get(link)
question = driver.find_element(By.CSS_SELECTOR, "#post_1 .cooked").text
tags = driver.find_elements(By.CSS_SELECTOR, ".discourse-tag")
solution = driver.find_element(By.CSS_SELECTOR, ".accepted-answer .cooked").text
```

---

## 3. 데이터 전처리 

### 3.1 교차 카테고리 (중복) 현황
- **Hardware-Infrastructure + Network**: 4,124개
- **Hardware-Infrastructure + Storage-SAN**: 987개
- **Software-Applications + Virtualization**: 573개

* **카테고리 간 경계를 명확히 하기 위해, 포괄적 범위(Infrastructure)의 중복은 구체적인 주제로 이관하고 모호한 교차 데이터는 제거함.**

### 3.2 전체 데이터 처리 개요
| 구분 | 개수 |
| :--- | :--- |
| **제거 전 데이터** | 65,545개 |
| **제거된 데이터** | 6,257개 |
| **제거 후 데이터** | **59,288개** |

### 3.3 카테고리별 상세 비교표
| Category | 제거 전 | 제거 후 | 제거된 수 | 제거율(%) |
| :--- | ---: | ---: | ---: | ---: |
| **Hardware-Infrastructure** | 8,489 | 3,378 | 5,111 | **60.21** |
| **Network** | 10,019 | 10,019 | 0 | 0.00 |
| **Programming-Development** | 10,020 | 10,020 | 0 | 0.00 |
| **Security** | 10,019 | 10,019 | 0 | 0.00 |
| **Software-Applications** | 10,048 | 9,475 | 573 | 5.70 |
| **Storage-SAN** | 6,930 | 6,930 | 0 | 0.00 |
| **Virtualization** | 10,020 | 9,447 | 573 | 5.72 |

## 3.4 불필요한 컬럼 제거
- 제거된 컬럼:  'Has_Code','Views'(views_cleaned 와 중복됨)

## 4. 탐색적 데이터 분석 (EDA)

> 전처리 완료된 **59,288건**의 데이터를 기반으로 IT 헬프데스크 커뮤니티의 특성을 분석했다.

### 4.1 카테고리별 데이터 현황

각 카테고리별 게시글 특성을 분석한 결과, 카테고리마다 뚜렷한 차이가 발견되었다.

| 카테고리 | 게시글 수 | 평균 조회수 | 평균 답변수 | 평균 이슈 길이 | 코드 포함률 |
|:---|---:|---:|---:|---:|---:|
| **Programming-Development** | 10,020 | 799.0 | 5.2 | 1,179자 | **13.5%** |
| **Network** | 10,019 | 745.8 | 7.0 | 881자 | 0.5% |
| **Security** | 10,019 | 444.3 | 7.6 | **1,321자** | 0.5% |
| **Software-Applications** | 9,475 | **994.4** | 5.6 | 847자 | 1.0% |
| **Virtualization** | 9,447 | 680.7 | **8.4** | 863자 | 0.3% |
| **Storage-SAN** | 6,930 | 506.0 | 7.9 | 932자 | 0.6% |
| **Hardware-Infrastructure** | 3,378 | 911.4 | 6.9 | 730자 | 0.1% |

**주요 발견사항:**
- **Software-Applications**: 평균 조회수(994.4)가 가장 높고 2016년부터 가장 오래된 데이터 보유
- **Virtualization**: 평균 답변수(8.4)가 가장 높아 커뮤니티 참여도가 활발함
- **Security**: 평균 이슈 길이(1,321자)가 가장 길어 복잡한 문제가 많음
- **Programming-Development**: 코드 포함률(13.5%)이 압도적으로 높아 기술적 질문 비중이 큼
- **Hardware-Infrastructure**: 전처리 과정에서 중복 제거로 데이터가 가장 적음 (3,378건)

---

### 4.2 연도별·카테고리별 포스팅 추이

각 카테고리의 데이터 수집 시작 시점이 달라 그래프 시작점이 상이하다.

![연도별 포스팅 추이](output/eda/01_monthly_posts_by_category.png)

**분석 결과:**
- 대부분의 카테고리에서 월평균 포스팅 수가 감소하는 경향을 보임
- **Programming-Development**와 **Network**는 비교적 늦은 2020년부터 데이터 수집 시작


---

### 4.3 요약 통계

| 지표 | 값 |
|:---|---:|
| **총 게시글 수** | 59,288건 |
| **카테고리 수** | 7개 |
| **고유 태그 수** | 402개 |
| **평균 조회수** | 714.6회 |
| **평균 답변수** | 6.9개 |

---

### 4.4 상위 20개 태그 분석

![상위 20개 태그](output/eda/02_top20_tags.png)

| 순위 | 태그 | 빈도 | 순위 | 태그 | 빈도 |
|:---:|:---|---:|:---:|:---|---:|
| 1 | question | 182,922 | 11 | general-saas-cloud-computing | 13,192 |
| 2 | discussion | 181,917 | 12 | active-directory-gpo | 13,178 |
| 3 | general-windows | 49,115 | 13 | data-storage | 12,945 |
| 4 | general-networking | 44,833 | 14 | microsoft-office-365 | 10,243 |
| 5 | **powershell** | **31,973** | 15 | team-collaboration | 10,130 |
| 6 | virtualization | 26,122 | 16 | cisco | 8,147 |
| 7 | vmware | 25,771 | 17 | microsoft-exchange | 7,990 |
| 8 | windows-server | 22,555 | 18 | wireless | 6,364 |
| 9 | general-it-security | 21,668 | 19 | dns | 6,077 |
| 10 | data-backup | 15,010 | 20 | firewalls | 6,038 |

**주요 인사이트:**
- **question**과 **discussion**이 압도적으로 많아 커뮤니티의 질문/토론 중심 특성 확인
- 기술 태그 중 **powershell**(31,973건)이 가장 인기 → IT 자동화/스크립팅 수요 높음
- **VMware**, **Windows Server**, **Active Directory** 등 Microsoft/VMware 생태계 질문 다수
- **cisco**, **dns**, **firewalls** 등 네트워크 인프라 관련 태그도 상위권

---

### 4.5 카테고리별 태그 분포 및 워드클라우드

각 카테고리별로 어떤 태그가 주로 사용되는지 분석했다. 왼쪽은 상위 태그 분포, 오른쪽은 본문 텍스트 기반 워드클라우드이다.

<table>
  <tr>
    <th>태그 분포</th>
    <th>워드클라우드</th>
  </tr>
  <tr>
    <td colspan="2"><strong>Hardware-Infrastructure</strong> - 서버, 프린터, PC 등 물리적 하드웨어 관련 이슈</td>
  </tr>
  <tr>
    <td><img src="output/eda/tags_hardware_infrastructure.png" width="400"/></td>
    <td><img src="output/eda/wordcloud_hardware_infrastructure.png" width="400"/></td>
  </tr>
  <tr>
    <td colspan="2"><strong>Network</strong> - Cisco, DNS, VPN, 무선 네트워크 등 네트워킹 이슈</td>
  </tr>
  <tr>
    <td><img src="output/eda/tags_network.png" width="400"/></td>
    <td><img src="output/eda/wordcloud_network.png" width="400"/></td>
  </tr>
  <tr>
    <td colspan="2"><strong>Programming-Development</strong> - PowerShell, Python, 스크립팅 및 자동화</td>
  </tr>
  <tr>
    <td><img src="output/eda/tags_programming_development.png" width="400"/></td>
    <td><img src="output/eda/wordcloud_programming_development.png" width="400"/></td>
  </tr>
  <tr>
    <td colspan="2"><strong>Security</strong> - 방화벽, 보안 정책, 위협 대응 관련 이슈</td>
  </tr>
  <tr>
    <td><img src="output/eda/tags_security.png" width="400"/></td>
    <td><img src="output/eda/wordcloud_security.png" width="400"/></td>
  </tr>
  <tr>
    <td colspan="2"><strong>Software-Applications</strong> - Office 365, Exchange 등 엔터프라이즈 소프트웨어</td>
  </tr>
  <tr>
    <td><img src="output/eda/tags_software_applications.png" width="400"/></td>
    <td><img src="output/eda/wordcloud_software_applications.png" width="400"/></td>
  </tr>
  <tr>
    <td colspan="2"><strong>Storage-SAN</strong> - 백업, 스토리지 솔루션, SAN 구성</td>
  </tr>
  <tr>
    <td><img src="output/eda/tags_storage_san.png" width="400"/></td>
    <td><img src="output/eda/wordcloud_storage_san.png" width="400"/></td>
  </tr>
  <tr>
    <td colspan="2"><strong>Virtualization</strong> - VMware, Hyper-V 등 가상화 기술</td>
  </tr>
  <tr>
    <td><img src="output/eda/tags_virtualization.png" width="400"/></td>
    <td><img src="output/eda/wordcloud_virtualization.png" width="400"/></td>
  </tr>
</table>

---

### 4.6 주요 기술 태그 연도별 추이

IT 핵심 기술 태그들의 연도별 언급 빈도 변화를 분석했다.

![기술 태그 연도별 추이](output/eda/05_tech_tags_yearly_trend.png)

**분석 결과:**
- **powershell**: 2020년 이후 지속적으로 가장 높은 언급 빈도 유지 → IT 자동화 수요 증가
- **vmware**: 2020~2022년 피크 후 다소 감소 추세
- **azure**: 2022년 이후 급격한 상승 → 클라우드 전환 가속화
- **python**: 꾸준한 상승세 → 데이터 분석 및 자동화 스크립팅 수요

---

### 4.7 기술 태그 히트맵

연도별 주요 기술 태그의 상대적 인기도를 히트맵으로 시각화했다.

![기술 태그 히트맵](output/eda/06_tech_tags_heatmap.png)

**인사이트:**
- 색상이 진할수록 해당 연도/태그 조합의 빈도가 높음
- **2020~2024년** 구간에서 대부분의 기술 태그 활동이 집중
- **VMware**, **PowerShell**, **Windows Server**가 전 기간에 걸쳐 높은 빈도 유지

---

## 5. 모델링

### 5.1 모델 개요

IT 헬프데스크 게시글의 **카테고리 자동 분류**를 위해 **DeBERTa-v3-base** 사전학습 모델을 Fine-tuning했다.

| 항목 | 설정값 |
|:---|:---|
| **모델** | `microsoft/deberta-v3-base` |
| **학습 데이터** | 8,000건 (Stratified Sampling) |
| **테스트 데이터** | 51,281건 |
| **Epochs** | 6 |
| **Batch Size** | 16 |
| **Learning Rate** | 1e-5 |
| **Max Sequence Length** | 128 |
| **저장 정책** | Best Accuracy 기준 |

---

### 5.2 7개 카테고리 전체 학습 결과

전처리된 7개 카테고리 전체를 대상으로 모델을 학습한 결과:

**학습 그래프**
![](output/training_graph_7.png)

**테스트 성능 (51,281건):**

| 카테고리 | Precision | Recall | F1-Score | Support |
|:---|:---:|:---:|:---:|---:|
| Hardware-Infrastructure | 0.63 | 0.61 | **0.62** | 2,921 |
| Network | 0.75 | 0.80 | 0.78 | 8,666 |
| Programming-Development | 0.87 | 0.88 | **0.87** | 8,668 |
| Security | 0.80 | 0.80 | 0.80 | 8,666 |
| Software-Applications | 0.73 | 0.63 | **0.68** | 8,193 |
| Storage-SAN | 0.76 | 0.76 | 0.76 | 5,995 |
| Virtualization | 0.85 | 0.90 | **0.88** | 8,172 |
| **Overall Accuracy** | | | **0.79** | 51,281 |


![Confusion Matrix](output/inference/confusion_matrix_colored.png)

![F1 Score](output/inference/f1_score_bar_colored.png)

---

### 5.3 문제점 분석: Hardware-Infrastructure & Software-Applications

분류 성능 분석 결과, **Hardware-Infrastructure**와 **Software-Applications** 두 카테고리에서 뚜렷한 문제가 확인되었다.

#### 문제 1: 낮은 F1-Score
- **Hardware-Infrastructure** (F1: 0.62) — 전체 카테고리 중 최저
- **Software-Applications** (F1: 0.68) — 두 번째로 낮음

#### 문제 2: 높은 오분류율 (Confusion Matrix 분석)

| 실제 카테고리 | 주요 오분류 대상 | 오분류 건수 |
|:---|:---|---:|
| **Hardware-Infrastructure** | Network | 412건 |
| | Storage-SAN | 268건 |
| | Software-Applications | 166건 |
| **Software-Applications** | Programming-Development | 666건 |
| | Network | 597건 |
| | Security | 549건 |

#### 문제 3: 카테고리 정의의 모호성

> **Hardware-Infrastructure**와 **Software-Applications**는 카테고리 정의 자체가 너무 포괄적이다.

- **Hardware-Infrastructure**: 서버, PC, 프린터, 네트워크 장비 등 **모든 물리적 장치**를 포함
  - 네트워크 장비 문제 → Network와 중복
  - 스토리지 하드웨어 문제 → Storage-SAN과 중복
  
- **Software-Applications**: Office 365, Exchange부터 일반 앱까지 **모든 소프트웨어**를 포함
  - 스크립팅 관련 → Programming-Development와 중복
  - 보안 소프트웨어 → Security와 중복

**결론**: 이 두 카테고리는 다른 구체적인 카테고리들과 경계가 불분명하여 모델이 명확한 패턴을 학습하기 어렵다.

---

### 5.4 개선안: 5개 카테고리 학습

위 분석을 바탕으로, **Hardware-Infrastructure**와 **Software-Applications**를 **제외**하고 명확한 경계를 가진 5개 카테고리로 재학습을 진행했다.

**필터링 결과:**

| 구분 | 값 |
|:---|---:|
| **제외 전 데이터** | 59,281건 |
| **제외 카테고리** | Hardware-Infrastructure, Software-Applications |
| **제외 후 데이터** | 46,433건 |
| **학습 데이터** | 8,000건 (Stratified) |


> ![](output/training_log_graph_5.png)

**테스트 성능 (38,433건):**

| 카테고리 | Precision | Recall | F1-Score | Support |
|:---|:---:|:---:|:---:|---:|
| Network | 0.83 | 0.86 | 0.85 | 8,292 |
| Programming-Development | 0.92 | 0.93 | **0.93** | 8,294 |
| Security | 0.87 | 0.83 | 0.85 | 8,292 |
| Storage-SAN | 0.86 | 0.81 | 0.83 | 5,736 |
| Virtualization | 0.90 | 0.93 | **0.92** | 7,819 |
| **Overall Accuracy** | | | **0.88** | 38,433 |
| **Macro Avg** | 0.88 | 0.87 | 0.87 | 38,433 |
| **Weighted Avg** | 0.88 | 0.88 | 0.88 | 38,433 |

**Confusion Matrix (5개 카테고리):**

|  | Network | Programming | Security | Storage-SAN | Virtualization |
|:---|---:|---:|---:|---:|---:|
| **Network** | **7,130** | 140 | 652 | 184 | 186 |
| **Programming** | 123 | **7,750** | 141 | 144 | 136 |
| **Security** | 947 | 213 | **6,888** | 182 | 62 |
| **Storage-SAN** | 169 | 281 | 200 | **4,669** | 417 |
| **Virtualization** | 176 | 67 | 20 | 276 | **7,280** |

![Confusion Matrix (5개 카테고리)](output/train_eval_filtered/confusion_matrix_filtered.png)

![F1 Score (5개 카테고리)](output/train_eval_filtered/f1_score_bar_filtered.png)

---

### 5.5 결론

| 비교 항목 | 7개 카테고리 | 5개 카테고리 |
|:---|:---:|:---:|
| **학습 데이터** | 8,000건 | 8,000건 |
| **테스트 데이터** | 51,281건 | 38,433건 |
| **Epochs** | 6 | 6 |
| **Best Accuracy** | 78.69% | **87.44%** |
| **Overall F1 (Weighted)** | 0.79 | **0.88** |
| **차이** | — | **+8.75%p** |

**Hardware-Infrastructure**와 **Software-Applications**를 제외함으로써:
1. 카테고리 간 경계가 명확해져 **분류 성능이 향상**됨 (+8.75%p)
2. 여전히 네트워크와 보안 사이의 혼동이 비교적 심함. 실제 업무에서도 두 분야를 칼같이 나누기 힘들다 보니, 이 모호성이 모델 학습에도 반영된 결과라고 보임
2. 모든 카테고리에서 **F1-Score 0.83 이상** 달성 (기존 최저 0.62 → 0.83)
3. **Programming-Development**(0.93)와 **Virtualization**(0.92)은 특히 높은 분류 정확도
4. 실무적으로도 **Network, Security, Virtualization** 등 **구체적인 카테고리로 분류하는 것이 더 유의미**함

---

### 5.6 태그 분류 모델 (Multi-Label Classification)

카테고리 분류 모델과 함께 사용하여 **더 세밀한 티켓 라우팅**을 위한 태그 분류 모델을 학습했다.

#### 5.6.1 태그 분석 및 선별

전체 402개 태그 중 **의미없는 메타 태그**(`discussion`, `question` 등)를 제외하고, **최소 500번 이상 사용된 기술 태그**만 선별했다.

| 구분 | 값 |
|:---|---:|
| **전체 태그 종류** | 402개 |
| **총 태그 사용 횟수** | 783,026회 |
| **제외된 메타 태그** | `discussion`, `question`, `featured`, `blog` 등 |
| **선별된 학습 태그** | **84개** |
| **최소 빈도 기준** | 500회 이상 |

**선별된 주요 태그 (상위 20개):**

| 순위 | 태그 | 빈도 | 순위 | 태그 | 빈도 |
|:---:|:---|---:|:---:|:---|---:|
| 1 | general-windows | 45,846 | 11 | data-storage | 11,420 |
| 2 | general-networking | 33,874 | 12 | microsoft-office-365 | 10,035 |
| 3 | powershell | 31,804 | 13 | team-collaboration | 9,724 |
| 4 | vmware | 23,374 | 14 | microsoft-exchange | 7,863 |
| 5 | virtualization | 22,922 | 15 | cisco | 6,151 |
| 6 | general-it-security | 21,153 | 16 | firewalls | 5,399 |
| 7 | windows-server | 20,143 | 17 | general-hardware | 5,263 |
| 8 | data-backup | 13,323 | 18 | microsoft-sql-server | 4,907 |
| 9 | general-saas-cloud-computing | 12,708 | 19 | it-programming | 4,715 |
| 10 | active-directory-gpo | 12,596 | 20 | wireless | 4,684 |

#### 5.6.2 Multi-Label Classification 방식

일반적인 분류(Single-Label)와 달리, **하나의 텍스트에서 여러 태그를 동시에 예측**한다.

```
입력: "VPN connection keeps dropping on WiFi"
                    ↓
            [DeBERTa 모델]
                    ↓
         84개 태그별 확률 출력
                    ↓
        Threshold(0.4) 이상 태그 선택
                    ↓
출력: ["general-networking", "wireless", "firewalls"]
```

| 항목 | 설정값 |
|:---|:---|
| **모델** | `microsoft/deberta-v3-base` |
| **Problem Type** | `multi_label_classification` |
| **출력 라벨 수** | 84개 |
| **손실 함수** | Focal Loss (α=1, γ=2) |
| **학습 데이터** | 8,000건 (샘플링) |
| **검증 데이터** | 1,600건 |
| **Learning Rate** | 5e-05 |
| **Threshold** | 0.4 ~ 0.5 |

#### 5.6.3 학습 결과

**학습 로그 (10 Epoch):**

| Epoch | Train Loss | Val Loss | F1 Micro (0.4) | F1 Macro (0.4) | F1 Micro (0.5) | F1 Macro (0.5) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | 0.0274 | 0.0250 | 0.5336 | 0.1915 | 0.4929 | 0.1460 |
| 2 | 0.0242 | 0.0236 | 0.5476 | 0.2445 | 0.5390 | 0.1777 |
| 3 | 0.0215 | 0.0220 | 0.5762 | 0.3093 | 0.5557 | 0.2210 |
| 4 | 0.0194 | 0.0217 | 0.5933 | 0.3867 | 0.5773 | 0.2977 |
| 5 | 0.0177 | 0.0218 | 0.5880 | 0.3903 | 0.5773 | 0.2903 |
| 6 | 0.0160 | 0.0218 | 0.6018 | 0.4273 | 0.5953 | 0.3396 |
| 7 | 0.0145 | 0.0220 | 0.6007 | 0.4367 | 0.6059 | 0.3786 |
| 8 | 0.0131 | 0.0224 | 0.6055 | 0.4398 | 0.6058 | 0.3809 |
| 9 | 0.0119 | 0.0229 | 0.6075 | 0.4427 | 0.6049 | 0.3952 |
| **10** | **0.0111** | **0.0231** | **0.6079** | **0.4424** | **0.6119** | **0.3987** |

> ⭐ **최종 성능**: Threshold 0.5 기준 **F1 Micro 61.19%**, Threshold 0.4 기준 **F1 Macro 44.24%**

![태그 모델 학습 결과](output/tag/tag_model_training_results.png)


#### 5.6.4 추론 테스트 예시

```
입력: "VPN connection keeps dropping when switching WiFi networks"
예측 태그:
  - general-networking: 88.88%
  - wireless: 63.18%

입력: "PowerShell script to automate Active Directory user creation"
예측 태그:
  - active-directory-gpo: 87.03%
  - general-windows: 84.02%
  - powershell: 73.94%
  - windows-server: 41.61%

입력: "VMware ESXi server not responding after update"
예측 태그:
  - vmware: 94.18%
  - virtualization: 41.39%

```

#### 5.6.5 Multi-Label 성능 분석

| 분석 항목 | 결과 |
|:---|:---|
| **Threshold 선택** | 0.4 (Precision-Recall 균형) |
| **강점 태그** | `vmware`, `powershell`, `cisco` 등 명확한 기술 키워드 |
| **약점 태그** | `general-*` 계열 범용 태그 (경계가 모호함) |
| **특징** | 84개 태그 동시 예측으로 복잡도 높음 |

---

### 5.7 IT 티켓 라우팅 시스템 아키텍처

카테고리 분류 모델과 태그 분류 모델을 결합한 **2단계 티켓 라우팅 시스템**을 구현했다.

#### 5.7.1 전체 파이프라인

```
┌─────────────────────────────────────────────────────────────────┐
│  📥 INPUT: IT 티켓 텍스트                                          │
│  "VPN connection drops when switching between WiFi networks"    │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  🧠 모델 1: 카테고리 분류 (DeBERTa, 5개 카테고리)                       │
│  ────────────────────────────────────────────────────────────── │
│  출력: category = "Network", confidence = 87%                    │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  🏷️ 모델 2: 태그 분류 (DeBERTa, 84개 Multi-Label)                   │
│  ────────────────────────────────────────────────────────────── │
│  출력: tags = ["wireless", "firewalls", "general-networking"]    │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  🔀 라우터: 규칙 기반 배정 (각 조직 맞춤 설정 가능)                       │
│  ──────────────────────────────────────────────────────────────│
│  규칙 적용:                                                       │
│    • category = "Network" → 네트워크팀                            │
│    • "wireless" in tags → 무선 네트워크 담당자                       │
│    • confidence < 70% → 시니어 엔지니어 검토                         │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  📤 OUTPUT: 라우팅 결과                                            │
│  {                                                              │
│    "assigned_team": "Network Team",                             │
│    "assigned_person": "무선 네트워크 담당자",                        │
│    "tags": ["wireless", "firewalls"],                           │
│    "confidence": 87%,                                           │
│    "needs_review": false                                        │
│  }                                                              │
└─────────────────────────────────────────────────────────────────┘
```

#### 5.7.2 각 컴포넌트 역할

| 컴포넌트 | 역할 | 특징 |
|:---|:---|:---|
| **모델 1 (카테고리)** | 큰 팀/부서 분류 | ML 기반, 87.44% 정확도 |
| **모델 2 (태그)** | 세부 기술 키워드 추출 | ML 기반, 61.19% F1 Micro |
| **라우터** | 최종 담당자 배정 | **규칙 기반, 조직별 커스텀 가능** |

#### 5.7.3 라우터 규칙 구현

**팀 구조 및 담당자 매핑 예시:**

| 팀 | 담당 분야 | 담당자 |
|:---|:---|:---|
| **Network Team** | 네트워크 인프라 | Kim, Lee, Park |
| **Security Team** | 보안, 위협 대응 | Choi, Jung |
| **DevOps Team** | 개발, 스크립팅 | Han, Yoon |
| **Infra Team** | 스토리지, 가상화 | Kang, Cho |


#### 5.7.4 실제 데이터 라우팅 테스트

```
[Ticket #1]
Content: VPN connection keeps dropping when switching WiFi networks
Predicted Category: Network (96.95%)
Predicted Tags: ['general-networking', 'wireless']
Assignee: Kim (Network)
Notes: ['Assigned by tag wireless']

[Ticket #2]
Content: PowerShell script to automate AD user creation
Predicted Category: Programming-Development (92.31%)
Predicted Tags: ['active-directory-gpo', 'powershell', 'windows-server']
Assignee: Yoon (Script)
Notes: ['Assigned by tag powershell']

```

#### 5.7.5 기대 효과

| 구분 | 기존 방식 | 제안 시스템 |
|:---|:---|:---|
| **분류 수준** | 단일 카테고리만 | 카테고리 + 세부 태그 |
| **라우팅 정밀도** | 팀 단위 | 담당자 단위 |
| **커스터마이징** | 어려움 | `TEAM_MEMBERS` 딕셔너리만 수정 |
| **확장성** | 모델 재학습 필요 | 규칙 추가만으로 확장 |
| **신뢰도 관리** | 없음 | 70% 미만 시 시니어 검토 |

---

## 6. 결과 및 결론

### 6.1 프로젝트 성과 요약

| 구분 | 내용 | 성능 |
|:---|:---|:---|
| **데이터 수집** | Spiceworks 커뮤니티 크롤링 | 59,288건 |
| **카테고리 분류** | DeBERTa 5-Class Classification | **87.44% Accuracy** |
| **태그 분류** | DeBERTa 84-Label Multi-Label | **61.19% F1 Micro** |
| **티켓 라우팅** | 2단계 파이프라인 + 규칙 기반 | 담당자 자동 배정 |

### 6.2 주요 인사이트

1. **카테고리 경계 문제**: Hardware-Infrastructure, Software-Applications 제외 시 +8.75%p 성능 향상
2. **Network ↔ Security 혼동**: 실무에서도 두 분야의 경계가 모호하여 모델에도 반영됨
3. **태그 모델의 강점**: `vmware`, `cisco`, `powershell` 등 명확한 기술 키워드에서 높은 성능
4. **라우터의 유연성**: ML 모델 재학습 없이 조직 구조 변경에 대응 가능

### 6.3 향후 계획

* **긴급도(Priority) 분류 모델 추가**: 시급한 티켓 자동 판별 → 업무 시간 외 알림 자동화
* **실시간 연동**: Slack, Teams, Email 알림 시스템 연동
* **피드백 루프**: 실제 배정 결과를 기반으로 모델 지속 개선

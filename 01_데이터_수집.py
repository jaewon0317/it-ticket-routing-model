# 디렉토리 위치 수정해야함.
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
import time
import random
import pandas as pd
import os

# ==========================================
# [설정] 타겟 URL 리스트
# ==========================================
TARGET_URLS = [
    #("https://community.spiceworks.com/c/hardware-infrastructure/15","Hardware-Infrastructure",10000)
    # ("https://community.spiceworks.com/c/hardware-infrastructure/storage-san/10", "Storage-SAN", 10000),
    # ("https://community.spiceworks.com/c/hardware-infrastructure/networking/23","Network",10000),
    # ("https://community.spiceworks.com/c/programming-development/26", "Programming-Development", 10000),
    # ("https://community.spiceworks.com/c/security/28", "Security", 10000),
    # ("https://community.spiceworks.com/c/software-applications/29", "Software-Applications", 10000),
    # ("https://community.spiceworks.com/c/software-applications/virtualization/39", "Virtualization", 10000),
]


# ==========================================

def get_driver():
    options = Options()
    user_agent = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    options.add_argument(f'user-agent={user_agent}')
    options.add_argument("--headless=new")
    options.add_argument("--disable-blink-features=AutomationControlled")
    options.add_experimental_option("excludeSwitches", ["enable-automation"])

    driver = webdriver.Chrome(options=options)
    driver.set_window_size(1920, 1080)
    return driver


def sanitize_filename(name):
    """파일 이름으로 쓸 수 없는 문자 제거"""
    return name.replace("/", "_").replace("\\", "_").replace(" ", "_")


# ---------------------------------------------------------
# [Step 1] URL 및 댓글 수 수집 -> _urls.csv 저장
# ---------------------------------------------------------
def step1_collect_urls(driver, target_url, target_count, category_name):
    # 파일명 생성 (예: Storage-SAN_urls.csv)
    safe_name = sanitize_filename(category_name)
    filename = f"{safe_name}_urls.csv"

    # 이미 파일이 있으면 읽어와서 중복 방지
    seen_urls = set()
    if os.path.exists(filename):
        try:
            existing_df = pd.read_csv(filename)
            seen_urls = set(existing_df['Link'].tolist())
            print(f"   >>> [이어하기] '{filename}'에서 기존 {len(seen_urls)}개 발견.")
        except:
            pass

    print(f"   >>> [1단계] '{category_name}' URL 수집 시작 (목표: {target_count})...")

    driver.get(target_url)
    WebDriverWait(driver, 20).until(EC.presence_of_element_located((By.CSS_SELECTOR, ".topic-list-item")))
    time.sleep(2)

    collected_items = []

    scroll_attempts = 0
    no_change_count = 0
    last_count = 0
    total_collected_count = len(seen_urls)

    while total_collected_count < target_count:
        rows = driver.find_elements(By.CSS_SELECTOR, "tr.topic-list-item")
        new_batch = []

        for row in rows:
            try:
                # 링크 & 제목
                link_elem = row.find_element(By.CSS_SELECTOR, "a.title")
                url = link_elem.get_attribute("href")
                title = link_elem.text

                if url and url not in seen_urls:
                    # 댓글 수 (목록 화면에서 가져옴)
                    try:
                        replies_val = row.find_element(By.CSS_SELECTOR, ".posts").text.strip()
                    except:
                        replies_val = "0"

                    new_batch.append({
                        "Link": url,
                        "Title": title,
                        "Replies": replies_val
                    })
                    seen_urls.add(url)
            except:
                continue

        # 배치 저장 (데이터 날림 방지 위해 스크롤마다 저장)
        if new_batch:
            df = pd.DataFrame(new_batch)
            if not os.path.exists(filename):
                df.to_csv(filename, index=False, encoding="utf-8-sig", mode='w')
            else:
                df.to_csv(filename, index=False, encoding="utf-8-sig", mode='a', header=False)

            collected_items.extend(new_batch)
            total_collected_count += len(new_batch)

        print(
            f"   >>> 현재 확보: {total_collected_count}/{target_count} (스크롤 {scroll_attempts}회)")

        if total_collected_count >= target_count:
            break

        # 스크롤 로직
        if total_collected_count == last_count:
            no_change_count += 1
        else:
            no_change_count = 0
        last_count = total_collected_count

        if no_change_count > 15:  # 15번 스크롤해도 그대로면 끝난 것
            print("   >>> 더 이상 새로운 게시글이 없습니다.")
            break

        scroll_attempts += 1
        viewport = driver.execute_script("return window.innerHeight")
        driver.execute_script(f"window.scrollBy(0, {viewport});")
        time.sleep(1.0)
        driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
        time.sleep(1.0)
        driver.execute_script("window.scrollTo(0, document.body.scrollHeight - 500);")
        time.sleep(0.5)
        driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
        time.sleep(1.5)

    print(f"   >>> [1단계 완료] '{filename}' 저장 끝.\n")
    return filename


# ---------------------------------------------------------
# [Step 2] 상세 내용 & Views 수집 -> _data.csv 저장
# ---------------------------------------------------------
def step2_crawl_details(driver, urls_filename, category_name):
    # 입력 파일 읽기
    if not os.path.exists(urls_filename):
        print(f"!!! 오류: URL 파일({urls_filename})이 없습니다.")
        return

    # 출력 파일명 (예: Storage-SAN_data.csv)
    safe_name = sanitize_filename(category_name)
    output_filename = f"{safe_name}_data.csv"

    # URL 리스트 로드
    urls_df = pd.read_csv(urls_filename)
    urls_data = urls_df.to_dict('records')  # [{'Link':..., 'Title':..., 'Replies':...}, ...]

    # 이미 수집된 링크 확인 (중복 방지)
    existing_links = set()
    if os.path.exists(output_filename):
        try:
            done_df = pd.read_csv(output_filename)
            existing_links = set(done_df['Link'].tolist())
            print(f"   >>> [이어하기] '{output_filename}'에서 완료된 {len(existing_links)}개 건너뜀.")
        except:
            pass

    print(f"   >>> [2단계] '{category_name}' 상세 데이터 수집 시작 (대상: {len(urls_data)}개)...")

    for idx, item in enumerate(urls_data):
        link = item['Link']

        # 이미 한 거면 스킵
        if link in existing_links:
            continue

        try:
            driver.get(link)
            WebDriverWait(driver, 10).until(EC.presence_of_element_located((By.CSS_SELECTOR, ".post-stream")))
            time.sleep(random.uniform(0.5, 0.8))

            # --- 데이터 추출 ---

            # Views (상세 페이지에서 추출)
            views_val = "0"
            try:
                map_selector = "#post_1 > div.post__topic-map.topic-map.--op"
                topic_map = driver.find_element(By.CSS_SELECTOR, map_selector)
                views_elem = topic_map.find_element(By.CSS_SELECTOR, ".posts .number")
                views_val = views_elem.text.strip()
            except:
                pass

            # 본문
            try:
                question = driver.find_element(By.CSS_SELECTOR, "#post_1 .cooked").text.strip()
            except:
                question = ""

            # 태그
            try:
                tags = driver.find_elements(By.CSS_SELECTOR, ".discourse-tag")
                tags_str = ", ".join([t.text.strip() for t in tags if t.text.strip()])
            except:
                tags_str = ""

            # 해결책
            solution = "Unsolved"
            date_solved = ""
            try:
                sol_elem = driver.find_element(By.CSS_SELECTOR, ".accepted-answer")
                solution = sol_elem.find_element(By.CSS_SELECTOR, ".cooked").text.strip()
                date_solved = sol_elem.find_element(By.CSS_SELECTOR, ".relative-date").get_attribute("title")
            except:
                pass

            # 작성일
            date_created = ""
            try:
                date_created = driver.find_element(By.CSS_SELECTOR, "#post_1 .relative-date").get_attribute("title")
            except:
                pass

            # --- 저장 (바로바로 저장) ---
            row_data = {
                "Date_Created": date_created,
                "Date_Solved": date_solved,
                "Views": views_val,  # 상세에서 수집
                "Replies": item['Replies'],  # 1단계 URL 파일에서 가져옴
                "Category": category_name,
                "Title": item['Title'],
                "Tags": tags_str,
                "Issue": question,
                "Solution": solution,
                "Link": link
            }

            df = pd.DataFrame([row_data])
            if not os.path.exists(output_filename):
                df.to_csv(output_filename, index=False, encoding="utf-8-sig", mode='w')
            else:
                df.to_csv(output_filename, index=False, encoding="utf-8-sig", mode='a', header=False)

            print(
                f"   [{idx + 1}/{len(urls_data)}] 완료 | Reps: {item['Replies']} | Views: {views_val} | {item['Title'][:20]}...")

        except Exception as e:
            print(f"   [{idx + 1}] 실패 ({link}): {e}")
            continue

    print(f"   >>> [2단계 완료] '{output_filename}' 저장 끝.\n")


def main():
    # 카테고리 순회
    for url, category, count in TARGET_URLS:
        print(f"\n{'=' * 80}")
        print(f">>> [CATEGORY START] {category}")
        print(f"{'=' * 80}\n")

        driver = None
        try:
            driver = get_driver()

            # -------------------------------------------------
            # 1단계: URL 파일 만들기 (예: Storage-SAN_urls.csv)
            # -------------------------------------------------
            urls_file = step1_collect_urls(driver, url, count, category)

            # -------------------------------------------------
            # 2단계: 데이터 파일 만들기 (예: Storage-SAN_data.csv)
            # -------------------------------------------------
            step2_crawl_details(driver, urls_file, category)

        except Exception as e:
            print(f"!!! [{category}] 치명적 오류 발생: {e}")
        finally:
            if driver:
                driver.quit()
            time.sleep(5)  # 카테고리 사이 휴식


if __name__ == "__main__":
    main()
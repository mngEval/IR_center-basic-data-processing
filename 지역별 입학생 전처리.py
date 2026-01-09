import os
import sys
import warnings
import datetime as dt
from typing import Dict, List, Tuple, Optional

import pandas as pd
import polars as pl

warnings.filterwarnings("ignore")

# ================= 사용자 설정 =================
BASE_DIR = "/content"   # Colab 기본 경로 (필요 시 /content/drive/MyDrive/.. 로 변경)

# ====== 대상 조건 ======
CAMPUS_TARGET = "CM030.21"
CORS_TARGETS  = {'DB050.10200','DB050.10400','DB050.10600','DB050.15000','DB050.16000'}
CNTY_EQ       = "C0012.001"
ENT_DIV_NE    = "DB600.020"

# ====== 상태 라벨/터미널 ======
TERMINAL_LOCK_SET = {'자퇴', '졸업', '제적', '수료', '이동'}
STATE_MAP = {
    '수료':'수료','캠퍼스전입':'제외','재입학':'제외','신입학':'재학',
    '복학(군전역)':'재학','복학(일반)':'재학','복학(창업)':'재학',
    '복학(임신출산)':'재학','복학(육아)':'재학','복학(질병)':'재학',
    '재학(정학해제)':'재학','정학(재학中)':'재학','정학(휴학中)':'일반휴학',
    '편입학':'제외','캠퍼스전출':'이동',
    '제적':'제적','제적(유급)':'제적','제적(휴학기간만료)':'제적',
    '자퇴':'자퇴','제적(미등록-분납신청)':'제적',
    '제적(미등록-분납신청제외)':'제적','제적(학사경고)':'제적',
    '군입대휴학':'군입대휴학','일반휴학':'일반휴학',
    '일반휴학(육아)':'일반휴학(임신출산육아)',
    '일반휴학(임신출산)':'일반휴학(임신출산육아)',
    '일반휴학(임신)':'일반휴학(임신출산육아)',
    '일반휴학(창업)':'일반휴학(창업)','일반휴학(질병)':'일반휴학(질병)',
    '졸업':'졸업','입학취소':'제외','전입(기타)':'제외'
}

# ====== 신입학 판정 코드(HIS) ======
APLY_REGCHG_CODE_ADMISSION = "DB070.110"  # APLY_REGCHG_CD가 이 값인 이벤트가 한 번이라도 있으면 '대상자'

# ====== 분석 윈도우(최근 5개년: 올해 포함 달력 기준) ======
TODAY = dt.date.today()
START_YEAR = TODAY.year - 4
DATE_FROM = dt.date(START_YEAR, 1, 1)
DATE_TO   = dt.date(TODAY.year, 12, 31)

# ====== 출력 파일 ======
STAMP = dt.datetime.now().strftime("%y%m%d")
OUT_DETAIL = f"{STAMP}_최근5개년_자퇴생_목록_v5_신입학.csv"
OUT_DETAIL_ADDR2_TRIM = f"{STAMP}_최근5개년_자퇴생_목록_addr2어미제거_v1.csv"

# ====== 주소1 정규화 매핑 (정확 일치 시 변환) ======
ADDR1_MAP = {
    "강원특별자치도": "강원도",
    "경기": "경기도",
    "경남": "경상남도",
    "경북": "경상북도",
    "충북": "충청북도",
    "충남": "충청남도",
    "전남": "전라남도",
    "전북": "전라북도",
    "대구": "대구광역시",
    "대전": "대전광역시",
    "부산": "부산광역시",
    "서울": "서울특별시",
    "울산": "울산광역시",
    "제주": "제주도",
    "제주특별자치도": "제주도",
    "인천": "인천광역시",
    "전북특별자치도": "전라북도",
    "광주": "광주광역시",
    "세종": "세종특별자치시",
}

# 주소2 제거 대상 어미
ADDR2_SUFFIXES_TO_REMOVE = ("구", "로", "길", "읍")

# ================= 공통 유틸 =================
def ensure_exists(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(f"파일을 찾을 수 없습니다: {path}")

def pd_read_select_text(path: str, usecols: List[str]) -> pd.DataFrame:
    for enc in ("cp949", "utf-8-sig", "utf-8"):
        try:
            return pd.read_csv(path, usecols=usecols, dtype=str, encoding=enc, engine="python")
        except Exception:
            continue
    return pd.read_csv(path, usecols=usecols, dtype=str, encoding="latin1", engine="python")

def pd_read_header(path: str) -> List[str]:
    for enc in ("cp949", "utf-8-sig", "utf-8"):
        try:
            return pd.read_csv(path, nrows=0, encoding=enc, engine="python").columns.tolist()
        except Exception:
            continue
    return pd.read_csv(path, nrows=0, encoding="latin1", engine="python").columns.tolist()

def resolve_actual_names_required(path: str, wanted_lower_to_stdname: Dict[str, str]) -> Dict[str, str]:
    cols = pd_read_header(path)
    lowmap = {c.lower(): c for c in cols}
    rename_map = {}
    missing = []
    for low_name, std_name in wanted_lower_to_stdname.items():
        if low_name in lowmap:
            rename_map[lowmap[low_name]] = std_name
        else:
            missing.append(low_name)
    if missing:
        raise KeyError(f"컬럼을 찾을 수 없습니다: {missing}  (파일={os.path.basename(path)})")
    return rename_map

def resolve_actual_names_optional(path: str, wanted_lower_to_stdname: Dict[str, str]) -> Dict[str, str]:
    cols = pd_read_header(path)
    lowmap = {c.lower(): c for c in cols}
    rename_map = {}
    for low_name, std_name in wanted_lower_to_stdname.items():
        if low_name in lowmap:
            rename_map[lowmap[low_name]] = std_name
    return rename_map

def parse_yyyymmdd_to_date(s: str) -> Optional[dt.date]:
    s = (s or "").strip()
    if len(s) >= 8 and s[:8].isdigit():
        y, m, d = int(s[:4]), int(s[4:6]), int(s[6:8])
        try:
            return dt.date(y, m, d)
        except Exception:
            return None
    return None

def normalize_code_key(s: Optional[str]) -> Optional[str]:
    """코드 키 정규화: 공백 제거, 대문자화, 점(.) 제거."""
    if s is None:
        return None
    t = str(s).strip()
    if not t:
        return None
    t = t.replace(" ", "").upper().replace(".", "")
    return t

# ================= 파일 자동 탐색(하드코딩 제거) =================
def _extract_date_yyyymmdd_from_name(fname: str) -> Optional[int]:
    """
    파일명에서 8자리 날짜(YYYYMMDD)를 찾아 int로 반환.
    예) KIR_EDB_STD_BAS_20250902.csv -> 20250902
    없으면 None
    """
    base = os.path.splitext(os.path.basename(fname))[0]
    # 가장 흔한 패턴: 마지막 '_' 뒤가 날짜
    if "_" in base:
        tail = base.split("_")[-1]
        if len(tail) >= 8 and tail[:8].isdigit():
            return int(tail[:8])
    # fallback: 전체에서 8자리 숫자 찾기(연속)
    for i in range(0, max(0, len(base) - 7)):
        chunk = base[i:i+8]
        if chunk.isdigit():
            return int(chunk)
    return None

def pick_latest_file(base_dir: str, required_prefix: str, year_token: str = "_2025", ext: str = ".csv") -> str:
    """
    base_dir 내에서 다음 조건을 만족하는 파일 중 '가장 최신' 하나를 선택:
      - 파일명이 required_prefix 로 시작
      - year_token(기본 '_2025') 포함
      - 확장자 ext(기본 .csv)

    최신 기준:
      1) 파일명에서 YYYYMMDD 추출 가능하면 그 날짜가 가장 큰 것
      2) 그게 불가능하면 파일 수정시간(mtime)이 가장 최신인 것
    """
    if not os.path.isdir(base_dir):
        raise NotADirectoryError(f"BASE_DIR 폴더가 존재하지 않습니다: {base_dir}")

    candidates = []
    for fn in os.listdir(base_dir):
        if not fn.lower().endswith(ext.lower()):
            continue
        if not fn.startswith(required_prefix):
            continue
        if year_token not in fn:
            continue
        full = os.path.join(base_dir, fn)
        if os.path.isfile(full):
            date_key = _extract_date_yyyymmdd_from_name(fn)
            mtime = os.path.getmtime(full)
            candidates.append((date_key, mtime, full))

    if not candidates:
        raise FileNotFoundError(
            f"[자동탐색 실패] 조건에 맞는 파일이 없습니다.\n"
            f"- BASE_DIR: {base_dir}\n"
            f"- prefix: {required_prefix}\n"
            f"- 포함 토큰: {year_token}\n"
            f"- 확장자: {ext}\n"
            f"현재 폴더 파일 목록을 확인하세요."
        )

    # 날짜키 있는 후보 우선
    with_date = [c for c in candidates if c[0] is not None]
    if with_date:
        with_date.sort(key=lambda x: (x[0], x[1]), reverse=True)
        return with_date[0][2]

    # 날짜키 없으면 mtime 최신
    candidates.sort(key=lambda x: x[1], reverse=True)
    return candidates[0][2]

def resolve_input_files(base_dir: str) -> Dict[str, str]:
    """
    프로젝트에서 필요한 5개 파일을 prefix 기반으로 자동 선택.
    prefix는 사용자가 기존에 쓰던 공통 prefix 그대로 사용.
    """
    paths = {
        "REG":      pick_latest_file(base_dir, "KIR_EDB_REGCHG_SUM_HIS_"),
        "REG_HIS":  pick_latest_file(base_dir, "KIR_EDB_REGCHG_HIS_"),
        "STD":      pick_latest_file(base_dir, "KIR_EDB_STD_BAS_"),
        "CODE":     pick_latest_file(base_dir, "KIR_CMN_COD_CD_"),
        "DEPT":     pick_latest_file(base_dir, "KIR_CMN_COD_DEPT_CD_"),
    }
    return paths

# ================= 코드표 로더 =================
def load_regchg_code_map(path_codemap: str) -> pl.DataFrame:
    """REGCHG(학적변동) 코드명 매핑용: CMN_CD -> CD_NM"""
    wanted = {"cmn_cd":"CMN_CD", "cd_nm":"CD_NM"}
    rename_map = resolve_actual_names_required(path_codemap, wanted)
    usecols_actual = list(rename_map.keys())
    pdf = pd_read_select_text(path_codemap, usecols_actual).rename(columns=rename_map)
    for c in ["CMN_CD","CD_NM"]:
        pdf[c] = pdf[c].astype(str).str.strip()
    return pl.from_pandas(pdf).unique(subset=["CMN_CD"], keep="first")

def load_dept_map(path_deptmap: str) -> pl.DataFrame:
    """학과 전용 코드표: DEPT_CD -> DEPT_NM (정규화 키 추가)"""
    wanted = {"dept_cd":"DEPT_CD", "dept_nm":"DEPT_NM"}
    rename_map = resolve_actual_names_required(path_deptmap, wanted)
    usecols_actual = list(rename_map.keys())
    pdf = pd_read_select_text(path_deptmap, usecols_actual).rename(columns=rename_map)
    for c in ["DEPT_CD","DEPT_NM"]:
        pdf[c] = pdf[c].astype(str).str.strip()
    pl_dept = pl.from_pandas(pdf).unique(subset=["DEPT_CD"], keep="first")
    pl_dept = pl_dept.with_columns(
        pl.col("DEPT_CD").map_elements(normalize_code_key).alias("DEPT_CD_NORM")
    )
    return pl_dept

# ================= STD_BAS 로더 (대상 + 부가정보) =================
def load_targets_with_info(std_path: str, dept_map: pl.DataFrame) -> pl.DataFrame:
    """
    4가지 필터 적용 후, 학과명 매핑(FILE_DEPT) 수행.
    반환: ['STD_NO','DPTMJR_CD','DEPT_NAME','STD_NM','BASE_ADDR', ...]
    """
    ensure_exists(std_path)

    # 필수 컬럼
    req = {
        "std_no":"STD_NO", "campus_cd":"CAMPUS_CD", "cors_cd":"CORS_CD",
        "cnty_cd":"CNTY_CD", "ent_div_cd":"ENT_DIV_CD", "dptmjr_cd":"DPTMJR_CD"
    }
    # 선택 컬럼
    opt = {"std_nm":"STD_NM", "base_addr":"BASE_ADDR"}

    rename_req = resolve_actual_names_required(std_path, req)
    rename_opt = resolve_actual_names_optional(std_path, opt)

    usecols = list(rename_req.keys()) + list(rename_opt.keys())
    pdf = pd_read_select_text(std_path, usecols).rename(columns={**rename_req, **rename_opt})

    # 정규화
    for c in pdf.columns:
        pdf[c] = pdf[c].astype(str).str.strip()

    total = len(pdf)
    m_campus = pdf["CAMPUS_CD"] == CAMPUS_TARGET
    m_cors   = pdf["CORS_CD"].isin(CORS_TARGETS)
    m_cnty   = pdf["CNTY_CD"] == CNTY_EQ
    m_ent    = (pdf["ENT_DIV_CD"] != ENT_DIV_NE) | pdf["ENT_DIV_CD"].isna()

    def c(mask): return int(mask.sum())

    print(f"\n[STD_BAS] 총 행수: {total:,}")
    print("[조건별 통과 건수]")
    print(f"- CAMPUS_CD == {CAMPUS_TARGET}: {c(m_campus):,}")
    print(f"- CORS_CD in {sorted(CORS_TARGETS)}: {c(m_cors):,}")
    print(f"- CNTY_CD == {CNTY_EQ}: {c(m_cnty):,}")
    print(f"- ENT_DIV_CD != {ENT_DIV_NE} (또는 결측): {c(m_ent):,}")

    mask_all = m_campus & m_cors & m_cnty & m_ent
    keep_cols = ["STD_NO","DPTMJR_CD"] + [col for col in ["STD_NM","BASE_ADDR"] if col in pdf.columns]
    pdf_ok = pdf.loc[mask_all, keep_cols].drop_duplicates()
    print(f"=> 모든 조건 충족 학번 수(유니크 STD_NO): {pdf_ok['STD_NO'].nunique():,}")

    # Polars 변환
    pl_ok = pl.from_pandas(pdf_ok)

    # ===== 학과명 매핑: FILE_DEPT( DEPT_CD → DEPT_NM ) =====
    pl_ok = pl_ok.with_columns([
        pl.col("DPTMJR_CD").map_elements(normalize_code_key).alias("DPTMJR_CD_NORM")
    ])

    # 1차: 정규화 키 조인
    joined = pl_ok.join(
        dept_map.select(["DEPT_CD_NORM","DEPT_NM"]).rename({"DEPT_CD_NORM":"DPTMJR_CD_NORM"}),
        on="DPTMJR_CD_NORM", how="left"
    )

    # 2차: 정규화 실패분에 대해 원시 키로 재조인
    need_raw = joined.filter(pl.col("DEPT_NM").is_null()).select(["DPTMJR_CD"]).unique()
    if need_raw.height > 0:
        print(f"[학과 매핑] 정규화 키 미매칭 건수(원시키 재시도): {need_raw.height:,}")
        joined_raw = pl_ok.join(
            dept_map.select(["DEPT_CD","DEPT_NM"]),
            left_on="DPTMJR_CD", right_on="DEPT_CD", how="left"
        ).select(["STD_NO","DPTMJR_CD","DEPT_NM"]).unique(subset=["STD_NO","DPTMJR_CD"], keep="first")
        joined = joined.join(joined_raw, on=["STD_NO","DPTMJR_CD"], how="left", suffix="_raw") \
                       .with_columns([
                           pl.when(pl.col("DEPT_NM").is_null() | (pl.col("DEPT_NM").fill_null("").str.strip_chars() == ""))
                             .then(pl.col("DEPT_NM_raw"))
                             .otherwise(pl.col("DEPT_NM")).alias("DEPT_NM_final")
                       ])
    else:
        joined = joined.with_columns(pl.col("DEPT_NM").alias("DEPT_NM_final"))

    # 최종 학과명 보강: 그래도 없으면 코드 자체 출력
    joined = joined.with_columns(
        pl.when(pl.col("DEPT_NM_final").is_null() | (pl.col("DEPT_NM_final").fill_null("").str.strip_chars() == ""))
          .then(pl.col("DPTMJR_CD"))
          .otherwise(pl.col("DEPT_NM_final")).alias("DEPT_NAME")
    )

    # 매칭율 리포트
    matched_cnt = int(joined.filter(~pl.col("DEPT_NAME").eq(pl.col("DPTMJR_CD"))).height)
    total_cnt   = int(joined.height)
    print(f"[학과 매핑 요약] 이름 매칭 성공: {matched_cnt:,} / {total_cnt:,}  (성공률 {matched_cnt/total_cnt*100:.2f}%)")

    return joined

# ================= HIS에서 '신입학 대상자' 추출 =================
def load_admission_allowed_from_HIS(reg_his_path: str, targets_pl: pl.DataFrame) -> pl.DataFrame:
    """
    HIS 파일에서 APLY_REGCHG_CD가 한 번이라도 DB070.110인 학번만 추출.
    반환: allowed ['STD_NO'] (유니크)
    """
    ensure_exists(reg_his_path)

    req = {"std_no":"STD_NO", "aply_regchg_cd":"APLY_REGCHG_CD"}
    rename_req = resolve_actual_names_required(reg_his_path, req)
    usecols = list(rename_req.keys())
    pdf = pd_read_select_text(reg_his_path, usecols).rename(columns=rename_req)

    pdf["STD_NO"] = pdf["STD_NO"].astype(str).str.strip()
    pdf["APLY_REGCHG_CD"] = pdf["APLY_REGCHG_CD"].astype(str).str.strip().map(normalize_code_key)

    df = pl.from_pandas(pdf)

    df = df.join(targets_pl.select(["STD_NO"]).unique(), on="STD_NO", how="inner")

    target_code_norm = normalize_code_key(APLY_REGCHG_CODE_ADMISSION)
    allowed = df.filter(pl.col("APLY_REGCHG_CD") == pl.lit(target_code_norm)) \
                .select("STD_NO").unique()

    total_students = targets_pl.select(pl.col("STD_NO").n_unique()).item()
    print(f"[HIS-신입학] APLY_REGCHG_CD == {APLY_REGCHG_CODE_ADMISSION} 존재 학생 수: {allowed.height:,} / 대상 학생 {total_students:,}명")

    return allowed

# ================= 최종상태 '자퇴' 확정 + 자퇴발생일 산출 =================
def compute_dropout_in_window(reg_path: str,
                              regchg_code_map: pl.DataFrame,
                              targets_pl: pl.DataFrame,
                              date_from: dt.date,
                              date_to: dt.date) -> Tuple[pl.DataFrame, pl.DataFrame]:
    """최종상태 계산 후 최근5개년 최초 자퇴자 선별"""
    ensure_exists(reg_path)

    wanted = {"std_no":"STD_NO", "str_dt":"STR_DT", "end_dt":"END_DT", "regchg_cd":"REGCHG_CD"}
    rename_map = resolve_actual_names_required(reg_path, wanted)
    usecols_actual = list(rename_map.keys())
    pdf = pd_read_select_text(reg_path, usecols_actual).rename(columns=rename_map)
    for c in ["STD_NO","STR_DT","END_DT","REGCHG_CD"]:
        pdf[c] = pdf[c].astype(str).str.strip()

    df = pl.from_pandas(pdf)
    before_join = df.height
    df = df.join(targets_pl.select(["STD_NO"]).unique(), on="STD_NO", how="inner")
    n_students = df.select(pl.col("STD_NO").n_unique()).item()
    print(f"\n[REGCHG] 원본 이벤트 행수: {before_join:,} → 대상자 조인 후: {df.height:,} (학생 {n_students:,}명)")

    df = df.with_columns([
        pl.col("STR_DT").str.slice(0,8).map_elements(parse_yyyymmdd_to_date, return_dtype=pl.Date).alias("STR_DT_dt"),
        pl.col("END_DT").str.slice(0,8).map_elements(parse_yyyymmdd_to_date, return_dtype=pl.Date).alias("END_DT_dt"),
    ]).filter(pl.col("STR_DT_dt").is_not_null())

    df = df.join(regchg_code_map.select(["CMN_CD","CD_NM"]).rename({"CMN_CD":"REGCHG_CD","CD_NM":"REGCHG_CD_NM"}),
                 on="REGCHG_CD", how="left")
    miss = int(df["REGCHG_CD_NM"].is_null().sum())
    print(f"[코드 매핑] REGCHG_CD_NM 미매핑: {miss:,}건")

    map_df = pl.DataFrame({"status_label": list(STATE_MAP.keys()), "현재재학상태": list(STATE_MAP.values())})
    df = df.with_columns(pl.col("REGCHG_CD_NM").alias("status_label")).join(map_df, on="status_label", how="left")

    df_term = (
        df.with_columns([
            pl.when(pl.col("STR_DT_dt").dt.month() < 10)
              .then(pl.col("STR_DT_dt").dt.year())
              .otherwise(pl.col("STR_DT_dt").dt.year() + 1)
              .alias("AY"),
            pl.when(pl.col("STR_DT_dt").dt.month() < 4).then(1)
              .when(pl.col("STR_DT_dt").dt.month() < 10).then(2)
              .otherwise(1)
              .alias("AS"),
        ])
        .with_columns((pl.col("AY")*10 + pl.col("AS")).alias("AYSK"))
    )

    term_last = (
        df_term.sort(["STD_NO","AY","AS","STR_DT_dt"])
               .group_by(["STD_NO","AY","AS"])
               .agg([
                   pl.col("STR_DT_dt").last().alias("last_STR"),
                   pl.col("현재재학상태").last().alias("last_state"),
               ])
               .with_columns((pl.col("AY")*10 + pl.col("AS")).alias("AYSK"))
    )

    terminals = term_last.filter(pl.col("last_state").is_in(list(TERMINAL_LOCK_SET))) \
                         .select(["STD_NO","AYSK","last_state"])
    last_term_key = terminals.group_by("STD_NO").agg(pl.col("AYSK").max().alias("tYSK_last"))
    last_term = last_term_key.join(
        terminals, left_on=["STD_NO","tYSK_last"], right_on=["STD_NO","AYSK"], how="left"
    ).select(["STD_NO", pl.col("last_state").alias("최종학적상태")])

    status_final = last_term.unique()
    print(f"[요약] 최종 상태 산출 학생 수: {status_final.height:,}")
    n_dropout_final = int(status_final.filter(pl.col("최종학적상태") == "자퇴").height)
    print(f"       이 중 최종상태=자퇴 학생 수: {n_dropout_final:,}")

    df_dropout_events = df.filter(pl.col("현재재학상태") == "자퇴").select(["STD_NO","STR_DT_dt"])
    print(f"[이벤트] 자퇴 이벤트 총 건수: {df_dropout_events.height:,} (학생 {df_dropout_events.select(pl.col('STD_NO').n_unique()).item():,}명)")
    first_dropout = (
        df_dropout_events.group_by("STD_NO")
                         .agg(pl.col("STR_DT_dt").min().alias("first_dropout_date"))
    )

    drop_first = status_final.filter(pl.col("최종학적상태") == "자퇴") \
                             .join(first_dropout, on="STD_NO", how="left")

    in_window = (pl.col("first_dropout_date") >= pl.lit(date_from)) & (pl.col("first_dropout_date") <= pl.lit(date_to))
    drop_first_win = drop_first.filter(in_window)
    print(f"[윈도우] 최근 5개년 ({date_from} ~ {date_to}) 내 최초 자퇴자 수: {drop_first_win.height:,}")

    miss_dt = int(drop_first.filter(pl.col("first_dropout_date").is_null()).height)
    if miss_dt > 0:
        print(f"[경고] 최종 자퇴로 판정되었지만 최초 자퇴일을 찾지 못한 학생: {miss_dt:,}명 → 윈도우 판정에서 제외됨")

    return drop_first_win, status_final

# ================= 주소 분해/정규화 =================
def split_address_first_two(addr: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
    if addr is None:
        return (None, None)
    s = str(addr).strip()
    if not s:
        return (None, None)
    parts = s.split()
    a1 = parts[0] if len(parts) >= 1 else None
    a2 = parts[1] if len(parts) >= 2 else None
    return (a1, a2)

def normalize_addr1(token: Optional[str]) -> Optional[str]:
    if token is None:
        return None
    t = token.strip()
    if not t:
        return None
    return ADDR1_MAP.get(t, t)

def join_addr(a1: Optional[str], a2: Optional[str]) -> Optional[str]:
    a1 = (a1 or "").strip()
    a2 = (a2 or "").strip()
    if a1 and a2:
        return f"{a1} {a2}"
    return a1 or a2 or None

def endswith_any_suffix(s: Optional[str], suffixes: Tuple[str, ...] = ADDR2_SUFFIXES_TO_REMOVE) -> bool:
    """문자열이 지정된 어미들(구/로/길/읍) 중 하나로 끝나면 True (공백 제거 후 판정)."""
    if s is None:
        return False
    t = str(s).strip()
    if not t:
        return False
    return any(t.endswith(suf) for suf in suffixes)

# ================= 메인 =================
def main():
    # 1) 필요한 입력 파일 자동 탐색
    paths = resolve_input_files(BASE_DIR)
    reg_path      = paths["REG"]
    reg_his_path  = paths["REG_HIS"]
    std_path      = paths["STD"]
    code_path     = paths["CODE"]
    dept_path     = paths["DEPT"]

    out_path      = os.path.join(BASE_DIR, OUT_DETAIL)
    out_path_trim = os.path.join(BASE_DIR, OUT_DETAIL_ADDR2_TRIM)

    # 2) 존재 체크
    for p in [reg_path, reg_his_path, std_path, code_path, dept_path]:
        ensure_exists(p)

    print("==== 파라미터 ====")
    print(f"기간: {DATE_FROM} ~ {DATE_TO} (최근 5개년, *달력 기준*)")
    print(f"CAMPUS_TARGET={CAMPUS_TARGET}")
    print(f"CORS_TARGETS={sorted(CORS_TARGETS)}")
    print(f"CNTY_EQ={CNTY_EQ} / ENT_DIV_NE={ENT_DIV_NE}")
    print(f"HIS 신입학 기준: APLY_REGCHG_CD == {APLY_REGCHG_CODE_ADMISSION} (한 번이라도 있으면 대상)")
    print("-----------------")
    print("[자동 선택된 입력 파일]")
    print(f"- REG      : {os.path.basename(reg_path)}")
    print(f"- REG_HIS  : {os.path.basename(reg_his_path)}")
    print(f"- STD      : {os.path.basename(std_path)}")
    print(f"- CODE     : {os.path.basename(code_path)}")
    print(f"- DEPT     : {os.path.basename(dept_path)}")
    print("=================\n")

    # 0) 코드표/학과표 로드
    regchg_code_map = load_regchg_code_map(code_path)
    dept_map        = load_dept_map(dept_path)

    # 1) STD_BAS 대상 + 부가정보
    targets_pl_base = load_targets_with_info(std_path, dept_map)
    n_targets_base = targets_pl_base.select(pl.col("STD_NO").n_unique()).item()
    print(f"[대상] (STD_BAS 조건) 필터 후 대상 학생(유니크 STD_NO): {n_targets_base:,}명")
    if n_targets_base == 0:
        print("[알림] STD_BAS 조건을 만족하는 대상 학번이 없습니다. 빈 파일 두 개를 저장 후 종료합니다.")
        empty_cols = ["연도","학번","이름","학과","주소1","주소2","주소"]
        pd.DataFrame(columns=empty_cols).to_csv(out_path, index=False, encoding="utf-8-sig")
        pd.DataFrame(columns=empty_cols).to_csv(out_path_trim, index=False, encoding="utf-8-sig")
        return

    # 2) HIS에서 '신입학' 있었던 학번만 추가로 한정
    allowed_his = load_admission_allowed_from_HIS(reg_his_path, targets_pl_base)
    if allowed_his.height == 0:
        print("[알림] HIS 기준 신입학(DB070.110) 이력이 있는 학번이 없습니다. 빈 파일 두 개를 저장합니다.")
        empty_cols = ["연도","학번","이름","학과","주소1","주소2","주소"]
        pd.DataFrame(columns=empty_cols).to_csv(out_path, index=False, encoding="utf-8-sig")
        pd.DataFrame(columns=empty_cols).to_csv(out_path_trim, index=False, encoding="utf-8-sig")
        print(f"[저장 완료] {out_path}")
        print(f"[저장 완료] {out_path_trim}")
        return

    # 2-1) STD_BAS 정보에도 이 제한을 적용하여 이름/주소/학과 보존
    targets_pl = targets_pl_base.join(allowed_his, on="STD_NO", how="inner")
    n_targets = targets_pl.select(pl.col("STD_NO").n_unique()).item()
    print(f"[대상] (STD_BAS 조건 ∩ HIS-신입학) 최종 대상 학생 수: {n_targets:,}명")

    # 3) 최종상태 계산 + 최근5개년 최초 자퇴자 선별
    drop_first_win, status_final = compute_dropout_in_window(
        reg_path=reg_path, regchg_code_map=regchg_code_map, targets_pl=targets_pl,
        date_from=DATE_FROM, date_to=DATE_TO
    )

    # 4) 상세 목록 조립
    if drop_first_win.height == 0:
        print("[알림] (HIS-신입학 한정) 최근 5개년 범위 내 최초 자퇴자가 없습니다. 빈 파일 두 개를 저장합니다.")
        empty_cols = ["연도","학번","이름","학과","주소1","주소2","주소"]
        pd.DataFrame(columns=empty_cols).to_csv(out_path, index=False, encoding="utf-8-sig")
        pd.DataFrame(columns=empty_cols).to_csv(out_path_trim, index=False, encoding="utf-8-sig")
        print(f"[저장 완료] {out_path}")
        print(f"[저장 완료] {out_path_trim}")
        return

    want_cols = [c for c in ["STD_NO","STD_NM","DEPT_NAME","BASE_ADDR"] if c in targets_pl.columns]
    info_df = targets_pl.select(want_cols).unique(subset=["STD_NO"], keep="first")
    merged = drop_first_win.join(info_df, on="STD_NO", how="left") \
                           .with_columns(pl.col("first_dropout_date").dt.year().alias("연도"))

    tmp = merged.select([
        pl.col("연도"),
        pl.col("STD_NO"),
        pl.col("STD_NM") if "STD_NM" in merged.columns else pl.lit(None).alias("STD_NM"),
        pl.col("DEPT_NAME") if "DEPT_NAME" in merged.columns else pl.lit(None).alias("DEPT_NAME"),
        pl.col("BASE_ADDR") if "BASE_ADDR" in merged.columns else pl.lit(None).alias("BASE_ADDR")
    ]).with_columns([
        pl.col("BASE_ADDR").map_elements(lambda s: split_address_first_two(s)[0]).alias("ADDR1_raw"),
        pl.col("BASE_ADDR").map_elements(lambda s: split_address_first_two(s)[1]).alias("ADDR2"),
    ]).with_columns([
        pl.col("ADDR1_raw").map_elements(normalize_addr1).alias("ADDR1")
    ]).with_columns([
        pl.struct(["ADDR1","ADDR2"]).map_elements(lambda d: join_addr(d["ADDR1"], d["ADDR2"])).alias("ADDR")
    ])

    final_pl = tmp.select([
        pl.col("연도"),
        pl.col("STD_NO").alias("학번"),
        pl.col("STD_NM").alias("이름"),
        pl.col("DEPT_NAME").alias("학과"),
        pl.col("ADDR1").alias("주소1"),
        pl.col("ADDR2").alias("주소2"),
        pl.col("ADDR").alias("주소"),
    ])

    cond_endswith_suffix = pl.col("주소2").map_elements(endswith_any_suffix)
    trimmed_pl = final_pl.with_columns([
        pl.when(cond_endswith_suffix).then(pl.lit(None)).otherwise(pl.col("주소2")).alias("주소2_mod")
    ]).with_columns([
        pl.struct(["주소1","주소2_mod"]).map_elements(lambda d: join_addr(d["주소1"], d["주소2_mod"])).alias("주소_mod")
    ]).select([
        pl.col("연도"),
        pl.col("학번"),
        pl.col("이름"),
        pl.col("학과"),
        pl.col("주소1"),
        pl.col("주소2_mod").alias("주소2"),
        pl.col("주소_mod").alias("주소"),
    ])

    out_pdf = final_pl.to_pandas()
    out_pdf.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"[저장 완료] {out_path} (행수 {len(out_pdf):,})")

    out_pdf2 = trimmed_pl.to_pandas()
    out_pdf2.to_csv(out_path_trim, index=False, encoding="utf-8-sig")
    print(f"[저장 완료] {out_path_trim} (행수 {len(out_pdf2):,})")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("[오류]", e)
        sys.exit(1)

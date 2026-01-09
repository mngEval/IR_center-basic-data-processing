import os
import sys
import warnings
from typing import List, Optional, Dict, Set, Tuple

import pandas as pd
import polars as pl

warnings.filterwarnings("ignore")

# ================= 사용자 조건/상수 =================
CAMPUS_TARGET = "CM030.21"
CORS_TARGETS  = {'DB050.10200','DB050.10400','DB050.10600','DB050.15000','DB050.16000'}
STD_NO_MIN    = 2017000000
CNTY_EQ       = "C0012.001"   # 선택적 (있으면 필터)
ENT_DIV_NE    = "DB600.020"   # 선택적 (있으면 제외)
DPTMJR_EXCL   = {'DK020901','DK020902','DK021002','DK021001'}  # 제외 학과(전공) 코드

# 결과 파일
OUT_FILE = "학기별_학적상태v2.xlsx"

# ====== 상태 라벨/터미널 ======
TERMINAL_LOCK_SET: Set[str] = {'자퇴', '졸업', '제적', '수료', '이동'}
STATE_MAP: Dict[str, str] = {
    '수료':'수료','캠퍼스전입':'재학','재입학':'재학','신입학':'재학',
    '복학(군전역)':'재학','복학(일반)':'재학','복학(창업)':'재학',
    '복학(임신출산)':'재학','복학(육아)':'재학','복학(질병)':'재학',
    '재학(정학해제)':'재학','정학(재학中)':'재학','정학(휴학中)':'일반휴학',
    '편입학':'재학','캠퍼스전출':'이동',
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

# ================= Colab 기본 경로 =================
BASE_DIR = "/content"  # 필요 시 /content/drive/MyDrive/... 로 변경

# ================= 공통 유틸 =================
def ensure_exists(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(f"파일을 찾을 수 없습니다: {path}")

def pd_read_select_text(path: str, usecols: Optional[List[str]] = None) -> pd.DataFrame:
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

def resolve_actual_names(path: str, wanted_lower_to_stdname: Dict[str, str]) -> Dict[str, str]:
    cols = pd_read_header(path)
    lowmap = {c.lower(): c for c in cols}
    rename_map, missing = {}, []
    for low_name, std_name in wanted_lower_to_stdname.items():
        if low_name in lowmap:
            rename_map[lowmap[low_name]] = std_name
        else:
            missing.append(low_name)
    if missing:
        raise KeyError(f"컬럼을 찾을 수 없습니다: {missing}  (파일={os.path.basename(path)})")
    return rename_map

def resolve_optional_name(path: str, candidates: List[str], stdname: str) -> Dict[str, str]:
    cols = pd_read_header(path)
    lowmap = {c.lower(): c for c in cols}
    for low_name in candidates:
        if low_name in lowmap:
            return {lowmap[low_name]: stdname}
    return {}

def add_ay_as_from_date(df_pl: pl.DataFrame, date_col: str) -> pl.DataFrame:
    return df_pl.with_columns([
        pl.when(pl.col(date_col).dt.month() < 10)
          .then(pl.col(date_col).dt.year())
          .otherwise(pl.col(date_col).dt.year() + 1)
          .alias("AY"),
        pl.when(pl.col(date_col).dt.month() < 4).then(1)
          .when(pl.col(date_col).dt.month() < 10).then(2)
          .otherwise(1)
          .alias("AS"),
    ]).with_columns((pl.col("AY")*10 + pl.col("AS")).alias("AYSK"))

# ================= 파일 자동 탐색(하드코딩 제거) =================
def _extract_date_yyyymmdd_from_name(fname: str) -> Optional[int]:
    """
    파일명에서 8자리 날짜(YYYYMMDD)를 찾아 int로 반환.
    예) KIR_EDB_STD_BAS_20250902.csv -> 20250902
    없으면 None
    """
    base = os.path.splitext(os.path.basename(fname))[0]
    if "_" in base:
        tail = base.split("_")[-1]
        if len(tail) >= 8 and tail[:8].isdigit():
            return int(tail[:8])
    for i in range(0, max(0, len(base) - 7)):
        chunk = base[i:i+8]
        if chunk.isdigit():
            return int(chunk)
    return None

def pick_latest_file(
    base_dir: str,
    required_prefix: str,
    year_token: Optional[str] = "_2025",
    ext: str = ".csv"
) -> str:
    """
    base_dir 내에서 다음 조건을 만족하는 파일 중 '가장 최신' 하나를 선택.
    - 파일명이 required_prefix 로 시작
    - 확장자 ext 일치
    - year_token이 None이 아니면, 파일명에 year_token 포함 필수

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
        if year_token is not None and year_token not in fn:
            continue

        full = os.path.join(base_dir, fn)
        if os.path.isfile(full):
            date_key = _extract_date_yyyymmdd_from_name(fn)
            mtime = os.path.getmtime(full)
            candidates.append((date_key, mtime, full))

    if not candidates:
        token_msg = year_token if year_token is not None else "(제약 없음)"
        raise FileNotFoundError(
            f"[자동탐색 실패] 조건에 맞는 파일이 없습니다.\n"
            f"- BASE_DIR: {base_dir}\n"
            f"- prefix: {required_prefix}\n"
            f"- 포함 토큰: {token_msg}\n"
            f"- 확장자: {ext}\n"
            f"현재 폴더 파일 목록을 확인하세요."
        )

    with_date = [c for c in candidates if c[0] is not None]
    if with_date:
        with_date.sort(key=lambda x: (x[0], x[1]), reverse=True)
        return with_date[0][2]

    candidates.sort(key=lambda x: x[1], reverse=True)
    return candidates[0][2]

def resolve_input_files(base_dir: str) -> Dict[str, str]:
    """
    필요한 입력 파일을 prefix 기반으로 자동 선택.
    - CSV 4종: '_2025' 포함 파일 중 최신
    - 학제개편: '학제개편' prefix + .xlsx 최신 (연도 토큰 제한 없음)
    """
    paths = {
        "REG":   pick_latest_file(base_dir, "KIR_EDB_REGCHG_SUM_HIS_", year_token="_2025", ext=".csv"),
        "STD":   pick_latest_file(base_dir, "KIR_EDB_STD_BAS_",        year_token="_2025", ext=".csv"),
        "CODE":  pick_latest_file(base_dir, "KIR_CMN_COD_CD_",         year_token="_2025", ext=".csv"),
        "DEPT":  pick_latest_file(base_dir, "KIR_CMN_COD_DEPT_CD_",    year_token="_2025", ext=".csv"),
        "CURR":  pick_latest_file(base_dir, "학제개편",                 year_token=None,   ext=".xlsx"),
    }
    return paths

# ================= 로더 =================
def load_code_map_df(path_codemap: str) -> pl.DataFrame:
    ensure_exists(path_codemap)
    rename_map = resolve_actual_names(path_codemap, {"cmn_cd":"CMN_CD", "cd_nm":"CD_NM"})
    pdf = pd_read_select_text(path_codemap, list(rename_map.keys())).rename(columns=rename_map)
    for c in ["CMN_CD","CD_NM"]:
        pdf[c] = pdf[c].astype(str).str.strip()
    pdf = pdf[pdf["CMN_CD"].astype(bool)]
    return pl.from_pandas(pdf).unique(subset=["CMN_CD"], keep="first")

def load_dept_map_df(path_dept: str) -> pl.DataFrame:
    ensure_exists(path_dept)
    rename_map = resolve_actual_names(path_dept, {"dept_cd":"DEPT_CD", "dept_all_nm":"DEPT_ALL_NM"})
    pdf = pd_read_select_text(path_dept, list(rename_map.keys())).rename(columns=rename_map)
    for c in ["DEPT_CD","DEPT_ALL_NM"]:
        pdf[c] = pdf[c].astype(str).str.strip()
    pdf = pdf[pdf["DEPT_CD"].astype(bool)]
    return pl.from_pandas(pdf).unique(subset=["DEPT_CD"], keep="first")

def load_reg_events(reg_path: str, code_map: pl.DataFrame) -> pl.DataFrame:
    ensure_exists(reg_path)
    rename_map = resolve_actual_names(reg_path, {
        "std_no":"STD_NO", "str_dt":"STR_DT", "end_dt":"END_DT", "regchg_cd":"REGCHG_CD"
    })
    pdf = pd_read_select_text(reg_path, list(rename_map.keys())).rename(columns=rename_map)
    for c in ["STD_NO","STR_DT","END_DT","REGCHG_CD"]:
        pdf[c] = pdf[c].astype(str).str.strip()

    df = pl.from_pandas(pdf)
    df = df.with_columns([
        pl.col("STR_DT").str.slice(0,8).str.strptime(pl.Date, "%Y%m%d", strict=False).alias("STR_DT_dt"),
        pl.col("END_DT").str.slice(0,8).str.strptime(pl.Date, "%Y%m%d", strict=False).alias("END_DT_dt"),
    ]).filter(pl.col("STR_DT_dt").is_not_null())

    df = df.with_columns(
        pl.when(pl.col("END_DT_dt").is_null() | (pl.col("END_DT_dt") < pl.col("STR_DT_dt")))
          .then(pl.date(2999,12,31)).otherwise(pl.col("END_DT_dt")).alias("END_DT_eff")
    )

    code_map2 = code_map.rename({"CMN_CD":"REGCHG_CD","CD_NM":"REGCHG_CD_NM"})
    df = df.join(code_map2, on="REGCHG_CD", how="left")

    map_df = pl.DataFrame({"status_label": list(STATE_MAP.keys()), "last_state": list(STATE_MAP.values())})
    df = df.with_columns(pl.col("REGCHG_CD_NM").alias("status_label")).join(map_df, on="status_label", how="left")
    return df

def extract_admission_year(std_no: str, fallback_year: Optional[int]) -> Tuple[Optional[int], str]:
    s = (std_no or "").strip()
    if len(s) >= 4 and s[:4].isdigit():
        return int(s[:4]), "STD_NO_앞4자리"
    # 추측한 내용입니다: 이벤트 최소 STR_DT 기반 보정
    return fallback_year, "추정(최초 STR_DT 기반)"

def load_curriculum_map(xlsx_path: str, sheet_name: Optional[str] = None) -> Dict[str, str]:
    """
    학제개편.xlsx에서 '구학제(명칭)' → '신학제(명칭)' 매핑 딕셔너리를 로드.
    - sheet_name이 None이면 첫 시트를 사용.
    - 공백을 제거한 문자열 기준으로 매핑.
    - 컬럼명이 다르면 KeyError 발생.
    """
    ensure_exists(xlsx_path)
    df = pd.read_excel(xlsx_path, sheet_name=sheet_name, dtype=str)
    required_cols = {"구학제(명칭)", "신학제(명칭)"}
    if not required_cols.issubset(set(df.columns)):
        missing = required_cols - set(df.columns)
        raise KeyError(f"학제개편 매핑 엑셀에 필요한 컬럼이 없습니다: {missing}")

    df = df[["구학제(명칭)", "신학제(명칭)"]].copy()
    for c in df.columns:
        df[c] = df[c].astype(str).str.strip()
    df = df[df["구학제(명칭)"].astype(bool)]
    return dict(zip(df["구학제(명칭)"], df["신학제(명칭)"]))

def load_std_bas_filtered(std_path: str,
                          dept_map: pl.DataFrame,
                          code_map: pl.DataFrame,
                          events: pl.DataFrame,
                          curriculum_map: Optional[Dict[str, str]] = None) -> pl.DataFrame:
    """
    STD_BAS에서 필터링 후 [STD_NO, SEX_CD, 성별, 학과, 입학연도] 반환
    - 필수 필터:
        STD_NO >= STD_NO_MIN,
        CAMPUS_CD == CAMPUS_TARGET,
        CORS_CD ∈ CORS_TARGETS,
        STD_DIV_CD == "DB370.100"
    - 선택 필터:
        CNTY_CD == CNTY_EQ (컬럼 있으면)
        ENT_DIV_CD != ENT_DIV_NE (컬럼 있으면)
    - 제외: DPTMJR_CD ∈ DPTMJR_EXCL
    - 성별: SEX_CD → 코드표 매핑
    - 학과: DPTMJR_CD → DEPT_ALL_NM → (있다면) curriculum_map으로 최종 치환
    - 입학연도: STD_NO 앞 4자리 기본, 실패 시 이벤트 최소 STR_DT 연도 추정
    """
    ensure_exists(std_path)

    req_map = resolve_actual_names(std_path, {
        "std_no": "STD_NO",
        "campus_cd": "CAMPUS_CD",
        "cors_cd": "CORS_CD",
        "dptmjr_cd": "DPTMJR_CD",
        "std_div_cd": "STD_DIV_CD",
    })

    sex_map = resolve_optional_name(std_path, ["sex_cd", "gender_cd", "sex", "gender"], "SEX_CD")
    cnty_map = resolve_optional_name(std_path, ["cnty_cd", "country_cd", "nat_cd"], "CNTY_CD")
    ent_map  = resolve_optional_name(std_path, ["ent_div_cd", "ent_cd", "entrance_div_cd"], "ENT_DIV_CD")

    usecols = list(req_map.keys()) + list(sex_map.keys()) + list(cnty_map.keys()) + list(ent_map.keys())
    pdf = pd_read_select_text(std_path, usecols).rename(columns={**req_map, **sex_map, **cnty_map, **ent_map})

    for c in ["STD_NO", "CAMPUS_CD", "CORS_CD", "DPTMJR_CD", "STD_DIV_CD"]:
        pdf[c] = pdf[c].astype(str).str.strip()
    if "SEX_CD" in pdf.columns:
        pdf["SEX_CD"] = pdf["SEX_CD"].astype(str).str.strip()
    if "CNTY_CD" in pdf.columns:
        pdf["CNTY_CD"] = pdf["CNTY_CD"].astype(str).str.strip()
    if "ENT_DIV_CD" in pdf.columns:
        pdf["ENT_DIV_CD"] = pdf["ENT_DIV_CD"].astype(str).str.strip()

    s_std = pdf["STD_NO"].astype(str).str.strip().map(lambda x: int(x) if x.isdigit() else 0).astype(int)
    mask = (
        (s_std >= STD_NO_MIN) &
        (pdf["CAMPUS_CD"] == CAMPUS_TARGET) &
        (pdf["CORS_CD"].isin(CORS_TARGETS)) &
        (pdf["STD_DIV_CD"] == "DB370.100")
    )
    if "CNTY_CD" in pdf.columns:
        mask = mask & (pdf["CNTY_CD"] == CNTY_EQ)
    if "ENT_DIV_CD" in pdf.columns:
        mask = mask & (pdf["ENT_DIV_CD"] != ENT_DIV_NE)

    df_ok = pdf.loc[mask, ["STD_NO", "DPTMJR_CD"] + (["SEX_CD"] if "SEX_CD" in pdf.columns else [])].drop_duplicates()

    if not df_ok.empty:
        df_ok = df_ok[~df_ok["DPTMJR_CD"].isin(DPTMJR_EXCL)]

    dept_pdf = dept_map.to_pandas()
    out = df_ok.merge(dept_pdf[["DEPT_CD", "DEPT_ALL_NM"]], left_on="DPTMJR_CD", right_on="DEPT_CD", how="left")
    out["학과"] = out["DEPT_ALL_NM"].where(out["DEPT_ALL_NM"].astype(str).str.strip().astype(bool), "확실하지 않음")

    if curriculum_map:
        out["학과"] = out["학과"].astype(str).str.strip()
        out["학과"] = out["학과"].map(lambda v: curriculum_map.get(v, v))
        out["학과"] = out["학과"].astype(str).str.strip()
        out.loc[~out["학과"].astype(str).str.strip().astype(bool), "학과"] = "확실하지 않음"

    if "SEX_CD" in out.columns:
        code_pdf = code_map.to_pandas()
        out = out.merge(code_pdf.rename(columns={"CMN_CD": "SEX_CD", "CD_NM": "성별"}), on="SEX_CD", how="left")
        out["성별"] = out["성별"].where(out["성별"].astype(str).str.strip().astype(bool), "확실하지 않음")
    else:
        out["SEX_CD"] = ""
        out["성별"] = "확실하지 않음"

    ev_min = (
        events.select(["STD_NO", "STR_DT_dt"])
              .group_by("STD_NO").agg(pl.col("STR_DT_dt").min().alias("MIN_STR"))
              .sort("STD_NO")
              .to_pandas()
    )
    out = out.merge(ev_min, on="STD_NO", how="left")
    years, srcs = [], []
    for std_no, min_dt in zip(out["STD_NO"], out["MIN_STR"]):
        fallback_year = int(min_dt.year) if pd.notnull(min_dt) else None
        y, src = extract_admission_year(str(std_no), fallback_year)
        years.append(y)
        srcs.append(src)
    out["입학연도"] = years
    out["입학연도_출처"] = srcs
    out.loc[out["입학연도"].isna(), "입학연도_출처"] = "알 수 없습니다"

    return pl.from_pandas(out[["STD_NO", "SEX_CD", "성별", "학과", "입학연도", "입학연도_출처"]])

# ================= 상태 스냅샷 =================
def build_term_events(df_events: pl.DataFrame) -> pl.DataFrame:
    df_term = add_ay_as_from_date(df_events, "STR_DT_dt")
    term_last = (
        df_term.sort(["STD_NO","AY","AS","STR_DT_dt"])
               .group_by(["STD_NO","AY","AS"])
               .agg([
                   pl.col("STR_DT_dt").last().alias("last_STR"),
                   pl.col("END_DT_eff").last().alias("last_END"),
                   pl.col("last_state").last().alias("last_state")
               ])
               .with_columns((pl.col("AY")*10 + pl.col("AS")).alias("AYSK"))
               .sort(["STD_NO","AYSK"])
    )
    return term_last

def four_terms_for_year(yr: Optional[float]) -> List[Tuple[int,int,int]]:
    if yr is None:
        return []
    y = int(float(yr))
    terms = [(y,1),(y,2),(y+1,1),(y+1,2)]
    return [(ay,as_, ay*10+as_) for ay,as_ in terms]

def compute_states_for_first_two_years(df_events: pl.DataFrame, targets: pl.DataFrame) -> pd.DataFrame:
    """
    출력: 학번, 성별, 학과, 학기, 재학상태
    (중복 발생 원인 제거: merge로 term_YSK 붙이지 않고 matched 내부의 term_YSK로 정렬 후 제거)
    """
    if targets.height == 0:
        return pd.DataFrame(columns=["학번","성별","학과","학기","재학상태"])

    term_last = build_term_events(df_events)
    events_small = (
        term_last.select(["STD_NO","AYSK","last_state"])
                 .rename({"AYSK":"term_YSK"})
                 .sort(["STD_NO","term_YSK"])
    )

    tgt_pdf = targets.to_pandas()
    rows = []
    for _, r in tgt_pdf.iterrows():
        std = str(r["STD_NO"]).strip()
        sex = r["성별"]
        dept= r["학과"]
        yr  = r["입학연도"] if pd.notnull(r["입학연도"]) else None
        for ay, as_, aysk in four_terms_for_year(yr):
            rows.append((std, sex, dept, ay, as_, aysk))

    if not rows:
        return pd.DataFrame(columns=["학번","성별","학과","학기","재학상태"])

    snaps = (
        pl.DataFrame(rows, schema=["STD_NO","성별","학과","AY","AS","term_YSK"])
          .sort(["STD_NO","term_YSK"])
    )

    matched = snaps.join_asof(
        events_small,
        left_on="term_YSK",
        right_on="term_YSK",
        by="STD_NO",
        strategy="backward"
    ).with_columns(
        pl.when(pl.col("last_state").is_null())
          .then(pl.lit("알 수 없습니다"))
          .otherwise(pl.col("last_state"))
          .alias("재학상태")
    )

    out = (
        matched.with_columns(
            (pl.col("AY").cast(pl.Int64).cast(pl.Utf8) + "_" + pl.col("AS").cast(pl.Int64).cast(pl.Utf8)).alias("학기")
        )
        .select([pl.col("STD_NO").alias("학번"), "성별","학과","학기","재학상태","term_YSK"])
        .sort(["학번","term_YSK"])
        .drop(["term_YSK"])
        .unique(maintain_order=True)
        .to_pandas()
    )

    out = out.drop_duplicates(subset=["학번","학기"], ignore_index=True)
    return out

# ================= 메인 =================
def main():
    try:
        # 0) 입력 파일 자동 탐색
        paths = resolve_input_files(BASE_DIR)
        reg_path  = paths["REG"]
        std_path  = paths["STD"]
        code_path = paths["CODE"]
        dept_path = paths["DEPT"]
        cur_path  = paths["CURR"]

        for p in [reg_path, std_path, code_path, dept_path]:
            ensure_exists(p)

        print("==== 자동 선택된 입력 파일 ====")
        print(f"- REG   : {os.path.basename(reg_path)}")
        print(f"- STD   : {os.path.basename(std_path)}")
        print(f"- CODE  : {os.path.basename(code_path)}")
        print(f"- DEPT  : {os.path.basename(dept_path)}")
        print(f"- CURR  : {os.path.basename(cur_path)}")
        print("============================\n")

        # 1) 공통 테이블 로드
        code_map  = load_code_map_df(code_path)
        dept_map  = load_dept_map_df(dept_path)
        df_events = load_reg_events(reg_path, code_map)

        # 2) 학제개편 매핑 로드 (옵셔널 적용)
        try:
            curriculum_map = load_curriculum_map(cur_path)
        except Exception as e:
            print(f"[경고] 학제개편 매핑을 적용하지 않습니다: {e}")
            curriculum_map = None

        # 3) 대상자 로드 (+ 학제개편 치환 적용)
        targets = load_std_bas_filtered(std_path, dept_map, code_map, df_events,
                                        curriculum_map=curriculum_map)

        if targets.height == 0:
            print("[알림] STD_BAS 조건을 만족하는 학번이 없습니다.")
            out_df = pd.DataFrame(columns=["학번","성별","학과","학기","재학상태"])
            out_df.to_excel(os.path.join(BASE_DIR, OUT_FILE), index=False)
            print(f"[저장 완료] {OUT_FILE} (행수 0)")
            return

        out_df = compute_states_for_first_two_years(df_events, targets)

        out_df = out_df.drop_duplicates(subset=["학번","학기"], ignore_index=True)

        out_path = os.path.join(BASE_DIR, OUT_FILE)
        out_df.to_excel(out_path, index=False)
        print(f"[저장 완료] {OUT_FILE} (행수 {len(out_df):,})")

        tgt_pdf = targets.to_pandas()
        unknown_year = int((pd.isna(tgt_pdf["입학연도"])).sum())
        guessed = int((tgt_pdf["입학연도_출처"] == "추정(최초 STR_DT 기반)").sum())
        print(f"[요약] 대상 학생 수: {targets.height:,}, 입학연도 미확정: {unknown_year:,}, 추정 사용: {guessed:,}")

    except Exception as e:
        print("[오류]", e)
        sys.exit(1)

if __name__ == "__main__":
    main()

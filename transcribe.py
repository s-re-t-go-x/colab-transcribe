import ctypes
import hashlib
import importlib
import importlib.util
import json
import logging
import re
import shutil
import subprocess
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from zoneinfo import ZoneInfo

logging.getLogger("google_auth_httplib2").setLevel(logging.ERROR)


# ====== 默认配置（通过 Colab 薄壳传入 CONFIG 覆盖，仓库内不存放任何真实 ID） ======
DEFAULT_CONFIG = {
    "FOLDER_ID": "",               # 录音文件夹 ID 或链接
    "SPREADSHEET_ID": "",          # 目标表格 ID 或链接
    "TRANSCRIBE_LANG": "vi",       # "vi" 越语 | "hmn" 苗语 | "ne" 尼泊尔语 | "ko" 韩语等
    "HMONG_MODEL_FILE_ID": "",     # 仅当 TRANSCRIBE_LANG = "hmn" 时需要（ct2-hmong.tar 的 Drive ID 或链接）
    "TEMPLATE_SHEET": "模板",      # 格式模板，脚本不会往此表写数据
    "AUTO_CREATE_SHEET": True,
    "TIMEZONE": "Asia/Ho_Chi_Minh",
    "DEFAULT_DAYS": 2,             # 含今天。输入 0 可列出全部
    "TITLE_SUFFIX": "录音翻译",    # 自动命名后缀，不需要可改为 ""
    "BEAM_SIZE": 5,
    "BATCH_SIZE": 32,
    # 自定义文件名日期识别格式（带年份 %Y 的格式会自动优先匹配，避免去年同月日误入）
    "DATE_FORMATS": [
        "%Y-%m-%d",     # 例：2026-12-23
        "%Y%m%d",       # 例：20261223
        "%m-%d",        # 例：12-23
    ],
}

FOLDER_ID = DEFAULT_CONFIG["FOLDER_ID"]
SPREADSHEET_ID = DEFAULT_CONFIG["SPREADSHEET_ID"]
TRANSCRIBE_LANG = DEFAULT_CONFIG["TRANSCRIBE_LANG"]
HMONG_MODEL_FILE_ID = DEFAULT_CONFIG["HMONG_MODEL_FILE_ID"]
TEMPLATE_SHEET = DEFAULT_CONFIG["TEMPLATE_SHEET"]
AUTO_CREATE_SHEET = DEFAULT_CONFIG["AUTO_CREATE_SHEET"]
TIMEZONE = DEFAULT_CONFIG["TIMEZONE"]
DEFAULT_DAYS = DEFAULT_CONFIG["DEFAULT_DAYS"]
TITLE_SUFFIX = DEFAULT_CONFIG["TITLE_SUFFIX"]
BEAM_SIZE = DEFAULT_CONFIG["BEAM_SIZE"]
BATCH_SIZE = DEFAULT_CONFIG["BATCH_SIZE"]
DATE_FORMATS = list(DEFAULT_CONFIG["DATE_FORMATS"])

HMONG_MODEL_DIR = Path("/content/ct2-hmong")
JOURNAL_SHEET = "_转录任务"
JOURNAL_HEADER = "colab-transcribe-journal-v1"
QUEUED, READY, DONE, CANCELLED = "待转录", "待写表", "已完成", "已取消"
PENDING = (QUEUED, READY)
INVALID_TITLE = re.compile(r"[\[\]:*?/\\\x00-\x1f]")
DRIVE_FIELDS = "id,name,webViewLink,headRevisionId,md5Checksum,version"


def apply_config(config=None):
    merged = {k: list(v) if isinstance(v, list) else v for k, v in DEFAULT_CONFIG.items()}
    if config is not None:
        if not isinstance(config, dict):
            raise ValueError("CONFIG 必须是字典（dict）。")
        unknown = sorted(set(config) - set(DEFAULT_CONFIG))
        if unknown:
            raise ValueError(f"CONFIG 中存在未识别的配置项：{', '.join(unknown)}")
        for key, value in config.items():
            if value is not None:
                merged[key] = list(value) if isinstance(value, list) else value
    globals().update(merged)


def get_preset(lang):
    code = (lang or "").strip().lower()
    if not code:
        raise ValueError('请先在 CONFIG 中填写 TRANSCRIBE_LANG，例如 "vi"、"hmn"、"ne"、"ko"。')
    if code == "hmn":
        return {
            "label": "苗语 (hmn)",
            "model": "drive:hmong",
            "language": "en",           # 该微调模型训练时借用了 en token 代表苗语
            "without_timestamps": True, # 模型未训时间戳，改由 VAD 提供每段起止时间
            "chunk_length": 30,
            "batch_size_gpu": min(BATCH_SIZE, 16),
        }
    if code == "ne":
        return {
            "label": "尼泊尔语 (ne · 微调 Turbo)",
            "model": "kiranpantha/whisper-large-v3-turbo-nepali-ctranslate2",
            "language": "ne",
            "without_timestamps": True, # 模型未训时间戳，改由 VAD 提供每段起止时间
            "chunk_length": 30,
            "batch_size_gpu": min(BATCH_SIZE, 12),
        }
    return {
        "label": f"{code} (large-v3-turbo)",
        "model": "large-v3-turbo",
        "language": code,
        "without_timestamps": False,
        "chunk_length": 30,
        "batch_size_gpu": BATCH_SIZE,
    }


def extract_drive_id(raw):
    text = str(raw or "").strip()
    match = re.search(r"/(?:folders|d)/([A-Za-z0-9_-]+)|[?&]id=([A-Za-z0-9_-]+)", text)
    candidate = (match.group(1) or match.group(2)) if match else text
    return candidate if re.fullmatch(r"[A-Za-z0-9_-]+", candidate) else None


def _format_to_regex(fmt):
    pattern = re.escape(fmt)
    pattern = (
        pattern.replace("%Y", r"(?P<Y>\d{4})")
               .replace("%m", r"(?P<m>\d{2})")
               .replace("%d", r"(?P<d>\d{2})")
    )
    return re.compile(rf"(?<!\d){pattern}(?!\d)")


def recording_date(name, today):
    # 带年份的完整格式优先，避免去年的文件因月日相同而被选进今年。
    for fmt in sorted(DATE_FORMATS, key=lambda f: "%Y" not in f):
        for match in _format_to_regex(fmt).finditer(name):
            groups = match.groupdict()
            month, day = int(groups["m"]), int(groups["d"])
            if "Y" in groups:
                try:
                    return date(int(groups["Y"]), month, day)
                except ValueError:
                    continue
            # 只有月日时取截至今天最近一次出现的该日期，兼容跨年和闰日。
            for year in range(today.year, today.year - 9, -1):
                try:
                    candidate = date(year, month, day)
                except ValueError:
                    continue
                if candidate <= today:
                    return candidate
    return None


def parse_selection(raw, total):
    raw = raw.strip().lower().replace("，", ",")
    if raw in ("a", "all", "*"):
        return list(range(total))
    indices = []
    for part in raw.split(","):
        match = re.fullmatch(r"(\d+)(?:\s*-\s*(\d+))?", part.strip())
        if not match:
            raise ValueError("请输入编号或范围，例如 1,3-5；全部输入 all。")
        start = int(match[1])
        end = int(match[2] or match[1])
        if not 1 <= start <= end <= total:
            raise ValueError(f"编号范围 {start}-{end} 无效，可选 1~{total}。")
        indices.extend(range(start - 1, end))
    return list(dict.fromkeys(indices))


def file_revision(file):
    if file.get("headRevisionId"):
        return "head:" + file["headRevisionId"]
    if file.get("md5Checksum"):
        return "md5:" + file["md5Checksum"]
    if file.get("version"):
        return "version:" + file["version"]
    raise ValueError(f"Drive 未返回文件版本，无法登记任务：{file['name']}")


def list_recordings(drive, days, today):
    page_token = None
    first_day = today - timedelta(days=min(days - 1, today.toordinal() - 1)) if days else None
    files = []
    while True:
        page = drive.files().list(
            q=(
                f"'{FOLDER_ID}' in parents and trashed = false "
                "and mimeType != 'application/vnd.google-apps.folder' "
                "and mimeType != 'application/vnd.google-apps.shortcut'"
            ),
            fields=f"nextPageToken,files({DRIVE_FIELDS})",
            orderBy="modifiedTime desc",
            pageSize=1000,
            pageToken=page_token,
            supportsAllDrives=True,
            includeItemsFromAllDrives=True,
        ).execute(num_retries=3)
        for file in page.get("files", []):
            if not file["name"].lower().endswith(".mp3"):
                continue
            if first_day is not None:
                day = recording_date(file["name"], today)
                if day is None or not first_day <= day <= today:
                    continue
            files.append(file)
        page_token = page.get("nextPageToken")
        if not page_token:
            return files


def source_link(file):
    return file.get("webViewLink") or f"https://drive.google.com/open?id={file['id']}"


def default_title(file):
    stem = INVALID_TITLE.sub("_", file["name"][:-4]).strip(" '") or "录音"
    limit = 100 - len(TITLE_SUFFIX)
    return (stem[:limit].rstrip(" '") or "录音") + TITLE_SUFFIX


def default_titles(files):
    titles = []
    used = {TEMPLATE_SHEET.casefold(), JOURNAL_SHEET.casefold()}
    for file in files:
        base = default_title(file)
        title = base
        seq = 2
        while title.casefold() in used:
            suffix = f" ({seq})"
            title = (base[:100 - len(suffix)].rstrip(" '") or "录音") + suffix
            seq += 1
        used.add(title.casefold())
        titles.append(title)
    return titles


def quoted_sheet(title):
    return "'" + title.replace("'", "''") + "'"


def compact_json(data):
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def output_signature(values):
    return hashlib.sha256(compact_json(values).encode("utf-8")).hexdigest()


def string_cell(value):
    return {"userEnteredValue": {"stringValue": value}}


def value_range(sheet_id, row, column, end_row, end_column):
    return {
        "sheetId": sheet_id, "startRowIndex": row, "endRowIndex": end_row,
        "startColumnIndex": column, "endColumnIndex": end_column,
    }


def update_values(area, rows, fields="userEnteredValue"):
    return {"updateCells": {
        "range": area, "rows": [{"values": row} for row in rows], "fields": fields,
    }}


def resize_requests(sheet, rows, columns):
    current = sheet["gridProperties"]
    updates = {}
    if rows > current["rowCount"]:
        updates["rowCount"] = rows
    if columns > current["columnCount"]:
        updates["columnCount"] = columns
    if not updates:
        return []
    return [{"updateSheetProperties": {
        "properties": {"sheetId": sheet["sheetId"], "gridProperties": updates},
        "fields": ",".join(f"gridProperties.{key}" for key in updates),
    }}]


def apply_local_resize(sheet, rows, columns):
    grid = sheet["gridProperties"]
    grid["rowCount"] = max(grid["rowCount"], rows)
    grid["columnCount"] = max(grid["columnCount"], columns)


def _http_status(error):
    return getattr(getattr(error, "resp", None), "status", None)


def _call_sheets(request_fn, *, retries=3):
    for attempt in range(retries + 1):
        try:
            return request_fn().execute(num_retries=retries)
        except Exception as error:
            if _http_status(error) == 429 and attempt < retries:
                wait = 15 * (attempt + 1)
                print(f"  触发 Sheets 频控（429），等待 {wait} 秒后重试...")
                time.sleep(wait)
                continue
            raise


class Workbook:
    def __init__(self, sheets):
        self.sheets = sheets

    def tabs(self):
        result = _call_sheets(lambda: self.sheets.get(
            spreadsheetId=SPREADSHEET_ID,
            fields="sheets(properties(sheetId,title,sheetType,gridProperties(rowCount,columnCount)))",
        ))
        return {tab["properties"]["sheetId"]: tab["properties"] for tab in result["sheets"]}

    def values(self, ranges):
        out = []
        batch = []
        budget = 0
        for item in ranges:
            cost = len(item.encode("utf-8")) * 3 + 12
            if batch and budget + cost > 6000:
                result = _call_sheets(lambda b=batch: self.sheets.values().batchGet(
                    spreadsheetId=SPREADSHEET_ID, ranges=b, valueRenderOption="FORMULA",
                ))
                out.extend(vr.get("values", []) for vr in result["valueRanges"])
                batch = []
                budget = 0
            batch.append(item)
            budget += cost
        if batch:
            result = _call_sheets(lambda b=batch: self.sheets.values().batchGet(
                spreadsheetId=SPREADSHEET_ID, ranges=b, valueRenderOption="FORMULA",
            ))
            out.extend(vr.get("values", []) for vr in result["valueRanges"])
        return out

    def output_values_batch(self, tab_list):
        ranges = []
        slots = []
        for tab in tab_list:
            title = quoted_sheet(tab["title"])
            start = len(ranges)
            ranges.append(f"{title}!A:A")
            has_c1 = tab["gridProperties"]["columnCount"] >= 3
            if has_c1:
                ranges.append(f"{title}!C1")
            slots.append((tab["sheetId"], start, has_c1))
        if not ranges:
            return {}
        fetched = self.values(ranges)
        return {
            sheet_id: [fetched[start], fetched[start + 1] if has_c1 else []]
            for sheet_id, start, has_c1 in slots
        }

    def output_values(self, tab):
        return self.output_values_batch([tab])[tab["sheetId"]]

    def submit(self, requests, *, retries=3):
        return _call_sheets(lambda: self.sheets.batchUpdate(
            spreadsheetId=SPREADSHEET_ID, body={"requests": requests},
        ), retries=retries)

    def journal(self, tabs):
        tab = next((tab for tab in tabs.values() if tab["title"] == JOURNAL_SHEET), None)
        if tab is None:
            return None, []
        rows, = self.values([quoted_sheet(JOURNAL_SHEET)])
        if not rows or rows[0] != [JOURNAL_HEADER]:
            raise ValueError(f"工作表 {JOURNAL_SHEET} 的表头不匹配，请保留或恢复原任务表。")
        jobs = []
        for row_index, row in enumerate(rows[1:], 1):
            if row and row[0]:
                jobs.append((row_index, json.loads(row[0]), row[1:]))
            elif row:
                raise ValueError(f"任务表第 {row_index + 1} 行缺少任务信息。")
        return tab, jobs


def journal_update(sheet_id, row, job, chunks=(), *, clear_chunks=0):
    cells = [string_cell(compact_json(job))] + [string_cell(chunk) for chunk in chunks]
    area = value_range(sheet_id, row, 0, row + 1, max(len(cells), 1 + clear_chunks))
    return update_values(area, [cells])


def cache_transcript(book, journal_id, row, job, lines, tabs):
    serialized = compact_json(lines)
    chunks = [serialized[i:i + 18000] for i in range(0, len(serialized), 18000)]
    pending = dict(job, status=READY)
    journal_tab = tabs[journal_id]
    requests = resize_requests(journal_tab, row + 1, 1 + len(chunks))
    requests.append(journal_update(journal_id, row, pending, chunks))
    book.submit(requests)
    apply_local_resize(journal_tab, row + 1, 1 + len(chunks))
    return pending, chunks


def publish(book, journal_id, row, job, chunks, tabs):
    if not chunks:
        raise ValueError("任务表里缺少转录稿。可取消该任务后重新建立。")
    lines = json.loads("".join(chunks))
    if not lines or not isinstance(lines, list) or not all(isinstance(line, str) for line in lines):
        raise ValueError("缓存转录稿格式无效。")
    tab = tabs.get(job["sheet_id"])
    if tab is None:
        tabs.clear()
        tabs.update(book.tabs())
        tab = tabs.get(job["sheet_id"])
    if tab is None:
        raise ValueError("目标工作表已删除。可取消该任务后重新建立。")
    try:
        existing = book.output_values(tab)
    except Exception as error:
        if _http_status(error) != 400:
            raise
        tabs.clear()
        tabs.update(book.tabs())
        tab = tabs.get(job["sheet_id"])
        if tab is None:
            raise ValueError("目标工作表已删除。可取消该任务后重新建立。")
        existing = book.output_values(tab)
    if output_signature(existing) != job["before"]:
        raise ValueError("目标 A 列或 C1 在登记后已改变。若仍要覆盖，请取消本任务并重新选择。")

    output = ["原文", *lines]
    last_row = max(len(existing[0]), len(output))
    sheet_id = tab["sheetId"]
    requests = resize_requests(tab, last_row, 3)
    requests.append(update_values(
        value_range(sheet_id, 0, 0, last_row, 1), [[string_cell(line)] for line in output],
    ))
    linked_title = string_cell(job["name"])
    linked_title["userEnteredFormat"] = {"textFormat": {"link": {"uri": job["link"]}}}
    requests.append(update_values(
        value_range(sheet_id, 0, 2, 1, 3), [[linked_title]],
        "userEnteredValue,userEnteredFormat.textFormat.link",
    ))
    signature = output_signature([[[line] for line in output], [[job["name"]]]])
    completed = dict(job, status=DONE, output=signature)
    requests.append(journal_update(journal_id, row, completed, clear_chunks=len(chunks)))
    book.submit(requests)
    apply_local_resize(tab, last_row, 3)
    return len(lines)


def plan_jobs(book, tabs, journal, jobs, files, titles, preset):
    by_title = {tab["title"].casefold(): tab for tab in tabs.values()}
    reserved = {TEMPLATE_SHEET.casefold(), JOURNAL_SHEET.casefold()}
    folded = [title.casefold() for title in titles]
    if len(titles) != len(files) or len(set(folded)) != len(titles):
        raise ValueError("工作表名称数量必须和文件数一致，且不能重复。")
    if any(not title or len(title) > 100 or INVALID_TITLE.search(title) for title in titles):
        raise ValueError("工作表名称不能为空、超过 100 字符或包含 []:*?/\\。")
    if reserved.intersection(folded):
        raise ValueError("模板表和任务表不能用作转录目标。")

    pending_by_tab = {job["sheet_id"]: job for _, job, _ in jobs if job["status"] in PENDING}
    last_done = {job["sheet_id"]: job for _, job, _ in jobs if job["status"] == DONE}
    existing_tabs = []
    for title in titles:
        tab = by_title.get(title.casefold())
        if tab is None:
            continue
        if tab["sheetType"] != "GRID":
            raise ValueError(f"目标 {tab['title']} 不是普通工作表。")
        if tab["sheetId"] in pending_by_tab:
            raise ValueError(f"{tab['title']} 有未完成任务，请先续跑或取消该任务。")
        existing_tabs.append(tab)
    existing_by_id = book.output_values_batch(existing_tabs)

    next_id = (i for i in range(1, 2**31) if i not in tabs)
    next_row = max((row for row, _, _ in jobs), default=0) + 1
    options = {
        "model": preset["model"],
        "language": preset["language"],
        "beam": BEAM_SIZE,
        "vad": True,
        "without_timestamps": preset["without_timestamps"],
        "chunk_length": preset["chunk_length"],
        "batch_size_gpu": preset["batch_size_gpu"],
    }
    planned = []
    creates = []
    overwrites = []
    print(f"\n【任务规划 · {preset['label']}】")
    for file, title in zip(files, titles):
        revision = file_revision(file)
        tab = by_title.get(title.casefold())
        if tab is not None:
            sheet_id = tab["sheetId"]
            title = tab["title"]
            existing = existing_by_id[sheet_id]
            previous = last_done.get(sheet_id, {})
            same_job = (file["id"], revision, options)
            previous_job = (previous.get("file_id"), previous.get("revision"), previous.get("options"))
            if same_job == previous_job and output_signature(existing) == previous.get("output"):
                print(f"  已完成，跳过  {file['name']} → {title}")
                continue
            if any(existing):
                overwrites.append(title)
        else:
            template = by_title.get(TEMPLATE_SHEET.casefold())
            if not AUTO_CREATE_SHEET or not template or template["sheetType"] != "GRID":
                raise ValueError(f"无法新建 {title}。请检查模板表 {TEMPLATE_SHEET} 和 AUTO_CREATE_SHEET。")
            sheet_id = next(next_id)
            creates.append({"duplicateSheet": {
                "sourceSheetId": template["sheetId"], "newSheetId": sheet_id, "newSheetName": title,
            }})
            creates.append({"updateSheetProperties": {
                "properties": {"sheetId": sheet_id, "hidden": False}, "fields": "hidden",
            }})
            grid = template["gridProperties"]
            creates.append(update_values(value_range(sheet_id, 0, 0, grid["rowCount"], 1), []))
            if grid["columnCount"] >= 3:
                creates.append(update_values(
                    value_range(sheet_id, 0, 2, 1, 3), [],
                    "userEnteredValue,userEnteredFormat.textFormat.link",
                ))
            existing = [[], []]
        job = {
            "status": QUEUED, "sheet_id": sheet_id, "title": title, "file_id": file["id"],
            "name": file["name"], "link": source_link(file), "revision": revision,
            "options": options, "before": output_signature(existing),
        }
        print(f"  {file['name']} → {title}")
        planned.append((next_row, job, []))
        next_row += 1

    if not planned:
        return None, []
    if overwrites:
        print("\n将替换以下工作表的 A 列和 C1：" + "、".join(overwrites))
        if input("输入 y 确认覆盖，其他输入取消本批任务：").strip().lower() not in ("y", "yes", "覆盖"):
            return None, []

    requests = creates
    if journal is None:
        journal_id = next(next_id)
        requests.append({"addSheet": {"properties": {
            "sheetId": journal_id, "title": JOURNAL_SHEET, "hidden": True,
            "gridProperties": {"rowCount": max(100, next_row), "columnCount": 2},
        }}})
        requests.append(update_values(value_range(journal_id, 0, 0, 1, 1), [[string_cell(JOURNAL_HEADER)]]))
    else:
        journal_id = journal["sheetId"]
        requests.extend(resize_requests(journal, next_row, 1))
    requests.extend(journal_update(journal_id, row, job) for row, job, _ in planned)
    book.submit(requests, retries=0)
    return journal_id, planned


def check_revision(drive, job):
    file = drive.files().get(
        fileId=job["file_id"], fields=f"{DRIVE_FIELDS},trashed", supportsAllDrives=True,
    ).execute(num_retries=3)
    if file.get("trashed") or file_revision(file) != job["revision"]:
        raise ValueError("源文件已更新或移入回收站。请取消本任务，再选择需要转录的文件版本。")


def download(make_drive, job, path):
    from googleapiclient.http import MediaIoBaseDownload

    with make_drive() as drive:
        check_revision(drive, job)
        media = drive.files().get_media(fileId=job["file_id"], supportsAllDrives=True)
        with path.open("wb") as handle:
            downloader = MediaIoBaseDownload(handle, media, chunksize=8 * 1024 * 1024)
            done = False
            while not done:
                _, done = downloader.next_chunk(num_retries=3)
        check_revision(drive, job)
    return path


def extract_model_tar(tar_path, target_dir):
    with tarfile.open(tar_path) as archive:
        members = archive.getmembers()
        top_dirs = {Path(m.name).parts[0] for m in members if Path(m.name).parts}
        dest = target_dir.parent if top_dirs == {target_dir.name} else target_dir
        dest.mkdir(parents=True, exist_ok=True)
        dest_root = dest.resolve()
        for member in members:
            resolved = (dest / member.name).resolve()
            if not resolved.is_relative_to(dest_root):
                raise RuntimeError(f"模型包内包含异常路径：{member.name}")
        archive.extractall(dest)


def resolve_model_path(make_drive, target_model):
    if target_model != "drive:hmong":
        return target_model
    if (HMONG_MODEL_DIR / "model.bin").exists():
        return str(HMONG_MODEL_DIR)
    model_file_id = extract_drive_id(HMONG_MODEL_FILE_ID)
    if not model_file_id:
        raise RuntimeError("请先在 CONFIG 中填入 HMONG_MODEL_FILE_ID（ct2-hmong.tar 的 Drive ID 或链接）。")
    from googleapiclient.http import MediaIoBaseDownload

    tar_path = Path("/content/ct2-hmong.tar")
    print("\n正在从 Google Drive 下载苗语模型包（约 1.6 GB）...")
    with make_drive() as drive:
        req = drive.files().get_media(fileId=model_file_id, supportsAllDrives=True)
        with tar_path.open("wb") as handle:
            dl = MediaIoBaseDownload(handle, req, chunksize=32 * 1024 * 1024)
            done = False
            while not done:
                _, done = dl.next_chunk(num_retries=3)
    print("正在解压苗语模型...")
    try:
        extract_model_tar(tar_path, HMONG_MODEL_DIR)
    finally:
        tar_path.unlink(missing_ok=True)
    if not (HMONG_MODEL_DIR / "model.bin").exists():
        raise RuntimeError("解压后的苗语模型包缺少 model.bin，请确认上传的是 ct2-hmong.tar。")
    return str(HMONG_MODEL_DIR)


def _cuda_libs_ready():
    for library in ("libcublasLt.so.12", "libcublas.so.12", "libcudnn.so.9", "libcudnn_ops.so.9"):
        try:
            ctypes.CDLL(library, mode=ctypes.RTLD_GLOBAL)
        except OSError:
            return False
    return True


def _find_nvidia_dir(pkg, marker):
    rel = Path(*pkg.split("."))
    for base in sys.path:
        candidate = Path(base) / rel
        if (candidate / marker).exists():
            return candidate
    try:
        spec = importlib.util.find_spec(pkg)
    except ModuleNotFoundError:
        return None
    if not spec or not spec.submodule_search_locations:
        return None
    return next((Path(p) for p in spec.submodule_search_locations if (Path(p) / marker).exists()), None)


def prepare_inference():
    gpu_tool = shutil.which("nvidia-smi")
    use_gpu = bool(gpu_tool and subprocess.run(
        [gpu_tool, "-L"], capture_output=True, text=True,
    ).stdout.strip().startswith("GPU "))
    has_whisper = importlib.util.find_spec("faster_whisper") is not None
    cuda_ready = _cuda_libs_ready() if use_gpu else True
    if has_whisper and cuda_ready:
        return use_gpu

    dependencies = []
    if not has_whisper:
        dependencies += ["faster-whisper", "av<19"]
    if use_gpu and not cuda_ready:
        if _find_nvidia_dir("nvidia.cublas.lib", "libcublas.so.12") is None:
            dependencies.append("nvidia-cublas-cu12")
        if _find_nvidia_dir("nvidia.cudnn.lib", "libcudnn.so.9") is None:
            dependencies.append("nvidia-cudnn-cu12==9.*")
    if dependencies:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *dependencies], check=True)
        importlib.invalidate_caches()

    if use_gpu and not cuda_ready:
        cublas_dir = _find_nvidia_dir("nvidia.cublas.lib", "libcublas.so.12")
        cudnn_dir = _find_nvidia_dir("nvidia.cudnn.lib", "libcudnn.so.9")
        if not cublas_dir or not cudnn_dir:
            raise RuntimeError("未找到 CUDA 12 / cuDNN 9 动态库目录，请检查 Colab GPU 运行时环境。")
        Path("/etc/ld.so.conf.d/nvidia_cu12.conf").write_text(f"{cublas_dir}\n{cudnn_dir}\n")
        subprocess.run(["ldconfig"], check=True)
        for directory, library in (
            (cublas_dir, "libcublasLt.so.12"),
            (cublas_dir, "libcublas.so.12"),
            (cudnn_dir, "libcudnn.so.9"),
        ):
            ctypes.CDLL(str(directory / library), mode=ctypes.RTLD_GLOBAL)
    return use_gpu


def fmt_ts(seconds):
    seconds, milliseconds = divmod(round(seconds * 1000), 1000)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{milliseconds:03d}"


def cleanup_journal(book, journal_id):
    try:
        tabs = book.tabs()
        if journal_id not in tabs:
            return
        _, all_jobs = book.journal(tabs)
        if any(job["status"] in PENDING for _, job, _ in all_jobs):
            return
        book.submit([{"deleteSheet": {"sheetId": journal_id}}])
        print(f"已清理任务表 {JOURNAL_SHEET}。")
    except Exception as error:
        print(f"提示：清理 {JOURNAL_SHEET} 未完成（不影响已写入结果）：{error}")


def run_jobs(book, drive, make_drive, journal_id, jobs):
    tabs = book.tabs()
    first_queued = next((job for _, job, _ in jobs if job["status"] == QUEUED), None)
    use_gpu = prepare_inference() if first_queued is not None else None
    model_name = None
    engine = None
    failures = []
    finished = 0

    def ensure_engine(target_model):
        nonlocal engine, model_name
        if model_name == target_model:
            return
        from faster_whisper import BatchedInferencePipeline, WhisperModel

        engine = None
        model_name = None
        resolved = resolve_model_path(make_drive, target_model)
        device = "cuda" if use_gpu else "cpu"
        compute = "int8_float16" if use_gpu else "int8"
        print(f"\n加载模型 {target_model}，设备 {device}，计算类型 {compute}")
        engine = BatchedInferencePipeline(model=WhisperModel(
            resolved, device=device, compute_type=compute,
        ))
        model_name = target_model

    with TemporaryDirectory(prefix="colab-transcribe-") as directory, ThreadPoolExecutor(max_workers=1) as pool:
        downloads = iter((row, job) for row, job, _ in jobs if job["status"] == QUEUED)

        def prefetch():
            item = next(downloads, None)
            if item is None:
                return None
            row, job = item
            return pool.submit(download, make_drive, job, Path(directory) / f"{row}.mp3")

        next_audio = prefetch()
        if first_queued is not None:
            ensure_engine(first_queued["options"]["model"])
        for index, (row, job, chunks) in enumerate(jobs, 1):
            print(f"\n[{index}/{len(jobs)}] {job['status']}  {job['name']} → {job['title']}")
            audio_path = Path(directory) / f"{row}.mp3"
            if job["status"] == QUEUED:
                ensure_engine(job["options"]["model"])
            try:
                if job["status"] == QUEUED:
                    try:
                        audio_path = next_audio.result()
                    finally:
                        next_audio = prefetch()
                    options = job["options"]
                    segments, info = engine.transcribe(
                        str(audio_path),
                        language=options["language"],
                        beam_size=options["beam"],
                        vad_filter=options["vad"],
                        without_timestamps=options.get("without_timestamps", False),
                        chunk_length=options.get("chunk_length", 30),
                        batch_size=options.get("batch_size_gpu", BATCH_SIZE) if use_gpu else 4,
                    )
                    total_dur = info.duration or 0
                    lines = []
                    next_mark = 600
                    for seg in segments:
                        text = seg.text.strip()
                        if text:
                            lines.append(f"{fmt_ts(seg.start)} --> {fmt_ts(seg.end)} {text}")
                        if total_dur >= 600 and seg.end >= next_mark:
                            print(f"  进度：{fmt_ts(seg.end)[:8]} / {fmt_ts(total_dur)[:8]}")
                            next_mark += 600
                    if not lines:
                        raise ValueError("没有检测到可写入的语音，原有表格内容已保留。")
                    job, chunks = cache_transcript(book, journal_id, row, job, lines, tabs)
                check_revision(drive, job)
                count = publish(book, journal_id, row, job, chunks, tabs)
                finished += 1
                print(f"  完成，共 {count} 行。")
            except Exception as error:
                failures.append(job["name"])
                print(f"  本次未确认完成：{error}")
            finally:
                audio_path.unlink(missing_ok=True)
    print("\n" + "─" * 40)
    print(f"本次确认完成 {finished} 条，未确认完成 {len(failures)} 条。")
    if failures:
        print("重新运行此代码，按任务表中的实际状态续跑。")
    else:
        cleanup_journal(book, journal_id)


def main():
    global FOLDER_ID, SPREADSHEET_ID
    FOLDER_ID = extract_drive_id(FOLDER_ID) or ""
    SPREADSHEET_ID = extract_drive_id(SPREADSHEET_ID) or ""
    if not (FOLDER_ID and SPREADSHEET_ID):
        raise ValueError("请先在 CONFIG 中填入有效的 FOLDER_ID 和 SPREADSHEET_ID（支持网盘/表格链接或纯 ID）。")
    if importlib.util.find_spec("googleapiclient") is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "google-api-python-client"], check=True)
        importlib.invalidate_caches()
    from google.colab import auth
    from google.auth import default
    from googleapiclient.discovery import build

    auth.authenticate_user()
    scopes = [
        "https://www.googleapis.com/auth/drive.readonly",
        "https://www.googleapis.com/auth/spreadsheets",
    ]
    creds, _ = default(scopes=scopes)

    def make_drive():
        drive_creds, _ = default(scopes=scopes)
        return build("drive", "v3", credentials=drive_creds, cache_discovery=False)

    with make_drive() as drive, build("sheets", "v4", credentials=creds, cache_discovery=False) as sheets:
        book = Workbook(sheets.spreadsheets())
        tabs = book.tabs()
        journal, jobs = book.journal(tabs)
        pending = [item for item in jobs if item[1]["status"] in PENDING]
        if pending:
            print(f"\n【待处理任务（共 {len(pending)} 条）】")
            for i, (_, job, _) in enumerate(pending, 1):
                print(f"  {i}. [{job['status']}] {job['name']} → {job['title']}")
            print()
            mode = input("回车=续跑 | c=清空重选（或 c 1,2） | n=保留并新建：").strip()
            if mode == "":
                run_jobs(book, drive, make_drive, journal["sheetId"], pending)
                return
            cancel_match = re.fullmatch(r"(?:c|取消)(?:\s+(.+))?", mode, re.I)
            if cancel_match:
                targets = [pending[i] for i in parse_selection(cancel_match.group(1) or "all", len(pending))]
                if any(chunks for _, _, chunks in targets):
                    if input("含已转录缓存稿，输 y 确认丢弃：").strip().lower() not in ("y", "yes", "确认"):
                        print("已放弃取消。")
                        return
                book.submit([
                    journal_update(journal["sheetId"], row, dict(job, status=CANCELLED), clear_chunks=len(chunks))
                    for row, job, chunks in targets
                ])
                cleanup_journal(book, journal["sheetId"])
                print(f"\n已取消 {len(targets)} 条，继续选择录音...")
            elif mode.lower() not in ("n", "新建"):
                raise ValueError("请直接回车、输 c（清空重选）或 n（保留并新建）。")

        preset = get_preset(TRANSCRIBE_LANG)
        if preset["model"] == "drive:hmong" and not extract_drive_id(HMONG_MODEL_FILE_ID):
            raise ValueError("请先在 CONFIG 中填入 HMONG_MODEL_FILE_ID（ct2-hmong.tar 的 Drive ID 或链接）。")
        print(f"\n当前语言：{preset['label']}")

        today = datetime.now(ZoneInfo(TIMEZONE)).date()
        raw_days = input(f"\n筛选最近几天的 MP3（含 {today}，默认 {DEFAULT_DAYS}，0 为全部）：").strip()
        days = int(raw_days or DEFAULT_DAYS)
        if days < 0:
            raise ValueError("天数不能为负数。")
        files = list_recordings(drive, days, today)
        if not files:
            print("\n没有找到符合条件的 MP3。输 0 可以查看没有日期的文件。")
            return
        print(f"\n【可选录音（共 {len(files)} 条）】")
        for i, file in enumerate(files, 1):
            print(f"  {i}. {file['name']}  ({source_link(file)})")
        print()
        selected = [files[i] for i in parse_selection(
            input("选文件，例如 1,3-5，全部输入 all："), len(files),
        )]
        custom = input("\n目标工作表名按顺序用逗号分隔；回车按录音文件名自动命名：").strip()
        titles = [title.strip() for title in custom.replace("，", ",").split(",")] if custom else default_titles(selected)
        tabs = book.tabs()
        journal, jobs = book.journal(tabs)
        journal_id, planned = plan_jobs(book, tabs, journal, jobs, selected, titles, preset)
        if planned:
            run_jobs(book, drive, make_drive, journal_id, planned)


def run(config=None):
    try:
        apply_config(config)
        main()
    except (ValueError, RuntimeError) as error:
        print(f"\n无法继续：{error}")


if __name__ == "__main__":
    run()

# src/data/google_sheets.py
"""
Google Sheets sync module cho hệ thống chấm công.
Real-time sync với fallback strategy.

Features:
- Non-blocking background sync
- Auto-create tabs và headers
- Retry với exponential backoff
- Queue-based batching
"""
import os
import threading
import queue
import time
from datetime import datetime
from typing import Optional, Dict, List, Any

# Lazy imports để tránh load nếu không dùng
gspread = None
Credentials = None


def _lazy_import():
    """Import gspread chỉ khi cần."""
    global gspread, Credentials
    if gspread is None:
        try:
            import gspread as gs
            from google.oauth2.service_account import Credentials as Creds
            gspread = gs
            Credentials = Creds
            return True
        except ImportError:
            print("[Sheets] Cần cài: pip install gspread google-auth")
            return False
    return True


# Sheet configuration
SCOPES = [
    'https://www.googleapis.com/auth/spreadsheets',
    'https://www.googleapis.com/auth/drive'
]

# Headers cho các sheets
RAWLOG_HEADERS = [
    'employee_name', 'event_type', 'date', 'time', 
    'session_id', 'confidence', 'synced_at'
]

DAILY_SUMMARY_HEADERS = [
    'date', 'employee_name', 'check_in_time', 'check_out_time',
    'hours_worked', 'status', 'session_id'
]

EMPLOYEES_HEADERS = [
    'employee_name', 'registered_at', 'total_embeddings', 'status'
]


class GoogleSheetsSync:
    """
    Non-blocking Google Sheets sync cho attendance data.
    
    Usage:
        sync = GoogleSheetsSync(credentials_path, spreadsheet_id)
        sync.start()
        
        # Trong code chấm công:
        sync.queue_event(name, 'CHECK_IN', confidence=0.95)
        
        # Cleanup:
        sync.stop()
    """
    
    def __init__(self, credentials_path: str, spreadsheet_id: str):
        self._credentials_path = credentials_path
        self._spreadsheet_id = spreadsheet_id
        
        # Queue và threading
        self._queue: queue.Queue = queue.Queue()
        self._worker_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        
        # Connection (lazy init)
        self._client = None
        self._spreadsheet = None
        self._sheets: Dict[str, Any] = {}
        
        # Stats
        self._total_synced = 0
        self._total_failed = 0
        self._last_sync_time: Optional[datetime] = None
        self._connected = False
    
    def start(self) -> bool:
        """Khởi động background worker. Returns True nếu thành công."""
        if not _lazy_import():
            return False
        
        if not self._connect():
            return False
        
        self._stop_event.clear()
        self._worker_thread = threading.Thread(
            target=self._worker_loop,
            daemon=True,
            name="GoogleSheetsSync"
        )
        self._worker_thread.start()
        print(f"[Sheets] Started sync to: {self._spreadsheet_id[:20]}...")
        return True
    
    def stop(self):
        """Dừng worker và flush remaining queue."""
        self._stop_event.set()
        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=10)
        print(f"[Sheets] Stopped. Total synced: {self._total_synced}, failed: {self._total_failed}")
    
    def queue_event(self, name: str, event_type: str, 
                    session_id: Optional[int] = None,
                    confidence: Optional[float] = None,
                    timestamp: Optional[datetime] = None):
        """Thêm event vào queue để sync (non-blocking)."""
        if not self._connected:
            return
        
        now = timestamp or datetime.now()
        
        self._queue.put({
            'employee_name': name,
            'event_type': event_type,
            'date': now.strftime('%Y-%m-%d'),
            'time': now.strftime('%H:%M:%S'),
            'session_id': session_id or '',
            'confidence': round(confidence, 3) if confidence else '',
            'synced_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        })
    
    def queue_daily_summary(self, date: str, name: str, 
                           check_in: Optional[str], check_out: Optional[str],
                           hours_worked: Optional[float], status: str,
                           session_id: Optional[int] = None):
        """Thêm daily summary vào queue."""
        if not self._connected:
            return
        
        self._queue.put({
            '_sheet': 'DailySummary',
            'date': date,
            'employee_name': name,
            'check_in_time': check_in or '',
            'check_out_time': check_out or '',
            'hours_worked': round(hours_worked, 2) if hours_worked else '',
            'status': status,
            'session_id': session_id or ''
        })
    
    def sync_employee(self, name: str, total_embeddings: int, status: str = 'ACTIVE'):
        """Sync employee info (gọi khi đăng ký/xóa)."""
        if not self._connected:
            return
        
        self._queue.put({
            '_sheet': 'Employees',
            '_action': 'upsert',
            'employee_name': name,
            'registered_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'total_embeddings': total_embeddings,
            'status': status
        })
    
    def _connect(self) -> bool:
        """Kết nối tới Google Sheets."""
        try:
            if not os.path.exists(self._credentials_path):
                print(f"[Sheets] Không tìm thấy credentials: {self._credentials_path}")
                return False
            
            creds = Credentials.from_service_account_file(
                self._credentials_path, scopes=SCOPES
            )
            self._client = gspread.authorize(creds)
            self._spreadsheet = self._client.open_by_key(self._spreadsheet_id)
            
            self._setup_sheets()
            
            self._connected = True
            print(f"[Sheets] Connected: {self._spreadsheet.title}")
            return True
            
        except Exception as e:
            print(f"[Sheets] Connection failed: {e}")
            self._connected = False
            return False
    
    def _setup_sheets(self):
        """Tạo các sheets và headers nếu chưa có."""
        existing = [ws.title for ws in self._spreadsheet.worksheets()]
        
        # RawLog sheet
        if 'RawLog' not in existing:
            ws = self._spreadsheet.add_worksheet('RawLog', rows=1000, cols=10)
            ws.append_row(RAWLOG_HEADERS)
            ws.format('A1:G1', {'textFormat': {'bold': True}})
            print("[Sheets] Created sheet: RawLog")
        self._sheets['RawLog'] = self._spreadsheet.worksheet('RawLog')
        
        # DailySummary sheet
        if 'DailySummary' not in existing:
            ws = self._spreadsheet.add_worksheet('DailySummary', rows=1000, cols=10)
            ws.append_row(DAILY_SUMMARY_HEADERS)
            ws.format('A1:G1', {'textFormat': {'bold': True}})
            print("[Sheets] Created sheet: DailySummary")
        self._sheets['DailySummary'] = self._spreadsheet.worksheet('DailySummary')
        
        # Employees sheet
        if 'Employees' not in existing:
            ws = self._spreadsheet.add_worksheet('Employees', rows=100, cols=5)
            ws.append_row(EMPLOYEES_HEADERS)
            ws.format('A1:D1', {'textFormat': {'bold': True}})
            print("[Sheets] Created sheet: Employees")
        self._sheets['Employees'] = self._spreadsheet.worksheet('Employees')
        
        # Xóa Sheet1 mặc định nếu có
        if 'Sheet1' in existing:
            try:
                self._spreadsheet.del_worksheet(self._spreadsheet.worksheet('Sheet1'))
            except:
                pass
    
    def _worker_loop(self):
        """Background worker: process queue và sync to Sheets."""
        batch: List[Dict] = []
        last_write = time.time()
        
        while not self._stop_event.is_set():
            try:
                try:
                    item = self._queue.get(timeout=2)
                    batch.append(item)
                except queue.Empty:
                    pass
                
                # Ghi ngay khi có data (real-time) hoặc batch đủ 10
                should_write = (
                    len(batch) >= 10 or 
                    (len(batch) > 0 and time.time() - last_write >= 3)
                )
                
                if should_write:
                    self._write_batch(batch)
                    batch = []
                    last_write = time.time()
                    
            except Exception as e:
                print(f"[Sheets] Worker error: {e}")
                time.sleep(1)
        
        # Flush remaining
        if batch:
            self._write_batch(batch)
    
    def _write_batch(self, batch: List[Dict]):
        """Ghi batch records với retry."""
        if not batch:
            return
        
        # Group by target sheet
        by_sheet: Dict[str, List[Dict]] = {}
        for item in batch:
            sheet_name = item.pop('_sheet', 'RawLog')
            action = item.pop('_action', 'append')
            
            key = f"{sheet_name}:{action}"
            if key not in by_sheet:
                by_sheet[key] = []
            by_sheet[key].append(item)
        
        # Write each group
        for key, items in by_sheet.items():
            sheet_name, action = key.split(':')
            
            for attempt in range(3):
                try:
                    ws = self._sheets.get(sheet_name)
                    if not ws:
                        continue
                    
                    if action == 'append':
                        headers = ws.row_values(1)
                        rows = []
                        for item in items:
                            row = [item.get(h, '') for h in headers]
                            rows.append(row)
                        
                        ws.append_rows(rows, value_input_option='USER_ENTERED')
                        
                    elif action == 'upsert':
                        for item in items:
                            self._upsert_employee(ws, item)
                    
                    self._total_synced += len(items)
                    self._last_sync_time = datetime.now()
                    print(f"[Sheets] Synced {len(items)} to {sheet_name}")
                    break
                    
                except Exception as e:
                    print(f"[Sheets] Write attempt {attempt+1} failed: {e}")
                    if attempt < 2:
                        time.sleep(2 ** attempt)
                    else:
                        self._total_failed += len(items)
    
    def _upsert_employee(self, ws, item: Dict):
        """Update hoặc insert employee record."""
        try:
            cell = ws.find(item['employee_name'])
            if cell:
                row_num = cell.row
                ws.update(f'A{row_num}:D{row_num}', [[
                    item['employee_name'],
                    item['registered_at'],
                    item['total_embeddings'],
                    item['status']
                ]])
            else:
                ws.append_row([
                    item['employee_name'],
                    item['registered_at'],
                    item['total_embeddings'],
                    item['status']
                ])
        except Exception as e:
            print(f"[Sheets] Upsert employee error: {e}")
    
    @property
    def is_connected(self) -> bool:
        return self._connected
    
    @property
    def stats(self) -> Dict:
        return {
            'connected': self._connected,
            'total_synced': self._total_synced,
            'total_failed': self._total_failed,
            'queue_size': self._queue.qsize(),
            'last_sync': self._last_sync_time.isoformat() if self._last_sync_time else None
        }


# Global instance
_sheets_sync: Optional[GoogleSheetsSync] = None


def init_sheets_sync(credentials_path: str, spreadsheet_id: str) -> Optional[GoogleSheetsSync]:
    """Khởi tạo Google Sheets sync."""
    global _sheets_sync
    
    if not credentials_path or not spreadsheet_id:
        print("[Sheets] Missing credentials_path or spreadsheet_id")
        return None
    
    _sheets_sync = GoogleSheetsSync(credentials_path, spreadsheet_id)
    if _sheets_sync.start():
        return _sheets_sync
    else:
        _sheets_sync = None
        return None


def get_sheets_sync() -> Optional[GoogleSheetsSync]:
    """Lấy global sheets sync instance."""
    return _sheets_sync


def stop_sheets_sync():
    """Dừng sheets sync."""
    global _sheets_sync
    if _sheets_sync:
        _sheets_sync.stop()
        _sheets_sync = None

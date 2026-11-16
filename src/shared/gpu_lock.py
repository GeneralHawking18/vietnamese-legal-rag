"""Khoá dùng chung cho mọi lời gọi model trên MPS/GPU (MPS không an toàn khi nhiều luồng chạy kernel đồng thời)."""
import threading

GPU_LOCK = threading.Lock()

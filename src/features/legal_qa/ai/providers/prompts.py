"""Prompt dùng chung. Prompt trả lời giống hệt nhau cho mọi pipeline."""

SYSTEM_VI = "Bạn là trợ lý pháp luật Việt Nam. Luôn trả lời bằng tiếng Việt, chính xác và ngắn gọn."

HYDE = """Mô tả ngắn gọn (100-150 từ) nội dung mà một điều luật Việt Nam trả lời được câu hỏi dưới đây nhiều khả năng sẽ quy định: chủ thể, hành vi, điều kiện, mức xử lý, dùng đúng thuật ngữ pháp lý. Đoạn mô tả chỉ dùng nội bộ làm truy vấn tìm kiếm văn bản thật trong kho, không hiển thị cho ai và không thay thế văn bản thật. Chỉ in đoạn mô tả, không lời mở đầu, không markdown.

Câu hỏi: {q}"""

MULTI_QUERY = """Viết 3 cách diễn đạt khác nhau cho câu hỏi pháp luật dưới đây để tìm kiếm văn bản luật: dùng thuật ngữ pháp lý chính thức, tách ý, hoặc nêu tên văn bản/lĩnh vực liên quan. Chỉ trả về JSON là một mảng 3 chuỗi.

Câu hỏi: {q}"""

CRAG_GRADE = """Câu hỏi: {q}

Các điều luật tìm được:
{docs}

Điều nào thực sự chứa thông tin để trả lời câu hỏi? Nếu không điều nào phù hợp, hãy viết lại câu hỏi bằng thuật ngữ pháp lý để tìm lại.
Chỉ trả về JSON: {{"relevant": ["<mã điều>", ...], "rewrite": "<câu hỏi viết lại>" hoặc null}}"""

ROUTER = """Bạn điều phối công cụ tìm kiếm văn bản luật. Công cụ:
- "bm25": tìm theo từ khoá chính xác — tốt khi câu hỏi nêu số hiệu văn bản, tên riêng, thuật ngữ chuyên ngành hiếm.
- "dense": tìm theo ngữ nghĩa — tốt khi câu hỏi diễn đạt đời thường.
- "hybrid": kết hợp cả hai — lựa chọn an toàn.

Câu hỏi: {q}

Chọn một công cụ và viết truy vấn tối ưu cho công cụ đó. Chỉ trả về JSON: {{"tool": "bm25"|"dense"|"hybrid", "query": "..."}}"""

ANSWER = """Trả lời câu hỏi CHỈ dựa trên các điều luật dưới đây. Mỗi ý phải dẫn mã điều trong ngoặc vuông, ví dụ [01/2009/tt-bnn+1]. Nếu các điều luật không đủ căn cứ để trả lời, đặt "insufficient": true và không suy đoán.

Các điều luật:
{context}

Câu hỏi: {q}

Chỉ trả về JSON:
{{"answer": "<câu trả lời>", "citations": [{{"article_id": "<mã điều>", "quote": "<trích nguyên văn ngắn từ điều đó>"}}], "insufficient": false}}"""

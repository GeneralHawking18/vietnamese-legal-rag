# Phân tích lỗi truy hồi (788 câu test)

## BM25 và dense bổ trợ nhau thế nào (Hit@10)
| | số câu |
|---|---|
| cả hai trúng | 658 |
| chỉ BM25 trúng | 25 |
| chỉ dense trúng | 73 |
| cả hai trượt | 32 |

## Tác động của rerank (P3 → P4_hybrid_rerank): hạng điều đúng
- Lên hạng: **226** câu · xuống hạng: **68** câu · giữ nguyên: 494 câu

## Kiểu lỗi của P4_hybrid_rerank khi hạng 1 sai (229 câu)
- Điều hạng 1 **cùng văn bản** với điều đúng (đúng văn bản, sai điều): **102**
- Khác văn bản: 127
- Điều đúng vẫn nằm trong top 10 (LLM vẫn có thể đọc được nếu đưa top 5–10): 208

### 15 ví dụ

| câu hỏi | điều đúng | hạng | hạng 1 của hệ thống |
|---|---|---|---|
| Các loại báo cáo về công tác thanh tra, giải quyết khiếu nại, tố cáo và phòng, chống tham nhũng được quy định như thế nào? | `03/2013/tt-ttcp+5` Điều 5. Các loại báo cáo | 3 | `03/2013/tt-ttcp+10` Điều 10. Hình thức báo cáo, phương thức gửi báo cáo |
| Chạy xe máy mà trong hơi thở hoặc máu có nồng độ cồn thì mức phạt thấp nhất là bao nhiêu? | `100/2019/nđ-cp+6` Điều 6. Xử phạt người điều khiển xe mô tô, xe gắn máy (kể cả xe máy điện), các loại xe tương tự xe mô tô và các loại xe tương tự xe gắn máy vi phạm quy tắc giao thông đường bộ | 3 | `100/2019/nđ-cp+7` Điều 7. Xử phạt người điều khiển máy kéo, xe máy chuyên dùng (sau đây gọi chung là xe) vi phạm quy tắc giao thông đường bộ |
| Mức phạt đối với hành vi điều khiển xe máy có sử dụng ô (dù) | `100/2019/nđ-cp+6` Điều 6. Xử phạt người điều khiển xe mô tô, xe gắn máy (kể cả xe máy điện), các loại xe tương tự xe mô tô và các loại xe tương tự xe gắn máy vi phạm quy tắc giao thông đường bộ | 2 | `100/2019/nđ-cp+8` Điều 8. Xử phạt người điều khiển xe đạp, xe đạp máy (kể cả xe đạp điện), người điều khiển xe thô sơ khác vi phạm quy tắc giao thông đường bộ |
| Đi xe máy chuyển hướng không nhường quyền đi trước cho người đi bộ bị phạt bao nhiêu? | `100/2019/nđ-cp+6` Điều 6. Xử phạt người điều khiển xe mô tô, xe gắn máy (kể cả xe máy điện), các loại xe tương tự xe mô tô và các loại xe tương tự xe gắn máy vi phạm quy tắc giao thông đường bộ | 2 | `100/2019/nđ-cp+7` Điều 7. Xử phạt người điều khiển máy kéo, xe máy chuyên dùng (sau đây gọi chung là xe) vi phạm quy tắc giao thông đường bộ |
| Đình chỉ hoạt động KCB do sai sót chuyên môn kỹ thuật trong quân đội được quy định như thế nào? | `50/2019/nđ-cp+28` Điều 28. Các trường hợp người hành nghề khám bệnh, chữa bệnh bị đình chỉ hoạt động chuyên môn do sai sót chuyên môn kỹ thuật | 4 | `50/2019/nđ-cp+34` Điều 34. Thời gian đình chỉ hoạt động chuyên môn của người hành nghề; cơ sở khám bệnh, chữa bệnh |
| Năm 2020, mức phạt cho hành vi quẹt chân chống xuống đường được quy định như thế nào? | `100/2019/nđ-cp+6` Điều 6. Xử phạt người điều khiển xe mô tô, xe gắn máy (kể cả xe máy điện), các loại xe tương tự xe mô tô và các loại xe tương tự xe gắn máy vi phạm quy tắc giao thông đường bộ | >10 | `100/2019/nđ-cp+11` Điều 11. Xử phạt các hành vi vi phạm khác về quy tắc giao thông đường bộ |
| Kỷ niệm chương Vì sự nghiệp Tài chính Việt Nam là gì? | `17/2019/tt-btc+3` Điều 3. Kỷ niệm chương “Vì sự nghiệp Tài chính Việt Nam” | 2 | `42/2005/qđ-btc+1` Điều 1. Kỷ niệm chương "Vì sự nghiệp Tài chính Việt Nam" (sau đây gọi tắt là Kỷ niệm chương) là hình thức tặng thưởng của Bộ trưởng Bộ Tài chính để ghi nhận và động viên sự cống hiến của các cá nhân đã có nhiều đóng góp cho sự nghiệp xây dựng và phát triển ngành Tài chính. |
| Tránh xe máy không đúng quy định gây tai nạn giao thông sẽ bị xử phạt thế nào? | `100/2019/nđ-cp+6` Điều 6. Xử phạt người điều khiển xe mô tô, xe gắn máy (kể cả xe máy điện), các loại xe tương tự xe mô tô và các loại xe tương tự xe gắn máy vi phạm quy tắc giao thông đường bộ | 2 | `100/2019/nđ-cp+7` Điều 7. Xử phạt người điều khiển máy kéo, xe máy chuyên dùng (sau đây gọi chung là xe) vi phạm quy tắc giao thông đường bộ |
| Mức phạt nếu không phối hợp với cơ quan nhà nước có thẩm quyền thực hiện việc đình chỉ, tạm đình chỉ vận chuyển, phát bưu gửi được quy định như thế nào? | `15/2020/nđ-cp+10` Điều 10. Vi phạm các quy định về bảo đảm an toàn, an ninh trong cung ứng và sử dụng dịch vụ bưu chính | 2 | `174/2013/nđ-cp+8` Điều 8. Vi phạm các quy định về bảo đảm an toàn, an ninh trong cung ứng và sử dụng dịch vụ bưu chính |
| Hồ sơ thành lập quán karaoke bao gồm những gì? | `54/2019/nđ-cp+10` Điều 10. Hồ sơ đề nghị cấp Giấy phép đủ điều kiện kinh doanh | >10 | `01/2012/nđ-cp+6` Điều 6 được sửa đổi, bổ sung như sau: |
| Mức phạt khi đỗ xe máy không đúng quy định gây tai nạn giao thông ? | `100/2019/nđ-cp+6` Điều 6. Xử phạt người điều khiển xe mô tô, xe gắn máy (kể cả xe máy điện), các loại xe tương tự xe mô tô và các loại xe tương tự xe gắn máy vi phạm quy tắc giao thông đường bộ | 2 | `100/2019/nđ-cp+7` Điều 7. Xử phạt người điều khiển máy kéo, xe máy chuyên dùng (sau đây gọi chung là xe) vi phạm quy tắc giao thông đường bộ |
| Quay đầu xe trên cầu thì bị phạt bao nhiêu? | `100/2019/nđ-cp+5` Điều 5. Xử phạt người điều khiển xe ô tô và các loại xe tương tự xe ô tô vi phạm quy tắc giao thông đường bộ | 3 | `100/2019/nđ-cp+7` Điều 7. Xử phạt người điều khiển máy kéo, xe máy chuyên dùng (sau đây gọi chung là xe) vi phạm quy tắc giao thông đường bộ |
| Hợp đồng làm việc của viên chức là gì? | `58/2010/qh12+3` Điều 3. Giải thích từ ngữ | 3 | `115/2020/nđ-cp+20` Điều 20. Các nội dung liên quan đến hợp đồng làm việc |
| Làm đơn tố cáo mà không ghi tên mình được không? | `07/2014/tt-ttcp+19` Điều 19. Đơn tố cáo không rõ họ tên, địa chỉ người tố cáo nhưng có nội dung rõ ràng, kèm theo các thông tin, tài liệu, bằng chứng về hành vi tham nhũng, hành vi tội phạm | 2 | `12/2015/tt-bca+8` Điều 8. Tiếp nhận tố cáo, kiểm tra điều kiện thụ lý tố cáo |
| Có được xem là tài sản đối với bất động sản không? | `91/2015/qh13+105` Điều 105. Tài sản | 2 | `205/2013/tt-btc+8` Điều 8. Định nghĩa bất động sản |

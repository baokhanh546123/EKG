#!/usr/bin/env bash

PROJECT_NAME="tieuluanpp"

# Luôn chạy từ thư mục chứa script (nơi có docker-compose.yml, .env)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR" || exit 1

WORDCOUNT_DIR="test/wordcount"
KG_DIR="test/ML"                 # thư mục project Knowledge Graph trên host
KG_CONTAINER_DIR="/opt/test/ML"  # cùng thư mục, nhìn từ trong spark-client (compose mount ./test:/opt/test)
JOB_LOG_FILTER='WARN|^\s+at |^Caused|^$|^To adjust|Setting default log'

show_header() {
    clear
    echo "===================================================="
    echo "       QUẢN LÝ CỤM DOCKER SPARK - TIEULUANPP       "
    echo "===================================================="
}

# Hàm kiểm tra xem các container cốt lõi đã tồn tại hay chưa
check_containers_exist() {
    local containers=$(docker ps -a --format '{{.Names}}' | grep -E "spark-master|spark-worker")
    if [ -n "$containers" ]; then
        return 0 # Đã tồn tại
    else
        return 1 # Chưa tồn tại
    fi
}

# Kiểm tra cú pháp docker-compose.yml TRƯỚC khi build/start/down; lỗi YAML được in kèm dòng nghi vấn
# (trước đây lỗi parse bị che bằng thông báo chung "Lỗi khi build và khởi động").
validate_compose() {
    local out ln
    if out=$(docker compose config -q 2>&1); then
        return 0
    fi
    echo "[ERROR] docker-compose.yml/.env không hợp lệ, dừng lại (chưa build, chưa xóa gì):"
    echo "$out" | sed 's/^/        /'
    ln=$(echo "$out" | grep -oE 'L[0-9]+' | head -1 | tr -d 'L')
    if [ -n "$ln" ] && [ -f docker-compose.yml ]; then
        echo "[INFO] Quanh dòng $ln của docker-compose.yml:"
        awk -v s=$((ln - 3)) -v e=$((ln + 2)) 'NR >= s && NR <= e { printf "   %4d | %s\n", NR, $0 }' docker-compose.yml
        echo "[INFO] Gợi ý: khóa thiếu dấu ':' (vd 'kg-cache' phải là 'kg-cache:'), thụt lề sai hoặc dòng bị cắt khi sao chép."
    fi
    return 1
}

start_or_resume_cluster() {
    validate_compose || return 1
    if check_containers_exist; then
        echo "[INFO] Phát hiện các container đã tồn tại trong hệ thống."
        echo "[INFO] Đang khởi động lại các container hiện có (không build lại, giữ nguyên dữ liệu)..."
        docker compose start
        if [ $? -ne 0 ]; then
            echo "[ERROR] Lỗi khi khởi động lại container!"
            exit 1
        fi
        echo "[SUCCESS] Khởi động lại cụm thành công nhanh chóng!"
    else
        echo "[INFO] Chưa tìm thấy container nào trong hệ thống."
        echo "[INFO] Tiến hành build mới hoàn toàn và khởi động từ đầu..."
        if ! docker compose build --no-cache; then
            echo "[ERROR] Lỗi khi build image (xem log build ở trên)!"
            return 1
        fi
        if ! docker compose up -d; then
            echo "[ERROR] Lỗi khi khởi động cụm (xem: docker compose logs)!"
            return 1
        fi
        echo "[SUCCESS] Build và khởi động cụm từ con số 0 thành công!"
    fi
}

build_from_scratch() {
    validate_compose || return 1
    echo "[INFO] Đang dọn dẹp triệt để container, volume, network và image cũ..."
    docker compose down --volumes --remove-orphans --rmi local

    echo "[INFO] Bắt đầu build lại Dockerfile không dùng cache..."
    docker compose build --no-cache
    if [ $? -ne 0 ]; then
        echo "[ERROR] Lỗi khi build Docker image!"
        exit 1
    fi

    echo "[INFO] Khởi động cụm Spark ở chế độ nền..."
    docker compose up -d
    if [ $? -ne 0 ]; then
        echo "[ERROR] Lỗi khi khởi động docker compose!"
        exit 1
    fi
    echo "[SUCCESS] Build và khởi động từ đầu thành công!"
}

restart_cluster() {
    validate_compose || return 1
    echo "[INFO] Đang tiến hành khởi động lại (restart) các container hiện tại..."
    docker compose restart
    if [ $? -ne 0 ]; then
        echo "[ERROR] Lỗi khi restart container!"
        exit 1
    fi
    echo "[SUCCESS] Khởi động lại hệ thống thành công!"
}

# ====================================================================
# Hàm dùng chung cho các chế độ chạy job (Test / Wordcount)
# ====================================================================

# spark-client (container chạy driver) có đang chạy không?
client_running() {
    [ "$(docker inspect -f '{{.State.Running}}' spark-client 2>/dev/null)" = "true" ]
}

# Đảm bảo cụm đang chạy; nếu chưa thì hỏi có khởi động luôn không
ensure_cluster_running() {
    if client_running; then
        return 0
    fi
    echo "[WARNING] Cụm Spark chưa chạy (container spark-client không hoạt động)."
    read -p "Khởi động cụm ngay bây giờ? [y/N]: " ans
    case "$ans" in
        y|Y) start_or_resume_cluster ;;
        *)   echo "[INFO] Đã hủy. Hãy chọn mục 1 để khởi động cụm trước."; return 1 ;;
    esac
    if ! client_running; then
        echo "[ERROR] spark-client vẫn chưa chạy sau khi khởi động cụm."
        return 1
    fi
}

# Chờ worker ALIVE trên master. Đủ 2 thì chạy ngay; sau ~10s mà mới có 1 thì vẫn chạy.
wait_for_workers() {
    echo "[INFO] Chờ worker đăng ký với master..."
    local n=0 i
    for i in $(seq 1 30); do
        n=$(docker compose exec -T spark-client python3 -c 'import json,urllib.request as u;d=json.load(u.urlopen("http://spark-master:8080/json/",timeout=3));print(sum(w["state"]=="ALIVE" for w in d["workers"]))' 2>/dev/null || echo 0)
        if [ "$n" -ge 2 ]; then
            echo "[INFO] $n worker ALIVE."
            return 0
        fi
        if [ "$n" -ge 1 ] && [ "$i" -ge 5 ]; then
            echo "[WARNING] Chỉ có $n/2 worker ALIVE, vẫn tiếp tục chạy (chậm hơn)."
            return 0
        fi
        sleep 2
    done
    echo "[ERROR] Không có worker nào ALIVE (xem: docker compose logs spark-master spark-worker-1 spark-worker-2)."
    return 1
}

# ====================================================================
# Chế độ Wordcount
# ====================================================================

prepare_wordcount() {
    if [ ! -f .env ]; then
        echo "[ERROR] Thiếu file .env (cần SPARK_AUTH_SECRET=...)."
        return 1
    fi
    if [ ! -d "$WORDCOUNT_DIR/data" ]; then
        echo "[ERROR] Không tìm thấy $WORDCOUNT_DIR/data (thư mục wordcount phải nằm trong test/)."
        return 1
    fi

    mkdir -p "$WORDCOUNT_DIR/output"
    # user 185 trong container cần quyền ghi vào output/
    chmod a+rwX "$WORDCOUNT_DIR/output" 2>/dev/null \
        || echo "[WARNING] Không chmod được $WORDCOUNT_DIR/output (nếu job báo Permission denied: sudo chmod -R a+rwX $WORDCOUNT_DIR/output)."

    ensure_cluster_running || return 1
    wait_for_workers || return 1
}

# Chạy WordCount (Spark thuần): python3 -m jobs.job
run_wordcount() {
    local rc
    prepare_wordcount || return 1

    echo "[INFO] Chạy WordCount..."
    docker compose exec -T spark-client \
        python3 -m jobs.job --data-dir /app/data 2>&1 \
        | grep -v -E "$JOB_LOG_FILTER"
    rc=${PIPESTATUS[0]}

    if [ "$rc" -eq 0 ]; then
        echo "[SUCCESS] WordCount hoàn tất. Kết quả: $WORDCOUNT_DIR/output/wordcount.csv"
    else
        echo "[ERROR] WordCount thất bại (exit code $rc)."
    fi
    return "$rc"
}


while true; do
    show_header
    echo "1. Khởi động nhanh (Tự động bật lại nếu đã tồn tại, hoặc Build mới nếu chưa có)"
    echo "2. Build từ đầu (Xóa sạch, Clean volumes, Rebuild & Start)"
    echo "3. Khởi động lại nhanh (Restart containers)"
    echo "4. Dừng toàn bộ hệ thống (Stop - Giữ nguyên trạng thái)"
    echo "5. Chạy chế độ Wordcount"
    echo "6. Thoát"
    echo "----------------------------------------------------"
    read -p "Vui lòng chọn một tùy chọn [1-8]: " choice

    case $choice in
        1)
            echo ""
            start_or_resume_cluster
            read -p "Nhấn Enter để tiếp tục..."
            ;;
        2)
            echo ""
            build_from_scratch
            read -p "Nhấn Enter để tiếp tục..."
            ;;
        3)
            echo ""
            restart_cluster
            read -p "Nhấn Enter để tiếp tục..."
            ;;
        4)
            echo ""
            echo "[INFO] Đang dừng toàn bộ hệ thống (giữ nguyên container và volume)..."
            docker compose stop
            echo "[SUCCESS] Đã dừng thành công!"
            read -p "Nhấn Enter để tiếp tục..."
            ;;
        5)
            echo ""
            run_wordcount
            read -p "Nhấn Enter để quay lại menu..."
            ;;
        6)
            echo "Đang thoát chương trình. Tạm biệt!"
            exit 0
            ;;
        *)
            echo "[WARNING] Lựa chọn không hợp lệ. Vui lòng chọn từ 1 đến 8."
            sleep 1
            ;;
    esac
done
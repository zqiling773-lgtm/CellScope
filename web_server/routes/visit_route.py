from pathlib import Path
from flask import Blueprint, jsonify, request
from datetime import datetime, timedelta 
import csv
import geoip2.database
from config.paths import PathConfig
from threading import Lock
import logging

Visit_bp = Blueprint('visit', __name__)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger('visit_tracker')


GEOIP_DB_PATH = Path(PathConfig.GEOIP_CITY_DB)
VISIT_RECORD_PATH = Path(PathConfig.VISIT_RECORD_FILE)
TOTAL_UV_PATH = Path(PathConfig.TOTAL_UV_FILE)

file_lock = Lock()

LOCAL_TIMEZONE_DELTA = timedelta(hours=8)


def init_files():
    try:
        VISIT_RECORD_PATH.parent.mkdir(parents=True, exist_ok=True)
        TOTAL_UV_PATH.parent.mkdir(parents=True, exist_ok=True)
        
        test_file = VISIT_RECORD_PATH.parent / ".write_test"
        with open(test_file, 'w') as f:
            f.write("test")
        test_file.unlink()
        logger.info("目录写入权限验证通过")

        if not VISIT_RECORD_PATH.exists():
            with open(VISIT_RECORD_PATH, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(['visit_datetime', 'ip_address', 'country', 'city'])
            logger.info(f"创建访问记录文件: {VISIT_RECORD_PATH}")

        if not TOTAL_UV_PATH.exists():
            with open(TOTAL_UV_PATH, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(['total_uv'])
                writer.writerow([0])
            logger.info(f"创建UV计数文件: {TOTAL_UV_PATH}")

    except PermissionError:
        logger.error(f"权限错误: 无法写入目录 {VISIT_RECORD_PATH.parent}")
    except Exception as e:
        logger.error(f"初始化文件失败: {str(e)}")

#ip定位
def get_location_by_ip(ip):
    try:
        if not GEOIP_DB_PATH.exists():
            logger.error(f"GeoIP数据库不存在: {GEOIP_DB_PATH}")
            return {"country": "Unknown", "city": "Unknown"}

        with geoip2.database.Reader(str(GEOIP_DB_PATH)) as reader:
            response = reader.city(ip)
            country = response.country.name or "Unknown"
            city = response.city.name or "Unknown"
            logger.info(f"IP定位成功: {ip} -> {country}/{city}")
            return {"country": country, "city": city}

    except geoip2.errors.AddressNotFoundError:
        logger.warning(f"IP未找到: {ip}")
        return {"country": "Unknown", "city": "Unknown"}
    except Exception as e:
        logger.error(f"IP定位失败: {str(e)} (IP: {ip})")
        return {"country": "Unknown", "city": "Unknown"}


def get_real_ip():
    x_forwarded_for = request.headers.get('X-Forwarded-For')
    if x_forwarded_for:
        return x_forwarded_for.split(',')[0].strip()
    
    real_ip = request.headers.get('X-Real-IP')
    if real_ip:
        return real_ip
    
    return request.remote_addr


@Visit_bp.route('/visit_count', methods=['POST'])
def record_visit():
    try:
        logger.info("\n===== 新的访问请求 =====")
        logger.info(f"访问记录文件路径: {VISIT_RECORD_PATH}")
        logger.info(f"UV计数文件路径: {TOTAL_UV_PATH}")
        logger.info(f"GeoIP数据库路径: {GEOIP_DB_PATH}")

        current_utc_time = datetime.utcnow()
        current_local_time = current_utc_time + LOCAL_TIMEZONE_DELTA  
        current_datetime = current_local_time.strftime('%Y-%m-%d %H:%M')  
        current_date = current_local_time.strftime('%Y-%m-%d') 
        
        current_ip = get_real_ip()
        location = get_location_by_ip(current_ip)
        current_country = location["country"]
        current_city = location["city"]

        logger.info(f"访客信息 - IP: {current_ip}, 本地时间: {current_datetime}, 位置: {current_country}/{current_city}")

        is_new_visitor = False
        existing_ips = []

        with file_lock:
            if VISIT_RECORD_PATH.exists():
                with open(VISIT_RECORD_PATH, 'r', newline='', encoding='utf-8') as f:
                    reader = csv.reader(f)
                    next(reader) 
                    existing_records = list(reader)
                    existing_ips = [row[1] for row in existing_records if row[0].split(' ')[0] == current_date]
                    is_new_visitor = current_ip not in existing_ips

        logger.info(f"当日已记录IP: {existing_ips}")
        logger.info(f"是否为新访客: {is_new_visitor}")

        #记录新访客
        if is_new_visitor:
            with file_lock:
                with open(VISIT_RECORD_PATH, 'a', newline='', encoding='utf-8') as f:
                    writer = csv.writer(f)
                    writer.writerow([current_datetime, current_ip, current_country, current_city])
            logger.info(f"已写入新记录: {current_datetime}, {current_ip}")

            with file_lock:
                with open(TOTAL_UV_PATH, 'r', encoding='utf-8') as f:
                    reader = csv.reader(f)
                    next(reader)
                    total_uv = int(next(reader)[0]) + 1

                with open(TOTAL_UV_PATH, 'w', newline='', encoding='utf-8') as f:
                    writer = csv.writer(f)
                    writer.writerow(['total_uv'])
                    writer.writerow([total_uv])
            logger.info(f"UV计数更新: {total_uv}")

        else:
            # 读取现有UV
            with file_lock:
                with open(TOTAL_UV_PATH, 'r', encoding='utf-8') as f:
                    reader = csv.reader(f)
                    next(reader)
                    total_uv = int(next(reader)[0])
            logger.info(f"非新访客，当前UV: {total_uv}")

        return jsonify({
            "success": True,
            "total_visitors": total_uv,
            "current_visitor": {
                "datetime": current_datetime, 
                "ip": current_ip,
                "country": current_country,
                "city": current_city
            }
        }), 200

    except Exception as e:
        logger.error(f"处理访问时出错: {str(e)}", exc_info=True)
        return jsonify({
            "success": False,
            "error": str(e),
            "total_visitors": "Error"
        }), 500

init_files()
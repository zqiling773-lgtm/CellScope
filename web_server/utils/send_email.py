import csv
from email import encoders
from email.header import Header
from email.mime.base import MIMEBase
from email.utils import formataddr
import os
from pathlib import Path
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import zipfile

from flask import request
from config.paths import PathConfig

sender_email = os.getenv("MAIL_SENDER")
password = os.getenv("MAIL_PASSWORD")
def sendResultEmail(result):
    taskUUid = result.get('taskUUid')
    
    # 读取任务信息
    with open(PathConfig.get_path('test_csv_file'), 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row['uuid'] == taskUUid:
                task_info = row
                break
    
    receiver_email = task_info.get('userEmail', '').strip()
    print(f"Receiver email: {receiver_email}")
    
    if not receiver_email:
        print(f"No email provided for task {taskUUid}, skipping email sending.")
        return
    
    if not is_valid_email(receiver_email):
        print(f"Invalid email format for task {taskUUid}: {receiver_email}, skipping email sending.")
        return

    try:
        msg = MIMEMultipart('alternative')
        msg['Subject'] = Header('Processing Results - Task Completed', 'utf-8')  
        msg['From'] = formataddr(('CellScope Processing Server', sender_email)) 
        msg['To'] = formataddr(('User', receiver_email))  

        text = f"Task {taskUUid} has been completed successfully. Please check the attachment for results."
        html = f"""
        <html>
          <body>
            <p>Hello,<br>
            Your task {taskUUid} has been completed successfully. Please check the attachment for the processing results.</p>
            <p>You can also view your results online by visiting the result page with your task ID.</p>
            <p>Thank you for using our service!</p>
          </body>
        </html>
        """
        
        part1 = MIMEText(text, 'plain')
        part2 = MIMEText(html, 'html')

        msg.attach(part1)
        msg.attach(part2)

        npy_file_path = result.get('npy_file_path')
        zip_dir = Path(PathConfig.get_path('result_zip'))
        zip_file_path = zip_dir/f'{taskUUid}.zip'

        with zipfile.ZipFile(zip_file_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
            zipf.write(npy_file_path, os.path.basename(npy_file_path))

        with open(zip_file_path, 'rb') as f:
            part = MIMEBase('application', 'octet-stream')
            part.set_payload(f.read())
            encoders.encode_base64(part)
            part.add_header('Content-Disposition', f'attachment; filename={os.path.basename(zip_file_path)}')
            msg.attach(part)

        server = smtplib.SMTP_SSL('smtp.qcloudmail.com', 465)
        server.login(sender_email, password)
        msg_str = msg.as_string().encode('utf-8') 
        server.sendmail(sender_email, receiver_email, msg_str)
        server.quit()
        
        print(f"Email sent successfully to {receiver_email} for task {taskUUid}")

    except Exception as e:
        print(f"Failed to send email for task {taskUUid}: {str(e)}")

    return

def senderrorEmail(error):
    
    taskUUid = error.get('taskUUid')
    
    # 读取任务信息
    with open(PathConfig.get_path('test_csv_file'), 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row['uuid'] == taskUUid:
                task_info = row
                break

    receiver_email = task_info.get('userEmail', '').strip()
    print(f"Receiver email for error: {receiver_email}")
    
    # 如果没有邮箱或邮箱为空，跳过发送邮件
    if not receiver_email:
        print(f"No email provided for task {taskUUid}, skipping error email sending.")
        return
    
    # 验证邮箱格式
    if not is_valid_email(receiver_email):
        print(f"Invalid email format for task {taskUUid}: {receiver_email}, skipping error email sending.")
        return

    try:
        # 创建邮件
        msg = MIMEMultipart('alternative')
        msg['Subject'] = Header('Processing Error - Task Failed', 'utf-8')  
        msg['From'] = formataddr(('CellScope Processing Server', sender_email))  
        msg['To'] = formataddr(('User', receiver_email))  

        text = f"Task {taskUUid} has failed during processing. Please try again or contact support."
        html = f"""
        <html>
          <body>
            <p>Hello,<br>
            Unfortunately, your task {taskUUid} has failed during processing.</p>
            <p>Please try submitting your data again, or contact our support team if the problem persists.</p>
            <p>We apologize for any inconvenience.</p>
          </body>
        </html>
        """
        
        part1 = MIMEText(text, 'plain')
        part2 = MIMEText(html, 'html')

        msg.attach(part1)
        msg.attach(part2)

        # 发送邮件
        server = smtplib.SMTP_SSL('smtp.qcloudmail.com', 465)
        server.login(sender_email, password)
        msg_str = msg.as_string().encode('utf-8') 
        server.sendmail(sender_email, receiver_email, msg_str)
        server.quit()
        
        print(f"Error email sent successfully to {receiver_email} for task {taskUUid}")

    except Exception as e:
        print(f"Failed to send error email for task {taskUUid}: {str(e)}")
        # 不抛出异常，让程序继续执行

    return

def is_valid_email(email):
    """验证邮箱格式是否正确"""
    import re
    pattern = r'^[^\s@]+@[^\s@]+\.[^\s@]+$'
    return re.match(pattern, email) is not None
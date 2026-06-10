import csv
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.header import Header
from email.utils import formataddr
# from flask import request

def sendContactEmail(data):
    sender_email = os.getenv("MAIL_SENDER")
    password = os.getenv("MAIL_PASSWORD")
    receiver_email = os.getenv("MAIL_RECEIVER")

    msg = MIMEMultipart('alternative')
    msg['Subject'] = Header('用户反馈', 'utf-8') 

    msg['From'] = formataddr(('From_web_server', sender_email))  
    msg['To'] = formataddr(('myself', receiver_email))  

    text = f"Name: {data['name']}\nEmail: {data['email']}\nPhone: {data['phone']}\nMessage: {data['message']}"
    part1 = MIMEText(text, 'plain','utf-8')

    msg.attach(part1)

    server = smtplib.SMTP_SSL('smtp.qcloudmail.com', 465)
    server.login(sender_email, password)
    msg_str = msg.as_string().encode('utf-8')  
    server.sendmail(sender_email, receiver_email, msg_str)
    server.quit()
    return


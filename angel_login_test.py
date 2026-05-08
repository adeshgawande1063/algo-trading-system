from smartapi import SmartConnect
import pyotp

API_KEY = "OVHprNQ1"
CLIENT_ID = "PII07172"
PASSWORD = "Adesh@123456"
TOTP_SECRET = "573819"

obj = SmartConnect(api_key=API_KEY)

otp = pyotp.TOTP(TOTP_SECRET).now()
session = obj.generateSession(CLIENT_ID, PASSWORD, otp)

print("LOGIN SUCCESS")
print(session)

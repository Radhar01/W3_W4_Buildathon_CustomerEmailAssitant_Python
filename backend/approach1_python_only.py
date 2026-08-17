# =================================================================
# APPROACH 1  -  FULLY PYTHON
# Receives Gmail (IMAP), stores in Google Sheets, runs the brain,
# sends the reply (SMTP), logs the response. No n8n.
#
# NOTE: the print() lines are ONLY for learning - they let you watch
# the flow, and show exactly where this file hands off to the brain.
# =================================================================

import os
import csv
import time
import email
import imaplib
import smtplib
from email.mime.text import MIMEText
from email.header import decode_header
from dotenv import load_dotenv

import gspread
from google.oauth2.service_account import Credentials

# ==== INTEGRATION POINT #1 ====
# Importing the brain RUNS all of email_brain.py top-to-bottom right here,
# which builds the knowledge base ONCE. Watch for the [BRAIN] lines above
# the [APPROACH1] lines when you start the program.
print("[APPROACH1] importing the brain (this triggers the one-time KB build)...")
from email_brain import answer_email
print("[APPROACH1] brain imported and ready.\n")

load_dotenv()

# resolve paths relative to THIS file's folder (backend/) and to the project
# root (one level up), so it no longer matters what directory you launch the
# script from after the backend/frontend split.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)

GMAIL_ADDRESS = os.getenv("GMAIL_ADDRESS")            # your gmail address
GMAIL_APP_PASSWORD = os.getenv("GMAIL_APP_PASSWORD")  # 16-char app password
SHEET_ID = os.getenv("SHEET_ID")                      # the long id from the sheet URL
POLL_SECONDS = 20                                     # how often to check the inbox


# ---- Google Sheets setup (service account) ----
def get_sheet():
    scopes = ["https://www.googleapis.com/auth/spreadsheets"]
    creds = Credentials.from_service_account_file(
        os.path.join(BASE_DIR, "service_account.json"), scopes=scopes)
    gc = gspread.authorize(creds)
    return gc.open_by_key(SHEET_ID).sheet1

print("[APPROACH1] connecting to Google Sheets...")
sheet = get_sheet()
print("[APPROACH1] Google Sheets connected.\n")


# ---- STEP 2: store an incoming email as a new row ----
def store_email_row(sender, subject, body):
    sheet.append_row([
        time.strftime("%Y-%m-%d %H:%M:%S"),
        "INCOMING", sender, subject, body, "", ""
    ])


# ---- STEP 6 (log): store the response as a new row ----
def log_response_row(result):
    sheet.append_row([
        time.strftime("%Y-%m-%d %H:%M:%S"),
        "RESPONSE", result["sender"], result["subject"], result["reply"],
        result["source"], f'{result["confidence"]}% in {result["elapsed_seconds"]}s'
    ])


# ---- write a clean one-row-per-email log for the dashboard to read ----
# kept at the project root (not inside backend/) since the frontend dashboard
# reads this same file - it is shared output, not backend-only code.
LOG_CSV = os.path.join(PROJECT_ROOT, "assistant_log.csv")

def log_to_csv(result):
    file_exists = os.path.exists(LOG_CSV)
    with open(LOG_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            # write the header row only the first time
            writer.writerow(["timestamp", "sender", "subject", "source",
                             "confidence", "elapsed_seconds", "status"])
        status = "needs_human" if result["source"] == "fallback_human" else "answered"
        writer.writerow([
            time.strftime("%Y-%m-%d %H:%M:%S"),
            result["sender"], result["subject"], result["source"],
            result["confidence"], result["elapsed_seconds"], status
        ])


# ---- read the plain-text body out of an email message ----
def get_body(msg):
    if msg.is_multipart():
        for part in msg.walk():
            if part.get_content_type() == "text/plain":
                return part.get_payload(decode=True).decode(errors="ignore")
        return ""
    return msg.get_payload(decode=True).decode(errors="ignore")


# ---- decide whether an email is automated / should NOT be replied to ----
# This stops the assistant replying to notifications, no-reply addresses,
# and bounce messages - which is what caused the wrong reply earlier.
SKIP_SENDER_WORDS = ["noreply", "no-reply", "no_reply", "donotreply",
                     "do-not-reply", "mailer-daemon", "postmaster"]

def is_automated(sender, msg):
    s = (sender or "").lower()

    # 1) sender address looks automated (e.g. privacy-noreply@..., mailer-daemon@...)
    for word in SKIP_SENDER_WORDS:
        if word in s:
            return True

    # 2) don't reply to our own address (avoids talking to ourselves in a loop)
    if s == (GMAIL_ADDRESS or "").lower():
        return True

    # 3) standard email headers that mark automated / bulk / notification mail
    auto = (msg.get("Auto-Submitted", "") or "").lower()
    if auto and auto != "no":
        return True
    precedence = (msg.get("Precedence", "") or "").lower()
    if precedence in ("bulk", "list", "junk", "auto_reply"):
        return True

    return False


# ---- STEP 1: check the inbox for unread emails ----
def check_inbox():
    imap = imaplib.IMAP4_SSL("imap.gmail.com")
    imap.login(GMAIL_ADDRESS, GMAIL_APP_PASSWORD)
    imap.select("inbox")

    status, data = imap.search(None, "UNSEEN")     # only unread mails
    emails = []
    for num in data[0].split():
        status, raw = imap.fetch(num, "(RFC822)")
        msg = email.message_from_bytes(raw[0][1])

        sender = email.utils.parseaddr(msg.get("From"))[1]

        subject_raw = decode_header(msg.get("Subject", ""))[0][0]
        if isinstance(subject_raw, bytes):
            subject = subject_raw.decode(errors="ignore")
        else:
            subject = subject_raw or ""

        # skip automated / no-reply / bounce emails - do NOT reply to them
        if is_automated(sender, msg):
            print(f"[APPROACH1]   skipping automated email from {sender}")
            continue

        body = get_body(msg)
        emails.append((sender, subject, body))

    imap.close()
    imap.logout()
    return emails


# ---- STEP 6 (send): send the reply email ----
def send_reply(to_addr, subject, body):
    msg = MIMEText(body)
    msg["Subject"] = "Re: " + subject
    msg["From"] = GMAIL_ADDRESS
    msg["To"] = to_addr
    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
        server.login(GMAIL_ADDRESS, GMAIL_APP_PASSWORD)
        server.send_message(msg)


# ---- MAIN LOOP: keep watching the inbox ----
if __name__ == "__main__":
    print("[APPROACH1] Assistant is running. Watching the inbox...\n")

    while True:
        try:
            print("[APPROACH1] STEP 1: checking inbox for unread emails...")
            new_emails = check_inbox()               # step 1
            print(f"[APPROACH1]   found {len(new_emails)} new email(s)")

            for sender, subject, body in new_emails:
                print(f"\n[APPROACH1] --- processing email from {sender} | {subject} ---")

                print("[APPROACH1] STEP 2: storing the incoming email in Google Sheets")
                store_email_row(sender, subject, body)       # step 2

                # ==== INTEGRATION POINT #2 ====
                # This is where APPROACH1 hands the email to the BRAIN.
                # Control leaves this file and runs inside email_brain.py,
                # then comes back with the finished result dictionary.
                print("[APPROACH1] >>>>>>>>> HANDING OFF to email_brain.answer_email() >>>>>>>>>")
                result = answer_email(sender, subject, body)  # steps 3-6 (brain)
                print("[APPROACH1] <<<<<<<<< BACK from the brain with a result <<<<<<<<<")

                print("[APPROACH1] STEP 6: sending the reply email (SMTP)")
                send_reply(sender, subject, result["reply"])  # step 6: send

                print("[APPROACH1] STEP 6: logging the response in Google Sheets")
                log_response_row(result)                      # step 6: log
                log_to_csv(result)                            # also log for the dashboard

                print(f"[APPROACH1]   DONE: replied via {result['source']} "
                      f"({result['confidence']}%, {result['elapsed_seconds']}s)")

        except Exception as e:
            print("[APPROACH1] Error:", e)

        print(f"[APPROACH1] sleeping {POLL_SECONDS}s before checking again...\n")
        time.sleep(POLL_SECONDS)   # wait, then check again
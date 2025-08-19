from flask import Flask, render_template, request, redirect, url_for, flash, jsonify, send_from_directory
import logging
import threading
from datetime import datetime
from web3 import Web3
import os, sqlite3, json, requests
from dotenv import load_dotenv
from spam_inference_4 import OptimizedSpamInference as SpamInference

# ──────────────── Config and Initialization ────────────────
# ⚠️ WARNING: The API keys and private key are hardcoded below.
# This is a major security risk. It is strongly recommended that you
# use environment variables instead.
app = Flask(__name__)
app.secret_key = 'quantumflow-secret-key'
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
model_lock = threading.Lock()
blockchain_enabled = True

# Hardcoded secrets (Do NOT do this in a real project)
PINATA_JWT = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJ1c2VySW5mb3JtYXRpb24iOnsiaWQiOiI3YmQwYjIxYS1lNDk5LTRhZjctYjk0NS0zMjkxOWVlMzgyODUiLCJlbWFpbCI6InN1YmhvYnJvdG8xMjNAZ21haWwuY29tIiwiZW1haWxfdmVyaWZpZWQiOnRydWUsInBpbl9wb2xpY3kiOnsicmVnaW9ucyI6W3siZGVzaXJlZFJlcGxpY2F0aW9uQ291bnQiOjEsImlkIjoiRlJBMSJ9LHsiZGVzaXJlZFJlcGxpY2F0aW9uQ291bnQiOjEsImlkIjoiTllDMSJ9XSwidmVyc2lvbiI6MX0sIm1mYV9lbmFibGVkIjpmYWxzZSwic3RhdHVzIjoiQUNUSVZFIn0sImF1dGhlbnRpY2F0aW9uVHlwZSI6InNjb3BlZEtleSIsInNjb3BlZEtleUtleSI6IjIxY2EyaWNyYmUwOGY1MDU5NmViIiwic2NvcGVkS2V5U2VjcmV0IjoiZjE0MmM0YTc4MTVhZDk5NWRkYWNkNTA5OTYzMmQwNTk2NzU3M2NlNDA5MzUwYjUxYzg3MDU5NWQxNDgyNmU0ZCIsImV4cCI6MTc4MTc4OTA4OX0.pF42TVqtZ6bXPcejKy2oIEXaSICAPXVfLc_b5k2yysM"  # Pinata JWT
PRIVATE_KEY = "0x917be109b1ef41b615cbc8defac507b1a308a657b0a1bb9300e39e060648fef8"

# You have two ABI_PATH variables in your code. This is the correct one to use.
# Please ensure this path is correct for your system.
ABI_PATH = "C:\\Users\\KIIT\\Downloads\\sas\\Final Final Final\\Block_Creator.json"
CONTRACT_ADDRESS = "0x9D7f74d0C41E726EC95884E0e97Fa6129e3b5E99"

# Try to connect to the blockchain and load the contract ABI
try:
    w3 = Web3(Web3.HTTPProvider("http://127.0.0.1:7545"))
    if w3.is_connected():
        logger.info("✅ Connected to Ganache")
        with open(ABI_PATH) as f:
            ABI = json.load(f)
        ACCOUNT = w3.eth.account.from_key(PRIVATE_KEY)
        contract = w3.eth.contract(address=CONTRACT_ADDRESS, abi=ABI)
        blockchain_enabled = True
    else:
        logger.warning("❌ Ganache RPC not reachable - blockchain features disabled")
        blockchain_enabled = False
except Exception as e:
    logger.error(f"❌ Blockchain initialization failed: {e}")
    blockchain_enabled = False

# ──────────────── In-Memory DBs ────────────────
activation_db = []
block_db = []
tower_db = []

# ──────────────── Routes ────────────────
@app.route("/activation.html", methods=["GET", "POST"])
def activation():
    db_path = os.path.join(os.getcwd(), "customers.db")

    if request.method == "POST":
        fullname = request.form.get("name", "").strip()
        pincode_str = request.form.get("address", "").strip()
        number = request.form.get("number", "").strip()
        conn_type = request.form.get("type", "").strip()
        status = request.form.get("status", "").strip()

        if not (fullname and pincode_str and number and conn_type and status):
            flash("❌ All fields are required.", "error")
            return render_template("activation.html")

        try:
            pincode = int(pincode_str)
            if len(str(pincode)) != 6:
                raise ValueError()
        except ValueError:
            flash("❌ Pincode must be a 6-digit number.", "error")
            return render_template("activation.html")

        try:
            phone = int(number)
            if len(str(phone)) != 10:
                raise ValueError()
        except ValueError:
            flash("❌ Phone number must be a 10-digit number.", "error")
            return render_template("activation.html")

        if not os.path.exists(db_path):
            flash("❌ customers.db not found.", "error")
            return render_template("activation.html")

        try:
            conn = sqlite3.connect(db_path)
            cursor = conn.cursor()

            cursor.execute("SELECT connection_type, status FROM customers WHERE phone = ?", (phone,))
            result = cursor.fetchone()

            if result:
                existing_type, existing_status = result
                if existing_type == conn_type and existing_status == status:
                    flash("⚠️ User already exists. Invalid entry.", "error")
                elif existing_status == "Inactive" and status == "Active":
                    cursor.execute("""
                        UPDATE customers
                        SET fullname = ?, pincode = ?, connection_type = ?, status = ?
                        WHERE phone = ?
                    """, (fullname, pincode, conn_type, status, phone))
                    conn.commit()
                    flash("✅ Inactive record updated to Active.", "success")
                else:
                    flash("⚠️ Record exists but cannot be updated with current status.", "error")
            else:
                cursor.execute("""
                    INSERT INTO customers (fullname, pincode, phone, connection_type, status)
                    VALUES (?, ?, ?, ?, ?)
                """, (fullname, pincode, phone, conn_type, status))
                conn.commit()
                flash("✅ Entry Successful! Number activated.", "success")

        except Exception as e:
            flash(f"❌ Error: {str(e)}", "error")
        finally:
            conn.close()

    return render_template("activation.html")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/login.html", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        userid = request.form["userid"].strip()
        password = request.form["password"].strip()
        if check_credentials(userid, password):
            flash("🎉 Hey! Logged in successfully! ✨", "success")
            return redirect(url_for("dashboard"))
        flash("❌ Invalid credentials. Please try again. 🔐", "error")
    return render_template("login.html")

@app.route("/dashboard.html")
def dashboard():
    return render_template("dashboard.html")

@app.route("/tower.html", methods=["GET", "POST"])
def tower():
    db_path = os.path.join(os.getcwd(), "towers.db")
    if request.method == "POST":
        tower_id = request.form["towerId"].strip()
        lat = request.form["latitude"].strip()
        lon = request.form["longitude"].strip()
        range_miles = request.form["range"].strip()
        network = request.form["network"].strip()

        if not (tower_id and lat and lon and range_miles and network):
            flash("❌ All fields are required.", "error")
            return render_template("tower.html")

        try:
            lat = float(lat)
            lon = float(lon)
            range_miles = int(range_miles)
        except ValueError:
            flash("❌ Invalid numeric values.", "error")
            return render_template("tower.html")

        if not os.path.exists(db_path):
            flash("❌ towers.db not found.", "error")
            return render_template("tower.html")

        try:
            conn = sqlite3.connect(db_path)
            cur = conn.cursor()
            cur.execute("SELECT 1 FROM towers WHERE tower_id = ? OR latitude = ? OR longitude = ?",
                        (tower_id, lat, lon))
            if cur.fetchone():
                flash("⚠️ Tower already exists.", "error")
            else:
                cur.execute("""
                    INSERT INTO towers (tower_id, latitude, longitude, range, network)
                    VALUES (?, ?, ?, ?, ?)
                """, (tower_id, lat, lon, range_miles, network))
                conn.commit()
                flash("✅ Tower deployed successfully", "success")
        except Exception as e:
            flash(f"❌ Error: {str(e)}", "error")
        finally:
            conn.close()
    return render_template("tower.html")

def check_credentials(userid, password):
    db_path = os.path.join(os.getcwd(), "users.db")
    if not os.path.exists(db_path):
        print("❌ users.db not found")
        return False

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    print("📄 All users in DB:")
    for row in cur.execute("SELECT * FROM users"):
        print(f"   → {row}")

    print(f"🔍 Verifying login: userid='{userid}' password='{password}'")

    cur.execute("SELECT * FROM users WHERE userid = ? AND password = ?", (userid, password))
    result = cur.fetchone()

    print(f"✅ Match found: {bool(result)}")
    conn.close()
    return result is not None

# ──────────────── Informational Pages ────────────────
@app.route('/aboutus.html')
def about():
    return render_template('aboutus.html')

@app.route('/blog.html')
def blog():
    return render_template('blog.html')

@app.route('/cases.html')
def case_studies():
    return render_template('cases.html')

@app.route('/docs.html')
def documentation():
    return render_template('docs.html')

@app.route('/features.html')
def features():
    return render_template('features.html')

@app.route('/pricing.html')
def pricing():
    return render_template('pricing.html')

# ──────────────── Model Initialization ────────────────
def initialize_model():
    # Construct an absolute path to the pickle file relative to the script's location.
    # This is a safer way to ensure the file is found.
    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(script_dir, "spam_models.pkl")
    history_file = "caller_hist.json"

    # Before trying to load, check if the model file actually exists.
    # This provides a more helpful error message than a generic FileNotFoundError.
    if not os.path.exists(model_path):
        logger.error(f"❌ SpamInference model file not found at: {model_path}")
        return None

    # Handle history file cleanup if it exists but is empty or corrupt.
    if os.path.exists(history_file):
        try:
            if os.path.getsize(history_file) == 0:
                os.remove(history_file)
            else:
                with open(history_file, 'r') as f:
                    content = f.read().strip()
                    if not content:
                        os.remove(history_file)
                    else:
                        json.loads(content)
        except (json.JSONDecodeError, OSError):
            try:
                os.remove(history_file)
            except OSError:
                pass

    try:
        model = SpamInference(pkl_path=model_path, history_path=history_file)
        logger.info("✅ SpamInference model initialized successfully")
        return model
    except Exception as e:
        logger.error(f"❌ Failed to initialize SpamInference: {e}")
        return None

# The model is initialized once when the application starts.
model = initialize_model()

# ──────────────── Core Logic ────────────────
def is_registered(num1, num2, tower_id):
    try:
        with sqlite3.connect("customers.db") as conn:
            cur = conn.cursor()
            cur.execute("SELECT 1 FROM customers WHERE phone=?", (num1,))
            if cur.fetchone() is None:
                return False
            cur.execute("SELECT 1 FROM customers WHERE phone=?", (num2,))
            if cur.fetchone() is None:
                return False
        with sqlite3.connect("towers.db") as conn:
            cur = conn.cursor()
            cur.execute("SELECT 1 FROM towers WHERE tower_id=?", (tower_id,))
            if cur.fetchone() is None:
                return False
        return True
    except Exception as e:
        logger.error(f"DB Check Failed: {e}")
        return False

def pin_to_ipfs(data):
    try:
        res = requests.post(
            "https://api.pinata.cloud/pinning/pinJSONToIPFS",
            headers={
                "Authorization": f"Bearer {PINATA_JWT}",
                "Content-Type": "application/json"
            },
            json={"pinataContent": data},
            timeout=30
        )
        res.raise_for_status()
        return res.json()["IpfsHash"]
    except Exception as e:
        logger.error(f"IPFS pinning failed: {e}")
        raise

def perform_spam_detection(spam_data):
    with model_lock:
        if model is None:
            # Return an error if the model failed to load
            return {"spam_score": 0.0, "is_spam": False, "error": "Model not available", "stored": False}
        try:
            result = model.predict(spam_data)
            model.save_history_json()
            result["stored"] = True
            return result
        except Exception as e:
            logger.error(f"Spam detection failed: {e}")
            return {"spam_score": 0.0, "is_spam": False, "error": str(e), "stored": False}

# ──────────────── API Endpoints ────────────────
@app.route("/block.html")
def root():
    return render_template("block.html")

@app.route("/detect_spam", methods=["POST"])
def detect():
    try:
        data = request.get_json(force=True)
        required_fields = ["caller_number", "callee_number", "timestamp", "duration"]
        for field in required_fields:
            if field not in data:
                return jsonify({"error": f"Missing required field: {field}"}), 400
        result = perform_spam_detection(data)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/submit", methods=["POST"])
def submit():
    if not blockchain_enabled:
        return jsonify(ok=False, reason="Blockchain disabled"), 503
    try:
        data = request.get_json(force=True)
        required_fields = ['caller', 'callee', 'towerId', 'timestamp', 'duration', 'callType']
        for field in required_fields:
            if field not in data:
                return jsonify(ok=False, reason=f"Missing field: {field}"), 400

        caller = str(data["caller"])
        callee = str(data["callee"])
        tower_id = data["towerId"]
        timestamp = data["timestamp"]
        duration_seconds = int(data["duration"])
        call_type = data["callType"]

        if not is_registered(caller, callee, tower_id):
            return jsonify(ok=False, reason="Caller/Callee or Tower not registered"), 400

        spam_data = {
            "caller_number": caller,
            "callee_number": callee,
            "timestamp": timestamp,
            "duration": duration_seconds
        }
        spam_result = perform_spam_detection(spam_data)

        if "error" in spam_result:
            return jsonify(ok=False, reason="Spam detection failed", spam_detection=spam_result), 500

        ipfs_data = {
            "caller": caller,
            "callee": callee,
            "towerId": tower_id,
            "timestamp": timestamp,
            "duration": duration_seconds,
            "callType": call_type,
            "spam_detection": spam_result
        }

        cid = pin_to_ipfs(ipfs_data)

        tx = contract.functions.createMeta(cid).build_transaction({
            "from": ACCOUNT.address,
            "nonce": w3.eth.get_transaction_count(ACCOUNT.address),
            "gas": 220000,
            "gasPrice": w3.to_wei("5", "gwei"),
            "chainId": w3.eth.chain_id
        })
        signed_tx = ACCOUNT.sign_transaction(tx)
        tx_hash = w3.eth.send_raw_transaction(signed_tx.raw_transaction)
        receipt = w3.eth.wait_for_transaction_receipt(tx_hash)

        return jsonify({
            "ok": True,
            "cid": cid,
            "txHash": tx_hash.hex(),
            "blockNumber": receipt.blockNumber,
            "spam_detection": spam_result
        })
    except Exception as e:
        logger.error(f"Blockchain submission error: {e}")
        return jsonify(ok=False, reason=str(e)), 500

@app.route("/health")
def health():
    return jsonify({
        "status": "healthy",
        "model_loaded": model is not None,
        "blockchain_enabled": blockchain_enabled
    })

# ──────────────── Entry Point ────────────────
if __name__ == "__main__":
    print("🚀 Flask app running with Web3 + Pinata integration.")
    app.run(debug=True)
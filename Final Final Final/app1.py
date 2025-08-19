from flask import Flask, render_template, request, redirect, url_for, flash, jsonify
import logging
import threading
from datetime import datetime
from web3 import Web3
import os, sqlite3, json, requests
from spam_inference_4 import OptimizedSpamInference as SpamInference

# ───────────────────────────────
# App + Logging
# ───────────────────────────────
app = Flask(__name__)
app.secret_key = 'quantumflow-secret-key'
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
model_lock = threading.Lock()
blockchain_enabled = True

# ───────────────────────────────
# Stable paths (script-relative)
# ───────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Guarantee our CWD matches script dir so any relative paths in other modules work
os.chdir(BASE_DIR)

ABI_PATH = os.path.join(BASE_DIR, "Block_Creator.json")
MODEL_PKL = os.path.join(BASE_DIR, "spam_models.pkl")
HISTORY_JSON = os.path.join(BASE_DIR, "caller_hist.json")

CUSTOMERS_DB = os.path.join(BASE_DIR, "customers.db")
TOWERS_DB    = os.path.join(BASE_DIR, "towers.db")
USERS_DB     = os.path.join(BASE_DIR, "users.db")
SPAM_DB      = os.path.join(BASE_DIR, "spam_detection.db")

# ───────────────────────────────
# KEYS (you asked to keep them inline)
# ───────────────────────────────
PINATA_JWT = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJ1c2VySW5mb3JtYXRpb24iOnsiaWQiOiIxMjZjZGNiZS0yNTdiLTQzNDMtYTA1Zi0zNWY5Mjg5MTVmNGYiLCJlbWFpbCI6ImFuYW55YWJpc29pMjAwNEBnbWFpbC5jb20iLCJlbWFpbF92ZXJpZmllZCI6dHJ1ZSwicGluX3BvbGljeSI6eyJyZWdpb25zIjpbeyJkZXNpcmVkUmVwbGljYXRpb25Db3VudCI6MSwiaWQiOiJGUkExIn0seyJkZXNpcmVkUmVwbGljYXRpb25Db3VudCI6MSwiaWQiOiJOWUMxIn1dLCJ2ZXJzaW9uIjoxfSwibWZhX2VuYWJsZWQiOmZhbHNlLCJzdGF0dXMiOiJBQ1RJVkUifSwiYXV0aGVudGljYXRpb25UeXBlIjoic2NvcGVkS2V5Iiwic2NvcGVkS2V5S2V5IjoiZDFmOWFkYzBlMWQ4MWE4YjY2NDgiLCJzY29wZWRLZXlTZWNyZXQiOiJkYWE5M2ZhZDE0NGQ2NTkxYzNhYmI2Y2E4YjFjNzM4M2EzNjVlYjRiMDU4MjBkOTljMmFiNjMzMGRmNWY4NGU2IiwiZXhwIjoxNzg2NjMzNTUyfQ._bwjRtqogPYaOQxneGUr9wccOUNIhdWKqJd8AIKZHNA"
PRIVATE_KEY = "0x917be109b1ef41b615cbc8defac507b1a308a657b0a1bb9300e39e060648fef8"
CONTRACT_ADDRESS = "0x9D7f74d0C41E726EC95884E0e97Fa6129e3b5E99"

# ───────────────────────────────
# DB helpers
# ───────────────────────────────
def ensure_db_schema():
    """
    Ensure all required tables exist so warm-start queries never fail with 'no such table'.
    This is safe to run every startup.
    """
    # users.db
    with sqlite3.connect(USERS_DB) as conn:
        cur = conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS users (
                userid TEXT PRIMARY KEY,
                password TEXT NOT NULL
            )
        """)
        conn.commit()

    # customers.db
    with sqlite3.connect(CUSTOMERS_DB) as conn:
        cur = conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS customers (
                fullname TEXT,
                pincode INTEGER,
                phone TEXT PRIMARY KEY,
                connection_type TEXT,
                status TEXT
            )
        """)
        conn.commit()

    # towers.db
    with sqlite3.connect(TOWERS_DB) as conn:
        cur = conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS towers (
                tower_id TEXT PRIMARY KEY,
                latitude REAL,
                longitude REAL,
                range INTEGER,
                network TEXT
            )
        """)
        conn.commit()

    # spam_detection.db — this is the one the warm-start SQL reads from
    with sqlite3.connect(SPAM_DB) as conn:
        cur = conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS call_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                caller_number TEXT,
                callee_number TEXT,
                duration INTEGER,
                date TEXT,
                timestamp TEXT
            )
        """)
        conn.commit()

# Run schema guard at startup
ensure_db_schema()

# ───────────────────────────────
# Blockchain init
# ───────────────────────────────
try:
    w3 = Web3(Web3.HTTPProvider("http://127.0.0.1:7545"))
    if w3.is_connected():
        logger.info("✅ Connected to Ganache")
        with open(ABI_PATH, "r") as f:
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

# ───────────────────────────────
# In-memory placeholders (UI)
# ───────────────────────────────
activation_db = []
block_db = []
tower_db = []

# ───────────────────────────────
# Model init
# ───────────────────────────────
def initialize_model():
    # Clean/validate history JSON if present
    if os.path.exists(HISTORY_JSON):
        try:
            if os.path.getsize(HISTORY_JSON) == 0:
                os.remove(HISTORY_JSON)
            else:
                with open(HISTORY_JSON, "r") as f:
                    content = f.read().strip()
                    if not content:
                        os.remove(HISTORY_JSON)
                    else:
                        json.loads(content)
        except Exception:
            try:
                os.remove(HISTORY_JSON)
            except OSError:
                pass

    if not os.path.exists(MODEL_PKL):
        logger.error(f"❌ SpamInference model file not found at: {MODEL_PKL}")
        return None

    try:
        # NOTE: spam_inference_4 internally does a warm start from spam_detection.db.
        # We’ve ensured the call_logs table exists above.
        model = SpamInference(pkl_path=MODEL_PKL, history_path=HISTORY_JSON)
        logger.info("✅ SpamInference model initialized successfully")
        return model
    except Exception as e:
        logger.error(f"❌ Failed to initialize SpamInference: {e}")
        return None

model = initialize_model()

# ───────────────────────────────
# Utilities
# ───────────────────────────────
def is_registered(num1, num2, tower_id):
    try:
        with sqlite3.connect(CUSTOMERS_DB) as conn:
            cur = conn.cursor()
            cur.execute("SELECT 1 FROM customers WHERE phone=?", (str(num1),))
            if cur.fetchone() is None:
                return False
            cur.execute("SELECT 1 FROM customers WHERE phone=?", (str(num2),))
            if cur.fetchone() is None:
                return False
        with sqlite3.connect(TOWERS_DB) as conn:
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
            return {"spam_score": 0.0, "is_spam": False, "error": "Model not available", "stored": False}
        try:
            result = model.predict(spam_data)
            model.save_history_json()
            result["stored"] = True
            return result
        except Exception as e:
            logger.error(f"Spam detection failed: {e}")
            return {"spam_score": 0.0, "is_spam": False, "error": str(e), "stored": False}

# ───────────────────────────────
# Routes
# ───────────────────────────────
@app.route("/activation.html", methods=["GET", "POST"])
def activation():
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

        if not os.path.exists(CUSTOMERS_DB):
            flash("❌ customers.db not found.", "error")
            return render_template("activation.html")

        try:
            conn = sqlite3.connect(CUSTOMERS_DB)
            cursor = conn.cursor()

            cursor.execute("SELECT connection_type, status FROM customers WHERE phone = ?", (str(phone),))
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
                    """, (fullname, pincode, conn_type, status, str(phone)))
                    conn.commit()
                    flash("✅ Inactive record updated to Active.", "success")
                else:
                    flash("⚠️ Record exists but cannot be updated with current status.", "error")
            else:
                cursor.execute("""
                    INSERT INTO customers (fullname, pincode, phone, connection_type, status)
                    VALUES (?, ?, ?, ?, ?)
                """, (fullname, pincode, str(phone), conn_type, status))
                conn.commit()
                flash("✅ Entry Successful! Number activated.", "success")

        except Exception as e:
            flash(f"❌ Error: {str(e)}", "error")
        finally:
            try:
                conn.close()
            except Exception:
                pass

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

        if not os.path.exists(TOWERS_DB):
            flash("❌ towers.db not found.", "error")
            return render_template("tower.html")

        try:
            conn = sqlite3.connect(TOWERS_DB)
            cur = conn.cursor()
            cur.execute(
                "SELECT 1 FROM towers WHERE tower_id = ? OR latitude = ? OR longitude = ?",
                (tower_id, lat, lon)
            )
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
            try:
                conn.close()
            except Exception:
                pass
    return render_template("tower.html")

def check_credentials(userid, password):
    if not os.path.exists(USERS_DB):
        logger.error("❌ users.db not found")
        return False
    try:
        with sqlite3.connect(USERS_DB) as conn:
            cur = conn.cursor()
            cur.execute("SELECT 1 FROM users WHERE userid = ? AND password = ?", (userid, password))
            row = cur.fetchone()
            return row is not None
    except Exception as e:
        logger.error(f"Login check failed: {e}")
        return False

# Informational pages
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

# Core pages/APIs
@app.route("/block.html")
def block_root():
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

        if "error" in spam_result and spam_result["error"]:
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

# ───────────────────────────────
# Entry
# ───────────────────────────────
if __name__ == "__main__":
    print("🚀 Flask app running with Web3 + Pinata integration.")
    app.run(debug=True)
